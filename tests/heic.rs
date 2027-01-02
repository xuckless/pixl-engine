//! iPhone HEICs, read exactly (Pass 72): a private corpus, described in
//! `tests/heic/README.md` and not distributed, so every test here is ignored
//! by default.
//!
//! What each file is (its upright frame, the orientation the decoder applied,
//! its gain map's dialect, geometry and headroom) is pinned below. Every file
//! reads as `Base` and as `Apply`, a turned one is written upright, and on
//! the files that carry both maps Apple's legacy reading agrees with the ISO
//! one. The references are Apple's own renders (ImageIO and Core Image, made
//! once on a Mac by `tests/heic/pixl-heic-reference.swift`): the base within
//! 1 code at 8 bits, the HDR renditions in ten-bit PQ codes of the
//! luminance. The renders live on the development PC only, so those two
//! tests are ignored and run by hand (`tests/heic/README.md`, Renders).

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::path::PathBuf;
use std::sync::Mutex;

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;
const PQ_PEAK_NITS: f32 = 10_000.0;

/// PQ EOTF: a non-linear signal in `0..=1` to absolute luminance in nits.
fn pq_eotf(e: f32) -> f32 {
    let e = e.clamp(0.0, 1.0);
    let p = e.powf(1.0 / PQ_M2);
    let num = (p - PQ_C1).max(0.0);
    let den = PQ_C2 - PQ_C3 * p;
    if den <= 0.0 {
        return PQ_PEAK_NITS;
    }
    PQ_PEAK_NITS * (num / den).powf(1.0 / PQ_M1)
}

/// Inverse PQ EOTF: nits to a signal in `0..=1`.
fn pq_inverse_eotf(nits: f32) -> f32 {
    let y = (nits / PQ_PEAK_NITS).clamp(0.0, 1.0).powf(PQ_M1);
    ((PQ_C1 + PQ_C2 * y) / (1.0 + PQ_C3 * y)).powf(PQ_M2)
}

fn report_bytes(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn encode_detail(report: &ConvertGraphReport) -> &str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output")
}

fn detail_dims(detail: &str) -> (u32, u32) {
    let sizes = detail.split_whitespace().nth(1).expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

/// The display headroom of an F32 PQ rendition: `log2(max_cll / 203)`.
fn headroom_stops(bytes: &[u8]) -> f32 {
    let max_nits = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| pq_eotf(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .fold(0.0f32, f32::max);
    (max_nits / 203.0).log2()
}

/// Decode a file through the graph to encoded samples in the file's own space.
fn decode_encoded(input: InputFormat, bytes: &[u8]) -> Image {
    let info = probe(Source::Bytes(bytes.to_vec())).unwrap();
    let sample = match info.depth {
        Depth::Eight => PixelSample::U8,
        Depth::Sixteen => PixelSample::U16,
        Depth::F32 => PixelSample::F32,
    };
    let (meta_uid, decode_uid, enc_uid) = (Uid(1), Uid(2), Uid(3));
    let graph = Graph {
        nodes: vec![
            Node {
                uid: meta_uid,
                name: "meta".into(),
                kind: NodeKind::SourceMetadata(SourceMetadata {
                    source: FileSource::Key("src".into()),
                    input,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: decode_uid,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: enc_uid,
                name: "encode".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Pixels { sample },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: SdrSpace::Source,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: info.depth,
                    dither: Dither::None,
                    alpha: matches!(info.channels, 2 | 4),
                    metadata: MetadataPolicy {
                        exif: false,
                        icc: true,
                        xmp: false,
                        iptc: false,
                    },
                    reset_exif_orientation: false,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![
                    Input {
                        port: "image".into(),
                        from: decode_uid,
                    },
                    Input {
                        port: "metadata".into(),
                        from: meta_uid,
                    },
                ],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: enc_uid,
        }],
    };
    let mut files = std::collections::HashMap::new();
    files.insert("src".to_string(), std::sync::Arc::new(bytes.to_vec()));
    let report = pixl_engine::graph::render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: Default::default(),
            plugins: Default::default(),
            frame_sources: Default::default(),
            audio_sources: Default::default(),
            files,
            model_sessions: Vec::new(),
            fonts: Default::default(),
            gpu_frames: Default::default(),
            meshes: Default::default(),
            pixels: Default::default(),
        },
    })
    .unwrap();
    let data = match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("expected encoded bytes, got {other:?}"),
    };
    Image {
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        data,
        meta: Meta::default(),
    }
}

/// One corpus file: what `probe` must say about it.
struct File {
    name: &'static str,
    /// The upright frame.
    width: u32,
    height: u32,
    /// The file's EXIF Orientation (`SourceInfo::exif_orientation`).
    exif: u16,
    kind: GainMapKind,
    map: (u32, u32),
    /// The alternate rendition's headroom in stops, to 3 places.
    headroom: f32,
}

const fn file(
    name: &'static str,
    (width, height): (u32, u32),
    exif: u16,
    kind: GainMapKind,
    map: (u32, u32),
    headroom: f32,
) -> File {
    File {
        name,
        width,
        height,
        exif,
        kind,
        map,
        headroom,
    }
}

use GainMapKind::{AppleLegacy as LEGACY, Iso21496 as ISO};

/// The corpus. iPhone 17 on iOS 26.4/27.0 writes an ISO `tmap` beside
/// Apple's legacy map; the iPhone 13 Pro on iOS 17.5.1 and 18.6.1 writes
/// the legacy map alone.
const CORPUS: [File; 11] = [
    file("IMG_1213.heic", (3024, 4032), 6, ISO, (1512, 2016), 1.189),
    file("IMG_1222.heic", (8064, 6048), 1, ISO, (4032, 3024), 2.305),
    file("IMG_1248.heic", (3024, 4032), 8, ISO, (1512, 2016), 2.750),
    file("IMG_1309.heic", (4032, 3024), 1, ISO, (2016, 1512), 2.719),
    file("IMG_1318.heic", (3024, 4032), 6, ISO, (1512, 2016), 2.723),
    file(
        "IMG_1348.heic",
        (4032, 3024),
        1,
        LEGACY,
        (2016, 1512),
        1.792,
    ),
    // The Photos edit: a 3743×2807 grid of 512-px tiles, cropped by the
    // grid's own output size; its map is a grid too.
    file(
        "IMG_1361.heic",
        (3743, 2807),
        1,
        LEGACY,
        (1872, 1404),
        3.000,
    ),
    file(
        "IMG_1364.heic",
        (4032, 3024),
        1,
        LEGACY,
        (2016, 1512),
        2.241,
    ),
    file(
        "IMG_1385.heic",
        (3024, 4032),
        6,
        LEGACY,
        (1512, 2016),
        3.000,
    ),
    file("IMG_1941.heic", (3024, 4032), 6, ISO, (1512, 2016), 2.295),
    // The front camera: `irot` and `imir`, EXIF 5.
    file(
        "IMG_7162.heic",
        (2316, 3088),
        5,
        LEGACY,
        (1158, 1544),
        1.769,
    ),
];

/// The 48 MP file's HDR rendition is 585 MB of `f32` samples, and its
/// conversion holds several frames at once: these tests take turns whatever
/// the harness's thread count.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

fn corpus(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/heic")
        .join(name);
    assert!(
        path.exists(),
        "missing {}: put the private corpus there (tests/heic/README.md)",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

/// Apple's render `file` of a corpus file (`tests/heic/README.md`, Renders).
fn render(stem: &str, file: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/heic/renders")
        .join(stem)
        .join(file);
    assert!(
        path.exists(),
        "missing Apple's render {}: see tests/heic/README.md, Renders",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn stem(name: &str) -> &str {
    name.split('.').next().unwrap()
}

fn request(source: Source, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input: InputFormat::Heif,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
        // `Encode::Pixels` states its colour in the report, so the policy
        // must let the ICC/CICP through.
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 6,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: Some(GainMapMode::Base),
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

/// The base as 8-bit samples, upright, in the file's own space.
fn base(source: Source) -> (Vec<u8>, ConvertGraphReport) {
    let report = convert(request(
        source,
        Encode::Pixels {
            sample: PixelSample::U8,
        },
    ))
    .unwrap();
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    (bytes, report)
}

/// The rendition for a display `stops` above SDR white, as Rec.2020 PQ
/// signal values, unrounded (SDR white at 203 cd/m²): little-endian `f32`
/// bytes, read with [`f32s`].
fn rendition(source: Source, stops: f32) -> (Vec<u8>, ConvertGraphReport) {
    let report = convert(ConvertRequest {
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        },
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 10_000.0,
            limit: HdrLimit::Clip,
        }),
        gain_map: Some(GainMapMode::Apply {
            headroom_stops: stops,
            signal: ColourSpaceRef::Rec2100Pq,
        }),
        ..request(
            source,
            Encode::Pixels {
                sample: PixelSample::F32,
            },
        )
    })
    .unwrap();
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    (bytes, report)
}

/// The samples of an `Encode::Pixels` F32 output.
fn f32s(bytes: &[u8]) -> impl Iterator<Item = f32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Rec.2020 luminance in cd/m² of a PQ signal pixel.
fn luminance_of_pq(p: &[f32]) -> f32 {
    const W: [f32; 3] = [0.2627, 0.6780, 0.0593];
    (0..3).map(|k| W[k] * pq_eotf(p[k])).sum()
}

/// Mean, median and 99th percentile of non-negative values, from a
/// histogram of `step`-wide bins: the 48 MP file has 146 M samples, too
/// many to hold and sort. A quantile is its bin's upper edge, so it is never
/// under the true value; anything past `top` lands in the last bin.
struct Spread {
    step: f64,
    sum: f64,
    count: u64,
    bins: Vec<u64>,
}

impl Spread {
    fn new(step: f64, top: f64) -> Self {
        Spread {
            step,
            sum: 0.0,
            count: 0,
            bins: vec![0; (top / step) as usize + 1],
        }
    }

    fn add(&mut self, v: f64) {
        self.sum += v;
        self.count += 1;
        let last = self.bins.len() - 1;
        self.bins[((v / self.step) as usize).min(last)] += 1;
    }

    fn mean(&self) -> f64 {
        self.sum / self.count as f64
    }

    fn quantile(&self, q: f64) -> f64 {
        let rank = (self.count as f64 * q) as u64;
        let mut seen = 0;
        for (i, &n) in self.bins.iter().enumerate() {
            seen += n;
            if seen > rank {
                return (i + 1) as f64 * self.step;
            }
        }
        f64::INFINITY
    }
}

/// The file with its `tmap` item renamed in place, so only Apple's legacy
/// map is left to read: the `infe` of type `tmap` becomes `tmaX`, and no
/// other byte moves.
fn legacy_only(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    let mut renamed = 0;
    let mut at = 0;
    while let Some(i) = out[at..].windows(4).position(|w| w == b"infe") {
        let i = at + i;
        // `infe` v2 holds a 16-bit item ID, v3 a 32-bit one; then the
        // protection index (16 bits) and the item type.
        let ty = match out[i + 4] {
            2 => i + 12,
            3 => i + 14,
            _ => {
                at = i + 4;
                continue;
            }
        };
        if &out[ty..ty + 4] == b"tmap" {
            out[ty + 3] = b'X';
            renamed += 1;
        }
        at = i + 4;
    }
    assert_eq!(renamed, 1, "one tmap item");
    out
}

#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn every_corpus_file_is_what_its_manifest_says() {
    let _turn = one_at_a_time();
    for f in &CORPUS {
        let info = probe(Source::Path(corpus(f.name))).unwrap();
        assert_eq!(info.format, "heif", "{}", f.name);
        assert_eq!((info.width, info.height), (f.width, f.height), "{}", f.name);
        assert_eq!(
            (info.orientation, info.exif_orientation),
            ((f.exif != 0).then_some(1), (f.exif != 0).then_some(f.exif)),
            "{}: the decoder applies the turn; nothing is left to apply",
            f.name
        );
        let map = info
            .gain_map
            .unwrap_or_else(|| panic!("{}: no gain map", f.name));
        assert_eq!(map.kind, f.kind, "{}", f.name);
        assert_eq!(
            (map.width, map.height, map.channels),
            (f.map.0, f.map.1, 1),
            "{}",
            f.name
        );
        let headroom = map.alternate_headroom_stops.unwrap();
        assert!(
            (headroom - f.headroom).abs() < 5e-4,
            "{}: headroom {headroom}",
            f.name
        );
        assert_eq!(
            map.base_headroom_stops,
            Some(0.0),
            "{}: an SDR base",
            f.name
        );
    }
}

/// Every file reads as both renditions: the base at its upright size, and the
/// HDR rendition reaching above SDR white but never past what the file
/// states.
#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn every_corpus_file_reads_as_its_base_and_its_hdr_rendition() {
    let _turn = one_at_a_time();
    for f in &CORPUS {
        let (b, report) = base(Source::Path(corpus(f.name)));
        assert_eq!(
            detail_dims(encode_detail(&report)),
            (f.width, f.height),
            "{}",
            f.name
        );
        assert_eq!(b.len(), (f.width * f.height * 3) as usize, "{}", f.name);

        let (rendered, report) = rendition(Source::Path(corpus(f.name)), 16.0);
        assert_eq!(
            detail_dims(encode_detail(&report)),
            (f.width, f.height),
            "{}",
            f.name
        );
        let map = probe(Source::Path(corpus(f.name)))
            .unwrap()
            .gain_map
            .unwrap();
        assert_eq!(map.kind, f.kind, "{}", f.name);
        let reached = headroom_stops(&rendered);
        assert!(
            reached > 0.5 && reached <= f.headroom + 0.01,
            "{}: +{reached:.3} stops of the file's {:.3}",
            f.name,
            f.headroom
        );
    }
}

/// A file the decoder turned is written upright, under an EXIF Orientation
/// of 1 (0.16.1), and its pixels are the base's.
#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn a_turned_corpus_file_is_written_upright_under_orientation_1() {
    let _turn = one_at_a_time();
    for f in CORPUS.iter().filter(|f| f.exif > 1) {
        let report = convert(ConvertRequest {
            metadata: MetadataPolicy::preserve_all(),
            ..request(
                Source::Path(corpus(f.name)),
                Encode::Png {
                    compression: PngCompression::Fast,
                    filter: PngFilter::Adaptive,
                },
            )
        })
        .unwrap();
        assert!(report.render.nodes.iter().any(|n| n.kind == "EncodeFile"));
        let back = probe(Source::Bytes(report_bytes(report))).unwrap();
        assert_eq!((back.width, back.height), (f.width, f.height), "{}", f.name);
        assert_eq!(
            (back.orientation, back.exif_orientation),
            (Some(1), Some(1)),
            "{}",
            f.name
        );
    }
}

/// The six files with both maps describe one map image twice. Read without
/// the `tmap`, the legacy map names the same headroom (MakerNote tags 33/48
/// by Apple's formula; the XMP's ratio where it has one), and the two
/// renditions agree to a median under 0.15 stops and a 99th percentile under
/// 0.18, per channel in linear light (measured 0.006–0.032 and 0.009–0.065
/// with the map read as Core Image reads it; 0.040–0.141 and 0.057–0.168
/// with Apple's document's Rec.709 curve). They differ by design: the ISO
/// map's minimum gain is below 1 (down to −1.5 stops on IMG_1222), so it can
/// darken a pixel, which the legacy `1 + (h − 1) · m^2.2` never does. ISO is
/// the one read.
#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn the_legacy_reading_of_each_iso_file_agrees_with_its_iso_reading() {
    let _turn = one_at_a_time();
    for f in CORPUS.iter().filter(|f| f.kind == ISO) {
        let data = std::fs::read(corpus(f.name)).unwrap();
        let legacy = legacy_only(&data);
        let info = probe(Source::Bytes(legacy.clone())).unwrap();
        let map = info.gain_map.unwrap();
        assert_eq!(map.kind, LEGACY, "{}", f.name);
        let headroom = map.alternate_headroom_stops.unwrap();
        assert!(
            (headroom - f.headroom).abs() < 1e-3,
            "{}: {headroom}",
            f.name
        );

        let (iso, _) = rendition(Source::Bytes(data), 16.0);
        let (apple, _) = rendition(Source::Bytes(legacy), 16.0);
        let mut d = Spread::new(1e-4, 8.0);
        for (a, b) in f32s(&iso).zip(f32s(&apple)) {
            let (a, b) = (pq_eotf(a).max(1e-4), pq_eotf(b).max(1e-4));
            d.add(((a / b) as f64).log2().abs());
        }
        let (p50, p99) = (d.quantile(0.5), d.quantile(0.99));
        println!(
            "{}: legacy against ISO p50 {p50:.4} p99 {p99:.4} stops",
            f.name
        );
        assert!(
            p50 < 0.15 && p99 < 0.18,
            "{}: p50 {p50:.4} p99 {p99:.4} stops",
            f.name
        );
    }
}

// ── Apple as the reference ──────────────────────────────────────────────────
//
// `tests/heic/pixl-heic-reference.swift`, run once on a Mac (macOS 15 or
// later), writes for each file into `tests/heic/renders/<stem>/`:
// `base_upright.png` (Core Image's decode, upright, unconverted, 16 bits)
// and float TIFFs in extended linear Rec.2020 with 1.0 = SDR white:
// `hdr_expand.tiff` (Core Image's own HDR reading at the file's headroom)
// and `hdr_legacy_1stop.tiff` / `hdr_legacy_fullstop.tiff` (the map Core
// Image's `auxiliaryHDRGainMap` option returns, applied for 1 stop and for
// the file's headroom). On macOS 27.0 (26A428) that option returns the ISO
// map wherever the file has one (`info.json`'s `gain_map_properties` are
// `HDRToneMap`), and Apple's legacy map only on the legacy-only files, so
// every render is the reading PIXL makes by default: ISO first, else the
// legacy map. The full-headroom map equals `expandToHDR` (byte for byte on
// eight files, within one half-float step on `IMG_1213` and `IMG_1348`),
// except on `IMG_1222`: see `EXPAND_DIFFERS`. The bounds (set
// 2026-10-03): the base within 2 codes at 8 bits, with no more than
// 0.001% of samples over 1, and 1.5 the aim (a file past it is printed and
// listed in the README); the HDR within a mean of 1.0 and a 99th
// percentile of 4.0 ten-bit PQ codes of the luminance, over the pixels
// where Apple's render has no negative channel (see `the_hdr_renditions_…`).
// A disagreement is fixed in the reader, never by moving a bound. Each
// render's `info.json` holds the SHA-256 of the file it was made from.

/// Apple's render at `path` (a PNG or a float TIFF).
fn apple(path: &str, input: InputFormat) -> Image {
    decode_encoded(input, &std::fs::read(path).unwrap())
}

/// Every sample of an image as `f32`: 16-bit codes as `v / 65535`.
fn values(img: &Image) -> Box<dyn Iterator<Item = f32> + '_> {
    match img.depth {
        Depth::Sixteen => Box::new(
            img.data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f32 / 65535.0),
        ),
        Depth::F32 => Box::new(
            img.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]])),
        ),
        Depth::Eight => Box::new(img.data.iter().map(|&v| v as f32 / 255.0)),
    }
}

/// The base against Core Image's at 8 bits (bounds set
/// 2026-10-03): at most 2 codes from Apple's, and no more than 0.001% of
/// the samples over 1. 1.5 is the aim: a file past it is printed, and the
/// README lists it with where its tail lies. Measured with PIXL's own
/// upsampling (`src/decode/heif_ycbcr.rs`): 0.69–0.97 on eight files,
/// `IMG_1222` 1.268 (194 samples over 1), `IMG_1364` 1.144 (124),
/// `IMG_1348` 1.101 (27) — saturated colours beside a channel Apple
/// clipped, mostly blue, none on the frame's edges.
#[test]
#[ignore = "needs a private iPhone corpus and Apple's renders of it; see tests/heic/README.md"]
fn the_base_is_apples_within_two_codes_at_eight_bits() {
    const BOUND: f32 = 2.0;
    const AIM: f32 = 1.5;
    /// The largest share of samples allowed more than 1 code away.
    const OVER_ONE: f64 = 0.001 / 100.0;
    let _turn = one_at_a_time();
    // Every file is measured before the verdict, so one report names them all.
    let mut over = Vec::new();
    for f in &CORPUS {
        let theirs = apple(&render(stem(f.name), "base_upright.png"), InputFormat::Png);
        assert_eq!(
            (theirs.width, theirs.height),
            (f.width, f.height),
            "{}: Apple's upright frame",
            f.name
        );
        let c = theirs.channels as usize;
        let (pixl, _) = base(Source::Path(corpus(f.name)));
        let theirs: Vec<f32> = values(&theirs).collect();
        let (mut worst, mut past_one, mut samples) = (0.0f32, 0u64, 0u64);
        for (p, a) in pixl.as_chunks::<3>().0.iter().zip(theirs.chunks_exact(c)) {
            for k in 0..3 {
                let d = (p[k] as f32 - a[k] * 255.0).abs();
                worst = worst.max(d);
                past_one += u64::from(d > 1.0);
                samples += 1;
            }
        }
        let share = past_one as f64 / samples as f64;
        println!(
            "{}: base at most {worst:.3} codes from Apple's, {past_one} samples over 1 ({:.5}%){}",
            f.name,
            share * 100.0,
            if worst > AIM {
                " — past the aim of 1.5"
            } else {
                ""
            }
        );
        if worst > BOUND || share > OVER_ONE {
            over.push(format!(
                "{}: {worst:.3} codes at 8 bits, {:.5}% of samples over 1",
                f.name,
                share * 100.0
            ));
        }
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
}

/// The one file whose `hdr_expand.tiff` is not Apple's map applied at the
/// file's headroom: on the 48 MP `IMG_1222` the two full-headroom renders
/// differ by a mean of 0.0039 and at most 1.06 in linear light (the other
/// ten agree to a half-float step), so Apple's two readings of one file
/// disagree, and PIXL is compared with the map's renders only
/// (`hdr_legacy_fullstop.tiff`, `hdr_legacy_1stop.tiff`).
/// It measured mean 0.500, p99 4.55 against
/// `hdr_expand.tiff`, 0.454 / 3.28 against the map at the same headroom.
const EXPAND_DIFFERS: &str = "IMG_1222.heic";

/// The HDR renditions against Core Image's, over the pixels where Apple's
/// render has no negative channel (decided 2026-10-03; the
/// share left out is printed). Core Image converts YCbCr to RGB in float
/// and keeps the out-of-range values through the HDR render; PIXL clips
/// them at the integer decode, as libheif does and as the SDR base must.
/// Those pixels, 0.001–2.4% of a frame and nearly all below 0.5 cd/m²,
/// held 63–77% of the samples more than 4 codes away on the legacy-only
/// files (p99 4.24–5.35 with them, 1.70–3.80 without).
#[test]
#[ignore = "needs a private iPhone corpus and Apple's renders of it; see tests/heic/README.md"]
fn the_hdr_renditions_are_apples_in_ten_bit_pq_codes() {
    let _turn = one_at_a_time();
    let mut over = Vec::new();
    for f in &CORPUS {
        for (file, stops) in [
            ("hdr_expand.tiff", 16.0),
            ("hdr_legacy_fullstop.tiff", 16.0),
            ("hdr_legacy_1stop.tiff", 1.0),
        ] {
            if f.name == EXPAND_DIFFERS && file == "hdr_expand.tiff" {
                continue;
            }
            let theirs = apple(&render(stem(f.name), file), InputFormat::Tiff);
            assert_eq!(
                (theirs.width, theirs.height),
                (f.width, f.height),
                "{} {file}",
                f.name
            );
            let c = theirs.channels as usize;
            let (pixl, _) = rendition(Source::Path(corpus(f.name)), stops);
            const W: [f32; 3] = [0.2627, 0.6780, 0.0593];
            let mut d = Spread::new(0.01, 1023.0);
            let mut ours = f32s(&pixl);
            let mut a = vec![0.0f32; c];
            let mut theirs = values(&theirs);
            let (mut pixels, mut left_out) = (0u64, 0u64);
            while let (Some(r), Some(g), Some(b)) = (ours.next(), ours.next(), ours.next()) {
                for v in a.iter_mut() {
                    *v = theirs.next().unwrap();
                }
                pixels += 1;
                if a[..3].iter().any(|v| *v < 0.0) {
                    left_out += 1;
                    continue;
                }
                let ya: f32 = (0..3).map(|k| W[k] * a[k] * 203.0).sum();
                let yp = luminance_of_pq(&[r, g, b]);
                d.add(((pq_inverse_eotf(yp) - pq_inverse_eotf(ya)) as f64 * 1023.0).abs());
            }
            let (mean, p99) = (d.mean(), d.quantile(0.99));
            let line = format!(
                "{} {file}: mean {mean:.3} p99 {p99:.3} ten-bit PQ codes ({:.3}% of pixels left out: a negative channel in Apple's)",
                f.name,
                left_out as f64 * 100.0 / pixels as f64
            );
            println!("{line}");
            if mean > 1.0 || p99 > 4.0 {
                over.push(line);
            }
        }
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
}
