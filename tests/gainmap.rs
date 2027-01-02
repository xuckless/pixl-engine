//! Gain maps: read in every dialect a fixture speaks, applied, and written
//! back as an UltraHDR JPEG and a HEIF `tmap`.
//!
//! The reference for reading is another implementation's rendition:
//! libultrahdr v2.0.2's decode of its own file (`tests/fixtures/
//! make_ultrahdr.sh`), PQ with SDR white at 203 cd/m². PIXL's writers are
//! checked by reading what they wrote back against the master it came from.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::encode_file::{
    EncodeFile, HdrTransfer, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pipeline::encode_gain_map_file::{EncodeGainMapFile, GainMapSpec};
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::path::PathBuf;

// ── PQ arithmetic and graph-era report helpers ───────────────────────────────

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

fn node_detail<'a>(report: &'a ConvertGraphReport, kind: &str) -> &'a str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == kind)
        .and_then(|n| n.detail.as_deref())
        .unwrap_or_else(|| panic!("no {kind} detail"))
}

/// `(map width, map height, map channels)` from `EncodeGainMapFile`'s detail.
fn map_shape(detail: &str) -> (u32, u32, u8) {
    let mut tokens = detail.split_whitespace();
    let sizes = tokens.next().expect("map dimensions");
    let mut parts = sizes.split('×');
    let w = parts.next().unwrap().parse().unwrap();
    let h = parts.next().unwrap().parse().unwrap();
    assert_eq!(tokens.next(), Some("map,"));
    let channels = tokens.next().unwrap().parse().unwrap();
    (w, h, channels)
}

/// The measured display headroom of a 16-bit PQ output: `log2(max_cll / 203)`.
fn headroom_stops(pq: &[u16]) -> f32 {
    let max_nits = pq
        .iter()
        .map(|&v| pq_eotf(v as f32 / 65535.0))
        .fold(0.0f32, f32::max);
    (max_nits / 203.0).log2()
}

const ISO_URN: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";

fn has_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

const IPHONE: &str = "iphone_gainmap.heic"; // 1512x850, Apple legacy, MakerNote tags 33 and 48
const ISO_IPHONE: &str = "../heic/IMG_1941.heic"; // private: 3024x4032, ISO tmap + Apple aux map
/// Apple's formula on the public file's MakerNote tags (33 = 1.025506,
/// 48 = 0.001686): −70 · tag48 + 3.
const IPHONE_STOPS: f32 = 2.882001;
const ULTRAHDR: &str = "ultrahdr_test.jpg"; // 600x262, libultrahdr v2.0.2, ISO only
const APPLE_NEW: &str = "apple_gainmap_new.jpg"; // 384x512, Apple legacy, HDRGainMapHeadroom
const APPLE_OLD: &str = "apple_gainmap_old.jpg"; // 384x512, Apple legacy, MakerNote only
const PQ: &str = "pq_test.heic"; // 1200x523 10-bit BT.2020 PQ, SDR white at 203
const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000 Display P3, no gain map

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

/// Decode a gain-map file's base through the graph to 8-bit encoded samples.
fn decode_base_pixels(input: InputFormat, bytes: &[u8]) -> Vec<u8> {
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
                    gain_map: Some(SourceGainMap::Base),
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
                    encode: Encode::Pixels {
                        sample: PixelSample::U8,
                    },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: SdrSpace::Source,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: Depth::Eight,
                    dither: Dither::None,
                    alpha: false,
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
    encoded(graph, files, Default::default())
}

/// The bytes `graph`'s output "file" writes.
fn encoded(
    graph: Graph,
    files: std::collections::HashMap<String, std::sync::Arc<Vec<u8>>>,
    pixels: std::collections::HashMap<String, std::sync::Arc<CallerPixels>>,
) -> Vec<u8> {
    let report = render(RenderRequest {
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
            pixels,
        },
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("expected encoded bytes, got {other:?}"),
    }
}

fn request(input: InputFormat, source: &str, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(fixture(source)),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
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
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

fn pixels(sample: PixelSample) -> Encode {
    Encode::Pixels { sample }
}

fn working(white: f32, peak: f32) -> Option<HdrWorking> {
    Some(HdrWorking {
        reference_white_nits: white,
        peak_nits: peak,
        limit: HdrLimit::Clip,
    })
}

fn apply(stops: f32) -> Option<GainMapMode> {
    Some(GainMapMode::Apply {
        headroom_stops: stops,
        signal: ColourSpaceRef::Rec2100Pq,
    })
}

fn eight() -> PixelSpec {
    PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    }
}

fn sixteen() -> PixelSpec {
    PixelSpec {
        depth: Some(Depth::Sixteen),
        channels: None,
    }
}

/// The rendition `r` asks for, as 16-bit PQ samples (Rec.2020).
fn pq16(r: ConvertRequest) -> (Vec<u16>, ConvertGraphReport) {
    let report = convert(ConvertRequest {
        encode: pixels(PixelSample::U16),
        pixel: sixteen(),
        ..r
    })
    .unwrap();
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    let out = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    (out, report)
}

/// What `r` writes, as bytes and the render report.
fn written(r: ConvertRequest) -> (Vec<u8>, ConvertGraphReport) {
    let report = convert(r).unwrap();
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    (bytes, report)
}

/// A libultrahdr `rgba1010102` file as 10-bit RGB codes.
fn rgba1010102(name: &str) -> Vec<[u16; 3]> {
    std::fs::read(fixture(name))
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            [0, 10, 20].map(|s| ((v >> s) & 1023) as u16)
        })
        .collect()
}

/// Mean, median and 99th percentile.
fn spread(mut d: Vec<f64>) -> (f64, f64, f64) {
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    d.sort_by(f64::total_cmp);
    (mean, d[d.len() / 2], d[(d.len() as f64 * 0.99) as usize])
}

/// |a − b| per sample of two 16-bit PQ buffers, in 10-bit PQ codes.
fn pq_codes(a: &[u16], b: &[u16]) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64 - *y as f64).abs() / 65535.0 * 1023.0)
        .collect()
}

/// |ΔY| per pixel of two 16-bit Rec.2020 PQ buffers, in 10-bit PQ codes of
/// the luminance.
fn pq_luminance(a: &[u16], b: &[u16]) -> Vec<f64> {
    let y = |p: &[u16]| -> f32 {
        let w = [0.2627f32, 0.6780, 0.0593];
        (0..3).map(|k| w[k] * pq_eotf(p[k] as f32 / 65535.0)).sum()
    };
    a.as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .map(|(p, q)| ((pq_inverse_eotf(y(p)) - pq_inverse_eotf(y(q))) as f64 * 1023.0).abs())
        .collect()
}

/// Strip the graph executor's `nodes[<uid>].` prefix from a field refusal.
fn bare_field(mut field: String) -> String {
    if let Some(rest) = field.strip_prefix("nodes[")
        && let Some(end) = rest.find("].")
    {
        field = rest[end + 2..].to_string();
    }
    field
}

fn field_of(r: Result<ConvertGraphReport, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => bare_field(field),
        other => panic!("expected InvalidRequest, got {:?}", other.map(|_| ())),
    }
}

fn refused(r: ConvertRequest, field: &str) {
    match convert(r) {
        Err(PixlError::InvalidRequest { field: f, detail }) => {
            assert_eq!(bare_field(f), field, "{detail}")
        }
        other => panic!("expected InvalidRequest on {field}, got {other:?}"),
    }
}

// ── Reading ───────────────────────────────────────────────────────────────────

#[test]
fn probe_names_each_files_gain_map_in_its_own_dialect() {
    let info = |name: &str| probe(Source::Path(fixture(name))).unwrap().gain_map;
    let iphone = info(IPHONE).unwrap();
    assert_eq!(iphone.kind, GainMapKind::AppleLegacy);
    assert_eq!(
        (iphone.width, iphone.height, iphone.channels),
        (756, 425, 1)
    );
    assert!((iphone.alternate_headroom_stops.unwrap() - IPHONE_STOPS).abs() < 1e-5);
    let uhdr = info(ULTRAHDR).unwrap();
    assert_eq!(uhdr.kind, GainMapKind::Iso21496);
    assert_eq!((uhdr.width, uhdr.height, uhdr.channels), (300, 131, 1));
    // HDRGainMapHeadroom 4.532783 is a ratio; the MakerNote's formula stops.
    for (name, stops) in [(APPLE_NEW, 4.532783f32.log2()), (APPLE_OLD, 3.0)] {
        let a = info(name).unwrap();
        assert_eq!(a.kind, GainMapKind::AppleLegacy, "{name}");
        assert!(
            (a.alternate_headroom_stops.unwrap() - stops).abs() < 1e-5,
            "{name}"
        );
        assert_eq!(a.base_headroom_stops, Some(0.0));
        assert_eq!((a.width, a.height), (192, 256), "{name}");
    }
    assert_eq!(info(JPEG), None);
    assert_eq!(info(PQ), None);
}

#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn an_iphone_tmap_is_read_before_its_aux_map() {
    let iphone = probe(Source::Path(fixture(ISO_IPHONE)))
        .unwrap()
        .gain_map
        .unwrap();
    assert_eq!(
        iphone.kind,
        GainMapKind::Iso21496,
        "ISO first, over the aux map"
    );
    assert_eq!(
        (iphone.width, iphone.height, iphone.channels),
        (1512, 2016, 1)
    );
    assert!((iphone.alternate_headroom_stops.unwrap() - 2.294922).abs() < 1e-5);
}

#[test]
fn gain_map_is_required_exactly_when_the_file_has_one() {
    refused(
        request(InputFormat::Heif, IPHONE, pixels(PixelSample::U8)),
        "gain_map",
    );
    refused(
        ConvertRequest {
            gain_map: Some(GainMapMode::Base),
            ..request(InputFormat::Heif, PQ, pixels(PixelSample::U16))
        },
        "gain_map",
    );
    // The graph reads a file's gain map through `DecodeFile`: the same
    // requirement applies, and an encoded-domain analysis no longer exists.
    let read = |input, name: &str, gain_map| {
        convert(ConvertRequest {
            gain_map,
            ..request(input, name, pixels(PixelSample::U8))
        })
    };
    assert_eq!(
        field_of(read(InputFormat::Jpeg, ULTRAHDR, None)),
        "gain_map"
    );
    assert!(read(InputFormat::Jpeg, ULTRAHDR, Some(GainMapMode::Base)).is_ok());
    assert_eq!(
        field_of(read(InputFormat::Jpeg, JPEG, Some(GainMapMode::Base))),
        "gain_map"
    );
}

#[test]
fn the_base_is_the_file_as_decoded() {
    for (input, name) in [(InputFormat::Heif, IPHONE), (InputFormat::Jpeg, ULTRAHDR)] {
        let (out, report) = written(ConvertRequest {
            gain_map: Some(GainMapMode::Base),
            ..request(input, name, pixels(PixelSample::U8))
        });
        let decoded = decode_base_pixels(input, &std::fs::read(fixture(name)).unwrap());
        assert_eq!(out, decoded, "{name}: the base, byte for byte");
        assert!(report.render.nodes.iter().any(|n| n.kind == "DecodeFile"));
    }
}

#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn apply_reaches_the_headroom_the_file_states_and_weights_below_it() {
    let full = |stops: f32| {
        pq16(ConvertRequest {
            hdr: working(203.0, 10000.0),
            gain_map: apply(stops),
            ..request(InputFormat::Heif, ISO_IPHONE, pixels(PixelSample::U16))
        })
    };
    // The map's dialect and geometry are what `probe` reads of the source.
    let info = probe(Source::Path(fixture(ISO_IPHONE)))
        .unwrap()
        .gain_map
        .unwrap();
    assert_eq!(info.kind, GainMapKind::Iso21496);
    assert_eq!((info.width, info.height, info.channels), (1512, 2016, 1));
    let (full_pq, r) = full(16.0);
    assert!(r.render.nodes.iter().any(|n| n.kind == "DecodeFile"));
    // The brightest pixel is lifted by the whole headroom: 2^2.2949 × white.
    let stops = headroom_stops(&full_pq);
    assert!((stops - 2.294922).abs() < 0.01, "{stops}");
    // Half the headroom: half the weight, about half the stops.
    let (half_pq, _) = full(2.294922 / 2.0);
    let stops = headroom_stops(&half_pq);
    assert!((stops - 1.147).abs() < 0.05, "{stops}");
}

/// At weight 0 the map moves nothing but its offsets, which cancel: the
/// rendition is the base, placed linearly at the white `hdr` names — what
/// `Expand::Linear` makes of the base.
#[test]
fn an_applied_map_at_no_headroom_is_the_base_placed_at_its_white() {
    let (applied, _) = pq16(ConvertRequest {
        hdr: working(203.0, 10000.0),
        gain_map: apply(0.0),
        ..request(InputFormat::Jpeg, ULTRAHDR, pixels(PixelSample::U16))
    });
    let (expanded, _) = pq16(ConvertRequest {
        colour: ColourPolicy::Expand {
            to: ColourSpaceRef::Rec2100Pq,
            operator: ExpandOperator::Linear {
                sdr_white_nits: 203.0,
            },
            peak_nits: 10000.0,
            limit: HdrLimit::Clip,
        },
        gain_map: Some(GainMapMode::Base),
        ..request(InputFormat::Jpeg, ULTRAHDR, pixels(PixelSample::U16))
    });
    let worst = applied
        .iter()
        .zip(&expanded)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    // (e + 1/64) − 1/64 in f32 is e to an ulp.
    assert!(worst <= 1, "{worst} 16-bit codes");
}

/// libultrahdr's decode of its own file at full boost. They differ in how
/// the map is brought to the picture's size — libultrahdr places map sample
/// i at pixel i·s and weights the nearest four by inverse distance, PIXL
/// resamples bilinearly between pixel centres — and nowhere else: the base
/// decodes identically, and over 8×8 blocks the two agree to 0.9 codes on
/// average. Measured, per sample: mean 2.6, median 0.55, 99th percentile 31
/// ten-bit PQ codes (at a gain edge).
#[test]
fn libultrahdrs_file_reads_as_libultrahdr_renders_it() {
    let (ours, _) = pq16(ConvertRequest {
        hdr: working(203.0, 10000.0),
        gain_map: apply(16.0),
        ..request(InputFormat::Jpeg, ULTRAHDR, pixels(PixelSample::U16))
    });
    let reference = rgba1010102("ultrahdr_test.pq1010102.raw");
    let per_sample: Vec<f64> = ours
        .as_chunks::<3>()
        .0
        .iter()
        .zip(&reference)
        .flat_map(|(o, r)| {
            (0..3).map(move |k| (o[k] as f64 / 65535.0 * 1023.0 - r[k] as f64).abs())
        })
        .collect();
    let (mean, median, _) = spread(per_sample);
    assert!(mean < 3.0 && median < 1.0, "mean {mean} median {median}");
    let (w, h, b) = (600usize, 262usize, 8usize);
    let mut blocks = Vec::new();
    for by in 0..h / b {
        for bx in 0..w / b {
            for k in 0..3 {
                let (mut so, mut sr) = (0f64, 0f64);
                for y in by * b..by * b + b {
                    for x in bx * b..bx * b + b {
                        let i = y * w + x;
                        so += pq_eotf(ours[i * 3 + k] as f32 / 65535.0) as f64;
                        sr += pq_eotf(reference[i][k] as f32 / 1023.0) as f64;
                    }
                }
                let n = (b * b) as f64;
                blocks.push(
                    ((pq_inverse_eotf((so / n) as f32) - pq_inverse_eotf((sr / n) as f32)) as f64
                        * 1023.0)
                        .abs(),
                );
            }
        }
    }
    let (mean, _, p99) = spread(blocks);
    assert!(mean < 1.0 && p99 < 9.0, "8×8 blocks: mean {mean} p99 {p99}");
}

/// Apple's legacy maps, applied as Core Image applies them
/// (`1 + (h − 1) · m^2.2`): nothing below the base, nothing above the
/// headroom, and a real lift where the map is bright (these two maps top out
/// at 1.37 and 2.05 of their 2.18 and 3 stops).
#[test]
fn apples_legacy_maps_lift_their_base_by_at_most_their_headroom() {
    for (name, stops) in [(APPLE_NEW, 4.532783f32.log2()), (APPLE_OLD, 3.0)] {
        let (hdr, _) = pq16(ConvertRequest {
            hdr: working(203.0, 10000.0),
            gain_map: apply(16.0),
            ..request(InputFormat::Jpeg, name, pixels(PixelSample::U16))
        });
        let info = probe(Source::Path(fixture(name)))
            .unwrap()
            .gain_map
            .unwrap();
        assert_eq!(info.kind, GainMapKind::AppleLegacy, "{name}");
        assert!((info.alternate_headroom_stops.unwrap() - stops).abs() < 1e-5);
        let (base, _) = pq16(ConvertRequest {
            colour: ColourPolicy::Expand {
                to: ColourSpaceRef::Rec2100Pq,
                operator: ExpandOperator::Linear {
                    sdr_white_nits: 203.0,
                },
                peak_nits: 10000.0,
                limit: HdrLimit::Clip,
            },
            gain_map: Some(GainMapMode::Base),
            ..request(InputFormat::Jpeg, name, pixels(PixelSample::U16))
        });
        let mut most = 0f32;
        for (h, b) in hdr.iter().zip(&base) {
            let (h, b) = (pq_eotf(*h as f32 / 65535.0), pq_eotf(*b as f32 / 65535.0));
            if b > 1.0 {
                let lift = (h / b).log2();
                assert!(lift > -0.01 && lift < stops + 0.01, "{name}: {lift}");
                most = most.max(lift);
            }
        }
        assert!(
            most > 1.0,
            "{name}: the map reaches {most} of {stops} stops"
        );
    }
}

/// The applied rendition is a PQ/HLG master like any other: `ToneMap` takes
/// it down as it would its PQ export, and `sdr` renders it as `ToneMap`.
#[test]
fn an_applied_map_tone_maps_as_its_pq_export_does() {
    let tone_map = ColourPolicy::ToneMap {
        to: ColourSpaceRef::Srgb,
        operator: ToneMapOperator::Bt2390,
        mode: ToneMapMode::PerChannel,
        source_peak: Peak::Nits(1000.0),
        target_peak_nits: 203.0,
        gamut: GamutMap::Clip,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
    };
    let (direct, report) = written(ConvertRequest {
        colour: tone_map.clone(),
        hdr: working(203.0, 1000.0),
        gain_map: apply(16.0),
        pixel: eight(),
        ..request(InputFormat::Jpeg, ULTRAHDR, pixels(PixelSample::U8))
    });
    assert!(report.render.nodes.iter().any(|n| n.kind == "EncodeFile"));
    let (export, _) = written(ConvertRequest {
        hdr: working(203.0, 1000.0),
        gain_map: apply(16.0),
        pixel: sixteen(),
        ..request(
            InputFormat::Jpeg,
            ULTRAHDR,
            Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
        )
    });
    let (via_export, _) = written(ConvertRequest {
        source: Source::Bytes(export),
        colour: tone_map,
        pixel: eight(),
        ..request(InputFormat::Png, ULTRAHDR, pixels(PixelSample::U8))
    });
    let worst = direct
        .iter()
        .zip(&via_export)
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(
        worst <= 1,
        "{worst} codes: the export only rounds to 16 bits"
    );

    let (rendition, _) = written(ConvertRequest {
        hdr: working(203.0, 1000.0),
        gain_map: apply(16.0),
        pixel: eight(),
        sdr: Some(SdrRendition {
            to: ColourSpaceRef::Srgb,
            operator: ToneMapOperator::Bt2390,
            mode: ToneMapMode::PerChannel,
            source_peak_nits: 1000.0,
            target_peak_nits: 203.0,
            gamut: GamutMap::Clip,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: true,
            grade: None,
        }),
        ..request(InputFormat::Jpeg, ULTRAHDR, pixels(PixelSample::U8))
    });
    assert_eq!(rendition, direct, "sdr and ToneMap are one computation");
}

#[test]
fn applying_is_bit_identical_whatever_the_thread_count() {
    let run = |threads| {
        pq16(ConvertRequest {
            hdr: working(203.0, 1000.0),
            gain_map: apply(1.5),
            threads,
            limits: None,
            ..request(InputFormat::Jpeg, ULTRAHDR, pixels(PixelSample::U16))
        })
        .0
    };
    assert_eq!(run(1), run(7));
}

#[test]
fn applying_is_refused_by_name() {
    let base = || ConvertRequest {
        hdr: working(203.0, 1000.0),
        gain_map: apply(3.0),
        pixel: sixteen(),
        ..request(InputFormat::Jpeg, ULTRAHDR, pixels(PixelSample::U16))
    };
    refused(
        ConvertRequest {
            hdr: None,
            ..base()
        },
        "hdr",
    );
    refused(
        ConvertRequest {
            gain_map: Some(GainMapMode::Apply {
                headroom_stops: -1.0,
                signal: ColourSpaceRef::Rec2100Pq,
            }),
            ..base()
        },
        "gain_map.headroom_stops",
    );
    refused(
        ConvertRequest {
            gain_map: Some(GainMapMode::Apply {
                headroom_stops: 3.0,
                signal: ColourSpaceRef::Srgb,
            }),
            ..base()
        },
        "gain_map.signal",
    );
    refused(
        ConvertRequest {
            colour: ColourPolicy::Assign {
                to: ColourSpaceRef::Rec2100Pq,
            },
            ..base()
        },
        "gain_map",
    );
    refused(
        ConvertRequest {
            colour: ColourPolicy::Expand {
                to: ColourSpaceRef::Rec2100Pq,
                operator: ExpandOperator::Linear {
                    sdr_white_nits: 203.0,
                },
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            },
            ..base()
        },
        "colour",
    );
    refused(
        ConvertRequest {
            colour: ColourPolicy::ToneMap {
                to: ColourSpaceRef::Rec2100Hlg,
                operator: ToneMapOperator::Bt2390,
                mode: ToneMapMode::PerChannel,
                source_peak: Peak::Nits(1000.0),
                target_peak_nits: 1000.0,
                gamut: GamutMap::Clip,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ..base()
        },
        "colour.to",
    );
    refused(
        ConvertRequest {
            colour: ColourPolicy::ToneMap {
                to: ColourSpaceRef::Srgb,
                operator: ToneMapOperator::Bt2390,
                mode: ToneMapMode::PerChannel,
                source_peak: Peak::FromFile,
                target_peak_nits: 203.0,
                gamut: GamutMap::Clip,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            pixel: eight(),
            encode: pixels(PixelSample::U8),
            ..base()
        },
        "colour.source_peak",
    );
    refused(
        ConvertRequest {
            enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
                iterations: 0,
                second_order: 0.5,
                fidelity: 500.0,
                chroma: Some(ChromaUpsample::Triangle),
            })]),
            ..base()
        },
        "enhance",
    );
    // An 8-bit PQ rendition would band: the depth is the caller's to raise.
    refused(
        ConvertRequest {
            pixel: eight(),
            encode: pixels(PixelSample::U8),
            ..base()
        },
        "depth",
    );
}

// ── Writing ───────────────────────────────────────────────────────────────────

fn rendition() -> Option<SdrRendition> {
    Some(SdrRendition {
        to: ColourSpaceRef::Srgb,
        operator: ToneMapOperator::Bt2390,
        mode: ToneMapMode::PerChannel,
        source_peak_nits: 1000.0,
        target_peak_nits: 203.0,
        gamut: GamutMap::Compress,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
        grade: None,
    })
}

fn map_spec(scale: u8, channels: u8, quality: u8) -> GainMapEncode {
    GainMapEncode {
        scale,
        channels,
        quality,
        gamma: 1.0,
        offset_sdr: 1.0 / 64.0,
        offset_hdr: 1.0 / 64.0,
        gain_min_log2: -2.0,
        gain_max_log2: 3.0,
        hdr_capacity_min: 0.0,
        hdr_capacity_max: 3.0,
    }
}

fn jpeg_with(map: GainMapEncode) -> Encode {
    Encode::Jpeg {
        quality: 100,
        subsampling: Subsampling::Yuv444,
        optimize: true,
        gain_map: Some(map),
    }
}

fn avif_with(map: GainMapEncode) -> Encode {
    Encode::Avif {
        quality: 100,
        lossless: true,
        bit_depth: 8,
        chroma: Chroma::Yuv444,
        speed: 9,
        matrix: YCbCrMatrix::Identity,
        gain_map: Some(map),
        threads: 4,
        tune: AvifTune::Ssim,
        tiling: AvifTiling::Single,
    }
}

/// The HDR master every writer test starts from: the PQ fixture, kept HDR
/// with SDR white at 203 cd/m², held to 1000, rendered for SDR.
fn master(encode: Encode) -> ConvertRequest {
    ConvertRequest {
        hdr: working(203.0, 1000.0),
        pixel: eight(),
        sdr: rendition(),
        ..request(InputFormat::Heif, PQ, encode)
    }
}

/// The master itself as 16-bit PQ, the truth a written file reads back to.
fn master_pq() -> Vec<u16> {
    pq16(ConvertRequest {
        hdr: working(203.0, 1000.0),
        ..request(InputFormat::Heif, PQ, pixels(PixelSample::U16))
    })
    .0
}

/// A written gain-map file read back as its full HDR rendition, white at the
/// rendition's 203 cd/m².
fn read_back(input: InputFormat, file: Vec<u8>) -> (Vec<u16>, ConvertGraphReport) {
    pq16(ConvertRequest {
        source: Source::Bytes(file),
        hdr: working(203.0, 1000.0),
        gain_map: apply(16.0),
        ..request(input, PQ, pixels(PixelSample::U16))
    })
}

#[test]
fn an_ultrahdr_jpeg_reads_back_to_its_master() {
    let truth = master_pq();
    for channels in [3u8, 1] {
        let (file, report) = written(master(jpeg_with(map_spec(1, channels, 100))));
        let detail = node_detail(&report, "EncodeGainMapFile").to_string();
        assert_eq!(map_shape(&detail), (1200, 523, channels));
        assert!(
            has_bytes(&file, ISO_URN) && has_bytes(&file, b"hdrgm:"),
            "ISO, and XMP: the base has none of its own"
        );
        let info = probe(Source::Bytes(file.clone()))
            .unwrap()
            .gain_map
            .unwrap();
        assert_eq!(
            (info.kind, info.channels, info.alternate_headroom_stops),
            (GainMapKind::Iso21496, channels, Some(3.0))
        );
        // The map's measured gain range and clamped-sample count are not in
        // `EncodeGainMapFile`'s detail; the read-back below is the proof.
        let (back, _) = read_back(InputFormat::Jpeg, file);
        let (mean, _, p99) = spread(pq_luminance(&back, &truth));
        // Measured: luminance mean 0.68 / 0.61, p99 2.6 / 2.4 ten-bit codes.
        assert!(
            mean < 0.8 && p99 < 3.5,
            "{channels}ch luminance: {mean} {p99}"
        );
        if channels == 3 {
            // Per channel too (a one-channel map keeps the SDR's
            // chromaticity, so only its luminance comes back): measured mean
            // 0.86, p99 3.6 — a q100 4:4:4 base and an 8-bit map.
            let (mean, _, p99) = spread(pq_codes(&back, &truth));
            assert!(mean < 1.0 && p99 < 4.5, "per sample: {mean} {p99}");
        }
    }
}

/// The primary of an UltraHDR JPEG is the JPEG the sink writes without a
/// map: the same pixels, with the container's segments added.
#[test]
fn the_base_of_a_written_file_is_the_sdr_rendition() {
    let (with, _) = written(master(jpeg_with(map_spec(4, 1, 90))));
    let (without, _) = written(master(Encode::Jpeg {
        quality: 100,
        subsampling: Subsampling::Yuv444,
        optimize: true,
        gain_map: None,
    }));
    let base = |file: Vec<u8>, gain_map| {
        written(ConvertRequest {
            source: Source::Bytes(file),
            gain_map,
            ..request(InputFormat::Jpeg, PQ, pixels(PixelSample::U8))
        })
        .0
    };
    assert_eq!(
        base(with, Some(GainMapMode::Base)),
        base(without, None),
        "jpeg"
    );
    // Lossless AVIF: the base is the rendition itself, sample for sample.
    let (file, _) = written(master(avif_with(map_spec(2, 1, 90))));
    let (rendition, _) = written(master(pixels(PixelSample::U8)));
    let (decoded, _) = written(ConvertRequest {
        source: Source::Bytes(file.clone()),
        gain_map: Some(GainMapMode::Base),
        ..request(InputFormat::Heif, PQ, pixels(PixelSample::U8))
    });
    assert_eq!(decoded, rendition, "avif");
    // The container says what it is: the brand, the group, the hidden map.
    for tag in [&b"tmap"[..], b"grpl", b"altr"] {
        assert!(
            file.windows(4).any(|w| w == tag),
            "{:?}",
            std::str::from_utf8(tag)
        );
    }
    let info = probe(Source::Bytes(file)).unwrap().gain_map.unwrap();
    assert_eq!((info.width, info.height), (600, 262), "scale 2, rounded up");
}

/// Without the ISO block a reader falls back to the `hdrgm` XMP PIXL writes
/// beside it, and gets the same numbers — so the same pixels.
#[test]
fn the_hdrgm_xmp_says_what_the_iso_block_says() {
    let (file, _) = written(master(jpeg_with(map_spec(2, 1, 95))));
    let (iso, _) = read_back(InputFormat::Jpeg, file.clone());
    // Break the ISO URN in the map's APP2 (the last one in the file).
    let urn = b"urn:iso:std:iso:ts:21496:-1\0";
    let at = file
        .windows(urn.len())
        .rposition(|w| w == urn)
        .expect("the map's ISO block");
    let mut xmp_only = file.clone();
    xmp_only[at] = b'X';
    let info = probe(Source::Bytes(xmp_only.clone()))
        .unwrap()
        .gain_map
        .unwrap();
    assert_eq!(info.kind, GainMapKind::UltraHdrXmp);
    let (xmp, _) = read_back(InputFormat::Jpeg, xmp_only);
    assert_eq!(iso, xmp);
}

/// A `tmap` whose base is another image than the primary does not describe
/// the picture PIXL decodes.
#[test]
fn a_tmap_over_another_base_is_not_the_primarys_map() {
    let (mut file, _) = written(master(avif_with(map_spec(2, 1, 90))));
    assert!(
        probe(Source::Bytes(file.clone()))
            .unwrap()
            .gain_map
            .is_some()
    );
    // The tmap's `dimg` reference: its own id, two items, the base, the map.
    let at = file.windows(4).position(|w| w == b"dimg").unwrap() + 4;
    assert_eq!(file[at + 2..at + 4], [0, 2]);
    let (base, map) = file[at + 4..at + 8].split_at_mut(2);
    base.swap_with_slice(map);
    assert!(probe(Source::Bytes(file)).unwrap().gain_map.is_none());
}

/// A base with an XMP packet of its own keeps it, and the map is described
/// by ISO 21496-1 alone. The master here is an expansion of an SDR photo.
#[test]
fn a_base_with_its_own_xmp_gets_the_iso_block_alone() {
    let (file, report) = written(ConvertRequest {
        resize: Resize::Scale { factor: 0.05 },
        colour: ColourPolicy::Expand {
            to: ColourSpaceRef::Rec2100Pq,
            operator: ExpandOperator::Bt2446A,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        },
        pixel: eight(),
        sdr: rendition(),
        ..request(InputFormat::Jpeg, JPEG, jpeg_with(map_spec(1, 1, 90)))
    });
    assert!(
        report
            .render
            .nodes
            .iter()
            .any(|n| n.kind == "EncodeGainMapFile")
    );
    let info = probe(Source::Bytes(file.clone())).unwrap();
    assert!(info.has_xmp, "the photo's own XMP");
    assert!(has_bytes(&file, ISO_URN));
    assert!(!has_bytes(&file, b"hdrgm:"));
    assert_eq!(info.gain_map.unwrap().kind, GainMapKind::Iso21496);
    let (back, _) = read_back(InputFormat::Jpeg, file);
    assert!(headroom_stops(&back) > 0.5);
}

#[test]
fn writing_is_bit_identical_whatever_the_thread_count() {
    let run = |threads| {
        written(ConvertRequest {
            threads,
            limits: None,
            ..master(jpeg_with(map_spec(2, 3, 90)))
        })
        .0
    };
    assert_eq!(run(1), run(7));
}

#[test]
fn writing_is_refused_by_name() {
    let good = || master(jpeg_with(map_spec(2, 1, 90)));
    refused(
        ConvertRequest {
            sdr: None,
            ..good()
        },
        "encode.gain_map",
    );
    refused(
        ConvertRequest {
            metadata: MetadataPolicy::strip_all(),
            ..good()
        },
        "metadata.icc",
    );
    // `linear_resample` is gone: the graph resamples in linear light always,
    // so a resize no longer has a gamma-space arm to refuse.
    let bad = |field: &str, spec: GainMapEncode| {
        refused(
            ConvertRequest {
                encode: jpeg_with(spec),
                ..good()
            },
            &format!("encode.gain_map.{field}"),
        )
    };
    let ok = map_spec(2, 1, 90);
    bad("scale", GainMapEncode { scale: 3, ..ok });
    bad("channels", GainMapEncode { channels: 2, ..ok });
    bad("quality", GainMapEncode { quality: 0, ..ok });
    bad("gamma", GainMapEncode { gamma: 0.0, ..ok });
    bad(
        "offset_sdr",
        GainMapEncode {
            offset_sdr: -0.1,
            ..ok
        },
    );
    bad(
        "gain_max_log2",
        GainMapEncode {
            gain_max_log2: -2.0,
            ..ok
        },
    );
    bad(
        "hdr_capacity_max",
        GainMapEncode {
            hdr_capacity_max: 0.0,
            ..ok
        },
    );
    bad(
        "gain_min_log2",
        GainMapEncode {
            gain_min_log2: f32::NAN,
            ..ok
        },
    );
    refused(
        ConvertRequest {
            pixel: PixelSpec {
                depth: Some(Depth::Eight),
                channels: Some(1),
            },
            sdr: Some(SdrRendition {
                to: ColourSpaceRef::GenericGray22,
                ..rendition().unwrap()
            }),
            encode: jpeg_with(map_spec(2, 3, 90)),
            ..good()
        },
        "encode.gain_map.channels",
    );
}

#[test]
fn a_heif_tmap_reads_back_to_its_master() {
    let truth = master_pq();
    let (file, report) = written(master(avif_with(map_spec(1, 3, 100))));
    assert!(
        report
            .render
            .nodes
            .iter()
            .any(|n| n.kind == "EncodeGainMapFile")
    );
    assert!(!has_bytes(&file, b"hdrgm:"));
    let info = probe(Source::Bytes(file.clone()))
        .unwrap()
        .gain_map
        .unwrap();
    assert_eq!((info.kind, info.channels), (GainMapKind::Iso21496, 3));
    let (back, _) = read_back(InputFormat::Heif, file);
    // A lossless base; the map is AV1 at quality 100. Measured: mean 0.38,
    // p99 0.69 ten-bit codes.
    let (mean, _, p99) = spread(pq_codes(&back, &truth));
    assert!(mean < 0.5 && p99 < 1.0, "{mean} {p99}");
}

/// ISO 21496-1: a map value is `(log2((hdr + o)/(sdr + o)) − min) / (max −
/// min)` (gamma 1), stored in 8 bits. Two flat halves: base white under three
/// times white, and the base's grey code 128 under 0.8. The numbers and the map
/// are read from the written file itself: its second JPEG and that image's
/// `hdrgm` packet.
#[test]
fn a_two_level_pictures_map_is_its_log_ratios() {
    let (w, h) = (32u32, 16u32);
    // IEC 61966-2-1: code 128 in linear light.
    let grey = ((128.0f64 / 255.0 + 0.055) / 1.055).powf(2.4);
    let levels = [(1.0f64, 3.0f64), (grey, 0.8)];
    let flat = |side: fn((f64, f64)) -> f64| {
        let samples = (0..w * h)
            .flat_map(|i| [side(levels[usize::from(i % w >= w / 2)]) as f32; 3])
            .collect();
        std::sync::Arc::new(CallerPixels {
            width: w,
            height: h,
            channels: 3,
            samples: PixelSamples::F32(samples),
        })
    };
    let node = |uid: u128, kind: NodeKind, inputs: &[(&str, u128)]| Node {
        uid: Uid(uid),
        name: String::new(),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|&(port, from)| Input {
                port: port.into(),
                from: Uid(from),
            })
            .collect(),
    };
    let source = |key: &str, peak_nits| {
        NodeKind::PixelSource(PixelSource {
            key: key.into(),
            colour: PixelColour::WorkingLinear { peak_nits },
            range: SignalRange::Full,
            alpha: PixelAlpha::None,
        })
    };
    let write = NodeKind::EncodeGainMapFile(EncodeGainMapFile {
        encode: Encode::Jpeg {
            quality: 100,
            subsampling: Subsampling::Yuv444,
            optimize: true,
            gain_map: None,
        },
        base: SdrSignal {
            space: SdrSpace::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: GamutMap::Clip,
        },
        depth: Depth::Eight,
        dither: Dither::None,
        alpha: false,
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        reset_exif_orientation: false,
        map: GainMapSpec::stated(&map_spec(1, 1, 100)),
        base_white_nits: 203.0,
        alternate: HdrTransfer::Pq,
    });
    let graph = Graph {
        nodes: vec![
            node(1, source("base", 203.0), &[]),
            node(2, source("alternate", 1000.0), &[]),
            node(3, write, &[("base", 1), ("alternate", 2)]),
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: Uid(3),
        }],
    };
    let pixels_in = [
        ("base".to_string(), flat(|(sdr, _)| sdr)),
        ("alternate".to_string(), flat(|(_, hdr)| hdr)),
    ];
    let file = encoded(graph, Default::default(), pixels_in.into_iter().collect());

    // The map is the last JPEG in the file.
    let start = file
        .windows(3)
        .rposition(|w| w == [0xFF, 0xD8, 0xFF])
        .unwrap();
    let map = file[start..].to_vec();
    let text = String::from_utf8_lossy(&map).into_owned();
    let stated = |name: &str| -> f64 {
        let (_, rest) = text.split_once(&format!("<hdrgm:{name}>")).unwrap();
        rest.split_once('<').unwrap().0.parse().unwrap()
    };
    // `map_spec`'s numbers.
    let (min, max, offset) = (-2.0, 3.0, 1.0 / 64.0);
    for (name, want) in [
        ("GainMapMin", min),
        ("GainMapMax", max),
        ("Gamma", 1.0),
        ("OffsetSDR", offset),
        ("OffsetHDR", offset),
        ("HDRCapacityMin", 0.0),
        ("HDRCapacityMax", 3.0),
    ] {
        assert_eq!(stated(name), want, "{name}");
    }
    let (codes, _) = written(ConvertRequest {
        source: Source::Bytes(map),
        // A map states no colour: its codes are kept as they are.
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        ..request(InputFormat::Jpeg, JPEG, pixels(PixelSample::U8))
    });
    assert_eq!(codes.len(), (w * h) as usize);
    for (i, &code) in codes.iter().enumerate() {
        let (sdr, hdr) = levels[usize::from(i as u32 % w >= w / 2)];
        let log = ((hdr + offset) / (sdr + offset)).log2();
        let want = (log - min) / (max - min) * 255.0;
        // The map's own rounding and the codec's, a code each at most.
        assert!(
            (f64::from(code) - want).abs() <= 1.5,
            "sample {i}: {code} for {want}"
        );
    }
}
