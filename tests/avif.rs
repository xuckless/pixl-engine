//! AVIF, the one HEIF export: what the caller states to the AV1 encoder, and
//! how the picture is laid out in coded images.
//!
//! `Encode::Avif` names the encoder's own threads and its tuning, because
//! libheif otherwise picks both (every core, and `ssim`). The tests hold what
//! each does to the file: the thread count must not change a byte, the tuning
//! must, and a value the encoder does not take is refused by its field.
//!
//! `tiling` is one coded image or a grid of tiles. A grid is held to the
//! single image it stands in for: the same picture exactly when lossless,
//! the same description and metadata, the layout `probe` reads back, and a
//! 102 MP frame written and read whole.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::*;
use pixl_engine::*;
use std::path::PathBuf;

// AVIF limits from the tiling contract (request.rs no longer re-exports them).
const AVIF_SINGLE_MAX_PIXELS: u64 = 16384 * 16384;
const AVIF_SINGLE_MAX_SIDE: u32 = 32768;
const AVIF_TILE_MAX: u32 = 16384;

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

/// `(width, height)` from an `EncodeFile` detail line.
fn detail_dims(detail: &str) -> (u32, u32) {
    let sizes = detail.split_whitespace().nth(1).expect("dimensions");
    let mut parts = sizes.split('×');
    let w = parts.next().unwrap().parse().unwrap();
    let h = parts.next().unwrap().parse().unwrap();
    (w, h)
}

/// The metadata blocks of an encoded file, read by the graph's own header reader.
fn meta_of(input: InputFormat, bytes: &[u8]) -> Meta {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "meta".into(),
            kind: NodeKind::SourceMetadata(SourceMetadata {
                source: FileSource::Key("src".into()),
                input,
            })
            .into(),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "meta".into(),
            from: uid,
        }],
    };
    let mut files = std::collections::HashMap::new();
    files.insert("src".to_string(), std::sync::Arc::new(bytes.to_vec()));
    let report = render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["meta".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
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
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, Display P3 ICC
const RGBA: &str = "sfsfs.png"; // 3084x1344, 8-bit RGBA, untagged
const PQ: &str = "pq_test.heic"; // 1200x523 10-bit BT.2020 PQ
const GFX: &str = "fujifilm_gfx100s.RAF"; // 11648x8736, fetched (tests/raws/fetch.sh)

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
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

fn request(input: InputFormat, source: Source, encode: Encode) -> ConvertRequest {
    // Untagged synthetic sources (sfsfs.png) were sRGB by the old formats'
    // convention; the graph asks the caller to state it.
    let untagged_sdr = input != InputFormat::Raw
        && probe(source.clone()).is_ok_and(|info| {
            !info.has_icc && !info.has_cicp && info.transfer == SignalTransfer::Sdr
        });
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
        metadata: MetadataPolicy::preserve_all(),
        colour: if untagged_sdr {
            ColourPolicy::Assign {
                to: ColourSpaceRef::Srgb,
            }
        } else {
            ColourPolicy::Preserve
        },
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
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
        limits: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

/// `Encode::Pixels` states its colour in the report, so it keeps that block.
const COLOUR_ONLY: MetadataPolicy = MetadataPolicy {
    exif: false,
    icc: true,
    xmp: false,
    iptc: false,
};

/// An AVIF as these tests state it; each test changes what it is about.
#[derive(Clone, Copy)]
struct Avif {
    quality: u8,
    lossless: bool,
    bit_depth: u8,
    chroma: Chroma,
    speed: u8,
    matrix: YCbCrMatrix,
    threads: u32,
    tune: AvifTune,
    tiling: AvifTiling,
}

const LOSSY: Avif = Avif {
    quality: 70,
    lossless: false,
    bit_depth: 8,
    chroma: Chroma::Yuv420,
    speed: 6,
    matrix: YCbCrMatrix::Bt601,
    threads: 4,
    tune: AvifTune::Ssim,
    tiling: AvifTiling::Single,
};

impl Avif {
    fn encode(self) -> Encode {
        Encode::Avif {
            quality: self.quality,
            lossless: self.lossless,
            bit_depth: self.bit_depth,
            chroma: self.chroma,
            speed: self.speed,
            matrix: self.matrix,
            gain_map: None,
            threads: self.threads,
            tune: self.tune,
            tiling: self.tiling,
        }
    }
}

/// The JPEG at a fifth of its size (1200x800), as an AVIF.
fn photo(avif: Avif) -> Vec<u8> {
    let mut r = request(
        InputFormat::Jpeg,
        Source::Path(fixture(JPEG)),
        avif.encode(),
    );
    r.resize = Resize::Scale { factor: 0.2 };
    report_bytes(convert(r).unwrap())
}

/// The decoded samples of a file PIXL wrote, as 8-bit RGB.
fn decoded(avif: &[u8]) -> (u32, u32, Vec<u8>) {
    let mut r = request(
        InputFormat::Heif,
        Source::Bytes(avif.to_vec()),
        Encode::Pixels {
            sample: PixelSample::U8,
        },
    );
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: Some(3),
    };
    r.metadata = COLOUR_ONLY;
    let report = convert(r).unwrap();
    let (w, h) = detail_dims(encode_detail(&report));
    (w, h, report_bytes(report))
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| {
            let d = *x as f64 - *y as f64;
            d * d
        })
        .sum();
    10.0 * (255.0f64 * 255.0 / (sum / a.len() as f64)).log10()
}

/// The frame the photo's AVIFs are made from, as 8-bit RGB.
fn photo_pixels() -> Vec<u8> {
    let mut r = request(
        InputFormat::Jpeg,
        Source::Path(fixture(JPEG)),
        Encode::Pixels {
            sample: PixelSample::U8,
        },
    );
    r.resize = Resize::Scale { factor: 0.2 };
    r.metadata = COLOUR_ONLY;
    report_bytes(convert(r).unwrap())
}

#[test]
fn the_thread_count_changes_no_byte_from_two_up() {
    // aom's row multithreading is deterministic: the encode is the same
    // whatever number of threads shares it.
    let two = photo(Avif {
        threads: 2,
        ..LOSSY
    });
    for threads in [3, 8, 64] {
        assert!(
            photo(Avif { threads, ..LOSSY }) == two,
            "the photo at {threads} threads is not the file at 2"
        );
    }
    // A larger frame with alpha (two coded images), and ten bits at 4:4:4.
    let rgba = |threads| {
        let r = request(
            InputFormat::Png,
            Source::Path(fixture(RGBA)),
            Avif { threads, ..LOSSY }.encode(),
        );
        report_bytes(convert(r).unwrap())
    };
    assert!(rgba(2) == rgba(8), "the RGBA frame at 8 threads");
    let pq = |threads| {
        let mut r = request(
            InputFormat::Heif,
            Source::Path(fixture(PQ)),
            Avif {
                threads,
                bit_depth: 10,
                chroma: Chroma::Yuv444,
                matrix: YCbCrMatrix::Bt2020Ncl,
                ..LOSSY
            }
            .encode(),
        );
        r.pixel = PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        };
        report_bytes(convert(r).unwrap())
    };
    assert!(pq(2) == pq(8), "the PQ frame at 8 threads");
}

#[test]
fn one_thread_is_another_encode_of_the_same_quality() {
    // At one thread libheif leaves aom's row multithreading off, and aom's
    // search then runs differently: another file (0.2% smaller here) and
    // other pixels (39 dB apart), at the same distance from the source. So a
    // host that needs the same bytes everywhere names a count of two or more.
    let source = photo_pixels();
    let one = photo(Avif {
        threads: 1,
        ..LOSSY
    });
    let eight = photo(Avif {
        threads: 8,
        ..LOSSY
    });
    let ratio = one.len() as f64 / eight.len() as f64;
    assert!(
        (0.98..=1.02).contains(&ratio),
        "sizes {} and {}",
        one.len(),
        eight.len()
    );
    let (w, h, a) = decoded(&one);
    let (_, _, b) = decoded(&eight);
    assert_eq!((w, h), (1200, 800));
    let (a, b) = (psnr(&a, &source), psnr(&b, &source));
    assert!(
        (a - b).abs() < 0.1,
        "against the source: {a:.2} dB at 1 thread, {b:.2} dB at 8"
    );
}

#[test]
fn the_tuning_changes_the_picture() {
    let source = photo_pixels();
    let files: Vec<Vec<u8>> = [AvifTune::Psnr, AvifTune::Ssim, AvifTune::Iq]
        .into_iter()
        .map(|tune| photo(Avif { tune, ..LOSSY }))
        .collect();
    assert!(files[0] != files[1] && files[1] != files[2] && files[0] != files[2]);
    for (file, name) in files.iter().zip(["psnr", "ssim", "iq"]) {
        let (_, _, pixels) = decoded(file);
        let db = psnr(&pixels, &source);
        assert!(db > 32.0, "tune {name} at quality 70: {db:.2} dB");
    }
    // PSNR's tuning is the best at PSNR for its bytes: the largest PSNR-tuned
    // file no larger than another tuning's scores above it.
    let score = |file: &[u8]| (file.len(), psnr(&decoded(file).2, &source));
    let tuned: Vec<_> = (LOSSY.quality - 6..=LOSSY.quality + 6)
        .map(|quality| {
            score(&photo(Avif {
                quality,
                tune: AvifTune::Psnr,
                ..LOSSY
            }))
        })
        .collect();
    for (file, name) in files[1..].iter().zip(["ssim", "iq"]) {
        let (bytes, db) = score(file);
        let best = tuned
            .iter()
            .filter(|(b, _)| *b <= bytes)
            .map(|(_, db)| *db)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            best > db,
            "{name}: {db:.2} dB in {bytes} bytes; tuned for PSNR (bytes, dB): {tuned:?}"
        );
    }
}

#[test]
fn what_the_encoder_does_not_take_is_refused_by_its_field() {
    let refused = |avif: Avif| {
        let mut r = request(
            InputFormat::Jpeg,
            Source::Path(fixture(JPEG)),
            avif.encode(),
        );
        r.resize = Resize::Scale { factor: 0.2 };
        match convert(r) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
        }
    };
    // libheif's aom plug-in takes speeds 0–9.
    assert_eq!(refused(Avif { speed: 10, ..LOSSY }), "encode.speed");
    assert_eq!(
        refused(Avif {
            threads: 0,
            ..LOSSY
        }),
        "encode.threads"
    );
    assert_eq!(
        refused(Avif {
            threads: 65,
            ..LOSSY
        }),
        "encode.threads"
    );
    // aom's iq tuning turns on chroma delta quantisation, which it refuses
    // beside lossless coding: said by the field, before the pixel work.
    assert_eq!(
        refused(Avif {
            tune: AvifTune::Iq,
            ..LOSSLESS
        }),
        "encode.tune"
    );
}

// ── The grid ──────────────────────────────────────────────────────────────────

const LOSSLESS: Avif = Avif {
    quality: 100,
    lossless: true,
    chroma: Chroma::Yuv444,
    matrix: YCbCrMatrix::Identity,
    speed: 9,
    ..LOSSY
};

fn grid(tile: u32, avif: Avif) -> Avif {
    Avif {
        tiling: AvifTiling::Grid { tile },
        ..avif
    }
}

#[test]
fn a_lossless_grid_is_the_picture_exactly() {
    // 1200x800 in tiles of 512: three columns and two rows, the last of each
    // reaching 336 and 224 pixels past the picture. Lossless with the
    // identity matrix, every decoded sample is the source's — so the tiles
    // lie where they should, and the padding is cropped away.
    let source = photo_pixels();
    let file = photo(grid(512, LOSSLESS));
    let (w, h, pixels) = decoded(&file);
    assert_eq!((w, h), (1200, 800));
    assert!(pixels == source, "the grid's pixels are not the source's");
    // And it is the picture the single image holds.
    let (_, _, single) = decoded(&photo(LOSSLESS));
    assert!(single == source);

    let info = probe(Source::Bytes(file)).unwrap();
    assert_eq!((info.width, info.height), (1200, 800));
    let heif = info
        .heif
        .expect("probe reads a grid's record through its first tile");
    assert_eq!(heif.codec, HeifCodec::Av1);
    assert_eq!(heif.chroma, Some(Chroma::Yuv444));
    assert_eq!(heif.bit_depth, 8);
    assert_eq!(heif.matrix, Some(YCbCrMatrix::Identity));
    assert_eq!(
        heif.grid,
        Some(HeifGrid {
            columns: 3,
            rows: 2,
            tile_width: 512,
            tile_height: 512,
        })
    );
    // A single image states no grid.
    let single = probe(Source::Bytes(photo(LOSSLESS))).unwrap();
    assert_eq!(single.heif.unwrap().grid, None);
}

#[test]
fn a_grid_of_many_tiles_is_read_whole_or_refused_never_wrong() {
    // 1200x800 in tiles of 64: 19 x 13 = 247 coded images. libheif 1.21
    // keeps a decoder per tile, each with a thread per core, so on a machine
    // with many cores under a thread limit (a container's 2 048) some tiles'
    // decoders cannot start. libheif's default then returns the picture
    // with those tiles green; PIXL decodes strictly, so the read is the
    // source exactly or a decode error that names the grid.
    let source = photo_pixels();
    let file = photo(grid(64, LOSSLESS));
    let heif = probe(Source::Bytes(file.clone())).unwrap().heif.unwrap();
    let layout = heif.grid.unwrap();
    assert_eq!((layout.columns, layout.rows), (19, 13));

    let mut r = request(
        InputFormat::Heif,
        Source::Bytes(file),
        Encode::Pixels {
            sample: PixelSample::U8,
        },
    );
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: Some(3),
    };
    r.metadata = COLOUR_ONLY;
    match convert(r) {
        Ok(report) => assert!(
            report_bytes(report) == source,
            "a grid that decoded is not the source"
        ),
        Err(PixlError::Decode { detail, .. }) => {
            assert!(detail.contains("a grid of 247 tiles"), "{detail}")
        }
        Err(other) => panic!("{other}"),
    }
}

#[test]
fn probe_reads_a_grid_another_writer_made() {
    // An iPhone's HEIC is a grid of 512-pixel HEVC tiles: 1512x850 here,
    // 3 columns by 2 rows, the last row and column reaching past the
    // picture.
    let info = probe(Source::Path(fixture("iphone_gainmap.heic"))).unwrap();
    let heif = info
        .heif
        .expect("the record is read through the first tile");
    assert_eq!(heif.codec, HeifCodec::Hevc);
    assert_eq!(heif.chroma, Some(Chroma::Yuv420));
    assert_eq!(heif.bit_depth, 8);
    assert_eq!(
        heif.grid,
        Some(HeifGrid {
            columns: 3,
            rows: 2,
            tile_width: 512,
            tile_height: 512,
        })
    );
}

#[test]
fn a_grid_carries_what_the_single_image_carries() {
    // The photograph's ICC profile, EXIF, XMP and IPTC, on the grid item.
    let read = |file: Vec<u8>| {
        let mut r = request(
            InputFormat::Heif,
            Source::Bytes(file.clone()),
            Encode::Pixels {
                sample: PixelSample::U8,
            },
        );
        r.pixel = PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        };
        r.metadata = COLOUR_ONLY;
        convert(r).unwrap();
        // The graph's `EncodeFile` detail does not carry the colour
        // description; read the source's own metadata through `SourceMetadata`.
        meta_of(InputFormat::Heif, &file).icc
    };
    let single = photo(LOSSY);
    let tiled = photo(grid(512, LOSSY));
    let (a, b) = (
        probe(Source::Bytes(single.clone())).unwrap(),
        probe(Source::Bytes(tiled.clone())).unwrap(),
    );
    assert!(b.has_exif && b.has_icc && b.has_xmp && b.has_iptc);
    assert_eq!(
        (
            a.has_exif,
            a.has_icc,
            a.has_xmp,
            a.has_iptc,
            a.colour_source
        ),
        (
            b.has_exif,
            b.has_icc,
            b.has_xmp,
            b.has_iptc,
            b.colour_source
        )
    );
    let icc = read(tiled);
    assert!(
        icc.is_some() && icc == read(single),
        "the grid's ICC profile"
    );

    // Ten bits of PQ: the code points and the light level, on the grid item.
    let pq = |tiling| {
        let mut r = request(
            InputFormat::Heif,
            Source::Path(fixture(PQ)),
            Avif {
                bit_depth: 10,
                chroma: Chroma::Yuv444,
                matrix: YCbCrMatrix::Bt2020Ncl,
                quality: 90,
                tiling,
                ..LOSSY
            }
            .encode(),
        );
        r.pixel = PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        };
        probe(Source::Bytes(report_bytes(convert(r).unwrap()))).unwrap()
    };
    let source = probe(Source::Path(fixture(PQ))).unwrap();
    let (single, tiled) = (pq(AvifTiling::Single), pq(AvifTiling::Grid { tile: 256 }));
    assert_eq!((tiled.width, tiled.height), (1200, 523));
    assert_eq!(tiled.bits, 10);
    assert!(tiled.has_cicp && tiled.transfer.is_hdr());
    assert_eq!(tiled.colour, source.colour);
    assert_eq!(tiled.colour, single.colour);
    assert_eq!(tiled.colour_source, single.colour_source);
    assert_eq!(tiled.peak_nits, single.peak_nits);
    assert_eq!(
        tiled.heif.unwrap().grid,
        Some(HeifGrid {
            columns: 5,
            rows: 3,
            tile_width: 256,
            tile_height: 256,
        })
    );
}

/// The items of a HEIF file's `meta` box: (item type, data), read from the
/// file's own boxes (`iinf`, `iloc`; data in the file or in `idat`).
fn heif_items(file: &[u8]) -> Vec<(String, Vec<u8>)> {
    fn be(b: &[u8], at: usize, n: usize) -> u64 {
        b[at..at + n].iter().fold(0, |v, &x| v << 8 | x as u64)
    }
    // (type, payload start, end) of each box in `b[from..to]`.
    fn boxes(b: &[u8], from: usize, to: usize) -> Vec<([u8; 4], usize, usize)> {
        let (mut out, mut at) = (Vec::new(), from);
        while at + 8 <= to {
            let (size, kind) = (be(b, at, 4) as usize, b[at + 4..at + 8].try_into().unwrap());
            let (head, size) = match size {
                1 => (16, be(b, at + 8, 8) as usize),
                0 => (8, to - at),
                n => (8, n),
            };
            out.push((kind, at + head, at + size));
            at += size;
        }
        out
    }
    let find = |list: &[([u8; 4], usize, usize)], kind: &[u8; 4]| {
        list.iter()
            .find(|b| &b.0 == kind)
            .map(|b| (b.1, b.2))
            .unwrap()
    };
    let (meta, meta_end) = find(&boxes(file, 0, file.len()), b"meta");
    let inner = boxes(file, meta + 4, meta_end);
    let (iinf, iinf_end) = find(&inner, b"iinf");
    let count_bytes = if file[iinf] == 0 { 2 } else { 4 };
    let mut kinds = std::collections::HashMap::new();
    for (_, at, _) in boxes(file, iinf + 4 + count_bytes, iinf_end) {
        let wide = file[at] == 3;
        let id = be(file, at + 4, if wide { 4 } else { 2 });
        let kind_at = at + if wide { 10 } else { 8 };
        kinds.insert(
            id,
            String::from_utf8_lossy(&file[kind_at..kind_at + 4]).into_owned(),
        );
    }
    let idat = inner.iter().find(|b| &b.0 == b"idat").map(|b| b.1);
    let (iloc, _) = find(&inner, b"iloc");
    let version = file[iloc];
    let mut at = iloc + 4;
    let (offset_size, length_size) = ((file[at] >> 4) as usize, (file[at] & 15) as usize);
    let (base_size, index_size) = (
        (file[at + 1] >> 4) as usize,
        if version > 0 {
            (file[at + 1] & 15) as usize
        } else {
            0
        },
    );
    at += 2;
    let wide = if version == 2 { 4 } else { 2 };
    let count = be(file, at, wide);
    at += wide;
    let mut items = Vec::new();
    for _ in 0..count {
        let id = be(file, at, wide);
        at += wide;
        let method = if version > 0 {
            at += 2;
            be(file, at - 2, 2) & 15
        } else {
            0
        };
        at += 2; // data reference index
        let base = be(file, at, base_size) as usize;
        at += base_size;
        let extents = be(file, at, 2);
        at += 2;
        let mut data = Vec::new();
        for _ in 0..extents {
            at += index_size;
            let offset = be(file, at, offset_size) as usize;
            let length = be(file, at + offset_size, length_size) as usize;
            at += offset_size + length_size;
            let start = base + offset + if method == 1 { idat.unwrap() } else { 0 };
            data.extend_from_slice(&file[start..start + length]);
        }
        items.push((kinds[&id].clone(), data));
    }
    items
}

/// The payload of each JPEG APPn segment (marker, payload), up to the scan.
fn jpeg_segments(jpeg: &[u8]) -> Vec<(u8, &[u8])> {
    let (mut out, mut at) = (Vec::new(), 2);
    while jpeg[at] == 0xFF && jpeg[at + 1] != 0xDA {
        let length = u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]) as usize;
        out.push((jpeg[at + 1], &jpeg[at + 4..at + 2 + length]));
        at += 2 + length;
    }
    out
}

#[test]
fn the_metadata_items_hold_the_source_blocks_verbatim() {
    // The photograph's EXIF, XMP and IPTC, read from the JPEG's segments.
    let jpeg = std::fs::read(fixture(JPEG)).unwrap();
    let segments = jpeg_segments(&jpeg);
    let app1 = |prefix: &[u8]| -> Vec<u8> {
        let s = segments
            .iter()
            .find(|s| s.0 == 0xE1 && s.1.starts_with(prefix));
        s.unwrap().1[prefix.len()..].to_vec()
    };
    let exif = app1(b"Exif\0\0");
    let xmp = app1(b"http://ns.adobe.com/xap/1.0/\0");
    // APP13: "Photoshop 3.0\0", then 8BIM resources; IPTC is resource 0x0404.
    let app13 = segments.iter().find(|s| s.0 == 0xED).unwrap().1;
    let mut at = b"Photoshop 3.0\0".len();
    let iptc = loop {
        assert_eq!(&app13[at..at + 4], b"8BIM");
        let id = u16::from_be_bytes([app13[at + 4], app13[at + 5]]);
        let name = 1 + app13[at + 6] as usize;
        let size_at = at + 6 + name + name % 2;
        let size = u32::from_be_bytes(app13[size_at..size_at + 4].try_into().unwrap()) as usize;
        if id == 0x0404 {
            break app13[size_at + 4..size_at + 4 + size].to_vec();
        }
        at = size_at + 4 + size + size % 2;
    };

    let items = heif_items(&photo(LOSSY));
    let item = |kind: &str| -> Vec<u8> {
        let found: Vec<_> = items.iter().filter(|i| i.0 == kind).collect();
        assert_eq!(found.len(), 1, "one {kind} item");
        found[0].1.clone()
    };
    // The EXIF item: a 4-byte offset of 0, then the TIFF block, as libheif,
    // libavif and an iPhone's reader expect it — not offset 4 over four zero
    // bytes, which a reader that does not read the offset takes for the TIFF.
    assert_eq!(item("Exif"), [&[0, 0, 0, 0][..], &exif].concat());
    // XMP is a `mime` item, the packet itself.
    assert_eq!(item("mime"), xmp);
    // IPTC is libheif's proposed `iptc` item, the IIM stream itself. Not
    // a standard: exiftool 13.50 and libavif 1.3.0 do not read it (Pass 73).
    assert_eq!(item("iptc"), iptc);
}

#[test]
fn a_lossy_grid_is_the_single_image_within_its_seams() {
    // Each tile is an AV1 still of its own, so the encoder does not smooth
    // across a tile's edge and spends a little more: about the same picture,
    // a slightly larger file.
    let source = photo_pixels();
    let single = photo(LOSSY);
    let tiled = photo(grid(256, LOSSY));
    let (a, b) = (
        psnr(&decoded(&single).2, &source),
        psnr(&decoded(&tiled).2, &source),
    );
    println!(
        "[avif] 1200x800 at quality 70: single {} bytes, {a:.2} dB; 5 x 4 tiles of 256 {} bytes, {b:.2} dB",
        single.len(),
        tiled.len()
    );
    assert!((a - b).abs() < 0.5, "single {a:.2} dB, grid {b:.2} dB");
    let ratio = tiled.len() as f64 / single.len() as f64;
    assert!(
        (0.95..1.15).contains(&ratio),
        "the grid is {ratio:.3} of the single image"
    );
    // The encoder's threads change no byte of a grid either.
    let eight = photo(Avif {
        threads: 8,
        ..grid(256, LOSSY)
    });
    let two = photo(Avif {
        threads: 2,
        ..grid(256, LOSSY)
    });
    assert!(two == eight, "a grid at 2 and at 8 encoder threads");
}

#[test]
fn a_layout_the_picture_cannot_take_is_refused_by_its_field() {
    let refused = |r: ConvertRequest| match convert(r) {
        Err(PixlError::InvalidRequest { field, .. }) => bare_field(field),
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    };
    let sized = |avif: Avif, width: u32, height: u32| {
        let mut r = request(
            InputFormat::Jpeg,
            Source::Path(fixture(JPEG)),
            avif.encode(),
        );
        r.resize = Resize::Exact { width, height };
        r.resampler = Resampler::Nearest;
        r
    };
    // A tile below 64 pixels, above the largest coded image, or odd under
    // subsampled chroma.
    assert_eq!(
        refused(sized(grid(63, LOSSY), 1200, 800)),
        "encode.tiling.tile"
    );
    assert_eq!(
        refused(sized(grid(AVIF_TILE_MAX + 2, LOSSY), 1200, 800)),
        "encode.tiling.tile"
    );
    assert_eq!(
        refused(sized(grid(255, LOSSY), 1200, 800)),
        "encode.tiling.tile"
    );
    assert!(convert(sized(grid(255, LOSSLESS), 1200, 800)).is_ok());
    // More than 256 columns.
    assert_eq!(
        refused(sized(grid(64, LOSSY), 64 * 257, 64)),
        "encode.tiling.tile"
    );
    // An odd side under subsampled chroma (MIAF); 4:2:2 subsamples across
    // only, and 4:4:4 not at all.
    assert_eq!(refused(sized(grid(256, LOSSY), 1201, 800)), "encode.tiling");
    assert_eq!(refused(sized(grid(256, LOSSY), 1200, 801)), "encode.tiling");
    let wide = Avif {
        chroma: Chroma::Yuv422,
        ..LOSSY
    };
    assert!(convert(sized(grid(256, wide), 1200, 801)).is_ok());
    assert_eq!(refused(sized(grid(256, wide), 1201, 800)), "encode.tiling");
    assert!(convert(sized(grid(256, LOSSLESS), 1201, 801)).is_ok());
    assert!(
        convert(sized(LOSSY, 1201, 801)).is_ok(),
        "a single image may be odd"
    );

    // Alpha: stated, and the source's own.
    let mut r = sized(grid(256, LOSSY), 1200, 800);
    r.pixel = PixelSpec {
        depth: None,
        channels: Some(4),
    };
    assert_eq!(refused(r), "encode.tiling");
    let rgba = request(
        InputFormat::Png,
        Source::Path(fixture(RGBA)),
        grid(512, LOSSY).encode(),
    );
    assert_eq!(refused(rgba), "encode.tiling");

    // One coded image past what decoders take: a side, and a pixel count.
    assert_eq!(
        refused(sized(LOSSY, AVIF_SINGLE_MAX_SIDE + 2, 64)),
        "encode.tiling"
    );
    let side = (AVIF_SINGLE_MAX_PIXELS as f64).sqrt() as u32 + 2;
    assert_eq!(refused(sized(LOSSY, side, side)), "encode.tiling");
}

#[test]
fn a_102_megapixel_frame_goes_out_as_a_grid_and_comes_back() {
    // The GFX100S, developed at full size and written as 3 x 3 tiles of
    // 4096 (the last column and row reaching past the frame). The developed
    // frame is 11648x8735: an odd height, which a grid takes at 4:4:4 only.
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/raws")
        .join(GFX);
    assert!(
        path.exists(),
        "missing fixture {}: run `sh tests/raws/fetch.sh`",
        path.display()
    );
    let develop = |encode: Encode| {
        let mut r = request(
            InputFormat::Raw,
            Source::Path(path.to_string_lossy().into_owned()),
            encode,
        );
        r.raw = Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        });
        r.pixel = PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        };
        r.metadata = COLOUR_ONLY;
        r.colour = ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        };
        r.threads = 8;
        convert(r)
    };
    let frame = develop(Encode::Pixels {
        sample: PixelSample::U8,
    })
    .unwrap();
    let (width, height) = detail_dims(encode_detail(&frame));
    let frame = report_bytes(frame);
    assert!(
        width as u64 * height as u64 > 100_000_000,
        "{width}x{height}"
    );
    let tiled = Avif {
        quality: 90,
        speed: 9,
        threads: 8,
        tiling: AvifTiling::Grid { tile: 4096 },
        ..LOSSY
    };
    assert_eq!(
        height % 2,
        1,
        "the frame this test is about has an odd height"
    );
    match develop(tiled.encode()) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(
                bare_field(field),
                "encode.tiling",
                "4:2:0 tiles under an odd height"
            )
        }
        other => panic!("expected a refusal, got {:?}", other.map(|_| ())),
    }
    let written = develop(
        Avif {
            chroma: Chroma::Yuv444,
            ..tiled
        }
        .encode(),
    )
    .unwrap();
    assert_eq!(detail_dims(encode_detail(&written)), (width, height));
    let encode_ms = written
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .map_or(0, |n| n.micros / 1000);
    let file = report_bytes(written);
    let info = probe(Source::Bytes(file.clone())).unwrap();
    assert_eq!((info.width, info.height), (width, height));
    assert_eq!(
        info.heif.unwrap().grid,
        Some(HeifGrid {
            columns: width.div_ceil(4096),
            rows: height.div_ceil(4096),
            tile_width: 4096,
            tile_height: 4096,
        })
    );
    let (w, h, pixels) = decoded(&file);
    assert_eq!((w, h), (width, height));
    let db = psnr(&pixels, &frame);
    println!(
        "[avif] {width}x{height} as a grid of 4096: {} bytes, {db:.2} dB, encode {encode_ms} ms",
        file.len(),
    );
    assert!(db > 38.0, "{db:.2} dB against the developed frame");
}

#[test]
fn a_cancel_stops_a_grid_between_two_tiles() {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    // The photo as a PNG in memory, so the request reaches the encoder in
    // milliseconds; then 19 x 13 tiles of 64 at a slow speed, which is
    // seconds of work cut into coded images the sink checks between.
    let png = {
        let mut r = request(
            InputFormat::Jpeg,
            Source::Path(fixture(JPEG)),
            Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
        );
        r.resize = Resize::Scale { factor: 0.2 };
        report_bytes(convert(r).unwrap())
    };
    let slow = Avif {
        speed: 3,
        threads: 2,
        ..grid(64, LOSSY)
    };
    let run = |cancel: Option<Arc<CancelToken>>| {
        let mut r = request(InputFormat::Png, Source::Bytes(png.clone()), slow.encode());
        r.cancel = cancel;
        convert(r)
    };

    let token = CancelToken::new();
    let canceller = {
        let token = Arc::clone(&token);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(400));
            token.cancel();
        })
    };
    let started = Instant::now();
    let result = run(Some(token));
    let took = started.elapsed();
    canceller.join().unwrap();
    match result {
        Err(PixlError::Cancelled { stage }) => {
            // The HEIF encoder stops between tiles (`encode`), or the graph
            // executor names the node it stopped before (`nodes[...]`).
            assert!(stage == "encode" || stage.starts_with("nodes["), "{stage}");
        }
        other => panic!("expected Cancelled, got {:?}", other.map(|_| ())),
    }
    // It stopped at the next tile, not at the end of the grid.
    let whole = Instant::now();
    let file = report_bytes(run(Some(CancelToken::new())).unwrap());
    let whole = whole.elapsed();
    assert!(
        took < whole / 2 && took < Duration::from_secs(3),
        "cancelled after {took:?}; the whole grid takes {whole:?}"
    );
    // A token never cancelled changes no byte.
    assert!(file == report_bytes(run(None).unwrap()));
}
