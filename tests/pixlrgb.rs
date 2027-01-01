//! PixlRGB in integer files (Pass 78): the rule that they hold at
//! least 10 bits, and a PixlRGB AVIF at 10 and 12 bits read back through
//! PIXL. PixlRGB has no CICP code, so such a file is described by its ICC
//! profile beside an `nclx` box that states only the matrix (2/2).

use colorfit::{lab, matrix};
use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
use pixl_engine::graph::render::{Placement, RenderRequest, RenderSpan, Resources, render};
use pixl_engine::graph::{Graph, Node, NodeKind, Output, Uid, Value};
use pixl_engine::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

/// PixlRGB's primaries, CIE 1931 xy (the published working space).
const PRIMARIES_XY: [[f64; 2]; 3] = [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]];

fn root(rel: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    assert!(path.exists(), "missing {}", path.display());
    path.to_string_lossy().into_owned()
}

/// PixlRGB's integer form (the 2.2 curve), as published.
fn pixlrgb_icc() -> Vec<u8> {
    std::fs::read(root("docs/pixlrgb/PixlRGB.icc")).unwrap()
}

fn into_pixlrgb() -> ColorPolicy {
    ColorPolicy::ConvertTo {
        to: ColorSpaceRef::Icc(pixlrgb_icc()),
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
        gamut: pixl_engine::ConvertGamut::Clip,
    }
}

fn request(source: Source, input: InputFormat, encode: Encode, depth: Depth) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(depth),
            channels: None,
        },
        encode,
        metadata: MetadataPolicy::preserve_all(),
        color: ColorPolicy::Preserve,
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

/// The P3 photograph at an eighth of its size, converted into PixlRGB.
fn photo(encode: Encode, depth: Depth) -> ConvertRequest {
    ConvertRequest {
        resize: Resize::Scale { factor: 0.125 },
        color: into_pixlrgb(),
        ..request(
            Source::Path(root("tests/images/jpeg_test.jpeg")),
            InputFormat::Jpeg,
            encode,
            depth,
        )
    }
}

/// The same photograph converted into Display P3 at 16 bits: the
/// yardstick a codec's loss in PixlRGB is held to.
fn p3(encode: Encode) -> ConvertRequest {
    ConvertRequest {
        color: ColorPolicy::ConvertTo {
            to: ColorSpaceRef::DisplayP3,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..photo(encode, Depth::Sixteen)
    }
}

fn png() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::Adaptive,
    }
}

fn avif(bit_depth: u8, lossless: bool, matrix: YCbCrMatrix) -> Encode {
    Encode::Avif {
        quality: 90,
        lossless,
        bit_depth,
        chroma: Chroma::Yuv444,
        speed: 9,
        matrix,
        gain_map: None,
        threads: 4,
        // aom refuses Iq beside lossless coding (encode.tune).
        tune: if lossless {
            AvifTune::Psnr
        } else {
            AvifTune::Iq
        },
        tiling: AvifTiling::Single,
    }
}

fn u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

/// A file read back through PIXL as it stands: its 16-bit samples and the
/// ICC profile it is described by.
fn meta_of(input: InputFormat, bytes: &[u8]) -> Meta {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "meta".into(),
            kind: NodeKind::SourceMetadata(SourceMetadata {
                source: FileSource::Key("src".into()),
                input,
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "meta".into(),
            from: uid,
        }],
    };
    let mut resources = Resources {
        stills: HashMap::new(),
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files: HashMap::new(),
        model_sessions: Vec::new(),
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    };
    resources
        .files
        .insert("src".into(), Arc::new(bytes.to_vec()));
    let report = render(RenderRequest {
        graph,
        outputs: vec!["meta".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<Meta>().unwrap().clone(),
        other => panic!("expected Meta, got {other:?}"),
    }
}

fn read_back(bytes: Vec<u8>, input: InputFormat) -> (Vec<u16>, Option<Vec<u8>>) {
    let meta = meta_of(input, &bytes);
    assert_eq!(meta.cicp, None);
    let report = convert(request(
        Source::Bytes(bytes),
        input,
        Encode::Pixels {
            sample: PixelSample::U16,
        },
        Depth::Sixteen,
    ))
    .unwrap();
    let bytes = match report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    };
    (u16s(&bytes), meta.icc)
}

fn written(r: ConvertRequest) -> Vec<u8> {
    match convert(r).unwrap().written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
    }
}

/// ΔE2000 between two renders in PixlRGB's integer form, mean and p99.
fn delta_e(a: &[u16], b: &[u16]) -> (f64, f64) {
    delta_e_in(a, b, PRIMARIES_XY, |v| v.powf(2.2))
}

/// ΔE2000 mean and p99 of two 16-bit RGB buffers in Display P3 (sRGB's
/// curve).
fn delta_e_p3(a: &[u16], b: &[u16]) -> (f64, f64) {
    let srgb = |v: f64| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    delta_e_in(a, b, [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]], srgb)
}

fn delta_e_in(
    a: &[u16],
    b: &[u16],
    primaries: [[f64; 2]; 3],
    decode: impl Fn(f64) -> f64,
) -> (f64, f64) {
    let to_xyz = matrix::rgb_to_xyz(primaries, [0.3127, 0.3290]);
    let white = matrix::apply(&to_xyz, [1.0; 3]);
    let lab_of = |p: &[u16]| {
        let rgb: [f64; 3] = std::array::from_fn(|c| decode(f64::from(p[c]) / 65535.0));
        lab::lab(matrix::apply(&to_xyz, rgb), white)
    };
    let mut d: Vec<f64> = a
        .as_chunks::<3>()
        .0
        .iter()
        .zip(b.as_chunks::<3>().0)
        .map(|(p, q)| lab::delta_e_2000(lab_of(p), lab_of(q)))
        .collect();
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    d.sort_by(f64::total_cmp);
    (mean, d[d.len() * 99 / 100])
}

/// The rule: PIXL never writes PixlRGB it computed at 8 bits.
/// A conversion into it (named, or by the published profile) and a Scene
/// RAW's linear frame are refused by `pixel.depth`; at 16 bits each is
/// written, described by PixlRGB's own published profile.
#[test]
fn eight_bit_pixlrgb_is_refused_by_pixel_depth() {
    let refused = |r: ConvertRequest| match convert(r) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "pixel.depth", "{detail}");
            assert!(detail.contains("PixlRGB"), "{detail}");
        }
        other => panic!("{:?}", other.map(|_| ())),
    };
    refused(photo(png(), Depth::Eight));
    refused(photo(avif(8, false, YCbCrMatrix::Bt709), Depth::Eight));
    let named = |to: ColorSpaceRef, depth| ConvertRequest {
        color: ColorPolicy::ConvertTo {
            to,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        ..photo(png(), depth)
    };
    refused(named(ColorSpaceRef::PixlRgb, Depth::Eight));
    refused(named(ColorSpaceRef::LinearPixlRgb, Depth::Eight));
    let scene = |depth| ConvertRequest {
        resize: Resize::Scale { factor: 0.25 },
        raw: Some(RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::Clip,
            crop: DngCrop::Best,
            denoise: None,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: pixl_engine::SceneDemosaic::Classic,
        }),
        ..request(
            Source::Path(root("tests/images/raw_test.CR2")),
            InputFormat::Raw,
            png(),
            depth,
        )
    };
    refused(scene(Depth::Eight));
    let (_, icc) = read_back(written(scene(Depth::Sixteen)), InputFormat::Png);
    assert!(icc.is_some_and(|i| i == written_linear_profile()));
    let (by_profile, icc) = read_back(written(photo(png(), Depth::Sixteen)), InputFormat::Png);
    assert_eq!(icc, Some(pixlrgb_icc()));
    // Named, it is the published profile: its bytes in the file, and its
    // own s15.16 numbers computing the pixels, so sample for sample the
    // render by the profile.
    let (by_name, icc) = read_back(
        written(named(ColorSpaceRef::PixlRgb, Depth::Sixteen)),
        InputFormat::Png,
    );
    assert_eq!(icc, Some(pixlrgb_icc()));
    assert!(by_name == by_profile);
    let (_, icc) = read_back(
        written(named(ColorSpaceRef::LinearPixlRgb, Depth::Sixteen)),
        InputFormat::Png,
    );
    assert!(icc.is_some_and(|i| i == written_linear_profile()));
}

fn written_linear_profile() -> Vec<u8> {
    std::fs::read(root("docs/pixlrgb/PixlRGB-linear.icc")).unwrap()
}

/// A 10- and a 12-bit PixlRGB AVIF, its ICC profile beside an `nclx` box of
/// 2/2 and the caller's matrix, read back through PIXL. Lossless with the
/// identity matrix it is the 16-bit render rounded to the file's depth, and
/// read again and written again it is the same samples; lossy it is within
/// the codec's error of it, held to the same encode's in Display P3.
#[test]
fn a_pixlrgb_avif_at_10_and_12_bits_reads_back() {
    let reference = {
        let r = convert(photo(
            Encode::Pixels {
                sample: PixelSample::U16,
            },
            Depth::Sixteen,
        ))
        .unwrap();
        u16s(&match r.written {
            Written::Bytes(b) => b,
            Written::File { path, .. } => panic!("expected bytes, wrote {path}"),
        })
    };
    for bits in [10u8, 12] {
        let step = 65535.0 / f64::from((1u32 << bits) - 1);
        // Lossless, identity: the render at the file's depth.
        let file = written(photo(
            avif(bits, true, YCbCrMatrix::Identity),
            Depth::Sixteen,
        ));
        let info = probe(Source::Bytes(file.clone())).unwrap();
        assert!(info.has_icc && !info.has_cicp, "{bits}: {}", info.color);
        let heif = info.heif.as_ref().unwrap();
        assert_eq!(heif.bit_depth, bits);
        assert_eq!(heif.matrix, Some(YCbCrMatrix::Identity));
        let (back, icc) = read_back(file.clone(), InputFormat::Heif);
        assert_eq!(icc, Some(pixlrgb_icc()), "{bits}");
        let off = back
            .iter()
            .zip(&reference)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "{bits}-bit lossless identity: at most {off:.1} 16-bit codes from the 16-bit render (a step is {step:.1})"
        );
        assert!(off <= step / 2.0 + 1.0, "{bits}: {off}");
        // Its samples, written again, come back as they are.
        let again = written(request(
            Source::Bytes(file),
            InputFormat::Heif,
            avif(bits, true, YCbCrMatrix::Identity),
            Depth::Sixteen,
        ));
        assert_eq!(read_back(again, InputFormat::Heif).0, back, "{bits}");
        // Lossy, through Y/Cb/Cr with the caller's matrix: within the
        // codec's error, which is the same encode's error in Display P3.
        // q90 under `Iq` loses a mean ΔE2000 of about 2.3 (p99 7.5) in P3 on
        // this photograph at 1/8 size, whatever the matrix; PixlRGB, whose
        // codes spread the visible colours over less of the cube, about 1.35
        // times that (p99 1.55 times).
        for m in [YCbCrMatrix::Bt709, YCbCrMatrix::Bt2020Ncl] {
            let (lossy, icc) = read_back(
                written(photo(avif(bits, false, m), Depth::Sixteen)),
                InputFormat::Heif,
            );
            assert_eq!(icc, Some(pixlrgb_icc()));
            let (mean, p99) = delta_e(&lossy, &reference);
            let (p3_mean, p3_p99) = {
                let reference = u16s(&written(p3(Encode::Pixels {
                    sample: PixelSample::U16,
                })));
                let lossy = u16s(&written(request(
                    Source::Bytes(written(p3(avif(bits, false, m)))),
                    InputFormat::Heif,
                    Encode::Pixels {
                        sample: PixelSample::U16,
                    },
                    Depth::Sixteen,
                )));
                delta_e_p3(&lossy, &reference)
            };
            eprintln!(
                "{bits}-bit lossy q90 4:4:4 {m:?}: ΔE2000 against the 16-bit render mean {mean:.3}, p99 {p99:.3}; Display P3's own {p3_mean:.3}, {p3_p99:.3}"
            );
            assert!(
                mean < 1.5 * p3_mean && p99 < 1.75 * p3_p99,
                "{bits} {m:?}: {mean} {p99} against P3's {p3_mean} {p3_p99}"
            );
        }
    }
}
