//! The models PIXL exports to ONNX itself (`tests/models/export/`): FBCNN
//! (JPEG artifacts), NAFNet (deblur) and realesr-general-wdn-x4v3. Each is
//! measured against the clean picture it is meant to recover.
//!
//! The exports come from this repository's release `models-r1`, through
//! `tests/models/fetch.sh` (which needs the GitHub CLI: the repository is
//! private). A missing file fails the test; it never skips.

#![cfg(feature = "enhance")]

use pixl_engine::*;
use std::path::PathBuf;

#[path = "common/convert.rs"]
mod harness;
use harness::{ConvertReport, EnhanceStepReport, convert, decode_any, encode_pixels};

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000 4:2:0, Display P3

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn asset(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/models")
        .join(name);
    assert!(
        path.exists(),
        "missing {}: run tests/models/fetch.sh (the exports need the GitHub CLI)",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn runtime_library() -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models/onnxruntime/lib");
    for name in [
        "libonnxruntime.dylib",
        "libonnxruntime.so",
        "onnxruntime.dll",
    ] {
        let candidate = dir.join(name);
        if candidate.exists() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    panic!(
        "no ONNX Runtime under {}: run tests/models/fetch.sh",
        dir.display()
    );
}

fn model(path: String) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: path,
        runtime_library: runtime_library(),
        provider: ExecutionProvider::Cpu,
        session: SessionSpec {
            threads: 8,
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: false,
            cpu_arena: true,
            dimensions: Vec::new(),
        },
    })
}

fn restorer(path: String, multiple: u32, conditioning: Vec<Conditioning>) -> EnhanceStep {
    EnhanceStep::Model(EnhancerRef {
        model: model(path),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        tiling: ModelInput::Dynamic {
            tile: 256,
            overlap: 32,
            multiple,
        },
        strength: 1.0,
        conditioning,
    })
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn request(source: Vec<u8>, input: InputFormat) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 8,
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

fn decode(bytes: &[u8], input: InputFormat) -> Image {
    decode_any(input, bytes).unwrap()
}

/// Where the 512×384 test windows sit in the photograph: the most detailed
/// window (a 9-px blur costs it most, 21 dB), a median one (30 dB) and a
/// flat sky.
const DETAILED: (usize, usize) = (200, 1300);
const MEDIAN: (usize, usize) = (1500, 2600);
const SKY: (usize, usize) = (2400, 200);

/// A 512×384 window of the photograph at `(x0, y0)` as an 8-bit RGB image
/// with no colour description.
fn crop((x0, y0): (usize, usize)) -> Image {
    let src = decode(&std::fs::read(fixture(JPEG)).unwrap(), InputFormat::Jpeg);
    let (w, h) = (512usize, 384usize);
    let mut data = Vec::with_capacity(w * h * 3);
    for y in y0..y0 + h {
        let row = (y * src.width as usize + x0) * 3;
        data.extend_from_slice(&src.data[row..row + w * 3]);
    }
    Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    }
}

fn png_of(img: &Image) -> Vec<u8> {
    encode_pixels(img, &png_encode(), &Default::default()).unwrap()
}

fn psnr(a: &Image, b: &Image) -> f64 {
    let mse = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum::<f64>()
        / a.data.len() as f64;
    10.0 * (255.0f64 * 255.0 / mse).log10()
}

/// `source` (as `input`) through `steps`, to 8-bit PNG, decoded.
fn chain(source: Vec<u8>, input: InputFormat, steps: Vec<EnhanceStep>) -> (ConvertReport, Image) {
    let mut r = request(source, input);
    r.enhance = Some(steps);
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    };
    let report = convert(r).expect("the chain");
    let img = decode(report.output.as_deref().unwrap(), InputFormat::Png);
    (report, img)
}

/// `clean` as a 4:2:0 JPEG at `quality`.
fn jpeg_of(clean: &Image, quality: u8) -> Vec<u8> {
    let mut r = request(png_of(clean), InputFormat::Png);
    r.encode = Encode::Jpeg {
        quality,
        subsampling: Subsampling::Yuv420,
        optimize: false,
        gain_map: None,
    };
    convert(r).unwrap().output.unwrap()
}

#[test]
fn fbcnn_takes_the_blocks_out_of_a_heavily_compressed_jpeg() {
    for (name, at) in [("detailed", DETAILED), ("median", MEDIAN), ("sky", SKY)] {
        let clean = crop(at);
        let jpeg = jpeg_of(&clean, 20);
        let plain = decode(&jpeg, InputFormat::Jpeg);
        let (report, blind) = chain(
            jpeg.clone(),
            InputFormat::Jpeg,
            vec![restorer(asset("fbcnn_color_blind_fp16s.onnx"), 8, vec![])],
        );
        // The exact reconstruction, alone and leading the model.
        let reconstruct = EnhanceStep::JpegReconstruct(JpegReconstruct {
            iterations: 40,
            second_order: 0.5,
            fidelity: 500.0,
            chroma: Some(ChromaUpsample::Triangle),
        });
        let (_, rebuilt) = chain(jpeg.clone(), InputFormat::Jpeg, vec![reconstruct.clone()]);
        let (_, both) = chain(
            jpeg,
            InputFormat::Jpeg,
            vec![
                reconstruct,
                restorer(asset("fbcnn_color_blind_fp16s.onnx"), 8, vec![]),
            ],
        );
        let (p_plain, p_blind, p_rebuilt, p_both) = (
            psnr(&plain, &clean),
            psnr(&blind, &clean),
            psnr(&rebuilt, &clean),
            psnr(&both, &clean),
        );
        let ms = match &report.enhance[0] {
            EnhanceStepReport::Model(m) => m.model_ms,
            _ => 0,
        };
        eprintln!(
            "{name} q20 JPEG: plain {p_plain:.2} dB; FBCNN blind {p_blind:+.2}; JpegReconstruct {p_rebuilt:+.2}; reconstruct → FBCNN {p_both:+.2}; {ms} ms",
            p_blind = p_blind - p_plain,
            p_rebuilt = p_rebuilt - p_plain,
            p_both = p_both - p_plain,
        );
        assert!(p_blind >= p_plain + 1.0, "{name}: {p_blind} vs {p_plain}");
    }
}

/// A horizontal 9-pixel box blur, as a camera moving sideways leaves.
fn motion_blur(img: &Image) -> Image {
    let (w, h) = (img.width as usize, img.height as usize);
    let mut out = img.data.clone();
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                let mut s = 0u32;
                for dx in -4i64..=4 {
                    let sx = (x as i64 + dx).clamp(0, w as i64 - 1) as usize;
                    s += img.data[(y * w + sx) * 3 + c] as u32;
                }
                out[(y * w + x) * 3 + c] = ((s as f64) / 9.0).round() as u8;
            }
        }
    }
    Image {
        data: out,
        meta: Default::default(),
        ..*img
    }
}

#[test]
fn nafnet_takes_back_a_sideways_motion_blur() {
    for (name, at) in [("detailed", DETAILED), ("median", MEDIAN)] {
        let sharp = crop(at);
        let blurred = motion_blur(&sharp);
        let (report, restored) = chain(
            png_of(&blurred),
            InputFormat::Png,
            vec![restorer(asset("nafnet_gopro_w32.onnx"), 16, vec![])],
        );
        let (p_blur, p_restored) = (psnr(&blurred, &sharp), psnr(&restored, &sharp));
        let ms = match &report.enhance[0] {
            EnhanceStepReport::Model(m) => m.model_ms,
            _ => 0,
        };
        eprintln!(
            "{name} 9-px motion blur: blurred {p_blur:.2} dB, NAFNet {p_restored:.2} dB; {ms} ms"
        );
        assert!(
            p_restored >= p_blur + 1.0,
            "{name}: {p_restored} vs {p_blur}"
        );
    }
}

#[test]
fn the_weak_denoise_general_x4_upscales_before_the_grade() {
    let clean = crop(MEDIAN);
    let mut small = request(png_of(&clean), InputFormat::Png);
    small.resize = Resize::Exact {
        width: 128,
        height: 96,
    };
    let small = convert(small).unwrap().output.unwrap();
    let (report, up) = chain(
        small,
        InputFormat::Png,
        vec![EnhanceStep::Upscale(UpscalerRef {
            model: model(asset("realesr_general_wdn_x4v3.onnx")),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            output: TensorSpec::nchw_rgb_unit("output"),
            scale: 4,
            tiling: ModelInput::Dynamic {
                tile: 512,
                overlap: 0,
                multiple: 1,
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        })],
    );
    assert_eq!((report.width, report.height), (512, 384));
    let p = psnr(&up, &clean);
    eprintln!("wdn-x4v3 ×4 from 128×96: {p:.2} dB against the original");
    assert!(p > 20.0, "{p}");
}
