//! The model path, end to end: `Resampler::Ai` through `pixl_engine::ai`.
//!
//! Two kinds of model. The synthetic ones in `tests/models/synthetic/` are
//! committed and their answers are known exactly (nearest-neighbour ×2 and
//! ×4 in every tensor convention), so a wrong layout, channel order, element
//! type, range, output, window or blend shows as a byte that differs from
//! the engine's own nearest resize. The real ones — SPAN ×4 and
//! realesr-general-x4v3 — are measured against a ground truth, because the
//! honest test of an upscaler is that it beats a kernel, not that it runs.
//! A ×2 is SPAN ×4 then Lanczos3 down (Real-ESRGAN x2plus was retired
//! 2026-10-07; its last figure, SSIM 0.952 against Lanczos3's 0.943 on the
//! test below, is in the roster).
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh` (the runtime
//! and the real models). A missing asset fails the test; it never skips.

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::*;
use std::path::PathBuf;

#[path = "common/convert.rs"]
mod harness;
use harness::{
    ConvertReport, EnhanceStepReport, ModelStepReport, UpscaleReport, convert, decode_any,
    decode_png, encode_pixels,
};

const PNG_SMALL: &str = "test222.png"; // 2698x1176 RGBA 8-bit
/// 3000x2000 RGB 16-bit, a photograph with no colour on its gamut's edge.
const PNG_PHOTO: &str = "png_test.png";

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
        "missing {}: run tests/models/fetch.sh to download the models and ONNX Runtime",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn synthetic(name: &str) -> String {
    asset(&format!("synthetic/{name}.onnx"))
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
        "no ONNX Runtime library under {}: run tests/models/fetch.sh",
        dir.display()
    );
}

fn model(path: String, provider: ExecutionProvider) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: path,
        runtime_library: runtime_library(),
        provider,
        session: SessionSpec {
            threads: 4,
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: false,
            cpu_arena: true,
            dimensions: Vec::new(),
        },
    })
}

fn dynamic(tile: u32, overlap: u32, multiple: u32) -> ModelInput {
    ModelInput::Dynamic {
        tile,
        overlap,
        multiple,
    }
}

/// An upscaler over `path` with the Real-ESRGAN tensor convention.
fn upscaler(path: String, scale: u8, tiling: ModelInput, space: ModelSpace) -> UpscalerRef {
    UpscalerRef {
        model: model(path, ExecutionProvider::Cpu),
        model_space: space,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        scale,
        tiling,
        then: None,
        alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
    }
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn request(source: Source, input: InputFormat) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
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

fn decode(bytes: &[u8]) -> Image {
    decode_png(bytes).expect("decode the PNG")
}

fn png_at(w: u32, h: u32) -> Vec<u8> {
    fixture_at(PNG_SMALL, w, h)
}

/// The fixture at `w × h`, 8-bit RGB, as PNG bytes.
fn fixture_at(name: &str, w: u32, h: u32) -> Vec<u8> {
    let mut r = request(Source::Path(fixture(name)), InputFormat::Png);
    r.resize = Resize::Exact {
        width: w,
        height: h,
    };
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: Some(3),
    };
    convert(r).unwrap().output.unwrap()
}

/// The photograph at `w` × `h`, its samples tagged sRGB, so that none lies
/// outside the model's space.
fn srgb_at(w: u32, h: u32) -> Vec<u8> {
    let mut retag = request(Source::Bytes(fixture_at(PNG_PHOTO, w, h)), InputFormat::Png);
    retag.colour = ColourPolicy::Assign {
        to: ColourSpaceRef::Srgb,
    };
    convert(retag).unwrap().output.unwrap()
}

/// `got` is `want` within one code: a model's sRGB is a round trip through the
/// colour engine's float pipeline, which may land a code off.
fn assert_within_a_code(got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let worst = got.iter().zip(want).map(|(a, b)| a.abs_diff(*b)).max();
    assert!(worst <= Some(1), "{what}: {worst:?} codes off");
}

/// `png` enlarged ×`factor` by the engine's own kernel.
fn kernel_up(png: &[u8], factor: f32, kernel: Resampler) -> Image {
    let mut r = request(Source::Bytes(png.to_vec()), InputFormat::Png);
    r.resize = Resize::Scale { factor };
    r.resampler = kernel;
    decode(&convert(r).unwrap().output.unwrap())
}

/// `png` through `up`, as the report and the decoded output.
fn model_up(png: &[u8], factor: f32, up: UpscalerRef) -> (UpscaleReport, Image) {
    let mut r = request(Source::Bytes(png.to_vec()), InputFormat::Png);
    r.resize = Resize::Scale { factor };
    r.resampler = Resampler::Ai;
    r.upscaler = Some(up);
    let report = convert(r).expect("the model path");
    let img = decode(report.output.as_deref().unwrap());
    (report.upscale.expect("the report says the model ran"), img)
}

/// BT.709 luma of an 8-bit RGB/RGBA buffer.
fn luma(img: &Image) -> Vec<f64> {
    img.data
        .chunks_exact(img.channels as usize)
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect()
}

/// Mean SSIM over 8×8 windows of luma — the standard constants, no Gaussian
/// weighting. Enough to rank two reconstructions of the same image.
fn ssim(a: &Image, b: &Image) -> f64 {
    assert_eq!((a.width, a.height), (b.width, b.height));
    let (la, lb) = (luma(a), luma(b));
    let (w, h) = (a.width as usize, a.height as usize);
    let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
    let mut total = 0.0;
    let mut windows = 0usize;
    for y0 in (0..h - 7).step_by(8) {
        for x0 in (0..w - 7).step_by(8) {
            let (mut ma, mut mb) = (0.0, 0.0);
            for y in y0..y0 + 8 {
                for x in x0..x0 + 8 {
                    ma += la[y * w + x];
                    mb += lb[y * w + x];
                }
            }
            ma /= 64.0;
            mb /= 64.0;
            let (mut va, mut vb, mut cov) = (0.0, 0.0, 0.0);
            for y in y0..y0 + 8 {
                for x in x0..x0 + 8 {
                    let (da, db) = (la[y * w + x] - ma, lb[y * w + x] - mb);
                    va += da * da;
                    vb += db * db;
                    cov += da * db;
                }
            }
            va /= 63.0;
            vb /= 63.0;
            cov /= 63.0;
            total += ((2.0 * ma * mb + c1) * (2.0 * cov + c2))
                / ((ma * ma + mb * mb + c1) * (va + vb + c2));
            windows += 1;
        }
    }
    total / windows as f64
}

/// PSNR of two 8-bit images of the same shape, every channel.
fn psnr(a: &Image, b: &Image) -> f64 {
    assert_eq!(
        (a.width, a.height, a.channels),
        (b.width, b.height, b.channels)
    );
    let mse = a
        .data
        .iter()
        .zip(&b.data)
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum::<f64>()
        / a.data.len() as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0f64 * 255.0 / mse).log10()
    }
}

// ── Synthetic models: every convention, exactly ──────────────────────────────

#[test]
fn every_tensor_convention_reproduces_the_exact_nearest_upscale() {
    let png = srgb_at(97, 61);
    let reference = kernel_up(&png, 2.0, Resampler::Nearest);
    let byte_range = TensorSpec {
        std: Rgb {
            r: 1.0 / 255.0,
            g: 1.0 / 255.0,
            b: 1.0 / 255.0,
        },
        ..TensorSpec::nchw_rgb_unit("input")
    };
    let nhwc_f16 = |name: &str| TensorSpec {
        layout: TensorLayout::Nhwc,
        element: TensorElement::F16,
        ..TensorSpec::nchw_rgb_unit(name)
    };
    // Tiles of 32 with context 4: 4 × 2 windows, so every seam is crossed.
    let tiled = dynamic(32, 4, 1);
    let cases: Vec<(&str, UpscalerRef)> = vec![
        (
            "NCHW f32",
            upscaler(synthetic("nearest2_nchw_f32"), 2, tiled, ModelSpace::Srgb),
        ),
        (
            "NHWC f16",
            UpscalerRef {
                input: nhwc_f16("image"),
                output: nhwc_f16("upscaled"),
                ..upscaler(synthetic("nearest2_nhwc_f16"), 2, tiled, ModelSpace::Srgb)
            },
        ),
        (
            "0–255 in",
            UpscalerRef {
                input: byte_range,
                ..upscaler(synthetic("nearest2_byte_in"), 2, tiled, ModelSpace::Srgb)
            },
        ),
        (
            "second output",
            UpscalerRef {
                output: TensorSpec::nchw_rgb_unit("image"),
                ..upscaler(
                    synthetic("nearest2_two_outputs"),
                    2,
                    tiled,
                    ModelSpace::Srgb,
                )
            },
        ),
        (
            "fixed 64×64",
            upscaler(
                synthetic("nearest2_fixed64"),
                2,
                ModelInput::Fixed {
                    width: 64,
                    height: 64,
                    overlap: 8,
                },
                ModelSpace::Srgb,
            ),
        ),
    ];
    for (name, up) in cases {
        let (report, img) = model_up(&png, 2.0, up);
        assert_eq!(report.input_clipped, 0, "an sRGB source is inside sRGB");
        assert_within_a_code(&img.data, &reference.data, name);
        assert!(report.tiles > 1, "{name}: {} tiles", report.tiles);
        assert_eq!(report.output_clamped, 0, "{name}");
        assert!(
            report.runtime_version.starts_with("1."),
            "{}",
            report.runtime_version
        );
    }

    // ×4, tiled, against the engine's ×4 nearest.
    let (report, img) = model_up(
        &png,
        4.0,
        upscaler(
            synthetic("nearest4_nchw_f32"),
            4,
            dynamic(32, 8, 1),
            ModelSpace::Srgb,
        ),
    );
    assert_eq!(report.scale, 4);
    let reference = kernel_up(&png, 4.0, Resampler::Nearest);
    assert_within_a_code(&img.data, &reference.data, "×4");
}

#[test]
fn the_declared_channel_order_is_the_one_used() {
    // The model answers every channel with its tensor's first: red when the
    // tensor is RGB, blue when it is BGR.
    let png = srgb_at(40, 30);
    let src = kernel_up(&png, 2.0, Resampler::Nearest);
    for (order, channel) in [(ChannelOrder::Rgb, 0usize), (ChannelOrder::Bgr, 2)] {
        let tensor = |name: &str| TensorSpec {
            order,
            ..TensorSpec::nchw_rgb_unit(name)
        };
        let (_, img) = model_up(
            &png,
            2.0,
            UpscalerRef {
                input: tensor("input"),
                output: TensorSpec::nchw_rgb_unit("output"),
                ..upscaler(
                    synthetic("first_channel2_nchw_f32"),
                    2,
                    dynamic(64, 0, 1),
                    ModelSpace::Srgb,
                )
            },
        );
        for (out, want) in img
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .zip(src.data.as_chunks::<3>().0)
        {
            assert_within_a_code(out, &[want[channel]; 3], &format!("{order:?}"));
        }
    }
}

#[test]
fn alpha_through_the_model_is_carried_exactly() {
    // An RGBA image with a ramp of alpha, through the nearest ×2 model with
    // alpha sent through the model too.
    let (w, h) = (23usize, 17usize);
    let mut data = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[(x * 11) as u8, (y * 15) as u8, 128, ((x + y) * 6) as u8]);
        }
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 4,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let png = encode_pixels(&img, &png_encode(), &Default::default()).unwrap();
    let reference = kernel_up(&png, 2.0, Resampler::Nearest);
    let (_, out) = model_up(
        &png,
        2.0,
        UpscalerRef {
            alpha: AlphaUpscale::Model,
            ..upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(32, 4, 1),
                ModelSpace::Srgb,
            )
        },
    );
    assert_within_a_code(&out.data, &reference.data, "colour and alpha");
}

#[test]
fn a_model_step_leaves_alpha_for_the_steps_after_it() {
    // A ×1 Model step leaves alpha as it was (enhance-ai.md): an RGBA
    // source through [identity Model, ×2 Upscale(alpha: Resample)] keeps
    // its channel, upscaled. The Model step used to take alpha and never
    // put it back, so the upscale's alpha setting was silently ignored
    // and the output had no alpha at all.
    let (w, h) = (23usize, 17usize);
    let alpha_at = |x: usize, y: usize| ((x + y) * 6) as u8;
    let mut data = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[(x * 11) as u8, (y * 15) as u8, 128, alpha_at(x, y)]);
        }
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 4,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let png = encode_pixels(&img, &png_encode(), &Default::default()).unwrap();
    let (_, out) = chain(
        &png,
        vec![
            restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(32, 4, 1),
                ModelSpace::Srgb,
                1.0,
                vec![],
            ),
            EnhanceStep::Upscale(UpscalerRef {
                alpha: AlphaUpscale::Resample(Resampler::Nearest),
                ..upscaler(
                    synthetic("nearest2_nchw_f32"),
                    2,
                    dynamic(32, 4, 1),
                    ModelSpace::Srgb,
                )
            }),
        ],
    );
    assert_eq!((out.width, out.height, out.channels), (46, 34, 4));
    for y in [0usize, 5, 16] {
        for x in [0usize, 7, 22] {
            let at = ((2 * y) * 46 + 2 * x) * 4 + 3;
            assert_eq!(out.data[at], alpha_at(x, y), "alpha at ({x}, {y})");
        }
    }
}

#[test]
fn an_upscale_step_premultiplies_so_a_transparent_colour_never_shows() {
    // Magenta under alpha 0, a ramp under alpha 128 and 255: item 7.
    let (w, h) = (24usize, 16usize);
    let at = |x: usize, y: usize| -> [u8; 4] {
        if x < 8 {
            [255, 0, 255, 0]
        } else {
            let a = if x < 16 { 128 } else { 255 };
            [(x * 10) as u8, (y * 15) as u8, 60, a]
        }
    };
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 4,
        depth: Depth::Eight,
        data: (0..w * h).flat_map(|i| at(i % w, i / w)).collect(),
        meta: Default::default(),
    };
    let png = encode_pixels(&img, &png_encode(), &Default::default()).unwrap();
    let (_, out) = chain(
        &png,
        vec![EnhanceStep::Upscale(UpscalerRef {
            alpha: AlphaUpscale::Resample(Resampler::Nearest),
            ..upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(32, 4, 1),
                ModelSpace::Srgb,
            )
        })],
    );
    assert_eq!((out.width, out.height, out.channels), (48, 32, 4));
    let want: Vec<u8> = (0..48 * 32)
        .flat_map(|i| {
            let p = at(i % 48 / 2, i / 48 / 2);
            if p[3] == 0 { [0; 4] } else { p }
        })
        .collect();
    assert_within_a_code(&out.data, &want, "nearest, colour 0 where alpha is");
}

#[test]
fn a_grey_frame_goes_through_a_model_step_as_grey() {
    let (w, h) = (23usize, 17usize);
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 1,
        depth: Depth::Eight,
        data: (0..w * h).map(|i| (i % 251) as u8).collect(),
        meta: Default::default(),
    };
    let png = encode_pixels(&img, &png_encode(), &Default::default()).unwrap();
    // 1 − v, and half way there: ½ everywhere.
    let inverted: Vec<u8> = img.data.iter().map(|v| 255 - v).collect();
    for (strength, want) in [(1.0, inverted), (0.5, vec![128; w * h])] {
        let (report, out) = chain(
            &png,
            vec![restorer(
                synthetic("invert1_nchw_f32"),
                dynamic(32, 0, 1),
                ModelSpace::Srgb,
                strength,
                vec![],
            )],
        );
        assert_eq!(out.channels, 1);
        assert!(step_report(&report, 0).grey_as_rgb);
        assert_within_a_code(&out.data, &want, "grey through 1 - v");
    }
}

#[test]
fn srgb_clips_what_it_cannot_say_and_counts_it() {
    // Saturated Display P3 primaries: outside sRGB, so the sRGB space has to
    // clip them and says so.
    let (w, h) = (24usize, 8usize);
    let mut data = Vec::with_capacity(w * h * 3);
    for _ in 0..h {
        for x in 0..w {
            data.extend_from_slice(match x / 8 {
                0 => &[255, 0, 0],
                1 => &[0, 255, 0],
                _ => &[0, 0, 255],
            });
        }
    }
    let raw = Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let untagged = encode_pixels(&raw, &png_encode(), &Default::default()).unwrap();
    let mut r = request(Source::Bytes(untagged), InputFormat::Png);
    r.colour = ColourPolicy::Assign {
        to: ColourSpaceRef::DisplayP3,
    };
    let p3 = convert(r).unwrap().output.unwrap();
    let reference = kernel_up(&p3, 2.0, Resampler::Nearest);

    let (clipped, srgb) = model_up(
        &p3,
        2.0,
        upscaler(
            synthetic("nearest2_nchw_f32"),
            2,
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
        ),
    );
    assert!(clipped.input_clipped > 0, "P3 primaries lie outside sRGB");
    assert_ne!(srgb.data, reference.data, "a clip moves them");
    assert!(clipped.model_space.starts_with("sRGB"));
    assert_eq!(srgb.meta.icc, reference.meta.icc, "still Display P3");
}

#[test]
fn a_mis_described_model_is_refused_by_the_field_to_fix() {
    let png = png_at(40, 30);
    let field_of = |up: UpscalerRef| {
        let mut r = request(Source::Bytes(png.clone()), InputFormat::Png);
        r.resize = Resize::Scale { factor: 2.0 };
        r.resampler = Resampler::Ai;
        r.upscaler = Some(up);
        match convert(r) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    };
    let base = || {
        upscaler(
            synthetic("nearest2_nchw_f32"),
            2,
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
        )
    };
    assert_eq!(
        field_of(UpscalerRef {
            input: TensorSpec::nchw_rgb_unit("pixels"),
            ..base()
        }),
        "upscaler.input.name"
    );
    assert_eq!(
        field_of(UpscalerRef {
            input: TensorSpec {
                element: TensorElement::F16,
                ..TensorSpec::nchw_rgb_unit("input")
            },
            ..base()
        }),
        "upscaler.input.element"
    );
    assert_eq!(
        field_of(UpscalerRef {
            input: TensorSpec {
                layout: TensorLayout::Nhwc,
                ..TensorSpec::nchw_rgb_unit("input")
            },
            ..base()
        }),
        "upscaler.input.layout"
    );
    assert_eq!(
        field_of(UpscalerRef {
            output: TensorSpec::nchw_rgb_unit("upscaled"),
            ..base()
        }),
        "upscaler.output.name"
    );
    assert_eq!(
        field_of(UpscalerRef {
            output: TensorSpec {
                element: TensorElement::F16,
                ..TensorSpec::nchw_rgb_unit("output")
            },
            ..base()
        }),
        "upscaler.output.element"
    );
    // A fixed-shape model described as dynamic, or as the wrong fixed size.
    assert_eq!(
        field_of(upscaler(
            synthetic("nearest2_fixed64"),
            2,
            dynamic(64, 0, 1),
            ModelSpace::Srgb
        )),
        "upscaler.tiling"
    );
    assert_eq!(
        field_of(upscaler(
            synthetic("nearest2_fixed64"),
            2,
            ModelInput::Fixed {
                width: 32,
                height: 32,
                overlap: 0
            },
            ModelSpace::Srgb
        )),
        "upscaler.tiling"
    );
    // A ×2 model declared ×4 is caught on its first tile.
    let mut r = request(Source::Bytes(png.clone()), InputFormat::Png);
    r.resize = Resize::Scale { factor: 4.0 };
    r.resampler = Resampler::Ai;
    r.upscaler = Some(UpscalerRef { scale: 4, ..base() });
    assert!(
        matches!(convert(r), Err(PixlError::InvalidRequest { ref field, .. }) if field == "upscaler.scale")
    );
}

// ── Real models, against the truth ───────────────────────────────────────────

#[test]
fn a_x2_by_span_x4_then_lanczos3_down_beats_lanczos3_at_recovering_a_downscaled_image() {
    // Ground truth at 960×420, a half-size copy, and two ways back up: a ×2
    // as a host now makes one (2026-10-07, retiring x2plus):
    // SPAN ×4, then Lanczos3 down to the target in the same convert.
    let truth = decode(&png_at(960, 420));
    let small = png_at(480, 210);
    let lanczos = kernel_up(&small, 2.0, Resampler::Lanczos3);
    let (up, ai) = model_up(
        &small,
        2.0,
        UpscalerRef {
            then: Some(Resampler::Lanczos3),
            ..upscaler(
                asset("span_x4_ch48.onnx"),
                4,
                dynamic(256, 16, 1),
                // The fixture is Display P3, which sRGB would clip.
                ModelSpace::Srgb,
            )
        },
    );
    assert_eq!(
        (up.scale, up.tiles, up.post_resample),
        (4, 2, Some(Resampler::Lanczos3)),
        "480 px is two 256 px tiles, then down to ×2"
    );
    assert!(up.model_ms > 0);
    let (s_ai, s_l) = (ssim(&ai, &truth), ssim(&lanczos, &truth));
    let (p_ai, p_l) = (psnr(&ai, &truth), psnr(&lanczos, &truth));
    eprintln!(
        "SPAN ×4 then ↓2: SSIM {s_ai:.4} vs Lanczos3 {s_l:.4}; PSNR {p_ai:.2} vs {p_l:.2} dB"
    );
    assert!(
        s_ai > s_l,
        "the model must beat Lanczos3: SSIM {s_ai:.4} vs {s_l:.4}"
    );
}

/// The same ×2 as an Enhance chain makes it (Playroom's form: its chain
/// takes no `Resampler::Ai` with `then`): an `EnhanceStep::Upscale` ×4, then
/// `resize` ½ in the same convert, which `resize` reads off the enhanced
/// frame. One rounding, to the output's 8 bits, with the resize in the
/// source's encoding (the encoded egress resizes in f32 before it
/// quantises, Pass 95b) and in linear light (the float pass). The same at
/// any request thread count (item 20).
#[test]
fn a_x2_by_an_enhance_step_x4_then_resize_half_beats_lanczos3() {
    let truth = decode(&png_at(960, 420));
    let small = png_at(480, 210);
    let lanczos = kernel_up(&small, 2.0, Resampler::Lanczos3);
    let x2 = |linear: bool, threads: u32| {
        let mut r = request(Source::Bytes(small.clone()), InputFormat::Png);
        // The model's session keeps its 4 threads: ONNX Runtime's own
        // arithmetic may depend on them; PIXL's may not.
        r.enhance = Some(vec![EnhanceStep::Upscale(upscaler(
            asset("span_x4_ch48.onnx"),
            4,
            dynamic(256, 16, 1),
            ModelSpace::Srgb,
        ))]);
        r.resize = Resize::Exact {
            width: 960,
            height: 420,
        };
        r.resampler = Resampler::Lanczos3;
        let _ = linear;
        r.threads = threads;
        convert(r).expect("the chain form")
    };
    for linear in [false, true] {
        let report = x2(linear, 4);
        assert_eq!(
            (report.width, report.height),
            (960, 420),
            "×4 by the chain, then ½ of the enhanced frame"
        );
        assert_eq!(
            report.loss.quantisations, 1,
            "one rounding (linear_resample: {linear})"
        );
        let ai = decode(report.output.as_deref().unwrap());
        let (s_ai, s_l) = (ssim(&ai, &truth), ssim(&lanczos, &truth));
        let (p_ai, p_l) = (psnr(&ai, &truth), psnr(&lanczos, &truth));
        eprintln!(
            "Enhance SPAN ×4, resize ½ (linear_resample: {linear}): SSIM {s_ai:.4} vs Lanczos3 {s_l:.4}; PSNR {p_ai:.2} vs {p_l:.2} dB"
        );
        assert!(
            s_ai > s_l,
            "the chain must beat Lanczos3: SSIM {s_ai:.4} vs {s_l:.4}"
        );
    }
    let one = x2(false, 1).output;
    for threads in [2, 8] {
        assert!(
            x2(false, threads).output == one,
            "the encoded egress's resize at {threads} request threads differs from 1"
        );
    }
}

#[test]
fn the_general_x4_model_beats_lanczos3() {
    let truth = decode(&png_at(960, 420));
    let small = png_at(240, 105);
    let lanczos = kernel_up(&small, 4.0, Resampler::Lanczos3);
    let whole = dynamic(512, 0, 1);
    let (up, ai) = model_up(
        &small,
        4.0,
        upscaler(
            asset("realesr_general_x4v3.onnx"),
            4,
            whole,
            ModelSpace::Srgb,
        ),
    );
    assert_eq!((up.scale, up.tiles), (4, 1));
    let (clipping, _) = model_up(
        &small,
        4.0,
        upscaler(
            asset("realesr_general_x4v3.onnx"),
            4,
            whole,
            ModelSpace::Srgb,
        ),
    );
    eprintln!(
        "the P3 fixture in sRGB: {} of {} samples clipped on the way in",
        clipping.input_clipped,
        240 * 105 * 3
    );
    let (s_ai, s_l) = (ssim(&ai, &truth), ssim(&lanczos, &truth));
    let (p_ai, p_l) = (psnr(&ai, &truth), psnr(&lanczos, &truth));
    eprintln!(
        "general-x4v3: SSIM {s_ai:.4} vs Lanczos3 {s_l:.4}; PSNR {p_ai:.2} vs {p_l:.2} dB; {} samples clamped",
        up.output_clamped
    );
    assert!(s_ai > s_l, "SSIM {s_ai:.4} vs {s_l:.4}");
}

#[test]
fn tiles_and_fixed_windows_leave_no_visible_seam_on_a_real_model() {
    let small = png_at(240, 105);
    let run = |tiling: ModelInput| {
        model_up(
            &small,
            4.0,
            upscaler(
                asset("realesr_general_x4v3.onnx"),
                4,
                tiling,
                ModelSpace::Srgb,
            ),
        )
    };
    let (_, whole) = run(dynamic(512, 0, 1));
    for (name, tiling, floor) in [
        ("64-px tiles, context 16", dynamic(64, 16, 1), 55.0),
        ("64-px tiles, context 24", dynamic(64, 24, 1), 60.0),
        (
            "fixed 128×128, context 32",
            ModelInput::Fixed {
                width: 128,
                height: 128,
                overlap: 32,
            },
            45.0,
        ),
    ] {
        let (report, tiled) = run(tiling);
        let agreement = psnr(&tiled, &whole);
        eprintln!(
            "{name}: {} windows, {agreement:.2} dB against one pass",
            report.tiles
        );
        assert!(report.tiles > 1);
        assert!(agreement >= floor, "{name}: {agreement} dB");
    }
}

#[test]
fn a_target_that_is_not_the_models_factor_needs_the_named_kernel() {
    let small = png_at(240, 105);
    let mut r = request(Source::Bytes(small.clone()), InputFormat::Png);
    r.resize = Resize::Exact {
        width: 408,
        height: 178,
    };
    r.resampler = Resampler::Ai;
    r.upscaler = Some(upscaler(
        asset("span_x4_ch48.onnx"),
        4,
        dynamic(256, 16, 1),
        ModelSpace::Srgb,
    ));
    let err = convert(r.clone()).unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "upscaler.then"),
        "got {err:?}"
    );
    r.upscaler.as_mut().unwrap().then = Some(Resampler::CatmullRom);
    let report = convert(r).unwrap();
    assert_eq!((report.width, report.height), (408, 178));
    assert_eq!(
        report.upscale.unwrap().post_resample,
        Some(Resampler::CatmullRom)
    );
}

#[test]
fn a_provider_this_machine_lacks_is_an_error_not_a_quiet_cpu_run() {
    // Neither CUDA nor DirectML exists in a macOS/Linux CPU build of the
    // runtime. Asked for twice: ort 2.0.0-rc.13 crashed the process on the
    // second DirectML registration after a first had failed, and the
    // engine now answers the second itself.
    let provider = if cfg!(target_os = "windows") {
        ExecutionProvider::Cuda { device: 0 }
    } else {
        ExecutionProvider::DirectMl { device: 0 }
    };
    for _ in 0..2 {
        let mut r = request(Source::Bytes(png_at(64, 32)), InputFormat::Png);
        r.resize = Resize::Scale { factor: 2.0 };
        r.resampler = Resampler::Ai;
        r.upscaler = Some(UpscalerRef {
            model: model(synthetic("nearest2_nchw_f32"), provider.clone()),
            ..upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
            )
        });
        match convert(r).unwrap_err() {
            PixlError::Model { stage, .. } => assert!(stage.starts_with("register "), "{stage}"),
            other => panic!("got {other:?}"),
        }
    }
}

#[test]
fn a_missing_model_file_is_reported_as_such() {
    let mut r = request(Source::Bytes(png_at(64, 32)), InputFormat::Png);
    r.resize = Resize::Scale { factor: 2.0 };
    r.resampler = Resampler::Ai;
    r.upscaler = Some(upscaler(
        "/nonexistent/model.onnx".into(),
        2,
        dynamic(64, 0, 1),
        ModelSpace::Srgb,
    ));
    let err = convert(r).unwrap_err();
    assert!(
        matches!(err, PixlError::Model { ref stage, .. } if stage == "load-model"),
        "got {err:?}"
    );
}

/// CoreML registers with every option stated, and with the CPU as its only
/// unit computes the synthetic model exactly. Runs on the Apple-silicon CI
/// runner, whose ONNX Runtime build carries CoreML.
#[cfg(target_os = "macos")]
#[test]
fn coreml_runs_with_its_options_stated() {
    let png = srgb_at(97, 61);
    let reference = kernel_up(&png, 2.0, Resampler::Nearest);
    let provider = ExecutionProvider::CoreMl {
        units: CoreMlUnits::CpuOnly,
        format: CoreMlFormat::MlProgram,
        static_shapes: false,
        low_precision_gpu: false,
        cache: None,
    };
    let (report, img) = model_up(
        &png,
        2.0,
        UpscalerRef {
            model: model(synthetic("nearest2_nchw_f32"), provider.clone()),
            ..upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(32, 4, 1),
                ModelSpace::Srgb,
            )
        },
    );
    assert_eq!(report.provider, provider);
    assert_within_a_code(&img.data, &reference.data, "CoreML");
}

// ── The enhance chain: models before the grade ───────────────────────────────

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000 4:2:0, Display P3

/// A ×1 model step.
fn restorer(
    path: String,
    tiling: ModelInput,
    space: ModelSpace,
    strength: f32,
    conditioning: Vec<Conditioning>,
) -> EnhanceStep {
    EnhanceStep::Model(EnhancerRef {
        model: model(path, ExecutionProvider::Cpu),
        model_space: space,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        tiling,
        strength,
        conditioning,
    })
}

/// `png` through `steps`, written as a PNG at the source's depth.
fn chain(png: &[u8], steps: Vec<EnhanceStep>) -> (ConvertReport, Image) {
    chain_with(png, steps, |_| {})
}

fn chain_with(
    png: &[u8],
    steps: Vec<EnhanceStep>,
    tweak: impl FnOnce(&mut ConvertRequest),
) -> (ConvertReport, Image) {
    let mut r = request(Source::Bytes(png.to_vec()), InputFormat::Png);
    r.enhance = Some(steps);
    tweak(&mut r);
    let report = convert(r).expect("the chain");
    let img = decode(report.output.as_deref().unwrap());
    (report, img)
}

fn step_report(r: &ConvertReport, i: usize) -> &ModelStepReport {
    match &r.enhance[i] {
        EnhanceStepReport::Model(m) | EnhanceStepReport::Upscale(m) => m,
        other => panic!("step {i} is {other:?}"),
    }
}

fn refusal(png: &[u8], steps: Vec<EnhanceStep>, tweak: impl FnOnce(&mut ConvertRequest)) -> String {
    let mut r = request(Source::Bytes(png.to_vec()), InputFormat::Png);
    r.enhance = Some(steps);
    tweak(&mut r);
    match convert(r) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => format!("unsupported: {operation}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn an_identity_step_returns_the_frame_and_strength_is_an_exact_blend() {
    let png = srgb_at(97, 61);
    let src = decode(&png);
    let (report, same) = chain(
        &png,
        vec![restorer(
            synthetic("identity1_nchw_f32"),
            dynamic(32, 4, 1),
            ModelSpace::Srgb,
            1.0,
            vec![],
        )],
    );
    assert_within_a_code(&same.data, &src.data, "an identity model: the file");
    assert_eq!(same.meta.icc, src.meta.icc);
    let m = step_report(&report, 0);
    assert_eq!(
        (m.scale, m.strength, m.input_clipped, m.output_clamped),
        (1, 1.0, 0, 0)
    );
    assert!(m.tiles > 1);
    assert!(report.loss.synthesised);
    assert_eq!(report.loss.quantisations, 1);

    // 1 − x at strength ½ is ½ everywhere, exactly.
    let (_, half) = chain(
        &png,
        vec![restorer(
            synthetic("invert1_nchw_f32"),
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
            0.5,
            vec![],
        )],
    );
    assert_within_a_code(
        &half.data,
        &vec![128; src.data.len()],
        "x + ½(1 − x − x) = ½",
    );
    // At ¼: ¼ + x/2, within a rounding.
    let (_, quarter) = chain(
        &png,
        vec![restorer(
            synthetic("invert1_nchw_f32"),
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
            0.25,
            vec![],
        )],
    );
    for (&q, &v) in quarter.data.iter().zip(&src.data) {
        let want = (0.25 + 0.5 * v as f64 / 255.0) * 255.0;
        assert!((q as f64 - want).abs() <= 1.0, "{q} vs {want}");
    }
}

#[test]
fn conditioning_reaches_the_model_as_stated_or_as_measured() {
    // A flat mid-grey frame: nothing to measure but nothing to hide either.
    let (w, h) = (64usize, 48usize);
    let flat = Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data: vec![100u8; w * h * 3],
        meta: Default::default(),
    };
    let png = encode_pixels(&flat, &png_encode(), &Default::default()).unwrap();
    let stated = ConditionValue::Stated { value: 0.1 };
    // A fourth plane, and a separate tensor: both answer 100/255 + 0.1.
    let want = ((100.0 / 255.0 + 0.1f64) * 255.0).round() as u8;
    let (report, plane) = chain(
        &png,
        vec![restorer(
            synthetic("plane1_nchw_f32"),
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
            1.0,
            vec![Conditioning::Channel { value: stated }],
        )],
    );
    assert_within_a_code(&plane.data, &vec![want; w * h * 3], "a stated plane");
    assert_eq!(
        step_report(&report, 0).conditioning,
        ["channel 0.10000 (stated)"]
    );
    let (_, tensor) = chain(
        &png,
        vec![restorer(
            synthetic("sigma1_nchw_f32"),
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
            1.0,
            vec![Conditioning::Tensor {
                name: "sigma".into(),
                value: stated,
            }],
        )],
    );
    assert_eq!(tensor.data, plane.data);
    // Measured on a frame with no noise: σ̂ is 0, and so is what is added.
    let (report, measured) = chain(
        &png,
        vec![restorer(
            synthetic("plane1_nchw_f32"),
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
            1.0,
            vec![Conditioning::Channel {
                value: ConditionValue::MeasuredNoise { gain: 1.33 },
            }],
        )],
    );
    assert_within_a_code(&measured.data, &flat.data, "no noise, nothing added");
    // The parser keeps the σ̂'s combining mark escaped; the figure follows it.
    let line = &step_report(&report, 0).conditioning[0];
    assert_eq!(line.split(' ').nth(4), Some("0.00000"), "{line}");
}

#[test]
fn steps_move_between_spaces_without_rounding_and_the_report_says_where() {
    // The P3 fixture: an sRGB step clips what sRGB cannot say, and the next
    // step sees what that left.
    let png = png_at(97, 61);
    let (report, _) = chain(
        &png,
        vec![
            restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![],
            ),
            restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![],
            ),
        ],
    );
    let (a, b) = (step_report(&report, 0), step_report(&report, 1));
    assert!(
        a.model_space.starts_with("sRGB") && a.input_clipped > 0,
        "{a:?}"
    );
    assert_eq!(b.input_clipped, 0, "the clip already happened");

    // The same samples tagged sRGB: through sRGB and back, within a code value.
    let srgb_png = srgb_at(97, 61);
    let (_, back) = chain(
        &srgb_png,
        vec![
            restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![],
            ),
            restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![],
            ),
        ],
    );
    let src = decode(&srgb_png);
    assert_within_a_code(&back.data, &src.data, "there and back");
}

#[test]
fn an_upscale_step_enlarges_the_frame_everything_after_it_sees() {
    let png = srgb_at(97, 61);
    let nearest2 = || {
        EnhanceStep::Upscale(UpscalerRef {
            then: None,
            ..upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(32, 4, 1),
                ModelSpace::Srgb,
            )
        })
    };
    let reference = kernel_up(&png, 2.0, Resampler::Nearest);
    let (report, up) = chain(&png, vec![nearest2()]);
    assert_within_a_code(&up.data, &reference.data, "×2");
    assert_eq!((report.frame_width, report.frame_height), (194, 122));
    assert!(matches!(report.enhance[0], EnhanceStepReport::Upscale(_)));

    // The resize is relative to the enlarged frame: ×½ with nearest is the
    // source again.
    let (_, back) = chain_with(&png, vec![nearest2()], |r| {
        r.resize = Resize::Exact {
            width: 97,
            height: 61,
        };
        r.resampler = Resampler::Nearest;
    });
    assert_within_a_code(&back.data, &decode(&png).data, "×2 then ×½");

    // A normalised crop and a normalised mask are fractions of it too: the
    // right half, made brighter, and the left half left alone.
    let (report, graded) = chain_with(&png, vec![nearest2()], |r| {
        r.framing = Some(Framing {
            orientation: Orientation::Normal,
            rotate_degrees: 0.0,
            rotate_resampler: Resampler::Bilinear,
            transform: None,
            outside: None,
            crop: Some(CropRect {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 0.5,
            }),
        });
        r.grade = Some(Grade {
            layers: vec![GradeLayer {
                name: "right".into(),
                enabled: true,
                opacity: 1.0,
                mask: Some(Mask {
                    components: vec![MaskComponent {
                        shape: MaskShape::Polygon(Polygon {
                            contours: vec![Contour {
                                points: vec![
                                    Point { x: 0.5, y: 0.0 },
                                    Point { x: 1.0, y: 0.0 },
                                    Point { x: 1.0, y: 1.0 },
                                    Point { x: 0.5, y: 1.0 },
                                ],
                            }],
                            fill_rule: FillRule::NonZero,
                        }),
                        mode: MaskMode::Add,
                        opacity: 1.0,
                        invert: false,
                        feather: Feather {
                            radius: 0.0,
                            edge: FeatherEdge::Zero,
                        },
                        refine: None,
                        smooth: 0.0,
                        contrast: 0.0,
                        shift: 0.0,
                    }],
                    edge: None,
                    invert: false,
                    space: None,
                }),
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary {
                        exposure: 1.0,
                        ..Primary::IDENTITY
                    })],
                }],
            }],
        });
    });
    assert_eq!(
        (report.width, report.height),
        (194, 61),
        "half the enlarged frame's height"
    );
    let row = 194 * 3;
    for y in 0..61 {
        for x in 0..194 {
            let (g, s) = (
                &graded.data[y * row + x * 3..][..3],
                &reference.data[y * row + x * 3..][..3],
            );
            if x < 97 {
                assert!(
                    g.iter()
                        .zip(s)
                        .all(|(a, b)| (*a as i32 - *b as i32).abs() <= 1),
                    "left ({x}, {y})"
                );
            } else {
                assert!(
                    g.iter().zip(s).all(|(a, b)| a.saturating_add(1) >= *b),
                    "right ({x}, {y})"
                );
            }
        }
    }
}

#[test]
fn the_chain_upscale_and_the_ai_resampler_agree() {
    // The same model, tiles and space two ways: before the grade as a
    // chain step, and as the resampler. Nothing else runs, so the bytes
    // must be the same.
    let small = png_at(120, 60);
    let up = upscaler(
        asset("realesr_general_x4v3.onnx"),
        4,
        dynamic(64, 16, 1),
        ModelSpace::Srgb,
    );
    let (_, resampled) = model_up(&small, 4.0, up.clone());
    let (report, chained) = chain(&small, vec![EnhanceStep::Upscale(up)]);
    assert_eq!(chained.data, resampled.data);
    assert!(step_report(&report, 0).model_ms > 0);
}

#[test]
fn alpha_rides_along_through_an_upscale_step() {
    let (w, h) = (23usize, 17usize);
    let mut data = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[(x * 11) as u8, (y * 15) as u8, 128, ((x + y) * 6) as u8]);
        }
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 4,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let png = encode_pixels(&img, &png_encode(), &Default::default()).unwrap();
    let (report, up) = chain(
        &png,
        vec![EnhanceStep::Upscale(UpscalerRef {
            alpha: AlphaUpscale::Model,
            ..upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(32, 4, 1),
                ModelSpace::Srgb,
            )
        })],
    );
    let reference = kernel_up(&png, 2.0, Resampler::Nearest);
    assert_within_a_code(&up.data, &reference.data, "colour and alpha");
    assert_eq!(step_report(&report, 0).alpha, Some(AlphaUpscale::Model));
}

#[test]
fn a_reconstruction_can_lead_a_model_step() {
    // The float frame the JPEG reconstruction makes goes straight into a
    // model, unrounded.
    let jpeg = std::fs::read(fixture(JPEG)).unwrap();
    let mut crop = request(Source::Bytes(jpeg), InputFormat::Jpeg);
    crop.framing = Some(Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Bilinear,
        transform: None,
        outside: None,
        crop: Some(CropRect {
            x: 0.4,
            y: 0.4,
            width: 0.02,
            height: 0.02,
        }),
    });
    crop.encode = Encode::Jpeg {
        quality: 70,
        subsampling: Subsampling::Yuv420,
        optimize: false,
        gain_map: None,
    };
    crop.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    };
    let small_jpeg = convert(crop).unwrap().output.unwrap();
    let mut r = request(Source::Bytes(small_jpeg), InputFormat::Jpeg);
    r.pixel = PixelSpec {
        depth: Some(Depth::Sixteen),
        channels: None,
    };
    r.enhance = Some(vec![
        EnhanceStep::JpegReconstruct(JpegReconstruct {
            iterations: 10,
            second_order: 0.5,
            fidelity: 500.0,
            chroma: Some(ChromaUpsample::Triangle),
        }),
        restorer(
            synthetic("identity1_nchw_f32"),
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
            1.0,
            vec![],
        ),
    ]);
    let report = convert(r).unwrap();
    assert!(matches!(
        report.enhance[0],
        EnhanceStepReport::JpegReconstruct(_)
    ));
    assert!(matches!(report.enhance[1], EnhanceStepReport::Model(_)));
    assert_eq!(report.depth, Depth::Sixteen);
    assert_eq!(report.loss.quantisations, 1);
}

#[test]
fn every_chain_refusal_names_its_field() {
    let png = png_at(40, 30);
    let id = || {
        restorer(
            synthetic("identity1_nchw_f32"),
            dynamic(64, 0, 1),
            ModelSpace::Srgb,
            1.0,
            vec![],
        )
    };
    assert_eq!(
        refusal(
            &png,
            vec![restorer(
                synthetic("nearest2_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![]
            )],
            |_| {}
        ),
        "enhance[0]",
        "a ×2 model is not a ×1 step"
    );
    assert_eq!(
        refusal(
            &png,
            vec![restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                0.0,
                vec![]
            )],
            |_| {}
        ),
        "enhance[0].strength"
    );
    assert_eq!(
        refusal(
            &png,
            vec![EnhanceStep::Upscale(UpscalerRef {
                then: Some(Resampler::Lanczos3),
                ..upscaler(
                    synthetic("nearest2_nchw_f32"),
                    2,
                    dynamic(64, 0, 1),
                    ModelSpace::Srgb
                )
            })],
            |_| {}
        ),
        "enhance[0].then"
    );
    let mut other_runtime = id();
    if let EnhanceStep::Model(e) = &mut other_runtime {
        onnx_mut(&mut e.model).runtime_library = "/elsewhere/libonnxruntime.so".into();
    }
    assert_eq!(
        refusal(&png, vec![id(), other_runtime], |_| {}),
        "enhance[1].model.runtime_library"
    );
    // A model that takes a noise plane, told nothing; and one that takes a
    // σ tensor, told nothing.
    assert_eq!(
        refusal(
            &png,
            vec![restorer(
                synthetic("plane1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![]
            )],
            |_| {}
        ),
        "enhance[0].conditioning"
    );
    assert_eq!(
        refusal(
            &png,
            vec![restorer(
                synthetic("sigma1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![]
            )],
            |_| {}
        ),
        "enhance[0].conditioning"
    );
    assert_eq!(
        refusal(
            &png,
            vec![restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![Conditioning::Tensor {
                    name: "quality".into(),
                    value: ConditionValue::Stated { value: 0.3 }
                }]
            )],
            |_| {}
        ),
        "enhance[0].conditioning"
    );
    // The same conditioning tensor fed twice is refused by its second name.
    assert_eq!(
        refusal(
            &png,
            vec![restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
                1.0,
                vec![
                    Conditioning::Tensor {
                        name: "sigma".into(),
                        value: ConditionValue::Stated { value: 0.1 }
                    },
                    Conditioning::Tensor {
                        name: "sigma".into(),
                        value: ConditionValue::Stated { value: 0.2 }
                    },
                ]
            )],
            |_| {}
        ),
        "enhance[0].conditioning[1].name"
    );
    // A region is of the chain's output, and must fit it.
    assert_eq!(
        refusal(&png, vec![id()], |r| r.region = Some(Region {
            x: 0,
            y: 0,
            width: 8000,
            height: 8,
            margin: 0
        })),
        "region"
    );
    assert_eq!(
        refusal(&png, vec![id()], |r| {
            r.resampler = Resampler::Ai;
            r.resize = Resize::Scale { factor: 2.0 };
            r.upscaler = Some(upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(64, 0, 1),
                ModelSpace::Srgb,
            ));
        }),
        "unsupported: enhance with the ai resampler"
    );
    // A PQ source goes through a chain only of PixlRgb steps (F7): this
    // step's space is the field to change.
    let pq = std::fs::read(fixture("pq_test.heic")).unwrap();
    let mut r = request(Source::Bytes(pq), InputFormat::Heif);
    r.enhance = Some(vec![id()]);
    r.hdr = Some(HdrWorking {
        reference_white_nits: 203.0,
        peak_nits: 1000.0,
        limit: HdrLimit::Clip,
    });
    let got = convert(r);
    assert!(
        matches!(got, Err(PixlError::InvalidRequest { ref field, .. }) if field == "enhance[0].model_space"),
        "{:?}",
        got.map(|r| r.enhance)
    );
}

// ── Real restorers, against the clean picture ────────────────────────────────

/// A 512×384 window of the photograph's sky (poles, wires, branches) as
/// 8-bit RGB, clean and with deterministic Gaussian noise of `sigma` code
/// values; as PNG bytes and the clean image.
fn clean_and_noisy(sigma: f32) -> (Vec<u8>, Vec<u8>, Image) {
    let src = decode_any(InputFormat::Jpeg, &std::fs::read(fixture(JPEG)).unwrap()).unwrap();
    let (x0, y0, w, h) = (2400usize, 200usize, 512usize, 384usize);
    let mut clean = Vec::with_capacity(w * h * 3);
    for y in y0..y0 + h {
        let row = (y * src.width as usize + x0) * 3;
        clean.extend_from_slice(&src.data[row..row + w * 3]);
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    };
    let noisy: Vec<u8> = clean
        .iter()
        .map(|&v| {
            let g = (-2.0 * uniform().max(1e-7).ln()).sqrt()
                * (2.0 * std::f32::consts::PI * uniform()).cos();
            (v as f32 + sigma * g).round().clamp(0.0, 255.0) as u8
        })
        .collect();
    let image = |data: Vec<u8>| Image {
        width: w as u32,
        height: h as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let png = |img: &Image| encode_pixels(img, &png_encode(), &Default::default()).unwrap();
    let clean = image(clean);
    (png(&clean), png(&image(noisy)), clean)
}

fn mean_abs(a: &Image, b: &Image) -> f64 {
    a.data
        .iter()
        .zip(&b.data)
        .map(|(&x, &y)| (x as f64 - y as f64).abs())
        .sum::<f64>()
        / a.data.len() as f64
}

/// The kernel denoiser (`GradeOp::Denoise`) on the same frame, for scale.
fn kernel_denoised(png: &[u8]) -> Image {
    let mut r = request(Source::Bytes(png.to_vec()), InputFormat::Png);
    r.grade = Some(Grade {
        layers: vec![GradeLayer {
            name: "nr".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::Encoded {
                    space: ColourSpaceRef::Srgb,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                },
                ops: vec![GradeOp::Denoise(Denoise {
                    luminance: 1.0,
                    luminance_detail: 0.5,
                    colour: 1.0,
                    colour_detail: 0.5,
                    reach: 0.15, // 58 px of 384: five levels
                })],
            }],
        }],
    });
    decode(&convert(r).unwrap().output.unwrap())
}

#[test]
fn drunet_removes_most_of_the_noise_told_or_measured_and_beats_the_kernel() {
    let sigma = 8.0f32;
    let (_, noisy, clean) = clean_and_noisy(sigma);
    let before = mean_abs(&decode(&noisy), &clean);
    let kernel = mean_abs(&kernel_denoised(&noisy), &clean);
    let drunet = |value: ConditionValue| {
        chain(
            &noisy,
            vec![restorer(
                asset("drunet_color.onnx"),
                dynamic(256, 32, 8),
                ModelSpace::Srgb,
                1.0,
                vec![Conditioning::Channel { value }],
            )],
        )
    };
    let (told_report, told) = drunet(ConditionValue::Stated {
        value: sigma / 255.0,
    });
    // σ̂ reads luma: independent per-channel noise of σ is 0.750 σ there.
    let (measured_report, measured) = drunet(ConditionValue::MeasuredNoise { gain: 1.0 / 0.750 });
    let (e_told, e_measured) = (mean_abs(&told, &clean), mean_abs(&measured, &clean));
    let m = step_report(&measured_report, 0);
    eprintln!(
        "DRUNet σ {sigma}: error {before:.2} → told {e_told:.2}, measured {e_measured:.2} ({}); kernel NR {kernel:.2}; {} ms",
        m.conditioning[0],
        step_report(&told_report, 0).model_ms
    );
    assert!(e_told < 0.5 * before, "{e_told} vs {before}");
    assert!(e_measured < 0.5 * before, "{e_measured} vs {before}");
    assert!(
        e_told < kernel,
        "the model must beat the kernel denoiser: {e_told} vs {kernel}"
    );
}

// SCUNet's blind case was here until it was retired (2026-10-07, too
// slow to ship; kept as a distillation teacher): on the σ = 8 sky crop it
// took the mean error from 6.37 to 0.71 code values, blind.

/// NAFNet SIDD, the shipped denoiser (Pass 95's rest), blind on the σ = 8
/// sky crop with the roster's tiling: the bar the other denoisers here meet
/// (under half the noisy error), and the same bytes at 1 and 8 request
/// threads. Gaussian noise is not its domain (SIDD's real noise is, 39.98 dB
/// from 23.77 in tests/ai_pending.rs, a measurement on a fixture CI does not
/// fetch).
#[test]
fn nafnet_sidd_removes_most_of_the_noise_blind() {
    let sigma = 8.0f32;
    let (_, noisy, clean) = clean_and_noisy(sigma);
    let before = mean_abs(&decode(&noisy), &clean);
    let run = |threads: u32| {
        chain_with(
            &noisy,
            vec![restorer(
                asset("nafnet_sidd_w32.onnx"),
                dynamic(256, 32, 16),
                ModelSpace::Srgb,
                1.0,
                vec![],
            )],
            |r| r.threads = threads,
        )
    };
    let (report, out) = run(8);
    let after = mean_abs(&out, &clean);
    eprintln!(
        "NAFNet SIDD σ {sigma}: error {before:.2} → {after:.2}; {} ms",
        step_report(&report, 0).model_ms
    );
    assert!(after < 0.5 * before, "{after} vs {before}");
    assert_eq!(run(1).1.data, out.data, "the same bytes at 1 and 8 threads");
}

#[test]
fn a_model_step_is_identical_whatever_the_request_threads() {
    let (_, noisy, _) = clean_and_noisy(8.0);
    let run = |threads: u32| {
        chain_with(
            &noisy,
            vec![restorer(
                asset("drunet_color.onnx"),
                dynamic(128, 16, 8),
                ModelSpace::Srgb,
                0.7,
                vec![Conditioning::Channel {
                    value: ConditionValue::MeasuredNoise { gain: 1.33 },
                }],
            )],
            |r| r.threads = threads,
        )
        .1
    };
    assert_eq!(run(1).data, run(7).data);
}

// ── A region of an enhanced frame ────────────────────────────────────────────

/// The chain's output whole, and each of `regions` of it on its own: every
/// region must be the whole render cut, byte for byte (16-bit). Returns the
/// tiles the whole run and the first region ran, step by step.
fn assert_regions_are_the_cut(
    what: &str,
    png: &[u8],
    steps: impl Fn() -> Vec<EnhanceStep>,
    regions: &[Region],
) -> (Vec<u32>, Vec<u32>) {
    let sixteen = |r: &mut ConvertRequest| {
        r.pixel = PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        };
    };
    let (full_report, full) = chain_with(png, steps(), sixteen);
    let tiles = |r: &ConvertReport| {
        (0..r.enhance.len())
            .map(|i| step_report(r, i).tiles)
            .collect::<Vec<_>>()
    };
    let mut first_tiles = Vec::new();
    for (k, region) in regions.iter().enumerate() {
        let (report, part) = chain_with(png, steps(), |r| {
            sixteen(r);
            r.region = Some(*region);
        });
        assert_eq!(
            (part.width, part.height),
            (region.width, region.height),
            "{what}"
        );
        let px = (full.channels as usize) * 2;
        let mut cut = Vec::new();
        for y in region.y..region.y + region.height {
            let start = (y * full.width + region.x) as usize * px;
            cut.extend_from_slice(&full.data[start..start + region.width as usize * px]);
        }
        assert!(
            part.data == cut,
            "{what}: the region at {},{} {}x{} is not the full render cut",
            region.x,
            region.y,
            region.width,
            region.height
        );
        if k == 0 {
            first_tiles = tiles(&report);
        }
    }
    (tiles(&full_report), first_tiles)
}

fn region(x: u32, y: u32, width: u32, height: u32) -> Region {
    Region {
        x,
        y,
        width,
        height,
        margin: 0,
    }
}

#[test]
fn a_region_of_an_enhanced_frame_is_the_full_render_cut() {
    // A blended ×1 step, then a ×2 upscale: the region is of the enlarged
    // frame (322 × 194), and only the tiles that reach it run.
    let png = png_at(161, 97);
    let steps = || {
        vec![
            restorer(
                synthetic("invert1_nchw_f32"),
                dynamic(32, 6, 1),
                ModelSpace::Srgb,
                0.6,
                vec![],
            ),
            EnhanceStep::Upscale(upscaler(
                synthetic("nearest2_nchw_f32"),
                2,
                dynamic(40, 6, 2),
                ModelSpace::Srgb,
            )),
        ]
    };
    let (whole, part) = assert_regions_are_the_cut(
        "blend + ×2",
        &png,
        steps,
        &[
            region(0, 0, 60, 40),
            region(150, 90, 90, 70),
            region(272, 164, 50, 30),
        ],
    );
    // The Enhance node's reach is Whole (docs/engine/enhance-ai.md): the
    // chain makes the whole output and the render cuts the region, so
    // every tile runs at every step.
    assert!(
        part.iter().zip(&whole).all(|(p, w)| p == w),
        "the region ran the same tiles at every step: {part:?} of {whole:?}"
    );

    // A step that measures the noise measures it on its whole input, so the
    // steps before it run whole — and the region is still the cut.
    let measured = || {
        vec![
            restorer(
                synthetic("invert1_nchw_f32"),
                dynamic(32, 6, 1),
                ModelSpace::Srgb,
                0.5,
                vec![],
            ),
            restorer(
                synthetic("plane1_nchw_f32"),
                dynamic(40, 8, 1),
                ModelSpace::Srgb,
                1.0,
                vec![Conditioning::Channel {
                    value: ConditionValue::MeasuredNoise { gain: 2.0 },
                }],
            ),
        ]
    };
    let (whole, part) = assert_regions_are_the_cut(
        "σ̂ in the second step",
        &png,
        measured,
        &[region(10, 20, 50, 40), region(100, 50, 61, 47)],
    );
    assert_eq!(
        part[0], whole[0],
        "the step before the measuring one ran whole"
    );
    assert_eq!(part[1], whole[1]);
}

#[test]
fn a_region_keeps_alpha_through_an_upscale_step() {
    let (w, h) = (83usize, 57usize);
    let mut data = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[
                (x * 3) as u8,
                (y * 4) as u8,
                128,
                ((x * 7 + y * 5) % 256) as u8,
            ]);
        }
    }
    let img = Image {
        width: w as u32,
        height: h as u32,
        channels: 4,
        depth: Depth::Eight,
        data,
        meta: Default::default(),
    };
    let png = encode_pixels(&img, &png_encode(), &Default::default()).unwrap();
    for alpha in [
        AlphaUpscale::Resample(Resampler::Lanczos3),
        AlphaUpscale::Model,
    ] {
        let steps = || {
            vec![EnhanceStep::Upscale(UpscalerRef {
                alpha,
                ..upscaler(
                    synthetic("nearest2_nchw_f32"),
                    2,
                    dynamic(32, 4, 1),
                    ModelSpace::Srgb,
                )
            })]
        };
        assert_regions_are_the_cut(
            &format!("alpha {alpha:?}"),
            &png,
            steps,
            &[region(0, 0, 40, 30), region(90, 60, 76, 54)],
        );
    }
}

/// Real models, which answer differently wherever a window is cut: NAFNet
/// (×1) then SPAN (×4), and DRUNet measuring the noise it is shown. A
/// region of each is the whole render cut, byte for byte.
#[test]
fn a_region_through_real_models_is_the_full_render_cut() {
    let png = png_at(256, 160);
    let deblur_then_up = || {
        vec![
            restorer(
                asset("nafnet_gopro_w32.onnx"),
                dynamic(96, 16, 16),
                ModelSpace::Srgb,
                0.8,
                vec![],
            ),
            EnhanceStep::Upscale(upscaler(
                asset("span_x4_ch48.onnx"),
                4,
                dynamic(96, 16, 1),
                ModelSpace::Srgb,
            )),
        ]
    };
    let (whole, part) = assert_regions_are_the_cut(
        "NAFNet + SPAN",
        &png,
        deblur_then_up,
        &[region(0, 0, 120, 90), region(260, 150, 180, 140)],
    );
    eprintln!("NAFNet + SPAN tiles: whole {whole:?}, a corner region {part:?}");
    assert_eq!(part, whole, "the chain makes the whole output");

    let drunet = || {
        vec![restorer(
            asset("drunet_color.onnx"),
            dynamic(96, 16, 8),
            ModelSpace::Srgb,
            1.0,
            vec![Conditioning::Channel {
                value: ConditionValue::MeasuredNoise { gain: 1.0 / 0.75 },
            }],
        )]
    };
    assert_regions_are_the_cut(
        "DRUNet, σ̂ measured",
        &png,
        drunet,
        &[region(30, 20, 100, 80), region(160, 100, 96, 60)],
    );
}

// ── Cancelling inside a tile, and counting the tiles (E6, E68; 0.21.0) ────────

/// An enhance chain lays out every step's windows on the caller's token
/// before the first runs: `total` is the whole chain's from the first read,
/// `done` reaches it, both are the steps' reported tiles, and counting
/// changes no byte.
#[test]
fn an_enhance_chain_counts_its_windows_on_the_token_and_counting_changes_no_byte() {
    let (_, noisy, _) = clean_and_noisy(8.0); // 512 × 384
    let steps = || {
        vec![
            restorer(
                synthetic("identity1_nchw_f32"),
                dynamic(64, 8, 1),
                ModelSpace::Srgb,
                1.0,
                vec![],
            ),
            restorer(
                synthetic("invert1_nchw_f32"),
                dynamic(100, 4, 1),
                ModelSpace::Srgb,
                0.5,
                vec![],
            ),
        ]
    };
    let token = CancelToken::new();
    let (counted, img) = chain_with(&noisy, steps(), |r| r.cancel = Some(token.clone()));
    let (_, plain) = chain(&noisy, steps());
    assert_eq!(img.data, plain.data, "counting changes no byte");
    let tiles: u64 = (0..2)
        .map(|i| u64::from(step_report(&counted, i).tiles))
        .sum();
    assert!(tiles > 2, "{tiles}");
    // The graph's nodes are counted beside the windows.
    let Progress { done, total } = token.progress();
    assert_eq!(done, total);
    assert!(total > tiles, "{total} of {tiles} windows");
}

/// A cancel raised once the enhance chain has planned its one window (the
/// token's total reaches the whole call's, before the window runs) stops the
/// call in the `enhance` stage with that window never counted done: `ImageModel` runs
/// through `run_until_cancelled`, so a cancel that lands while the window
/// runs stops it too. How long after the cancel the call came back is
/// printed, never asserted (it depends on the machine's load and on how
/// many graph nodes ONNX Runtime had left). The same call uncancelled is
/// unchanged.
#[test]
fn a_cancel_stops_an_enhance_tile_mid_run() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    let (_, noisy, _) = clean_and_noisy(8.0); // 512 × 384: one window
    let step = || {
        vec![restorer(
            asset("drunet_color.onnx"),
            dynamic(1024, 0, 8),
            ModelSpace::Srgb,
            1.0,
            vec![Conditioning::Channel {
                value: ConditionValue::Stated { value: 8.0 / 255.0 },
            }],
        )]
    };
    let counter = CancelToken::new();
    let (whole, plain) = chain_with(&noisy, step(), |r| r.cancel = Some(counter.clone()));
    // The graph's nodes, then the window: planned last, by the chain.
    let planned = counter.progress().total;
    let report = step_report(&whole, 0);
    assert_eq!(report.tiles, 1, "one window");
    let run = Duration::from_millis(report.model_ms);

    let token = CancelToken::new();
    let returned = AtomicBool::new(false);
    let (got, after) = std::thread::scope(|s| {
        let t = token.clone();
        let returned = &returned;
        // Raised the moment the chain has planned its window, never before
        // the call reaches the chain, so the stage is `enhance` every run.
        let fired = s.spawn(move || {
            loop {
                if t.progress().total == planned {
                    t.cancel();
                    return Some(Instant::now());
                }
                if returned.load(Ordering::Acquire) {
                    return None;
                }
                std::thread::yield_now();
            }
        });
        let mut r = request(Source::Bytes(noisy.clone()), InputFormat::Png);
        r.enhance = Some(step());
        r.cancel = Some(token.clone());
        let got = convert(r);
        let back = Instant::now();
        returned.store(true, Ordering::Release);
        let fired = fired.join().expect("the cancelling thread");
        (got, fired.and_then(|f| back.checked_duration_since(f)))
    });
    assert!(
        matches!(got, Err(PixlError::Cancelled { ref stage }) if stage == "enhance"),
        "{got:?}"
    );
    let Progress { done, total } = token.progress();
    assert_eq!(total, planned);
    assert!(
        done < total,
        "the window was planned and never counted done"
    );
    eprintln!(
        "DRUNet 512×384 in one window: {} ms uncancelled; the cancelled call came back {} ms after the cancel",
        run.as_millis(),
        after.map_or(0, |a| a.as_millis())
    );
    // The same call, uncancelled, is unchanged.
    let (_, again) = chain(&noisy, step());
    assert_eq!(again.data, plain.data);
}
