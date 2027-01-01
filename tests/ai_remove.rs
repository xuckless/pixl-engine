//! AI remove: `RetouchStep::Remove` through `convert`.
//!
//! The synthetic inpainters (`tests/models/synthetic/inpaint_const_*`) fill
//! the hole with a known colour — `image + mask · (fill − image)`, fill
//! `(0.25, 0.5, 0.75)` — so where the hole went, what the model was shown
//! and which mask polarity reached it are all checked exactly. MI-GAN (the
//! shipped inpainter since LaMa's retirement, 2026-10-04) runs on a
//! photograph with an object pasted in, whose clean original is known.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh`; a missing
//! asset fails the test, it never skips.

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::*;
use std::path::PathBuf;

#[path = "common/convert.rs"]
mod harness;
use harness::{ConvertReport, convert, decode_any, encode_pixels};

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

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn png16(w: u32, h: u32, ch: u8, f: impl Fn(f64, f64) -> [f64; 3]) -> Vec<u8> {
    let mut data = Vec::with_capacity((w * h * ch as u32 * 2) as usize);
    for y in 0..h {
        for x in 0..w {
            let v = f(x as f64 + 0.5, y as f64 + 0.5);
            for s in &v[..ch as usize] {
                let q = (s.clamp(0.0, 1.0) * 65535.0).round() as u16;
                data.extend_from_slice(&q.to_ne_bytes());
            }
        }
    }
    let img = Image {
        width: w,
        height: h,
        channels: ch,
        depth: Depth::Sixteen,
        data,
        meta: Meta::default(),
    };
    encode_pixels(&img, &png_encode(), &img.meta).unwrap()
}

fn noise(x: f64, y: f64, c: u64) -> f64 {
    let mut z = (x as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add(c.wrapping_mul(0x1656_67B1_9E37_79F9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

fn request(png: Vec<u8>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(png),
        sink: Sink::Bytes,
        input: InputFormat::Png,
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

fn render(req: ConvertRequest) -> (ConvertReport, Image) {
    let report = convert(req).unwrap();
    let bytes = report
        .output
        .clone()
        .expect("Sink::Bytes returns the output");
    let img = decode_any(InputFormat::Png, &bytes).unwrap();
    (report, img)
}

fn px(img: &Image, x: u32, y: u32) -> Vec<f64> {
    let ch = img.channels as usize;
    let i = (y as usize * img.width as usize + x as usize) * ch * 2;
    img.data[i..i + ch * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes([b[0], b[1]]) as f64 / 65535.0)
        .collect()
}

fn session() -> SessionSpec {
    SessionSpec {
        threads: 4,
        optimisation: GraphOptimisation::All,
        deterministic: true,
        intra_op_spinning: false,
        cpu_arena: true,
        dimensions: Vec::new(),
    }
}

/// A synthetic inpainter: `fixed` for the 64 × 64 export, else the dynamic
/// one on a grid whose longer side is 96.
fn synthetic(fixed: bool, hole: f32, keep: f32) -> InpainterRef {
    InpainterRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: asset(if fixed {
                "synthetic/inpaint_const_fixed64.onnx"
            } else {
                "synthetic/inpaint_const_nchw_f32.onnx"
            }),
            runtime_library: runtime_library(),
            provider: ExecutionProvider::Cpu,
            session: session(),
        }),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("image"),
        mask: MaskTensor {
            name: "mask".into(),
            layout: TensorLayout::Nchw,
            element: TensorElement::F32,
            hole,
            keep,
        },
        output: TensorSpec::nchw_rgb_unit("output"),
        size: if fixed {
            SegmentSize::Fixed {
                width: 64,
                height: 64,
            }
        } else {
            SegmentSize::LongestSide {
                longest: 96,
                multiple: 8,
            }
        },
        fit: if fixed {
            SegmentFit::Stretch
        } else {
            SegmentFit::Letterbox {
                fill: Rgb {
                    r: 0.5,
                    g: 0.5,
                    b: 0.5,
                },
                anchor: LetterboxAnchor::Centre,
            }
        },
        resampler: Resampler::Lanczos3,
    }
}

fn remove(model: InpainterRef, cx: f32, cy: f32, radius: f32, context: f32) -> Retouch {
    Retouch {
        space: GradeSpace::Encoded {
            space: ColourSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
        steps: vec![RetouchStep::Remove(AiRemove {
            shape: SpotShape::Circle {
                centre: Point { x: cx, y: cy },
                radius,
            },
            feather: Feather::NONE,
            refine: None,
            opacity: 1.0,
            context,
            model,
        })],
    }
}

fn identity(r: &Retouch) -> Retouch {
    let mut r = r.clone();
    for s in &mut r.steps {
        if let RetouchStep::Remove(a) = s {
            a.opacity = 0.0;
        }
    }
    r
}

const FILL: [f64; 3] = [0.25, 0.5, 0.75];

#[test]
fn a_synthetic_inpainter_fills_the_hole_and_touches_nothing_else() {
    let (w, h) = (320u32, 240u32);
    let png = png16(w, h, 3, |x, y| {
        [
            0.2 + 0.6 * noise(x, y, 0),
            0.2 + 0.6 * noise(x, y, 1),
            0.2 + 0.6 * noise(x, y, 2),
        ]
    });
    // A 19 px disc at (160, 120), shown with half its box of context around
    // it: an 80 px square crop squeezed onto the 64 × 64 grid.
    let steps = remove(synthetic(true, 1.0, 0.0), 0.5, 0.5, 0.08, 0.5);
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&steps)),
        ..request(png.clone())
    });
    let (report, out) = render(ConvertRequest {
        retouch: Some(steps),
        ..request(png)
    });
    let step = &report.retouch.as_ref().unwrap().steps[0];
    eprintln!("{}", step.line);
    let r = step.remove.as_ref().expect("a remove report");
    assert_eq!((r.grid_width, r.grid_height), (64, 64));
    assert_eq!(
        r.crop.width, r.crop.height,
        "a square grid gets a square crop"
    );
    assert!(r.hole_grid_pixels > 500, "{r:?}");
    assert!(report.loss.synthesised, "a model invented the hole");
    let radius = 0.08 * 240.0;
    for y in 0..h {
        for x in 0..w {
            let d = (x as f64 + 0.5 - 160.0).hypot(y as f64 + 0.5 - 120.0);
            if d < radius - 6.0 {
                // The model's colour, through the kernel both ways: exact
                // away from the hole's edge.
                let got = px(&out, x, y);
                for c in 0..3 {
                    assert!(
                        (got[c] - FILL[c]).abs() < 2.0 / 65535.0,
                        "({x}, {y}): {got:?}"
                    );
                }
            } else if d > radius + 1.0 {
                assert_eq!(px(&out, x, y), px(&reference, x, y), "({x}, {y})");
            }
        }
    }
}

#[test]
fn the_mask_polarity_is_the_one_the_request_states() {
    // A smooth ramp, so the crop's trip onto the grid and back is nearly
    // exact: with the polarity reversed the model fills everything but the
    // hole, and the hole comes back as the ramp.
    let (w, h) = (320u32, 240u32);
    let ramp = |x: f64, y: f64| [0.2 + 0.5 * x / 320.0, 0.3 + 0.3 * y / 240.0, 0.6];
    let png = png16(w, h, 3, ramp);
    let at = |x: u32, y: u32| ramp(x as f64 + 0.5, y as f64 + 0.5);
    for (hole, keep, want_fill) in [(1.0, 0.0, true), (0.0, 1.0, false)] {
        let (_, out) = render(ConvertRequest {
            retouch: Some(remove(synthetic(true, hole, keep), 0.5, 0.5, 0.08, 0.5)),
            ..request(png.clone())
        });
        let got = px(&out, 160, 120);
        let want = if want_fill { FILL } else { at(160, 120) };
        for c in 0..3 {
            assert!(
                (got[c] - want[c]).abs() < 0.01,
                "hole {hole}, keep {keep}: {got:?} against {want:?}"
            );
        }
    }
}

#[test]
fn a_region_is_the_full_render_cut_and_threads_change_nothing() {
    let (w, h) = (360u32, 240u32);
    let png = png16(w, h, 3, |x, y| {
        [
            0.3 + 0.4 * noise(x, y, 0),
            0.3 + 0.4 * noise(x, y, 1),
            0.3 + 0.4 * noise(x, y, 2),
        ]
    });
    let steps = remove(synthetic(false, 1.0, 0.0), 0.4, 0.45, 0.07, 1.0);
    let (full_report, full) = render(ConvertRequest {
        retouch: Some(steps.clone()),
        ..request(png.clone())
    });
    eprintln!("{}", full_report.retouch.as_ref().unwrap().steps[0].line);
    let (_, seven) = render(ConvertRequest {
        retouch: Some(steps.clone()),
        threads: 7,
        limits: None,
        ..request(png.clone())
    });
    assert_eq!(full.data, seven.data);
    let region = (120u32, 90u32, 60u32, 40u32);
    let (_, part) = render(ConvertRequest {
        retouch: Some(steps),
        region: Some(Region {
            x: region.0,
            y: region.1,
            width: region.2,
            height: region.3,
            margin: 0,
        }),
        ..request(png)
    });
    for row in 0..region.3 {
        for col in 0..region.2 {
            assert_eq!(
                px(&part, col, row),
                px(&full, region.0 + col, region.1 + row),
                "({}, {})",
                region.0 + col,
                region.1 + row
            );
        }
    }
}

#[test]
fn a_grey_picture_is_shown_as_three_equal_channels() {
    let png = png16(240, 160, 1, |x, _| [0.3 + 0.4 * x / 240.0, 0.0, 0.0]);
    let (report, out) = render(ConvertRequest {
        retouch: Some(Retouch {
            space: GradeSpace::LinearWorking,
            ..remove(synthetic(true, 1.0, 0.0), 0.5, 0.5, 0.1, 0.5)
        }),
        ..request(png)
    });
    assert!(report.retouch.unwrap().steps[0].ran);
    assert_eq!(out.channels, 1);
    // The fill's three channels, averaged: 0.5 in the grey's sRGB encoding.
    let got = px(&out, 120, 80)[0];
    assert!((got - 0.5).abs() < 2.0 / 65535.0, "{got}");
}

fn field_of(e: PixlError) -> String {
    match e {
        PixlError::InvalidRequest { field, .. } => field,
        other => panic!("not an InvalidRequest: {other:?}"),
    }
}

#[test]
fn every_refusal_names_what_to_change() {
    let png = png16(160, 120, 3, |x, y| [x / 160.0, y / 120.0, 0.5]);
    let refused = |model: InpainterRef, context: f32| {
        convert(ConvertRequest {
            retouch: Some(remove(model, 0.5, 0.5, 0.1, context)),
            ..request(png.clone())
        })
        .unwrap_err()
    };
    let at = "retouch.steps[0]";
    let same = synthetic(true, 1.0, 1.0);
    assert_eq!(
        field_of(refused(same, 0.5)),
        format!("{at}.model.mask.keep")
    );
    let mut named = synthetic(true, 1.0, 0.0);
    named.mask.name = "image".into();
    assert_eq!(
        field_of(refused(named, 0.5)),
        format!("{at}.model.mask.name")
    );
    let mut kernel = synthetic(true, 1.0, 0.0);
    kernel.resampler = Resampler::Ai;
    assert_eq!(
        field_of(refused(kernel, 0.5)),
        format!("{at}.model.resampler")
    );
    assert_eq!(
        field_of(refused(synthetic(true, 1.0, 0.0), 5.0)),
        format!("{at}.context")
    );
    // What the graph says.
    let mut size = synthetic(true, 1.0, 0.0);
    size.size = SegmentSize::Fixed {
        width: 32,
        height: 32,
    };
    assert_eq!(field_of(refused(size, 0.5)), format!("{at}.model.size"));
    let mut layout = synthetic(true, 1.0, 0.0);
    layout.mask.layout = TensorLayout::Nhwc;
    assert_eq!(
        field_of(refused(layout, 0.5)),
        format!("{at}.model.mask.layout")
    );
    let mut one_input = synthetic(false, 1.0, 0.0);
    onnx_mut(&mut one_input.model).model_path = asset("synthetic/identity1_nchw_f32.onnx");
    one_input.input.name = "input".into();
    assert_eq!(
        field_of(refused(one_input, 0.5)),
        format!("{at}.model.mask.name")
    );
    // An HDR pipeline carries highlights no model can be shown.
    match convert(ConvertRequest {
        source: Source::Path(fixture("pq_test.heic")),
        input: InputFormat::Heif,
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        }),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        retouch: Some(Retouch {
            space: GradeSpace::LinearWorking,
            ..remove(synthetic(true, 1.0, 0.0), 0.5, 0.5, 0.1, 0.5)
        }),
        ..request(Vec::new())
    }) {
        Err(PixlError::Unsupported { operation, detail }) => {
            assert_eq!(operation, "ai remove on an hdr pipeline");
            assert!(detail.contains(at), "{detail}");
        }
        other => panic!("{other:?}"),
    }
}

/// A 768 × 512 crop of the photograph, 16-bit, and the same crop with
/// a red disc pasted over it.
fn photo_with_object() -> (Vec<u8>, Vec<u8>, (f64, f64, f64)) {
    let (report, clean) = render(ConvertRequest {
        source: Source::Path(fixture("jpeg_test.jpeg")),
        input: InputFormat::Jpeg,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        region: Some(Region {
            x: 1200,
            y: 3300,
            width: 768,
            height: 512,
            margin: 0,
        }),
        ..request(Vec::new())
    });
    assert_eq!((report.width, report.height), (768, 512));
    let disc = (380.0, 330.0, 40.0);
    let mut dirty = clean.clone();
    for y in 0..512u32 {
        for x in 0..768u32 {
            if (x as f64 + 0.5 - disc.0).hypot(y as f64 + 0.5 - disc.1) < disc.2 {
                let i = (y as usize * 768 + x as usize) * 6;
                for (c, v) in [60000u16, 4000, 3000].iter().enumerate() {
                    dirty.data[i + c * 2..i + c * 2 + 2].copy_from_slice(&v.to_ne_bytes());
                }
            }
        }
    }
    let enc = |img: &Image| encode_pixels(img, &png_encode(), &img.meta).unwrap();
    (enc(&clean), enc(&dirty), disc)
}

fn mean_error_in(out: &Image, clean: &Image, (cx, cy, r): (f64, f64, f64)) -> f64 {
    let (mut sum, mut n) = (0f64, 0u32);
    for y in 0..out.height {
        for x in 0..out.width {
            if (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy) < r {
                let (a, b) = (px(out, x, y), px(clean, x, y));
                sum += a.iter().zip(&b).map(|(p, q)| (p - q).abs()).sum::<f64>() / 3.0;
                n += 1;
            }
        }
    }
    sum / n as f64
}

const HALF: Rgb = Rgb {
    r: 0.5,
    g: 0.5,
    b: 0.5,
};

#[test]
fn migan_removes_a_pasted_object() {
    let (clean_png, dirty_png, disc) = photo_with_object();
    let clean = decode_any(InputFormat::Png, &clean_png).unwrap();
    let dirty = decode_any(InputFormat::Png, &dirty_png).unwrap();
    let migan = InpainterRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: asset("migan_512_places2.onnx"),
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
        }),
        // MI-GAN's conventions (the roster's ref): both images at mean and
        // std 0.5, the mask 0 where it fills.
        model_space: ModelSpace::Srgb,
        input: TensorSpec {
            mean: HALF,
            std: HALF,
            ..TensorSpec::nchw_rgb_unit("image")
        },
        mask: MaskTensor {
            name: "mask".into(),
            layout: TensorLayout::Nchw,
            element: TensorElement::F32,
            hole: 0.0,
            keep: 1.0,
        },
        output: TensorSpec {
            mean: HALF,
            std: HALF,
            ..TensorSpec::nchw_rgb_unit("output")
        },
        size: SegmentSize::Fixed {
            width: 512,
            height: 512,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Lanczos3,
    };
    // The disc is 40 px; the hole a little wider (42 px, of 512) so no red
    // rim survives.
    let (cx, cy, radius) = (disc.0 as f32 / 768.0, disc.1 as f32 / 512.0, 42.0 / 512.0);
    let space = GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    };
    let shape = SpotShape::Circle {
        centre: Point { x: cx, y: cy },
        radius,
    };
    let (report, removed) = render(ConvertRequest {
        retouch: Some(Retouch {
            space: space.clone(),
            steps: vec![RetouchStep::Remove(AiRemove {
                shape: shape.clone(),
                feather: Feather::NONE,
                refine: None,
                opacity: 1.0,
                context: 1.5,
                model: migan,
            })],
        }),
        ..request(dirty_png.clone())
    });
    eprintln!("{}", report.retouch.as_ref().unwrap().steps[0].line);
    let (_, filled) = render(ConvertRequest {
        retouch: Some(Retouch {
            space,
            steps: vec![RetouchStep::Fill(ContentFill {
                shape,
                feather: Feather::NONE,
                refine: None,
                opacity: 1.0,
                source_area: None,
                patch: 7,
                iterations: 5,
                seed: 1,
            })],
        }),
        ..request(dirty_png)
    });
    let object = mean_error_in(&dirty, &clean, disc);
    let by_migan = mean_error_in(&removed, &clean, disc);
    let by_fill = mean_error_in(&filled, &clean, disc);
    eprintln!(
        "mean error in the disc: pasted object {object:.4}, MI-GAN {by_migan:.4}, content-aware fill {by_fill:.4}"
    );
    // Any plausible texture differs from the one that was there by about
    // the texture's own variation; the object differs by far more.
    assert!(
        by_migan < object / 5.0,
        "MI-GAN left {by_migan} of {object}"
    );
    assert!(by_migan < by_fill, "MI-GAN {by_migan}, fill {by_fill}");
}
