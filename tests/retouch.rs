//! Retouching: clone, heal, red eye and pet eye through `convert`, and
//! `suggest_heal_source`.
//!
//! Every picture here is synthetic and 16-bit, so the truth is known and a
//! sample is a value to a few parts in 65 535. "Untouched" is checked against
//! a reference render of the same request with every step at its identity:
//! the same float pass, so a pixel no step reaches must match it bit for bit.

use pixl_engine::graph::Placement;
use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::retouch::Retouch as RetouchNode;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::render::{RenderRequest, RenderSpan, Resources};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + data.len());
    c.extend_from_slice(&(data.len() as u32).to_be_bytes());
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    c.extend_from_slice(&crc.sum().to_be_bytes());
    c
}

/// A grey profile with the sRGB curve, for a one-channel synthetic PNG.
fn grey_srgb_icc() -> Vec<u8> {
    let d65 = lcms2::CIExyY {
        x: 0.3127,
        y: 0.3290,
        Y: 1.0,
    };
    let curve = lcms2::ToneCurve::new_parametric(
        4,
        &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
    )
    .unwrap();
    lcms2::Profile::new_gray(&d65, &curve)
        .unwrap()
        .icc()
        .unwrap()
}

/// Encode a PNG tagged sRGB with cICP (or grey with an sRGB-curve ICC), so
/// `convert` reads synthetic sources without guessing.
fn encode_png_tagged(img: &Image) -> Vec<u8> {
    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
        2 => png::ColorType::GrayscaleAlpha,
        3 => png::ColorType::Rgb,
        4 => png::ColorType::Rgba,
        n => panic!("png channels {n}"),
    };
    let mut info = png::Info::default();
    info.width = img.width;
    info.height = img.height;
    info.color_type = color_type;
    info.bit_depth = match img.depth {
        Depth::Eight => png::BitDepth::Eight,
        Depth::Sixteen => png::BitDepth::Sixteen,
        Depth::F32 => panic!("f32 png"),
    };
    let mut out = Vec::new();
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    if img.depth == Depth::Sixteen {
        let mut be = img.data.clone();
        for pair in be.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
        writer.write_image_data(&be).unwrap();
    } else {
        writer.write_image_data(&img.data).unwrap();
    }
    writer.finish().unwrap();
    let tail = out.split_off(8 + 25);
    if img.channels <= 2 {
        let icc = grey_srgb_icc();
        let mut iccp = b"grey\0\0".to_vec();
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&icc).unwrap();
        iccp.extend_from_slice(&z.finish().unwrap());
        out.extend_from_slice(&png_chunk(b"iCCP", &iccp));
    } else {
        out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    }
    out.extend_from_slice(&tail);
    out
}

fn decode_png_bytes(bytes: &[u8]) -> Image {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder.read_info().unwrap();
    let size = reader.output_buffer_size().unwrap();
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
    let channels = frame.color_type.samples() as u8;
    let depth = match frame.bit_depth {
        png::BitDepth::Sixteen => Depth::Sixteen,
        _ => Depth::Eight,
    };
    if depth == Depth::Sixteen {
        for pair in buf.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    Image {
        width: frame.width,
        height: frame.height,
        channels,
        depth,
        data: buf,
        meta: Meta::default(),
    }
}

/// A 16-bit PNG of `f(x, y)` (pixel centres), `ch` channels.
fn png16(w: u32, h: u32, ch: u8, f: impl Fn(f64, f64) -> [f64; 4]) -> Vec<u8> {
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
    encode_png_tagged(&img)
}

/// SplitMix64 of a pixel and a channel, in `0..1`.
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

fn textured(w: u32, h: u32) -> Vec<u8> {
    png16(w, h, 3, |x, y| {
        [
            0.2 + 0.6 * noise(x, y, 0),
            0.2 + 0.6 * noise(x, y, 1),
            0.2 + 0.6 * noise(x, y, 2),
            1.0,
        ]
    })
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

/// One step of the `Retouch` node's detail line, parsed back into the shape
/// the old `RetouchStepReport` had (the graph exposes only the detail line;
/// `bounds` and the structured remove/fill records are not in it).
#[derive(Clone, Debug, PartialEq)]
struct StepInfo {
    ran: bool,
    pixels: u64,
    heal: Option<HealInfo>,
    fill: Option<FillInfo>,
    remove: Option<()>,
    line: String,
}

#[derive(Clone, Debug, PartialEq)]
struct HealInfo {
    converged: bool,
    ring_pixels: u64,
}

#[derive(Clone, Debug, PartialEq)]
struct FillInfo {
    levels: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct RetouchInfo {
    steps: Vec<StepInfo>,
}

#[derive(Clone, Debug, PartialEq)]
struct LightInfo {
    max_cll_nits: f32,
}

#[derive(Clone, Debug, PartialEq)]
struct ColorInfo {
    light_level: Option<LightInfo>,
}

#[derive(Clone, Debug, PartialEq)]
struct LossInfo {
    synthesised: bool,
}

#[derive(Debug)]
struct ConvertReport {
    retouch: Option<RetouchInfo>,
    colour: ColorInfo,
    loss: LossInfo,
    frame_width: u32,
    frame_height: u32,
}

fn parse_step(line: &str) -> StepInfo {
    let ran = !line.contains("not run");
    let pixels = line
        .rsplit_once(": ")
        .and_then(|(_, rest)| rest.split_once(" px"))
        .and_then(|(n, _)| n.parse::<u64>().ok())
        .unwrap_or(0);
    let parts: Vec<&str> = line.split(", ").collect();
    let heal = parts
        .iter()
        .find_map(|p| p.strip_prefix("membrane on "))
        .map(|rest| HealInfo {
            ring_pixels: rest
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0),
            converged: !line.contains("(cycle limit)"),
        });
    let fill = parts.iter().find_map(|p| {
        p.strip_suffix(" level(s)")
            .and_then(|n| n.parse::<u32>().ok())
            .map(|levels| FillInfo { levels })
    });
    let remove = line.contains(", crop ").then_some(());
    StepInfo {
        ran,
        pixels,
        heal,
        fill,
        remove,
        line: line.to_string(),
    }
}

fn parse_retouch(detail: Option<&str>) -> Option<RetouchInfo> {
    let detail = detail?;
    if detail.is_empty() {
        return Some(RetouchInfo { steps: Vec::new() });
    }
    Some(RetouchInfo {
        steps: detail.split("; ").map(parse_step).collect(),
    })
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn converted(req: ConvertRequest) -> Result<(ConvertReport, Image), PixlError> {
    let graph = pixl_engine::convert(req)?;
    let bytes = written_bytes(&graph);
    let image = decode_png_bytes(&bytes);
    let detail = graph
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "Retouch")
        .and_then(|n| n.detail.as_deref());
    let retouch = parse_retouch(detail);
    let light_level = probe(Source::Bytes(bytes))
        .ok()
        .and_then(|i| i.peak_nits)
        .map(|max_cll_nits| LightInfo { max_cll_nits });
    let loss = LossInfo {
        synthesised: retouch.as_ref().is_some_and(|r| {
            r.steps
                .iter()
                .any(|s| s.fill.is_some() || s.remove.is_some())
        }),
    };
    Ok((
        ConvertReport {
            retouch,
            colour: ColorInfo { light_level },
            loss,
            frame_width: image.width,
            frame_height: image.height,
        },
        image,
    ))
}

/// Shadow the root `convert` so the old report shape stays readable; every
/// number comes from the graph's own outputs and node detail.
fn convert(req: ConvertRequest) -> Result<ConvertReport, PixlError> {
    converted(req).map(|(r, _)| r)
}

fn render(req: ConvertRequest) -> (ConvertReport, Image) {
    converted(req).unwrap()
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn p(x: f32, y: f32) -> Point {
    Point { x, y }
}

fn circle(cx: f32, cy: f32, radius: f32) -> SpotShape {
    SpotShape::Circle {
        centre: p(cx, cy),
        radius,
    }
}

fn spot(shape: SpotShape, dx: f32, dy: f32, feather: f32) -> Spot {
    Spot {
        shape,
        source_offset: p(dx, dy),
        feather: Feather {
            radius: feather,
            edge: FeatherEdge::Extend,
        },
        refine: None,
        opacity: 1.0,
    }
}

/// The same steps with nothing to do: the reference render.
fn identity(r: &Retouch) -> Retouch {
    Retouch {
        space: r.space.clone(),
        steps: r
            .steps
            .iter()
            .map(|s| match s {
                RetouchStep::Clone(s) => RetouchStep::Clone(Spot {
                    opacity: 0.0,
                    ..s.clone()
                }),
                RetouchStep::Heal(s) => RetouchStep::Heal(Spot {
                    opacity: 0.0,
                    ..s.clone()
                }),
                RetouchStep::Patch { spot, feather } => RetouchStep::Patch {
                    spot: Spot {
                        opacity: 0.0,
                        ..spot.clone()
                    },
                    feather: *feather,
                },
                // A move has no opacity: its identity is an offset that
                // rounds to no pixels.
                RetouchStep::Move { shape, feather, .. } => RetouchStep::Move {
                    shape: shape.clone(),
                    offset: p(0.0, 0.0),
                    feather: *feather,
                },
                RetouchStep::Fill(c) => RetouchStep::Fill(ContentFill {
                    opacity: 0.0,
                    ..c.clone()
                }),
                RetouchStep::Remove(a) => RetouchStep::Remove(AiRemove {
                    opacity: 0.0,
                    ..a.clone()
                }),
                RetouchStep::RedEye(e) => RetouchStep::RedEye(RedEye {
                    desaturate: 0.0,
                    darken: 0.0,
                    ..e.clone()
                }),
                RetouchStep::PetEye(e) => RetouchStep::PetEye(PetEye {
                    amount: 0.0,
                    catchlights: Vec::new(),
                    ..e.clone()
                }),
            })
            .collect(),
    }
}

fn px16(img: &Image, x: u32, y: u32) -> Vec<u16> {
    let ch = img.channels as usize;
    let i = (y as usize * img.width as usize + x as usize) * ch * 2;
    img.data[i..i + ch * 2]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_ne_bytes([b[0], b[1]]))
        .collect()
}

fn largest_difference(a: &[u16], b: &[u16]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as i32 - *y as i32).abs())
        .max()
        .unwrap_or(0)
}

// ── Clone ────────────────────────────────────────────────────────────────────

#[test]
fn a_clone_is_its_sources_samples_and_nothing_else_moves() {
    let (w, h) = (400u32, 300u32);
    let png = textured(w, h);
    // A 30 px disc at (120, 150), copied from 160 px to the right.
    let retouch = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Clone(spot(
            circle(0.3, 0.5, 0.1),
            0.4,
            0.0,
            0.0,
        ))],
    };
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&retouch)),
        ..request(png.clone())
    });
    let (report, out) = render(ConvertRequest {
        retouch: Some(retouch),
        ..request(png)
    });
    let r = report.retouch.expect("a retouch report");
    let step = &r.steps[0];
    assert!(step.ran, "{}", step.line);
    let area = std::f64::consts::PI * 30.0 * 30.0;
    assert!(
        (step.pixels as f64 - area).abs() < 2.0 * std::f64::consts::PI * 30.0 + 4.0,
        "{} px for a disc of {area:.0}",
        step.pixels
    );
    let (mut inside, mut outside) = (0, 0);
    for y in 0..h {
        for x in 0..w {
            let d = (x as f64 + 0.5 - 120.0).hypot(y as f64 + 0.5 - 150.0);
            if d < 29.0 {
                assert_eq!(px16(&out, x, y), px16(&reference, x + 160, y), "({x}, {y})");
                inside += 1;
            } else if d > 31.0 {
                assert_eq!(px16(&out, x, y), px16(&reference, x, y), "({x}, {y})");
                outside += 1;
            }
        }
    }
    assert!(inside > 2500 && outside > 100_000);
}

#[test]
fn a_feathered_clone_blends_its_edge_and_leaves_alpha_alone() {
    let (w, h) = (320u32, 240u32);
    let png = png16(w, h, 4, |x, y| {
        [
            0.2 + 0.6 * noise(x, y, 0),
            0.2 + 0.6 * noise(x, y, 1),
            0.2 + 0.6 * noise(x, y, 2),
            0.3 + 0.7 * noise(x, y, 3),
        ]
    });
    let retouch = Retouch {
        space: GradeSpace::LinearWorking,
        steps: vec![RetouchStep::Clone(spot(
            circle(0.4, 0.5, 0.1),
            -0.25,
            0.1,
            0.02,
        ))],
    };
    let input = decode_png_bytes(&png);
    let (_, out) = render(ConvertRequest {
        retouch: Some(retouch),
        ..request(png)
    });
    assert_eq!(out.channels, 4);
    for y in 0..h {
        for x in 0..w {
            assert_eq!(
                px16(&out, x, y)[3],
                px16(&input, x, y)[3],
                "alpha at ({x}, {y})"
            );
        }
    }
}

// ── Heal ─────────────────────────────────────────────────────────────────────

/// A ramp in sRGB code values, per channel, and a dark blemish on it.
fn ramp(x: f64, y: f64, c: usize) -> f64 {
    0.15 + 0.5 * x / 400.0 + 0.2 * y / 300.0 + 0.05 * c as f64
}

fn blemished(x: f64, y: f64) -> [f64; 4] {
    let dark = (x - 140.0).hypot(y - 135.0) < 16.0;
    let k = if dark { 0.3 } else { 1.0 };
    [ramp(x, y, 0) * k, ramp(x, y, 1) * k, ramp(x, y, 2) * k, 1.0]
}

#[test]
fn a_heal_over_a_ramp_gives_back_the_ramp_and_a_clone_does_not() {
    let (w, h) = (400u32, 300u32);
    let clean = png16(w, h, 3, |x, y| {
        [ramp(x, y, 0), ramp(x, y, 1), ramp(x, y, 2), 1.0]
    });
    let dirty = png16(w, h, 3, blemished);
    // A 45 px heal feathered by 6 px — the feather's taps are a square 18 px
    // to a side of the pixel, so its coverage is exactly 1 out to 45 − 18√2
    // ≈ 19.5 px, past the 16 px blemish — from 120 px right and 30 px down:
    // a brighter part of the same ramp.
    let heal = spot(circle(0.35, 0.45, 0.15), 0.3, 0.1, 0.02);
    let retouch = |step: RetouchStep| Retouch {
        space: srgb(),
        steps: vec![step],
    };
    let (_, truth) = render(ConvertRequest {
        retouch: Some(identity(&retouch(RetouchStep::Heal(heal.clone())))),
        ..request(clean)
    });
    let (report, healed) = render(ConvertRequest {
        retouch: Some(retouch(RetouchStep::Heal(heal.clone()))),
        ..request(dirty.clone())
    });
    let step = &report.retouch.as_ref().unwrap().steps[0];
    let membrane = step.heal.clone().expect("a heal report");
    eprintln!("{}", step.line);
    assert!(membrane.converged, "{membrane:?}");
    assert!(membrane.ring_pixels > 100);
    // The membrane is a constant on a ramp: the heal is the clean ramp,
    // to the rounding of the moves in and out of sRGB.
    let mut worst = 0;
    for y in 0..h {
        for x in 0..w {
            worst = worst.max(largest_difference(
                &px16(&healed, x, y),
                &px16(&truth, x, y),
            ));
        }
    }
    assert!(
        worst <= 1,
        "the healed frame is {worst} codes from the clean ramp"
    );

    // A clone of the same spot carries the source's brightness in with it.
    let (_, cloned) = render(ConvertRequest {
        retouch: Some(retouch(RetouchStep::Clone(heal))),
        ..request(dirty)
    });
    let step_at_centre = largest_difference(&px16(&cloned, 140, 135), &px16(&truth, 140, 135));
    assert!(
        step_at_centre > (0.1 * 65535.0) as i32,
        "the clone differs from the ramp by only {step_at_centre} codes"
    );
}

#[test]
fn a_heal_reaching_the_frame_edge_takes_its_colour_from_the_sides_it_has() {
    // A blemish on the left edge: the membrane has no ring there, and the
    // reflecting edge still gives back the ramp.
    let (w, h) = (400u32, 300u32);
    let clean = png16(w, h, 3, |x, y| {
        [ramp(x, y, 0), ramp(x, y, 1), ramp(x, y, 2), 1.0]
    });
    let dirty = png16(w, h, 3, |x, y| {
        let k = if x.hypot(y - 150.0) < 20.0 { 0.2 } else { 1.0 };
        [ramp(x, y, 0) * k, ramp(x, y, 1) * k, ramp(x, y, 2) * k, 1.0]
    });
    let heal = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Heal(spot(
            circle(0.0, 0.5, 0.09),
            0.2,
            0.0,
            0.0,
        ))],
    };
    let (_, truth) = render(ConvertRequest {
        retouch: Some(identity(&heal)),
        ..request(clean)
    });
    let (report, healed) = render(ConvertRequest {
        retouch: Some(heal),
        ..request(dirty)
    });
    assert!(
        report.retouch.unwrap().steps[0]
            .heal
            .clone()
            .unwrap()
            .converged
    );
    let mut worst = 0;
    for y in 100..200 {
        for x in 0..60 {
            worst = worst.max(largest_difference(
                &px16(&healed, x, y),
                &px16(&truth, x, y),
            ));
        }
    }
    assert!(
        worst <= 1,
        "{worst} codes from the ramp at the frame's edge"
    );
}

#[test]
fn a_heal_along_a_stroke_takes_a_wire_off_a_ramp() {
    // A 3 px dark wire from (40, 60) to (360, 240), healed along a stroke
    // from 20 px to its side.
    let (w, h) = (400u32, 300u32);
    let wire = |x: f64, y: f64| {
        let (vx, vy) = (320.0, 180.0);
        let t = (((x - 40.0) * vx + (y - 60.0) * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0);
        (x - 40.0 - t * vx).hypot(y - 60.0 - t * vy) < 1.5
    };
    let clean = png16(w, h, 3, |x, y| {
        [ramp(x, y, 0), ramp(x, y, 1), ramp(x, y, 2), 1.0]
    });
    let dirty = png16(w, h, 3, |x, y| {
        let k = if wire(x, y) { 0.4 } else { 1.0 };
        [ramp(x, y, 0) * k, ramp(x, y, 1) * k, ramp(x, y, 2) * k, 1.0]
    });
    let heal = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Heal(spot(
            SpotShape::Stroke {
                points: vec![p(0.1, 0.2), p(0.5, 0.5), p(0.9, 0.8)],
                radius: 0.02,
            },
            -10.0 / 400.0,
            17.0 / 300.0,
            0.0,
        ))],
    };
    let (_, truth) = render(ConvertRequest {
        retouch: Some(identity(&heal)),
        ..request(clean)
    });
    let (report, healed) = render(ConvertRequest {
        retouch: Some(heal),
        ..request(dirty)
    });
    let step = &report.retouch.unwrap().steps[0];
    eprintln!("{}", step.line);
    assert!(step.heal.clone().unwrap().converged);
    let mut worst = 0;
    for y in 0..h {
        for x in 0..w {
            worst = worst.max(largest_difference(
                &px16(&healed, x, y),
                &px16(&truth, x, y),
            ));
        }
    }
    assert!(worst <= 1, "the wire left {worst} codes");
}

#[test]
fn a_retouch_runs_on_an_hdr_master_in_its_working_space() {
    let pq = fixture("pq_test.heic");
    let clone = Retouch {
        space: GradeSpace::LinearWorking,
        steps: vec![RetouchStep::Clone(spot(
            circle(0.3, 0.5, 0.1),
            0.3,
            0.0,
            0.0,
        ))],
    };
    let hdr_request = |r: Retouch| ConvertRequest {
        source: Source::Path(pq.clone()),
        input: InputFormat::Heif,
        hdr: Some(HdrWorking {
            reference_white_nits: 203.0,
            peak_nits: 1000.0,
            limit: HdrLimit::Clip,
        }),
        metadata: MetadataPolicy {
            exif: false,
            icc: true,
            xmp: false,
            iptc: false,
        },
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        retouch: Some(r),
        ..request(Vec::new())
    };
    let (_, reference) = render(hdr_request(identity(&clone)));
    let (report, out) = render(hdr_request(clone));
    assert!(report.retouch.unwrap().steps[0].ran);
    assert!(
        report.colour.light_level.is_some(),
        "the output is still HDR"
    );
    let (w, h) = (out.width, out.height);
    let r = 0.1 * w.min(h) as f64;
    let (cx, cy, dx) = (
        0.3 * w as f64,
        0.5 * h as f64,
        (0.3 * w as f64).round() as u32,
    );
    for y in 0..h {
        for x in 0..w {
            let d = (x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy);
            if d < r - 1.0 {
                assert_eq!(px16(&out, x, y), px16(&reference, x + dx, y), "({x}, {y})");
            } else if d > r + 1.0 {
                assert_eq!(px16(&out, x, y), px16(&reference, x, y), "({x}, {y})");
            }
        }
    }
}

#[test]
fn a_cancel_stops_a_long_retouch_between_steps() {
    // Forty 480 px heals on a textured frame; the token is cancelled once one
    // has had time to run, on whatever machine and beside whatever else.
    let png = textured(1600, 1200);
    let heals = |n: usize, cancel: Option<std::sync::Arc<CancelToken>>| {
        convert(ConvertRequest {
            retouch: Some(Retouch {
                space: srgb(),
                steps: vec![RetouchStep::Heal(spot(circle(0.25, 0.5, 0.4), 0.3875, 0.0, 0.0)); n],
            }),
            threads: 2,
            limits: None,
            cancel,
            ..request(png.clone())
        })
    };
    let started = std::time::Instant::now();
    heals(1, None).expect("one heal");
    let one = started.elapsed();
    let token = CancelToken::new();
    let later = token.clone();
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(one);
        later.cancel();
    });
    let started = std::time::Instant::now();
    let result = heals(40, Some(token));
    canceller.join().unwrap();
    match result {
        Err(PixlError::Cancelled { stage }) => assert_eq!(stage, "retouch"),
        other => panic!("expected a cancel, got {:?}", other.map(|r| r.retouch)),
    }
    assert!(
        started.elapsed() < 4 * one,
        "{:?}, one heal {one:?}",
        started.elapsed()
    );
}

// ── Eyes ─────────────────────────────────────────────────────────────────────

fn eye(x: f64, y: f64) -> [f64; 4] {
    let d = (x - 150.0).hypot(y - 100.0);
    let catchlight = (x - 145.0).abs() < 2.0 && (y - 96.0).abs() < 2.0;
    if catchlight {
        [1.0, 1.0, 1.0, 1.0]
    } else if d < 20.0 {
        [0.85, 0.12, 0.1, 1.0]
    } else {
        [0.8, 0.6, 0.5, 1.0]
    }
}

fn pupil(radius: f32) -> Ellipse {
    Ellipse {
        centre: p(0.5, 0.5),
        radius_x: radius,
        radius_y: radius * 0.9,
        rotate_degrees: 20.0,
    }
}

#[test]
fn red_eye_takes_the_red_out_of_the_pupil_and_touches_nothing_else() {
    let png = png16(300, 200, 3, eye);
    let retouch = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::RedEye(RedEye {
            pupils: vec![pupil(0.09)],
            feather: Feather::NONE,
            refine: None,
            desaturate: 1.0,
            darken: 0.5,
        })],
    };
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&retouch)),
        ..request(png.clone())
    });
    let (report, out) = render(ConvertRequest {
        retouch: Some(retouch),
        ..request(png)
    });
    assert!(report.retouch.unwrap().steps[0].ran);
    let code = |v: f64| (v * 65535.0).round() as i32;
    // Red to the mean of green and blue, then everything halved.
    let want = [0.11 * 0.5, 0.12 * 0.5, 0.1 * 0.5].map(code);
    let got: Vec<i32> = px16(&out, 155, 105).iter().map(|&v| v as i32).collect();
    for c in 0..3 {
        assert!(
            (got[c] - want[c]).abs() <= 2,
            "channel {c}: {} vs {}",
            got[c],
            want[c]
        );
    }
    // The catchlight has no red excess: only the darkening moves it.
    let white: Vec<i32> = px16(&out, 145, 96).iter().map(|&v| v as i32).collect();
    assert!(
        white.iter().all(|&v| (v - code(0.5)).abs() <= 2),
        "{white:?}"
    );
    // Outside the ellipse (at most 18 px across here), nothing moved.
    for y in 0..200u32 {
        for x in 0..300u32 {
            if (x as f64 + 0.5 - 150.0).hypot(y as f64 + 0.5 - 100.0) > 19.0 {
                assert_eq!(px16(&out, x, y), px16(&reference, x, y), "({x}, {y})");
            }
        }
    }
}

#[test]
fn pet_eye_pulls_the_shine_to_the_named_level_on_colour_and_grey() {
    for ch in [3u8, 1] {
        let png = png16(300, 200, ch, |x, y| {
            if (x - 150.0).hypot(y - 100.0) < 20.0 {
                [0.6, 0.9, 0.3, 1.0]
            } else {
                [0.4, 0.4, 0.4, 1.0]
            }
        });
        let space = if ch == 1 {
            GradeSpace::LinearWorking
        } else {
            srgb()
        };
        let (report, out) = render(ConvertRequest {
            retouch: Some(Retouch {
                space,
                steps: vec![RetouchStep::PetEye(PetEye {
                    pupils: vec![pupil(0.09)],
                    feather: Feather::NONE,
                    refine: None,
                    amount: 1.0,
                    pupil_level: 0.05,
                    catchlights: Vec::new(),
                })],
            }),
            ..request(png)
        });
        assert!(report.retouch.unwrap().steps[0].ran);
        let got = px16(&out, 150, 100);
        assert_eq!(got.len(), ch as usize);
        if ch == 3 {
            // In sRGB code values.
            assert!(got.iter().all(|&v| (v as i32 - 3277).abs() <= 2), "{got:?}");
        } else {
            // Linear 0.05, through the sRGB curve the grey file carries.
            let want = (1.055 * 0.05f64.powf(1.0 / 2.4) - 0.055) * 65535.0;
            assert!((got[0] as f64 - want).abs() <= 2.0, "{got:?} vs {want}");
        }
    }
}

fn catchlight(cx: f32, cy: f32, radius: f32, level: f32, feather: f32) -> Catchlight {
    Catchlight {
        centre: p(cx, cy),
        radius,
        level,
        feather: Feather {
            radius: feather,
            edge: FeatherEdge::Zero,
        },
    }
}

fn pet_eye(amount: f32, catchlights: Vec<Catchlight>) -> Retouch {
    Retouch {
        space: srgb(),
        steps: vec![RetouchStep::PetEye(PetEye {
            pupils: vec![pupil(0.09)],
            feather: Feather::NONE,
            refine: None,
            amount,
            pupil_level: 0.05,
            catchlights,
        })],
    }
}

/// A catchlight is a disc of its level painted where the caller put it,
/// after the pupil is filled: on the pupil, across its edge or beside it.
#[test]
fn a_catchlight_is_painted_where_the_caller_put_it_after_the_pupil_is_filled() {
    let png = png16(300, 200, 3, eye);
    let code = |v: f64| (v * 65535.0).round() as i32;
    let near = |got: &[u16], want: f64| got.iter().all(|&v| (v as i32 - code(want)).abs() <= 2);
    // On the pupil (hard, 5 px), and on the skin (feathered: 10 px, 2 px).
    let lights = vec![
        catchlight(145.0 / 300.0, 96.0 / 200.0, 0.025, 0.9, 0.0),
        catchlight(60.0 / 300.0, 150.0 / 200.0, 0.05, 1.0, 0.01),
    ];
    let (_, plain) = render(ConvertRequest {
        retouch: Some(pet_eye(1.0, Vec::new())),
        ..request(png.clone())
    });
    let (report, out) = render(ConvertRequest {
        retouch: Some(pet_eye(1.0, lights.clone())),
        ..request(png.clone())
    });
    let step = &report.retouch.as_ref().unwrap().steps[0];
    assert!(
        step.ran && step.line.contains("2 catchlight(s)"),
        "{}",
        step.line
    );
    // The first is its level where it covers, on the filled pupil…
    assert!(near(&px16(&out, 145, 96), 0.9), "{:?}", px16(&out, 145, 96));
    assert!(near(&px16(&out, 142, 94), 0.9));
    // …and the pupil beside it is the pupil's level, the old shine gone.
    assert!(
        near(&px16(&out, 155, 105), 0.05),
        "{:?}",
        px16(&out, 155, 105)
    );
    // The second, on the skin: exactly its level inside the feather, between
    // the skin and it across the edge.
    assert_eq!(px16(&out, 60, 150), vec![65535; 3]);
    let edge = px16(&out, 70, 150);
    let skin = px16(&plain, 70, 150);
    assert!(
        edge.iter().zip(&skin).all(|(&e, &s)| e > s && e < 65535),
        "{edge:?} against {skin:?}"
    );
    // Everything a catchlight does not reach is the render without them
    // (the feather is three box passes: 6 px along each axis, so up to
    // 6√2 px past the disc on a diagonal).
    let reached = |x: u32, y: u32| {
        let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
        (fx - 145.0).hypot(fy - 96.0) < 6.0 || (fx - 60.0).hypot(fy - 150.0) < 20.0
    };
    let mut painted = 0u64;
    for y in 0..200u32 {
        for x in 0..300u32 {
            if !reached(x, y) {
                assert_eq!(px16(&out, x, y), px16(&plain, x, y), "({x}, {y})");
            } else if px16(&out, x, y) != px16(&plain, x, y) {
                painted += 1;
            }
        }
    }
    assert!(painted > 300, "{painted}");
    // The report counts the pupil's pixels and the catchlights' beside it.
    // (The graph's Retouch detail line carries the pixel count; the
    // structured bounds the old report had are not in the detail string.)
    let pupil_only = convert(ConvertRequest {
        retouch: Some(pet_eye(1.0, Vec::new())),
        ..request(png.clone())
    })
    .unwrap()
    .retouch
    .unwrap()
    .steps[0]
        .clone();
    assert!(step.pixels > pupil_only.pixels + 300, "{}", step.pixels);
    // The far catchlight at (60, 150) is painted: its pixel is white.
    assert_eq!(px16(&out, 60, 150), vec![65535; 3]);

    // With amount 0 the pupil is left as it is and the catchlights still
    // run: the step is not an identity.
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&pet_eye(1.0, Vec::new()))),
        ..request(png.clone())
    });
    let (report, out) = render(ConvertRequest {
        retouch: Some(pet_eye(0.0, lights)),
        ..request(png.clone())
    });
    assert!(report.retouch.unwrap().steps[0].ran);
    assert!(near(&px16(&out, 145, 96), 0.9));
    assert_eq!(px16(&out, 155, 105), px16(&reference, 155, 105));

    // On grey, in linear light, above white: the output clips it.
    let grey = png16(300, 200, 1, eye);
    let (_, out) = render(ConvertRequest {
        retouch: Some(Retouch {
            space: GradeSpace::LinearWorking,
            ..pet_eye(1.0, vec![catchlight(0.5, 0.5, 0.02, 0.5, 0.0)])
        }),
        ..request(grey.clone())
    });
    let want = (1.055 * 0.5f64.powf(1.0 / 2.4) - 0.055) * 65535.0;
    let got = px16(&out, 150, 100);
    assert!((got[0] as f64 - want).abs() <= 2.0, "{got:?} vs {want}");
    let (_, out) = render(ConvertRequest {
        retouch: Some(Retouch {
            space: GradeSpace::LinearWorking,
            ..pet_eye(1.0, vec![catchlight(0.5, 0.5, 0.02, 3.0, 0.0)])
        }),
        ..request(grey)
    });
    assert_eq!(px16(&out, 150, 100), vec![65535]);
}

/// A catchlight above white stays above white where the pipeline has
/// headroom.
#[test]
fn a_catchlight_above_white_reaches_the_headroom_of_an_hdr_master() {
    let pq = fixture("pq_test.heic");
    let run = |level: f32| {
        convert(ConvertRequest {
            source: Source::Path(pq.clone()),
            input: InputFormat::Heif,
            hdr: Some(HdrWorking {
                reference_white_nits: 203.0,
                peak_nits: 1000.0,
                limit: HdrLimit::Clip,
            }),
            metadata: MetadataPolicy {
                exif: false,
                icc: true,
                xmp: false,
                iptc: false,
            },
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: None,
            },
            retouch: Some(Retouch {
                space: GradeSpace::LinearWorking,
                ..pet_eye(1.0, vec![catchlight(0.5, 0.5, 0.05, level, 0.0)])
            }),
            ..request(Vec::new())
        })
        .unwrap()
        .colour
        .light_level
        .expect("the output is HDR")
        .max_cll_nits
    };
    // 4 × the 203 cd/m² white is 812 cd/m²; 0.02 × is 4.
    let bright = run(4.0);
    assert!((bright - 812.0).abs() < 2.0, "{bright}");
    assert!(run(0.02) < 700.0);
}

/// A step with catchlights over a region is the full render cut: a
/// catchlight straddling the region's edge, one outside it, and a region
/// that only a catchlight reaches.
#[test]
fn a_region_with_catchlights_is_the_full_render_cut_at_any_thread_count() {
    let png = textured(480, 360);
    let retouch = Retouch {
        space: srgb(),
        steps: vec![
            RetouchStep::PetEye(PetEye {
                pupils: vec![Ellipse {
                    centre: p(0.45, 0.45),
                    radius_x: 0.08,
                    radius_y: 0.06,
                    rotate_degrees: 30.0,
                }],
                feather: Feather {
                    radius: 0.01,
                    edge: FeatherEdge::Zero,
                },
                refine: None,
                amount: 0.8,
                pupil_level: 0.05,
                catchlights: vec![
                    // On the pupil, across the region's left edge.
                    catchlight(160.0 / 480.0, 150.0 / 360.0, 0.03, 0.9, 0.01),
                    // Over the first, half as bright: order matters.
                    catchlight(165.0 / 480.0, 152.0 / 360.0, 0.015, 0.4, 0.0),
                    // Far from the pupil.
                    catchlight(0.9, 0.9, 0.04, 0.8, 0.02),
                ],
            }),
            // Reads what the catchlight painted.
            RetouchStep::Clone(spot(circle(0.5, 0.5, 0.04), -0.16, -0.08, 0.005)),
        ],
    };
    let (_, full) = render(ConvertRequest {
        retouch: Some(retouch.clone()),
        threads: 1,
        limits: None,
        ..request(png.clone())
    });
    let (_, threaded) = render(ConvertRequest {
        retouch: Some(retouch.clone()),
        threads: 7,
        limits: None,
        ..request(png.clone())
    });
    assert_eq!(full.data, threaded.data);
    for (region, ran) in [
        ((160u32, 120u32, 120u32, 90u32), [true, true]),
        // Only the far catchlight reaches this one.
        ((400, 300, 80, 60), [true, false]),
        // Nothing does.
        ((0, 0, 60, 40), [false, false]),
    ] {
        let (report, part) = render(ConvertRequest {
            retouch: Some(retouch.clone()),
            region: Some(Region {
                x: region.0,
                y: region.1,
                width: region.2,
                height: region.3,
                margin: 0,
            }),
            ..request(png.clone())
        });
        let did: Vec<bool> = report
            .retouch
            .unwrap()
            .steps
            .iter()
            .map(|s| s.ran)
            .collect();
        assert_eq!(did, ran, "{region:?}");
        region_matches(&full, &part, region, &format!("{region:?}"));
    }
}

#[test]
fn a_catchlight_is_refused_by_the_field_that_is_wrong() {
    let png = textured(200, 100);
    let with = |c: Vec<Catchlight>| {
        field_of(refused(ConvertRequest {
            retouch: Some(pet_eye(1.0, c)),
            ..request(png.clone())
        }))
    };
    let ok = catchlight(0.5, 0.5, 0.02, 0.9, 0.0);
    assert_eq!(with(vec![ok; 33]), "retouch.steps[0].catchlights");
    assert_eq!(
        with(vec![ok, Catchlight { radius: 0.0, ..ok }]),
        "retouch.steps[0].catchlights[1].radius"
    );
    assert_eq!(
        with(vec![Catchlight {
            centre: p(1.5, 0.5),
            ..ok
        }]),
        "retouch.steps[0].catchlights[0].centre.x"
    );
    for level in [-0.1, 16.5, f32::NAN] {
        assert_eq!(
            with(vec![Catchlight { level, ..ok }]),
            "retouch.steps[0].catchlights[0].level"
        );
    }
    assert_eq!(
        with(vec![Catchlight {
            feather: Feather {
                radius: 0.6,
                edge: FeatherEdge::Zero
            },
            ..ok
        }]),
        "retouch.steps[0].catchlights[0].feather.radius"
    );
}

// ── Regions and threads ──────────────────────────────────────────────────────

/// Steps chained through each other's sources, around a region at
/// (160, 120) 120 × 90 of a 480 × 360 frame.
fn chained() -> Retouch {
    Retouch {
        space: srgb(),
        steps: vec![
            // Writes the second step's source, from the bottom right.
            RetouchStep::Clone(spot(circle(0.8, 0.45, 0.05), 0.0, 0.35, 0.01)),
            // Heals inside the region from far outside its context.
            RetouchStep::Heal(spot(circle(0.4, 0.45, 0.06), 0.4, 0.0, 0.01)),
            // Far away and read by nothing the region needs.
            RetouchStep::RedEye(RedEye {
                pupils: vec![Ellipse {
                    centre: p(0.1, 0.1),
                    radius_x: 0.03,
                    radius_y: 0.03,
                    rotate_degrees: 0.0,
                }],
                feather: Feather::NONE,
                refine: None,
                desaturate: 1.0,
                darken: 0.2,
            }),
            // Straddles the region's edge.
            RetouchStep::Clone(spot(circle(0.33, 0.32, 0.04), -0.2, 0.3, 0.005)),
        ],
    }
}

fn region_matches(full: &Image, part: &Image, (x, y, w, h): (u32, u32, u32, u32), what: &str) {
    assert_eq!((part.width, part.height), (w, h), "{what}");
    for row in 0..h {
        for col in 0..w {
            assert_eq!(
                px16(part, col, row),
                px16(full, x + col, y + row),
                "{what}: ({}, {})",
                x + col,
                y + row
            );
        }
    }
}

#[test]
fn a_region_is_the_full_render_cut_even_where_its_sources_lie_outside() {
    let png = textured(480, 360);
    let region = (160u32, 120u32, 120u32, 90u32);
    let (full_report, full) = render(ConvertRequest {
        retouch: Some(chained()),
        ..request(png.clone())
    });
    assert!(full_report.retouch.unwrap().steps.iter().all(|s| s.ran));
    let (report, part) = render(ConvertRequest {
        retouch: Some(chained()),
        region: Some(Region {
            x: region.0,
            y: region.1,
            width: region.2,
            height: region.3,
            margin: 0,
        }),
        ..request(png.clone())
    });
    let ran: Vec<bool> = report
        .retouch
        .unwrap()
        .steps
        .iter()
        .map(|s| s.ran)
        .collect();
    assert_eq!(ran, vec![true, true, false, true]);
    region_matches(&full, &part, region, "chained");
}

/// Every method a retouch step can refine its hole with (Pass 127b).
fn refines() -> [Refine; 4] {
    [
        Refine::Guided(GuidedRefine {
            radius: 0.01,
            epsilon: 1e-3,
            guide: RefineGuide::Colour,
        }),
        Refine::EdgeSnap(EdgeSnap { distance: 0.01 }),
        Refine::BilateralSolver(BilateralSolver {
            sigma_spatial: 0.01,
            sigma_luma: 0.1,
            sigma_chroma: 0.1,
            lambda: 128.0,
            iterations: 10,
        }),
        Refine::Matting(Matting {
            band: 0.01,
            epsilon: 1e-7,
            iterations: 20,
        }),
    ]
}

/// `chained()` with every step's hole refined by `r`.
fn chained_refined(r: Refine) -> Retouch {
    let mut retouch = chained();
    for step in &mut retouch.steps {
        match step {
            RetouchStep::Clone(s) | RetouchStep::Heal(s) => s.refine = Some(r),
            RetouchStep::RedEye(e) => e.refine = Some(r),
            _ => unreachable!("chained() holds clones, a heal and a red eye"),
        }
    }
    retouch
}

/// Dark noise left of x = 120, flat light grey right of it.
fn stepped(x: f64, y: f64) -> [f64; 4] {
    if x < 120.0 {
        let v = 0.15 + 0.1 * noise(x, y, 0);
        [v, v, v, 1.0]
    } else {
        [0.8, 0.8, 0.8, 1.0]
    }
}

#[test]
fn a_refined_hole_snaps_to_the_pictures_edge() {
    // A clone whose disc crosses a hard edge by about 6 px: unrefined it
    // writes the dark source over the light side; snapped to the edge it
    // leaves the light side alone and still clones the dark one.
    let png = png16(240, 160, 3, stepped);
    let (_, original) = render(request(png.clone()));
    let clone = |refine| {
        let mut s = spot(circle(0.46, 0.5, 0.1), -0.25, 0.0, 0.0);
        s.refine = refine;
        Retouch {
            space: srgb(),
            steps: vec![RetouchStep::Clone(s)],
        }
    };
    let light_changed = |img: &Image| {
        (0..160)
            .flat_map(|y| (120..240).map(move |x| (x, y)))
            .filter(|&(x, y)| px16(img, x, y) != px16(&original, x, y))
            .count()
    };
    let dark_changed = |img: &Image| {
        (0..160)
            .flat_map(|y| (0..120).map(move |x| (x, y)))
            .filter(|&(x, y)| px16(img, x, y) != px16(&original, x, y))
            .count()
    };
    let (_, plain) = render(ConvertRequest {
        retouch: Some(clone(None)),
        ..request(png.clone())
    });
    assert!(light_changed(&plain) > 40, "{}", light_changed(&plain));
    let (report, snapped) = render(ConvertRequest {
        retouch: Some(clone(Some(Refine::EdgeSnap(EdgeSnap { distance: 0.05 })))),
        ..request(png.clone())
    });
    assert_eq!(light_changed(&snapped), 0);
    assert!(dark_changed(&snapped) > 200, "{}", dark_changed(&snapped));
    let step = &report.retouch.unwrap().steps[0];
    assert!(
        step.line
            .contains("refine: snapped to the colour edges within 8 px"),
        "{}",
        step.line
    );
}

#[test]
fn a_region_with_refined_holes_is_the_full_render_cut_at_any_thread_count() {
    let png = textured(480, 360);
    let region = (160u32, 120u32, 120u32, 90u32);
    for r in refines() {
        let (_, full) = render(ConvertRequest {
            retouch: Some(chained_refined(r)),
            threads: 4,
            ..request(png.clone())
        });
        let (_, one) = render(ConvertRequest {
            retouch: Some(chained_refined(r)),
            threads: 1,
            ..request(png.clone())
        });
        assert_eq!(one.data, full.data, "{r:?}: one thread");
        let (report, part) = render(ConvertRequest {
            retouch: Some(chained_refined(r)),
            region: Some(Region {
                x: region.0,
                y: region.1,
                width: region.2,
                height: region.3,
                margin: 0,
            }),
            ..request(png.clone())
        });
        let ran: Vec<bool> = report
            .retouch
            .unwrap()
            .steps
            .iter()
            .map(|s| s.ran)
            .collect();
        assert_eq!(ran, vec![true, true, false, true], "{r:?}");
        region_matches(&full, &part, region, &format!("{r:?}"));
    }
}

#[test]
fn a_region_through_a_lens_and_a_retouch_is_the_full_render_cut() {
    let png = textured(480, 360);
    let lens = LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.04 },
            geometry: LensGeometry {
                centre: p(0.5, 0.5),
                unit: RadiusUnit::HalfDiagonal,
            },
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: None,
        outside: Some(Outside::Crop),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    };
    let (full_report, full) = render(ConvertRequest {
        lens: Some(lens.clone()),
        retouch: Some(chained()),
        ..request(png.clone())
    });
    let (fw, fh) = (full_report.frame_width, full_report.frame_height);
    let region = (fw / 3, fh / 3, fw / 4, fh / 4);
    let (_, part) = render(ConvertRequest {
        lens: Some(lens),
        retouch: Some(chained()),
        region: Some(Region {
            x: region.0,
            y: region.1,
            width: region.2,
            height: region.3,
            margin: 0,
        }),
        ..request(png)
    });
    region_matches(&full, &part, region, "through the lens");
}

#[test]
fn the_thread_count_changes_no_sample() {
    let png = textured(600, 400);
    let mut retouch = chained();
    // A heal big enough to be solved on several threads.
    retouch.steps.push(RetouchStep::Heal(spot(
        circle(0.3, 0.5, 0.2),
        0.45,
        0.0,
        0.01,
    )));
    let run = |threads| {
        render(ConvertRequest {
            retouch: Some(retouch.clone()),
            threads,
            limits: None,
            ..request(png.clone())
        })
    };
    let (a_report, a) = run(1);
    let (b_report, b) = run(7);
    assert_eq!(a.data, b.data);
    assert_eq!(a_report.retouch, b_report.retouch);
    let big = a_report.retouch.unwrap().steps[4].heal.clone().unwrap();
    eprintln!("big heal: {big:?}");
    assert!(big.converged);
}

#[test]
fn a_step_at_its_identity_changes_nothing_and_says_so() {
    let png = textured(300, 200);
    let one = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Clone(spot(
            circle(0.3, 0.5, 0.1),
            0.3,
            0.0,
            0.01,
        ))],
    };
    let mut padded = one.clone();
    // An offset that rounds to no pixels, and an opacity of 0.
    padded.steps.push(RetouchStep::Heal(spot(
        circle(0.5, 0.5, 0.1),
        0.001,
        0.001,
        0.0,
    )));
    padded.steps.push(RetouchStep::Clone(Spot {
        opacity: 0.0,
        ..spot(circle(0.6, 0.5, 0.1), 0.2, 0.0, 0.0)
    }));
    let (_, a) = render(ConvertRequest {
        retouch: Some(one),
        ..request(png.clone())
    });
    let (report, b) = render(ConvertRequest {
        retouch: Some(padded),
        ..request(png)
    });
    assert_eq!(a.data, b.data);
    let steps = report.retouch.unwrap().steps;
    assert!(
        !steps[1].ran && steps[1].line.contains("no pixels"),
        "{}",
        steps[1].line
    );
    assert!(
        !steps[2].ran && steps[2].line.contains("opacity 0"),
        "{}",
        steps[2].line
    );
}

#[test]
fn a_heal_whose_refine_selects_nothing_is_an_identity_step_reported_with_no_pixels() {
    // E60. A 4.8 px disc snapped at 8 px: EdgeSnap's inside seeds are the
    // disc shrunk by 8 px, which is empty, so the band is flooded from
    // outside and the refined hole is empty. The step is an identity
    // (no sample touched), not a refusal, and says so; at any thread count.
    let png = textured(240, 160);
    let mut heal = spot(circle(0.5, 0.5, 0.03), 0.3, 0.0, 0.0);
    heal.refine = Some(Refine::EdgeSnap(EdgeSnap { distance: 0.05 }));
    let retouch = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Heal(heal)],
    };
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&retouch)),
        ..request(png.clone())
    });
    let mut reports = Vec::new();
    for threads in [1u32, 8] {
        let (report, out) = render(ConvertRequest {
            retouch: Some(retouch.clone()),
            threads,
            ..request(png.clone())
        });
        assert_eq!(out.data, reference.data, "threads {threads}");
        let step = report.retouch.unwrap().steps[0].clone();
        assert!(step.ran, "{}", step.line);
        assert_eq!(step.pixels, 0, "{}", step.line);
        assert_eq!(step.heal, None);
        assert!(step.line.contains("selected nothing"), "{}", step.line);
        reports.push(step);
    }
    assert_eq!(reports[0], reports[1]);

    // The same snap on a disc wide enough to keep a core still heals.
    let mut wide = spot(circle(0.5, 0.5, 0.15), 0.3, 0.0, 0.0);
    wide.refine = Some(Refine::EdgeSnap(EdgeSnap { distance: 0.05 }));
    let (report, _) = render(ConvertRequest {
        retouch: Some(Retouch {
            space: srgb(),
            steps: vec![RetouchStep::Heal(wide)],
        }),
        ..request(png)
    });
    let step = &report.retouch.unwrap().steps[0];
    assert!(step.pixels > 0 && step.heal.is_some(), "{}", step.line);
}

#[test]
fn identity_steps_still_name_invalid_fields_and_skip_capability_refusals() {
    let png = textured(240, 160);
    // An opacity-0 clone whose source leaves the frame is refused by
    // source_offset: geometry.md states that refusal without an identity
    // exception (the field value is invalid whatever the opacity).
    let bad_source = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Clone(Spot {
            opacity: 0.0,
            ..spot(circle(0.95, 0.5, 0.05), 0.2, 0.0, 0.0)
        })],
    };
    let e = refused(ConvertRequest {
        retouch: Some(bad_source),
        ..request(png.clone())
    });
    assert_eq!(field_of(e), "retouch.steps[0].source_offset");
    // An identity red eye on grey does nothing and is reported, not
    // refused: the single-channel refusal is for a step that would act.
    let idle_eye = Retouch {
        space: GradeSpace::LinearWorking,
        steps: vec![RetouchStep::RedEye(RedEye {
            pupils: vec![pupil(0.1)],
            feather: Feather::NONE,
            refine: None,
            desaturate: 0.0,
            darken: 0.0,
        })],
    };
    let grey = png16(240, 160, 1, |_, _| [0.5, 0.0, 0.0, 0.0]);
    let (report, _) = render(ConvertRequest {
        retouch: Some(idle_eye),
        ..request(grey)
    });
    let step = &report.retouch.unwrap().steps[0];
    assert!(!step.ran && step.line.contains("not run"), "{}", step.line);
}

#[cfg(feature = "enhance")]
#[test]
fn a_remove_whose_refine_selects_nothing_is_an_identity_that_loads_no_model() {
    // E60 for Remove, as for Heal. The model path does not exist: the
    // step must not load it (or run it on an all-keep mask), and reports
    // pixels 0 with no remove report — in any build, enhance or not.
    let png = textured(240, 160);
    let model = InpainterRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: "no-such-model.onnx".into(),
            runtime_library: "no-such-runtime.so".into(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 1,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        }),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("image"),
        mask: MaskTensor {
            name: "mask".into(),
            layout: TensorLayout::Nchw,
            element: TensorElement::F32,
            hole: 1.0,
            keep: 0.0,
        },
        output: TensorSpec::nchw_rgb_unit("output"),
        size: SegmentSize::Fixed {
            width: 512,
            height: 512,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Lanczos3,
    };
    let retouch = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Remove(AiRemove {
            shape: circle(0.5, 0.5, 0.03),
            feather: Feather::NONE,
            refine: Some(Refine::EdgeSnap(EdgeSnap { distance: 0.05 })),
            opacity: 1.0,
            context: 1.0,
            model,
        })],
    };
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&retouch)),
        ..request(png.clone())
    });
    let (report, out) = render(ConvertRequest {
        retouch: Some(retouch),
        ..request(png)
    });
    assert_eq!(out.data, reference.data);
    let step = report.retouch.unwrap().steps[0].clone();
    assert!(step.ran, "{}", step.line);
    assert_eq!(step.pixels, 0, "{}", step.line);
    assert_eq!(step.remove, None);
    assert!(step.line.contains("selected nothing"), "{}", step.line);
}

// ── Content-aware fill ───────────────────────────────────────────────────────

fn fill_step(shape: SpotShape, feather: f32, seed: u64) -> RetouchStep {
    RetouchStep::Fill(ContentFill {
        shape,
        feather: Feather {
            radius: feather,
            edge: FeatherEdge::Extend,
        },
        refine: None,
        opacity: 1.0,
        source_area: None,
        patch: 7,
        iterations: 5,
        seed,
    })
}

fn fill_step_in(
    shape: SpotShape,
    feather: f32,
    seed: u64,
    source_area: Option<SpotShape>,
) -> RetouchStep {
    RetouchStep::Fill(ContentFill {
        shape,
        feather: Feather {
            radius: feather,
            edge: FeatherEdge::Extend,
        },
        refine: None,
        opacity: 1.0,
        source_area,
        patch: 7,
        iterations: 5,
        seed,
    })
}

/// Diagonal waves, period 14 px across and 28 down.
fn waves(x: f64, y: f64) -> f64 {
    0.5 + 0.3 * (std::f64::consts::TAU * (x + 0.5 * y) / 14.0).sin()
}

#[test]
fn a_fill_continues_the_pattern_around_it_and_touches_nothing_else() {
    let (w, h) = (320u32, 240u32);
    let clean = png16(w, h, 3, |x, y| {
        let v = waves(x, y);
        [v, v * 0.9, v * 0.8, 1.0]
    });
    // A dark object 18 px across, in the middle of the waves.
    let object = png16(w, h, 3, |x, y| {
        if (x - 150.0).hypot(y - 110.0) < 18.0 {
            [0.05, 0.05, 0.05, 1.0]
        } else {
            let v = waves(x, y);
            [v, v * 0.9, v * 0.8, 1.0]
        }
    });
    let fill = Retouch {
        space: srgb(),
        steps: vec![fill_step(
            circle(150.0 / 320.0, 110.0 / 240.0, 0.09),
            0.0,
            1,
        )],
    };
    let (_, truth) = render(ConvertRequest {
        retouch: Some(identity(&fill)),
        ..request(clean)
    });
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&fill)),
        ..request(object.clone())
    });
    let (report, filled) = render(ConvertRequest {
        retouch: Some(fill),
        ..request(object)
    });
    let step = &report.retouch.as_ref().unwrap().steps[0];
    eprintln!("{}", step.line);
    let f = step.fill.clone().expect("a fill report");
    assert!(f.levels >= 2, "{f:?}");
    assert!(
        report.loss.synthesised,
        "a fill invents what the hole holds"
    );
    // Inside the hole: the waves, not the object and not a blur.
    let r = 0.09 * 240.0;
    let (mut err, mut n) = (0f64, 0u32);
    for y in 0..h {
        for x in 0..w {
            let d = (x as f64 + 0.5 - 150.0).hypot(y as f64 + 0.5 - 110.0);
            if d < r - 1.0 {
                let (a, b) = (px16(&filled, x, y), px16(&truth, x, y));
                err += a
                    .iter()
                    .zip(&b)
                    .map(|(p, q)| (*p as f64 - *q as f64).abs())
                    .sum::<f64>()
                    / 3.0
                    / 65535.0;
                n += 1;
            } else if d > r + 1.0 {
                assert_eq!(px16(&filled, x, y), px16(&reference, x, y), "({x}, {y})");
            }
        }
    }
    let mean = err / n as f64;
    eprintln!("mean error in the hole {mean:.4} over {n} px (the object was 0.45 away)");
    assert!(mean < 0.03, "mean error {mean}");
}

#[test]
fn a_fill_is_its_seeds_at_any_thread_count() {
    let png = textured(400, 300);
    let fill = |seed| Retouch {
        space: srgb(),
        steps: vec![fill_step(
            SpotShape::Stroke {
                points: vec![p(0.3, 0.4), p(0.6, 0.55)],
                radius: 0.04,
            },
            0.01,
            seed,
        )],
    };
    let run = |seed, threads| {
        render(ConvertRequest {
            retouch: Some(fill(seed)),
            threads,
            limits: None,
            ..request(png.clone())
        })
    };
    let (a_report, a) = run(3, 1);
    let (b_report, b) = run(3, 7);
    assert_eq!(a.data, b.data);
    assert_eq!(a_report.retouch, b_report.retouch);
    let (_, c) = run(4, 7);
    assert_ne!(a.data, c.data, "another seed is another fill");
}

#[test]
fn a_region_with_a_fill_is_the_full_render_cut() {
    let png = textured(360, 240);
    let steps = Retouch {
        space: GradeSpace::LinearWorking,
        steps: vec![
            fill_step(circle(0.45, 0.5, 0.08), 0.01, 9),
            // A clone after it, reading from the filled area.
            RetouchStep::Clone(spot(circle(0.15, 0.2, 0.05), 0.3, 0.3, 0.0)),
        ],
    };
    let (_, full) = render(ConvertRequest {
        retouch: Some(steps.clone()),
        ..request(png.clone())
    });
    for (n, region) in [(140u32, 90u32, 60u32, 50u32), (20, 20, 70, 50)]
        .into_iter()
        .enumerate()
    {
        let (report, part) = render(ConvertRequest {
            retouch: Some(steps.clone()),
            region: Some(Region {
                x: region.0,
                y: region.1,
                width: region.2,
                height: region.3,
                margin: 0,
            }),
            ..request(png.clone())
        });
        assert!(report.retouch.unwrap().steps[0].ran, "region {n}");
        region_matches(&full, &part, region, &format!("region {n}"));
    }
}

// ── suggest_heal_source ──────────────────────────────────────────────────────

/// 8-bit noise in 40..200, with the neighbourhood of a spot at (180, 160)
/// copied to (+89, +133) — the candidate 4 radii out at 56.25° — raised by
/// `lift` codes, and the spot itself blacked out.
fn planted(lift: u8) -> Vec<u8> {
    let (w, h) = (600u32, 400u32);
    let at = |x: u32, y: u32, c: u64| 40 + (noise(x as f64, y as f64, c) * 160.0) as u8;
    let mut data = vec![0u8; (w * h * 3) as usize];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                data[((y * w + x) * 3 + c) as usize] = at(x, y, c as u64);
            }
        }
    }
    let original = data.clone();
    for y in 160 - 70..160 + 70u32 {
        for x in 180 - 70..180 + 70u32 {
            if (x as f64 + 0.5 - 180.0).hypot(y as f64 + 0.5 - 160.0) > 66.0 {
                continue;
            }
            for c in 0..3 {
                data[(((y + 133) * w + x + 89) * 3 + c) as usize] =
                    original[((y * w + x) * 3 + c) as usize] + lift;
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            if (x as f64 + 0.5 - 180.0).hypot(y as f64 + 0.5 - 160.0) < 38.0 {
                for c in 0..3 {
                    data[((y * w + x) * 3 + c) as usize] = 0;
                }
            }
        }
    }
    let img = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    };
    encode_png_tagged(&img)
}

fn suggest(png: Vec<u8>, score: HealSourceScore, threads: u32) -> HealSourceReport {
    let mut resources = Resources::empty();
    resources.files.insert("src".into(), Arc::new(png));
    let decode = Uid(1);
    let analysis = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input: InputFormat::Png,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: analysis,
                name: "heal_source".into(),
                kind: NodeKind::ImageAnalysis(ImageAnalysis {
                    analysis: ImageAnalysisKind::HealSource {
                        shape: circle(0.3, 0.4, 0.1),
                        feather: Feather::NONE,
                        refine: None,
                        score,
                    },
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: decode,
                }],
            },
        ],
        outputs: vec![Output {
            name: "analysis".into(),
            from: analysis,
        }],
    };
    let report = pixl_engine::graph::render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Measurement(m) => m.downcast_ref::<HealSourceReport>().unwrap().clone(),
        other => panic!("expected HealSourceReport, got {other:?}"),
    }
}

#[test]
fn suggest_heal_source_finds_the_planted_surroundings() {
    let exact = suggest(planted(0), HealSourceScore::Difference, 4);
    eprintln!("{exact:?}");
    assert_eq!((exact.offset_x_px, exact.offset_y_px), (89, 133));
    assert_eq!(exact.score, 0.0);
    assert_eq!((exact.frame_width, exact.frame_height), (600, 400));
    assert!(exact.candidates > 64 && exact.ring_pixels > 1000);
    // The normalised offset rounds back to the same pixels.
    assert_eq!((exact.source_offset.x as f64 * 600.0).round(), 89.0);
    assert_eq!((exact.source_offset.y as f64 * 400.0).round(), 133.0);

    // Brighter by 20 codes: its texture still matches exactly, which is
    // what a heal needs.
    let lifted = suggest(planted(20), HealSourceScore::Texture, 4);
    assert_eq!((lifted.offset_x_px, lifted.offset_y_px), (89, 133));
    assert!(lifted.score < 1e-10, "{}", lifted.score);
    // The same answer on one thread (timings aside).
    let one = suggest(planted(20), HealSourceScore::Texture, 1);
    assert_eq!(
        HealSourceReport {
            decode_ms: 0,
            search_ms: 0,
            ..one
        },
        HealSourceReport {
            decode_ms: 0,
            search_ms: 0,
            ..lifted
        }
    );
}

// ── Refusals ─────────────────────────────────────────────────────────────────

#[track_caller]
fn refused(req: ConvertRequest) -> PixlError {
    match convert(req) {
        Ok(_) => panic!("the request was not refused"),
        Err(e) => e,
    }
}

fn field_of(e: PixlError) -> String {
    match e {
        PixlError::InvalidRequest { field, .. } => field
            .strip_prefix("nodes[")
            .and_then(|rest| rest.find("].").map(|i| rest[i + 2..].to_string()))
            .unwrap_or(field),
        PixlError::Unsupported { detail, .. } if detail.contains("retouch.space") => {
            "retouch.space".into()
        }
        other => panic!("not an InvalidRequest: {other:?}"),
    }
}

#[test]
fn every_refusal_names_what_to_change() {
    let png = textured(200, 100);
    let one = |step: RetouchStep| Retouch {
        space: srgb(),
        steps: vec![step],
    };
    // A refine's numbers, by the step's field (Pass 127b).
    let mut snapped = spot(circle(0.5, 0.5, 0.1), 0.2, 0.0, 0.0);
    snapped.refine = Some(Refine::EdgeSnap(EdgeSnap { distance: 0.5 }));
    assert_eq!(
        field_of(refused(ConvertRequest {
            retouch: Some(one(RetouchStep::Heal(snapped))),
            ..request(png.clone())
        })),
        "retouch.steps[0].refine.EdgeSnap.distance"
    );
    // A source past the frame's right edge: a 10 px disc at x = 140 moved
    // 60 px right.
    let e = refused(ConvertRequest {
        retouch: Some(one(RetouchStep::Clone(spot(
            circle(0.7, 0.5, 0.1),
            0.3,
            0.0,
            0.0,
        )))),
        ..request(png.clone())
    });
    assert_eq!(field_of(e), "retouch.steps[0].source_offset");
    // A heal's ring counts: a 12.5 px disc at x = 50 covers pixels 37..63,
    // which 137 px to the right is 174..200 — a clone fits, and a heal,
    // which also reads the pixel on each side, does not.
    let moved = |heal: bool| {
        let s = spot(circle(0.25, 0.5, 0.125), 0.685, 0.0, 0.0);
        one(if heal {
            RetouchStep::Heal(s)
        } else {
            RetouchStep::Clone(s)
        })
    };
    convert(ConvertRequest {
        retouch: Some(moved(false)),
        ..request(png.clone())
    })
    .unwrap();
    let e = refused(ConvertRequest {
        retouch: Some(moved(true)),
        ..request(png.clone())
    });
    assert_eq!(field_of(e), "retouch.steps[0].source_offset");
    // Numbers.
    let e = refused(ConvertRequest {
        retouch: Some(Retouch {
            space: srgb(),
            steps: vec![],
        }),
        ..request(png.clone())
    });
    assert_eq!(field_of(e), "retouch.steps");
    let e = refused(ConvertRequest {
        retouch: Some(one(RetouchStep::Clone(spot(
            circle(0.5, 0.5, 0.0),
            0.1,
            0.0,
            0.0,
        )))),
        ..request(png.clone())
    });
    assert_eq!(field_of(e), "retouch.steps[0].shape.radius");
    let e = refused(ConvertRequest {
        retouch: Some(one(RetouchStep::Clone(spot(
            SpotShape::Stroke {
                points: vec![p(0.1, 0.1), p(1.2, 0.1)],
                radius: 0.05,
            },
            0.0,
            0.3,
            0.0,
        )))),
        ..request(png.clone())
    });
    assert_eq!(field_of(e), "retouch.steps[0].shape.points[1].x");
    // Red eye on grey: a one-channel source (the graph keeps the source's
    // colour channels; it cannot reduce RGB to grey per request).
    let grey = png16(200, 100, 1, |_, _| [0.4, 0.0, 0.0, 0.0]);
    match refused(ConvertRequest {
        retouch: Some(one(RetouchStep::RedEye(RedEye {
            pupils: vec![pupil(0.1)],
            feather: Feather::NONE,
            refine: None,
            desaturate: 1.0,
            darken: 0.0,
        }))),
        ..request(grey)
    }) {
        PixlError::Unsupported { detail, .. } => {
            assert!(detail.contains("retouch.steps[0]"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
    // A PQ space in an SDR conversion.
    match refused(ConvertRequest {
        retouch: Some(Retouch {
            space: GradeSpace::Encoded {
                space: ColourSpaceRef::Rec2100Pq,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            steps: vec![RetouchStep::Clone(spot(
                circle(0.3, 0.5, 0.1),
                0.3,
                0.0,
                0.0,
            ))],
        }),
        ..request(png.clone())
    }) {
        PixlError::Unsupported { detail, .. } => {
            assert!(detail.contains("retouch.space"), "{detail}")
        }
        other => panic!("{other:?}"),
    }
    // The AI resampler combination is refused by name, as lens + Ai is:
    // the request is well formed, the combination is not performed.
    match refused(ConvertRequest {
        retouch: Some(one(RetouchStep::Clone(spot(
            circle(0.3, 0.5, 0.1),
            0.3,
            0.0,
            0.0,
        )))),
        resampler: Resampler::Ai,
        resize: Resize::Scale { factor: 2.0 },
        upscaler: Some(UpscalerRef {
            model: ModelRef::Onnx(OnnxModel {
                model_path: "x2.onnx".into(),
                runtime_library: "libonnxruntime.so".into(),
                provider: ExecutionProvider::Cpu,
                session: SessionSpec {
                    threads: 1,
                    optimisation: GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    cpu_arena: true,
                    dimensions: Vec::new(),
                },
            }),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            output: TensorSpec::nchw_rgb_unit("output"),
            scale: 2,
            tiling: ModelInput::Dynamic {
                tile: 256,
                overlap: 16,
                multiple: 1,
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        }),
        ..request(png.clone())
    }) {
        PixlError::Unsupported { operation, .. } => {
            assert_eq!(operation, "retouch with the ai resampler")
        }
        PixlError::NotImplemented { .. } => {}
        other => panic!("{other:?}"),
    }
    let jpeg = fixture("jpeg_test.jpeg");
    match refused(ConvertRequest {
        source: Source::Path(jpeg),
        input: InputFormat::Jpeg,
        encode: Encode::JxlJpegRepack {
            effort: 7,
            threads: 1,
        },
        metadata: MetadataPolicy::preserve_all(),
        retouch: Some(one(RetouchStep::Clone(spot(
            circle(0.3, 0.5, 0.1),
            0.3,
            0.0,
            0.0,
        )))),
        ..request(png.clone())
    }) {
        PixlError::InvalidRequest { field, .. } => assert_eq!(field, "encode"),
        other => panic!("{other:?}"),
    }
    // A fill's patch and rounds, and a hole with nothing around it.
    let across = SpotShape::Stroke {
        points: vec![p(0.0, 0.5), p(1.0, 0.5)],
        radius: 0.5,
    };
    let filling = |patch: u32, iterations: u32, shape: SpotShape| {
        one(RetouchStep::Fill(ContentFill {
            shape,
            feather: Feather::NONE,
            refine: None,
            opacity: 1.0,
            source_area: None,
            patch,
            iterations,
            seed: 1,
        }))
    };
    for (retouch, field) in [
        (
            filling(4, 5, circle(0.5, 0.5, 0.1)),
            "retouch.steps[0].patch",
        ),
        (
            filling(17, 5, circle(0.5, 0.5, 0.1)),
            "retouch.steps[0].patch",
        ),
        (
            filling(7, 0, circle(0.5, 0.5, 0.1)),
            "retouch.steps[0].iterations",
        ),
        // A hole across the whole frame leaves no patch to copy from.
        (filling(7, 5, across), "retouch.steps[0].shape"),
    ] {
        let e = refused(ConvertRequest {
            retouch: Some(retouch),
            ..request(png.clone())
        });
        assert_eq!(field_of(e), field);
    }
    // A PQ source needs the working space's luminances.
    let e = refused(ConvertRequest {
        source: Source::Path(fixture("pq_test.heic")),
        input: InputFormat::Heif,
        retouch: Some(one(RetouchStep::Clone(spot(
            circle(0.3, 0.5, 0.1),
            0.3,
            0.0,
            0.0,
        )))),
        ..request(png)
    });
    assert_eq!(field_of(e), "hdr");
}

/// Without ONNX Runtime an ONNX Remove step is refused — after every field
/// has been checked, so a malformed one still hears which field.
#[cfg(not(feature = "enhance"))]
#[test]
fn ai_remove_needs_the_enhance_feature() {
    let model = InpainterRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: "lama.onnx".into(),
            runtime_library: "libonnxruntime.so".into(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 1,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        }),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("image"),
        mask: MaskTensor {
            name: "mask".into(),
            layout: TensorLayout::Nchw,
            element: TensorElement::F32,
            hole: 1.0,
            keep: 0.0,
        },
        output: TensorSpec::nchw_rgb_unit("output"),
        size: SegmentSize::Fixed {
            width: 512,
            height: 512,
        },
        fit: SegmentFit::Stretch,
        resampler: Resampler::Lanczos3,
    };
    let step = |context: f32| Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Remove(AiRemove {
            shape: circle(0.5, 0.5, 0.1),
            feather: Feather::NONE,
            refine: None,
            opacity: 1.0,
            context,
            model: model.clone(),
        })],
    };
    let png = textured(64, 48);
    match convert(ConvertRequest {
        retouch: Some(step(1.0)),
        ..request(png.clone())
    }) {
        Err(PixlError::NotImplemented { feature }) => {
            assert!(
                feature.starts_with("retouch.steps[0].model.model"),
                "{feature}"
            )
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(
        field_of(refused(ConvertRequest {
            retouch: Some(step(9.0)),
            ..request(png)
        })),
        "retouch.steps[0].context"
    );
}

// ── Polygon spots, Patch, Move, fill source area ─────────────────────────────

#[test]
fn a_polygon_spot_clone_copies_only_inside_the_polygon() {
    let (w, h) = (400u32, 300u32);
    let png = textured(w, h);
    // The rectangle x 100..300, y 75..225 as fractions, cloned from 50 px left.
    let polygon = SpotShape::Polygon {
        points: vec![p(0.25, 0.25), p(0.75, 0.25), p(0.75, 0.75), p(0.25, 0.75)],
    };
    let retouch = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Clone(spot(polygon, -0.125, 0.0, 0.0))],
    };
    let (_, reference) = render(ConvertRequest {
        retouch: Some(identity(&retouch)),
        ..request(png.clone())
    });
    let (report, out) = render(ConvertRequest {
        retouch: Some(retouch),
        ..request(png)
    });
    let step = &report.retouch.expect("a retouch report").steps[0];
    assert!(step.ran, "{}", step.line);
    for y in 0..h {
        for x in 0..w {
            if (103..297).contains(&x) && (78..222).contains(&y) {
                assert_eq!(px16(&out, x, y), px16(&reference, x - 50, y), "({x}, {y})");
            } else if !(97..303).contains(&x) || !(72..228).contains(&y) {
                assert_eq!(px16(&out, x, y), px16(&reference, x, y), "({x}, {y})");
            }
        }
    }
    // A corner pixel outside the polygon is the reference pixel itself.
    assert_eq!(px16(&out, 10, 10), px16(&reference, 10, 10));
}

#[test]
fn a_patch_takes_the_source_texture_and_feathers_into_the_destination() {
    let (w, h) = (800u32, 400u32);
    // Grey everywhere, with a red rectangle where the patch source lies.
    let png = png16(w, h, 3, |x, y| {
        if (560.0..675.0).contains(&x) && (165.0..235.0).contains(&y) {
            [0.9, 0.1, 0.1, 1.0]
        } else {
            [0.5, 0.5, 0.5, 1.0]
        }
    });
    let code = |v: f64| (v * 65535.0).round() as i32;
    // A 50 px spot at (200, 200) patched from 400 px right, the patch
    // feather adding 10 px (0.025 of the 400 px shorter side) of blend band
    // past the spot's hard edge.
    let patch = RetouchStep::Patch {
        spot: spot(circle(0.25, 0.5, 0.125), 0.5, 0.0, 0.0),
        feather: 0.025,
    };
    let (report, out) = render(ConvertRequest {
        retouch: Some(Retouch {
            space: srgb(),
            steps: vec![patch],
        }),
        ..request(png)
    });
    let step = &report.retouch.expect("a retouch report").steps[0];
    assert!(step.ran, "{}", step.line);
    assert!(
        step.heal.is_some(),
        "a patch reports its membrane like a heal"
    );
    // The centre is the source texture itself: the ring the membrane is
    // fitted on is grey on both sides, so the membrane is 0.
    let centre: Vec<i32> = px16(&out, 200, 200).iter().map(|&v| v as i32).collect();
    for (c, want) in [0.9, 0.1, 0.1].into_iter().enumerate() {
        // The working-space round trip moves a saturated colour a few codes.
        assert!(
            (centre[c] - code(want)).abs() <= 10,
            "channel {c}: {} vs {}",
            centre[c],
            want
        );
    }
    // In the feather band past the spot's edge (250 px, at 255 px): between
    // the destination grey and the patched red, neither end of it.
    let edge: Vec<i32> = px16(&out, 255, 200).iter().map(|&v| v as i32).collect();
    assert!(
        edge[0] > code(0.5) + 1000 && edge[0] < code(0.9) - 1000,
        "red edge {edge:?}"
    );
    assert!(
        edge[1] < code(0.5) - 1000 && edge[1] > code(0.1) + 1000,
        "green edge {edge:?}"
    );
}

#[test]
fn a_move_copies_the_shape_and_rebuilds_the_origin_at_any_thread_count() {
    let (w, h) = (400u32, 300u32);
    // Grey, with a red disc at (120, 150).
    let png = png16(w, h, 3, |x, y| {
        if (x - 120.0).hypot(y - 150.0) < 25.0 {
            [0.9, 0.1, 0.1, 1.0]
        } else {
            [0.5, 0.5, 0.5, 1.0]
        }
    });
    // Move the disc 160 px right (0.4 of the width), hard-edged.
    let retouch = Retouch {
        space: srgb(),
        steps: vec![RetouchStep::Move {
            shape: circle(0.3, 0.5, 25.0 / 300.0),
            offset: p(0.4, 0.0),
            feather: 0.0,
        }],
    };
    let run = |threads| {
        render(ConvertRequest {
            retouch: Some(retouch.clone()),
            threads,
            limits: None,
            ..request(png.clone())
        })
    };
    let (report, out) = run(1);
    let (_, threaded) = run(7);
    assert_eq!(out.data, threaded.data, "a move at any thread count");
    let step = &report.retouch.expect("a retouch report").steps[0];
    assert!(step.ran, "{}", step.line);
    assert!(
        step.fill.is_some(),
        "a move reports its origin fill like a fill"
    );
    assert!(
        step.pixels > 3000,
        "{}: origin and destination",
        step.pixels
    );
    let code = |v: f64| (v * 65535.0).round() as i32;
    // The destination centre is the origin's distinctive pattern, copied.
    let dest: Vec<i32> = px16(&out, 280, 150).iter().map(|&v| v as i32).collect();
    for (c, want) in [0.9, 0.1, 0.1].into_iter().enumerate() {
        // The working-space round trip moves a saturated colour a few codes.
        assert!(
            (dest[c] - code(want)).abs() <= 10,
            "channel {c}: {} vs {}",
            dest[c],
            want
        );
    }
    // The origin no longer holds it: rebuilt to the surrounding grey, far
    // closer to the surroundings than to the moved object's red.
    let origin: Vec<i32> = px16(&out, 120, 150).iter().map(|&v| v as i32).collect();
    for (c, &v) in origin.iter().enumerate() {
        assert!(
            (v - code(0.5)).abs() <= 3,
            "origin channel {c}: {v} vs the surrounding grey {}",
            code(0.5)
        );
    }
    assert!(
        (origin[0] - code(0.9)).abs() > 10_000,
        "the origin still holds the moved red: {origin:?}"
    );
}

#[test]
fn a_fill_restricted_to_a_source_area_copies_only_from_there() {
    let (w, h) = (320u32, 240u32);
    // Solid red left, solid blue right, a dark object in the blue at (240, 120).
    let png = png16(w, h, 3, |x, y| {
        if (x - 240.0).hypot(y - 120.0) < 18.0 {
            [0.05, 0.05, 0.05, 1.0]
        } else if x < 160.0 {
            [0.8, 0.15, 0.15, 1.0]
        } else {
            [0.15, 0.15, 0.8, 1.0]
        }
    });
    // The hole in the blue, filled only from the red region (a disc well
    // inside it) even though the hole's own surroundings are blue.
    let fill = fill_step_in(
        circle(240.0 / 320.0, 0.5, 0.09),
        0.0,
        1,
        Some(circle(0.25, 0.5, 0.25)),
    );
    let (report, out) = render(ConvertRequest {
        retouch: Some(Retouch {
            space: srgb(),
            steps: vec![fill],
        }),
        ..request(png)
    });
    let step = &report.retouch.expect("a retouch report").steps[0];
    assert!(step.ran, "{}", step.line);
    assert!(step.fill.is_some(), "{}", step.line);
    let code = |v: f64| (v * 65535.0).round() as i32;
    let centre: Vec<i32> = px16(&out, 240, 120).iter().map(|&v| v as i32).collect();
    for (c, want) in [0.8, 0.15, 0.15].into_iter().enumerate() {
        assert!(
            (centre[c] - code(want)).abs() <= 5,
            "channel {c}: {} vs the source area's {}",
            centre[c],
            want
        );
    }
}

#[test]
fn polygon_patch_move_and_source_area_refusals_name_their_fields() {
    let png = textured(200, 100);
    let one = |step: RetouchStep| Retouch {
        space: srgb(),
        steps: vec![step],
    };
    // A lasso needs at least three points.
    assert_eq!(
        field_of(refused(ConvertRequest {
            retouch: Some(one(RetouchStep::Clone(spot(
                SpotShape::Polygon {
                    points: vec![p(0.25, 0.25), p(0.75, 0.75)],
                },
                0.1,
                0.0,
                0.0,
            )))),
            ..request(png.clone())
        })),
        "retouch.steps[0].shape.points"
    );
    // A lasso vertex off the frame: refused by that point, unlike a circle
    // disc which may run off the edge.
    assert_eq!(
        field_of(refused(ConvertRequest {
            retouch: Some(one(RetouchStep::Clone(spot(
                SpotShape::Polygon {
                    points: vec![p(0.25, 0.25), p(1.2, 0.5), p(0.75, 0.75)],
                },
                -0.1,
                0.0,
                0.0,
            )))),
            ..request(png.clone())
        })),
        "retouch.steps[0].shape.points[1].x"
    );
    // A move whose destination runs off the right edge: refused by offset.
    assert_eq!(
        field_of(refused(ConvertRequest {
            retouch: Some(one(RetouchStep::Move {
                shape: circle(0.85, 0.5, 0.05),
                offset: p(0.3, 0.0),
                feather: 0.0,
            })),
            ..request(png.clone())
        })),
        "retouch.steps[0].offset"
    );
    // A patch feather past half the shorter side.
    assert_eq!(
        field_of(refused(ConvertRequest {
            retouch: Some(one(RetouchStep::Patch {
                spot: spot(circle(0.5, 0.5, 0.1), 0.2, 0.0, 0.0),
                feather: 0.6,
            })),
            ..request(png.clone())
        })),
        "retouch.steps[0].feather"
    );
    // A source area is a shape with the same rules.
    assert_eq!(
        field_of(refused(ConvertRequest {
            retouch: Some(one(fill_step_in(
                circle(0.5, 0.5, 0.1),
                0.0,
                1,
                Some(SpotShape::Polygon {
                    points: vec![p(0.1, 0.1), p(0.2, 0.2)],
                }),
            ))),
            ..request(png)
        })),
        "retouch.steps[0].source_area.points"
    );
}

/// A step reads a key its shape does not have: refused, not dropped.
#[test]
fn an_unknown_key_in_a_step_or_a_shape_is_refused() {
    let circle = serde_json::json!({"Circle": {"centre": {"x": 0.5, "y": 0.5}, "radius": 0.1}});
    let mut wide = circle.clone();
    wide["Circle"]["feather"] = serde_json::json!(0.05);
    assert!(serde_json::from_value::<SpotShape>(circle.clone()).is_ok());
    let e = serde_json::from_value::<SpotShape>(wide).unwrap_err();
    assert!(e.to_string().contains("feather"), "{e}");

    let step = serde_json::json!({"Move": {"shape": circle,
        "offset": {"x": 0.1, "y": 0.0}, "feather": 0.01}});
    let mut extra = step.clone();
    extra["Move"]["opacity"] = serde_json::json!(0.3);
    assert!(serde_json::from_value::<RetouchStep>(step).is_ok());
    let e = serde_json::from_value::<RetouchStep>(extra).unwrap_err();
    assert!(e.to_string().contains("opacity"), "{e}");
}

/// The source read whole by a second output: the retouch still runs on the
/// rectangle it needs, and its crop is the straight render's.
#[test]
fn a_retouch_beside_another_reader_of_its_source_is_the_straight_render() {
    let decode = Uid(1);
    let retouched = Uid(2);
    let cropped = Uid(3);
    let part = Rect::new(110, 80, 20, 20);
    let node = |uid: Uid, kind: NodeKind, from: Option<Uid>| Node {
        uid,
        name: format!("n{uid}"),
        kind: kind.into(),
        curves: Vec::new(),
        inputs: from
            .map(|from| Input {
                port: "image".into(),
                from,
            })
            .into_iter()
            .collect(),
    };
    let run = |outputs: &[(&str, Uid)], threads: u32| {
        let graph = Graph {
            nodes: vec![
                node(
                    decode,
                    NodeKind::DecodeFile(DecodeFile {
                        source: FileSource::Key("src".into()),
                        input: InputFormat::Png,
                        colour: SourceColour::Embedded,
                        gain_map: None,
                        scale: DecodeScale::Full,
                    }),
                    None,
                ),
                node(
                    retouched,
                    NodeKind::Retouch(pixl_engine::graph::nodes::pipeline::retouch::Retouch {
                        retouch: Retouch {
                            space: srgb(),
                            steps: vec![RetouchStep::Clone(spot(
                                circle(0.4, 0.45, 0.06),
                                0.4,
                                0.0,
                                0.01,
                            ))],
                        },
                        channels: 3,
                    }),
                    Some(decode),
                ),
                node(
                    cropped,
                    NodeKind::Crop(pixl_engine::graph::nodes::crop::Crop { rect: part }),
                    Some(retouched),
                ),
            ],
            outputs: outputs
                .iter()
                .map(|(name, from)| Output {
                    name: (*name).into(),
                    from: *from,
                })
                .collect(),
        };
        let mut resources = Resources::empty();
        resources
            .files
            .insert("src".into(), Arc::new(textured(300, 200)));
        let report = pixl_engine::graph::render(RenderRequest {
            graph: graph.into(),
            outputs: outputs.iter().map(|(n, _)| (*n).to_string()).collect(),
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: pixl_engine::Threads::Scoped(threads),
            limits: None,
            cancel: None,
            cache: None,
            resources,
        })
        .unwrap();
        report
            .outputs
            .iter()
            .map(|(_, v)| match v {
                Value::Image(i) => i.clone(),
                other => panic!("expected an image, got {other:?}"),
            })
            .collect::<Vec<_>>()
    };
    let samples = |i: &Arc<ImageValue>| i.rgb.cpu().unwrap().to_vec();
    let straight = run(&[("whole", retouched), ("source", decode)], 1);
    let want = samples(&ImageValue::cut(&straight[0], part).unwrap());
    assert_ne!(
        want,
        samples(&ImageValue::cut(&straight[1], part).unwrap()),
        "the clone must change the rectangle"
    );
    for threads in [1, 7] {
        let shared = run(&[("part", cropped), ("source", decode)], threads);
        assert_eq!(samples(&shared[0]), want, "{threads} threads");
        assert_eq!(samples(&shared[1]), samples(&straight[1]));
    }
}

// ── The kept picture ─────────────────────────────────────────────────────────

/// With a cache a retouch starts from the picture the cache kept: every render
/// equals the one without a cache, and the steps that picture has had are not
/// run again. The counts follow from the rule: a render keeps the picture
/// before the first step that changed since the last one.
#[test]
fn a_retouch_with_a_cache_redoes_only_what_changed() {
    let (w, h) = (64u32, 48u32);
    let samples: Vec<f32> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (f64::from(i % w), f64::from(i / w));
            [0, 1, 2].map(|c| (0.2 + 0.6 * noise(x, y, c)) as f32)
        })
        .collect();
    // One picture: another of the same samples is another input.
    let pixels = Arc::new(CallerPixels {
        width: w,
        height: h,
        channels: 3,
        samples: PixelSamples::F32(samples),
    });
    // Each step copies from where the next one writes, so order shows; the
    // second solves a membrane.
    let step = |k: usize| {
        let x = 0.2 + 0.15 * k as f32;
        let dx = if k == 4 { -0.15 } else { 0.15 };
        let s = spot(circle(x, 0.5, 0.08), dx, 0.0, 0.02);
        match k {
            1 => RetouchStep::Heal(s),
            _ => RetouchStep::Clone(s),
        }
    };
    let run = |steps: &[usize], roi: Option<Rect>, cache: Option<Arc<RenderCache>>| {
        let node = |uid, kind: NodeKind, inputs| Node {
            uid: Uid(uid),
            name: format!("n{uid}"),
            kind: kind.into(),
            curves: Vec::new(),
            inputs,
        };
        let source = NodeKind::PixelSource(PixelSource {
            key: "px".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::None,
        });
        let retouch = NodeKind::Retouch(RetouchNode {
            retouch: Retouch {
                space: srgb(),
                steps: steps.iter().map(|&k| step(k)).collect(),
            },
            channels: 3,
        });
        let image = Input {
            port: "image".into(),
            from: Uid(1),
        };
        let mut resources = Resources::empty();
        resources.pixels.insert("px".into(), Arc::clone(&pixels));
        let report = pixl_engine::graph::render(RenderRequest {
            graph: Arc::new(Graph {
                nodes: vec![node(1, source, Vec::new()), node(2, retouch, vec![image])],
                outputs: vec![Output {
                    name: "out".into(),
                    from: Uid(2),
                }],
            }),
            outputs: vec!["out".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: pixl_engine::Threads::Scoped(2),
            limits: None,
            cancel: None,
            cache,
            resources,
        })
        .expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let bits: Vec<u32> = img.rgb.cpu().unwrap().iter().map(|v| v.to_bits()).collect();
        let reused = report
            .nodes
            .iter()
            .filter_map(|n| n.detail.as_deref())
            .map(|d| d.matches("the cache kept").count())
            .sum::<usize>();
        (bits, reused)
    };
    let cache = RenderCache::new(1 << 26);
    let left = Some(Rect::new(0, 0, 24, 48));
    let renders: [(&str, &[usize], Option<Rect>, Option<usize>); 9] = [
        ("first", &[0, 1], None, Some(0)),
        ("added", &[0, 1, 2], None, Some(0)),
        ("added again", &[0, 1, 2, 3], None, Some(2)),
        ("and again", &[0, 1, 2, 3, 4], None, Some(3)),
        ("removed", &[0, 1, 3, 4], None, Some(2)),
        ("moved", &[3, 0, 1, 4], None, Some(0)),
        ("back to an earlier list", &[0, 1, 2, 3, 0], None, Some(4)),
        ("a region", &[0, 1, 2], left, None),
        ("a region, added", &[0, 1, 2, 0], left, None),
    ];
    for (name, steps, roi, want) in renders {
        let (got, reused) = run(steps, roi, Some(Arc::clone(&cache)));
        assert_eq!(got, run(steps, roi, None).0, "{name}");
        if let Some(want) = want {
            assert_eq!(reused, want, "{name}");
        }
    }
}
