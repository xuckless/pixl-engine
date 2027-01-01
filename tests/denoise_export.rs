//! Playroom's preview against its export: the same denoise has to look the
//! same in both (Pass 94c, the bug "the preview looks denoised, the export
//! comes out noisy").
//!
//! Playroom renders a RAW two ways:
//!
//! - **the preview**: the Develop master (linear, 16-bit) brought down to
//!   2560 px with Lanczos3 in linear light, the proxy, and the grade run on
//!   the proxy;
//! - **the export**: the grade run on the master at full size, with the RAW
//!   default sharpening the host rules (HR-0.18, `docs/integration.md`) tell
//!   it to send, in an encoded stage.
//!
//! Two bars, on two flat patches (a red surface in shade, a black knife handle),
//! for the noise of luma and of chroma:
//!
//! 1. the export brought down to the preview's size is within
//!    [`PREVIEW_TOLERANCE`] of the preview;
//! 2. the export at 100 % is never noisier than the master it was made from.
//!
//! Before Pass 94c the denoiser took five levels at any size and read its
//! threshold for every band from the finest one, and the export failed bar 2
//! (the sofa: 0.0332 against the master's 0.0263, 2026-10-06).
//!
//! The noise figure is measured as 16-bit linear values
//! over 65535, clipped to `0..=1`, the sRGB transfer function, BT.709 luma
//! `L`, and the standard deviation of `L` less its `s × s` box mean (edges
//! mirrored with the edge sample repeated, as scipy's `reflect`), the patch
//! cut first; `s` is 9 at full size and 5 at 2560 px. Chroma is the mean of
//! the same figure over the three `c − L`.
//!
//! The committed fixtures (`tests/images/noisy_*.png`) are two 640 × 640
//! crops of the linear master of a CC0 ISO 6400 photograph
//! (`tests/raws/canon_x9.CR2`). `the_full_frame_as_playroom_renders_it`
//! (ignored) runs the whole RAW and prints the table; with
//! `PIXL_WRITE_FIXTURES=1` it writes the crops again.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::path::PathBuf;
use std::time::Instant;

/// Playroom's proxy: 2560 px on the long side of a 6000 × 4000 master.
const PROXY_SCALE: f32 = 0.426667;

/// The reach the host rules recommend for Playroom (HR-0.18): 0.03 of the
/// shorter side, five levels on the 2560 × 1707 preview (51 px) and six on
/// the 6000 × 4000 export (120 px).
const RECOMMENDED_REACH: f32 = 0.03;

/// The masking the host rules recommend for the RAW default sharpening.
const RECOMMENDED_MASKING: f32 = 0.5;

/// Bar 1: the export brought down against the preview, relative.
const PREVIEW_TOLERANCE: f64 = 0.15;

/// The bright bar: the red patch's drop at 100 %, and how far under the dark one's
/// it may be (2026-10-07, set before the measurement run).
const BRIGHT_DROP: f64 = 0.30;
const BRIGHT_GAP: f64 = 0.10;

/// The master's frame and the crops' edge, in master pixels.
const MASTER_SHORT_SIDE: f32 = 4000.0;
const CROP: u32 = 640;

/// A flat patch: its name, the crop it sits in (top-left, master pixels),
/// and the patch itself `(x0, y0, x1, y1)` in master pixels, exclusive ends
/// (as measured).
struct Patch {
    name: &'static str,
    fixture: &'static str,
    crop: (u32, u32),
    master: (u32, u32, u32, u32),
}

const PATCHES: [Patch; 2] = [
    Patch {
        name: "red, shade",
        fixture: "noisy_red.png",
        crop: (2560, 3360),
        master: (2736, 3632, 3036, 3932),
    },
    Patch {
        name: "black handle",
        fixture: "noisy_dark.png",
        crop: (5360, 2100),
        master: (5520, 2256, 5920, 2506),
    },
];

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: write it with `the_full_frame_as_playroom_renders_it` (PIXL_WRITE_FIXTURES=1)",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

/// The RAW the committed crops were cut from (`PIXL_DENOISE_RAW`, else the
/// copy `tests/raws/fetch.sh` fetches).
fn noisy_raw() -> String {
    std::env::var("PIXL_DENOISE_RAW")
        .unwrap_or_else(|_| format!("{}/tests/raws/canon_x9.CR2", env!("CARGO_MANIFEST_DIR")))
}

fn png16() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn tiff16() -> Encode {
    Encode::Tiff {
        compression: TiffCompression::None,
    }
}

fn request(input: InputFormat, source: Source, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        encode,
        metadata: MetadataPolicy::preserve_all(),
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

/// Playroom's grade: the denoise in the linear working space and, for the
/// export, the RAW default sharpening in Display P3 (`recipe.ts`).
fn grade(reach: f32, sharpen: Option<f32>) -> Grade {
    let mut stages = vec![GradeStage {
        space: GradeSpace::LinearWorking,
        ops: vec![GradeOp::Denoise(Denoise {
            luminance: 0.6,
            luminance_detail: 0.5,
            colour: 0.6,
            colour_detail: 0.5,
            reach,
        })],
    }];
    if let Some(masking) = sharpen {
        stages.push(GradeStage {
            space: GradeSpace::Encoded {
                space: ColourSpaceRef::DisplayP3,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ops: vec![GradeOp::Sharpen(Sharpen {
                amount: 0.8,
                radius: 1.0,
                detail: 0.25,
                masking,
            })],
        });
    }
    Grade {
        layers: vec![GradeLayer {
            name: "base".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages,
        }],
    }
}

fn written(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn run(r: ConvertRequest) -> (Vec<u8>, ConvertGraphReport) {
    let report = convert(r).expect("convert");
    (written(&report), report)
}

/// `bytes` brought down by `PROXY_SCALE`, Lanczos3 in linear light.
fn down(input: InputFormat, bytes: Vec<u8>, encode: Encode) -> Vec<u8> {
    run(ConvertRequest {
        resize: Resize::Scale {
            factor: PROXY_SCALE,
        },
        ..request(input, Source::Bytes(bytes), encode)
    })
    .0
}

fn graded(input: InputFormat, bytes: Vec<u8>, g: Grade, encode: Encode) -> (Vec<u8>, String) {
    let (out, report) = run(ConvertRequest {
        grade: Some(g),
        ..request(input, Source::Bytes(bytes), encode)
    });
    let line = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "GradeOps")
        .map(|n| format!("GradeOps exact={} {} us", n.exact, n.micros))
        .unwrap_or_else(|| "no GradeOps node".into());
    (out, line)
}

/// A decoded 16-bit RGB picture as `0..=1` floats.
struct Linear {
    w: usize,
    h: usize,
    px: Vec<[f64; 3]>,
}

fn decode_u16(input: InputFormat, bytes: &[u8]) -> (usize, usize, Vec<u16>) {
    match input {
        InputFormat::Png => {
            let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
            decoder.set_transformations(png::Transformations::EXPAND);
            let mut reader = decoder.read_info().expect("a PNG header");
            let size = reader.output_buffer_size().unwrap();
            let mut buf = vec![0u8; size];
            let frame = reader.next_frame(&mut buf).unwrap();
            buf.truncate(frame.buffer_size());
            assert_eq!(frame.bit_depth, png::BitDepth::Sixteen);
            assert_eq!(frame.color_type.samples(), 3);
            let v = buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_be_bytes([b[0], b[1]]))
                .collect();
            (frame.width as usize, frame.height as usize, v)
        }
        InputFormat::Tiff => {
            let mut decoder =
                tiff::decoder::Decoder::new(std::io::Cursor::new(bytes)).expect("a TIFF header");
            let (w, h) = decoder.dimensions().unwrap();
            let mut limits = tiff::decoder::Limits::default();
            limits.decoding_buffer_size = usize::MAX;
            let mut decoder = decoder.with_limits(limits);
            match decoder.read_image().unwrap() {
                tiff::decoder::DecodingResult::U16(v) => {
                    assert_eq!(v.len(), (w * h * 3) as usize);
                    (w as usize, h as usize, v)
                }
                other => panic!("not a 16-bit TIFF: {other:?}"),
            }
        }
        other => panic!("the test helper decodes PNG and TIFF, not {other:?}"),
    }
}

fn linear(input: InputFormat, bytes: &[u8]) -> Linear {
    let (w, h, v) = decode_u16(input, bytes);
    let px = v
        .into_iter()
        .map(|x| f64::from(x) / 65535.0)
        .collect::<Vec<f64>>()
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    Linear { w, h, px }
}

fn encode_png(img: &Image) -> Vec<u8> {
    let color_type = match img.channels {
        1 => png::ColorType::Grayscale,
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
    out
}

fn srgb(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// scipy's `uniform_filter(p, s)` (mode `reflect`: `d c b a | a b c d`) on a
/// `w × h` plane, one axis after the other.
fn box_mean(p: &[f64], w: usize, h: usize, s: usize) -> Vec<f64> {
    let r = (s / 2) as isize;
    let mirror = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let mut i = i;
        loop {
            if i < 0 {
                i = -i - 1;
            } else if i >= n {
                i = 2 * n - i - 1;
            } else {
                return i as usize;
            }
        }
    };
    let mut rows = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let sum: f64 = (-r..=r).map(|d| p[y * w + mirror(x as isize + d, w)]).sum();
            rows[y * w + x] = sum / s as f64;
        }
    }
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let sum: f64 = (-r..=r)
                .map(|d| rows[mirror(y as isize + d, h) * w + x])
                .sum();
            out[y * w + x] = sum / s as f64;
        }
    }
    out
}

fn hp_std(p: &[f64], w: usize, h: usize, s: usize) -> f64 {
    let m = box_mean(p, w, h, s);
    let d: Vec<f64> = p.iter().zip(&m).map(|(a, b)| a - b).collect();
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    (d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
}

/// The noise figure on `(x0, y0, x1, y1)` of `img`: `[luma, chroma]`.
fn noise(img: &Linear, (x0, y0, x1, y1): (usize, usize, usize, usize), s: usize) -> [f64; 2] {
    let (pw, ph) = (x1 - x0, y1 - y0);
    let mut l = Vec::with_capacity(pw * ph);
    let mut c: [Vec<f64>; 3] = Default::default();
    for y in y0..y1 {
        for x in x0..x1 {
            let p = img.px[y * img.w + x].map(srgb);
            let luma = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            l.push(luma);
            for (ci, v) in c.iter_mut().zip(p) {
                ci.push(v - luma);
            }
        }
    }
    let chroma = c.iter().map(|ci| hp_std(ci, pw, ph, s)).sum::<f64>() / 3.0;
    [hp_std(&l, pw, ph, s), chroma]
}

/// A patch's rectangle on a frame brought down by `PROXY_SCALE`, as it was
/// scaled: each coordinate times the scale, rounded.
fn scaled((x0, y0, x1, y1): (usize, usize, usize, usize)) -> (usize, usize, usize, usize) {
    let k = |v: usize| (v as f64 * f64::from(PROXY_SCALE)).round() as usize;
    (k(x0), k(y0), k(x1), k(y1))
}

/// The figures one picture gives on one patch, full size and at the
/// preview's size.
#[derive(Debug)]
struct Row {
    master: [f64; 2],
    preview: [f64; 2],
    export: [f64; 2],
    export_down: [f64; 2],
}

/// Both of Playroom's paths on `master` (a 16-bit linear PNG or TIFF), with
/// `reach` the denoise's and `masking` the export's sharpening, measured on
/// `patch` (in `master`'s pixels).
fn both_paths(
    input: InputFormat,
    master: &[u8],
    reach: f32,
    masking: Option<f32>,
    patch: (usize, usize, usize, usize),
) -> (Row, [String; 2]) {
    let enc = || match input {
        InputFormat::Tiff => tiff16(),
        _ => png16(),
    };
    let proxy = down(input, master.to_vec(), enc());
    let (preview, preview_line) = graded(input, proxy, grade(reach, None), enc());
    let (export, export_line) = graded(input, master.to_vec(), grade(reach, masking), enc());
    let export_down = down(input, export.clone(), enc());
    let small = scaled(patch);
    let row = Row {
        master: noise(&linear(input, master), patch, 9),
        preview: noise(&linear(input, &preview), small, 5),
        export: noise(&linear(input, &export), patch, 9),
        export_down: noise(&linear(input, &export_down), small, 5),
    };
    (row, [preview_line, export_line])
}

/// Bars 1 and 2 on one patch's row; `what` names it in a failure.
/// The bright bar (Pass 94c): at 100 % the bright sofa's luma
/// noise drops by at least [`BRIGHT_DROP`] from the master, and by no more
/// than [`BRIGHT_GAP`] less than the dark one's. Up to 94c's per-band fix
/// one σ read in the frame's darkest flat tiles under-read a bright
/// surface's shot noise.
fn assert_bright(bright: &Row, dark: &Row) {
    let drop = |r: &Row| 1.0 - r.export[0] / r.master[0];
    let (s, t) = (drop(bright), drop(dark));
    println!(
        "bright bar: the bright patch drops {:.0} %, the dark one {:.0} %",
        s * 100.0,
        t * 100.0
    );
    assert!(
        s >= BRIGHT_DROP && s >= t - BRIGHT_GAP,
        "the bright patch's noise dropped {:.1} % at 100 % (the dark one's {:.1} %): at least {:.0} %, within {:.0} points",
        s * 100.0,
        t * 100.0,
        BRIGHT_DROP * 100.0,
        BRIGHT_GAP * 100.0
    );
}

fn assert_bars(what: &str, row: &Row) {
    for (k, plane) in ["luma", "chroma"].iter().enumerate() {
        let (p, e) = (row.preview[k], row.export_down[k]);
        assert!(
            (e - p).abs() / p <= PREVIEW_TOLERANCE,
            "{what}, {plane}: the export brought down {e:.4} against the preview {p:.4} (within {:.0} %)",
            PREVIEW_TOLERANCE * 100.0
        );
        assert!(
            row.export[k] <= row.master[k],
            "{what}, {plane}: the export {:.4} is noisier than the master {:.4}",
            row.export[k],
            row.master[k]
        );
    }
}

/// The standard deviation of each à trous band (B3, holes doubling, edges
/// mirrored) of the linear BT.709 luma inside `patch`, finest first: what
/// the patch itself holds per band, beside the σ the denoiser reports for
/// the frame. A band reading well above it on a flat patch is a slow
/// gradient lifting the coarse bands (the D2 check).
fn patch_bands(
    img: &Linear,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    levels: usize,
) -> Vec<f64> {
    let (w, h) = (x1 - x0, y1 - y0);
    let mut a: Vec<f64> = (y0..y1)
        .flat_map(|y| (x0..x1).map(move |x| (x, y)))
        .map(|(x, y)| {
            let p = img.px[y * img.w + x];
            0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
        })
        .collect();
    let b3 = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let mirror = |i: isize, n: usize| -> usize {
        let n = n as isize;
        let mut i = i;
        while i < 0 || i >= n {
            i = if i < 0 { -i } else { 2 * (n - 1) - i };
        }
        i as usize
    };
    let mut out = Vec::new();
    for level in 0..levels {
        let hole = 1isize << level;
        let mut rows = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                rows[y * w + x] = (0..5)
                    .map(|j| b3[j] * a[y * w + mirror(x as isize + (j as isize - 2) * hole, w)])
                    .sum();
            }
        }
        let mut next = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                next[y * w + x] = (0..5)
                    .map(|j| b3[j] * rows[mirror(y as isize + (j as isize - 2) * hole, h) * w + x])
                    .sum();
            }
        }
        let d: Vec<f64> = a.iter().zip(&next).map(|(p, q)| p - q).collect();
        let mean = d.iter().sum::<f64>() / d.len() as f64;
        out.push((d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d.len() as f64).sqrt());
        a = next;
    }
    out
}

/// The finest à trous band's noise per brightness bin of `img`'s linear
/// BT.709 luma, as the denoiser would read it per bin: 32 px tiles, each
/// tile's mean and median `|d_0|`; eight bins of equal tile count by mean;
/// in each, the lowest 10 % (at least 8) by median, σ the median of their
/// medians over 0.6745. Printed for the plane and for its `√`.
fn noise_curve(img: &Linear, patches: &[Patch]) {
    let (w, h) = (img.w, img.h);
    let l: Vec<f64> = img
        .px
        .iter()
        .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
        .collect();
    let finest = |p: &[f64]| -> Vec<f64> {
        let b3 = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
        let m = |i: isize, n: usize| i.clamp(0, n as isize - 1) as usize;
        let mut rows = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                rows[y * w + x] = (0..5)
                    .map(|j| b3[j] * p[y * w + m(x as isize + j as isize - 2, w)])
                    .sum();
            }
        }
        let mut d = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let b: f64 = (0..5)
                    .map(|j| b3[j] * rows[m(y as isize + j as isize - 2, h) * w + x])
                    .sum();
                d[y * w + x] = p[y * w + x] - b;
            }
        }
        d
    };
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[(v.len() - 1) / 2]
    };
    let sqrt: Vec<f64> = l.iter().map(|v| v.max(0.0).sqrt()).collect();
    let red: Vec<f64> = img.px.iter().map(|p| p[0]).collect();
    // The plane measured, and the plane its tiles are binned by.
    for (name, plane, key) in [
        ("luma linear", &l, &l),
        ("luma sqrt", &sqrt, &l),
        ("red linear, binned by red", &red, &red),
    ] {
        let d = finest(plane);
        // (mean of the linear luma, median |d_0|) per tile.
        let mut tiles = Vec::new();
        for ty in 0..h / 32 {
            for tx in 0..w / 32 {
                let (mut sum, mut abs) = (0.0, Vec::with_capacity(1024));
                for y in ty * 32..ty * 32 + 32 {
                    for x in tx * 32..tx * 32 + 32 {
                        sum += key[y * w + x];
                        abs.push(d[y * w + x].abs());
                    }
                }
                tiles.push((sum / 1024.0, median(&mut abs)));
            }
        }
        tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
        let per = tiles.len() / 8;
        let mut line = Vec::new();
        for bin in tiles.chunks(per).take(8) {
            let mut by_flat: Vec<(f64, f64)> = bin.to_vec();
            by_flat.sort_by(|a, b| a.1.total_cmp(&b.1));
            let keep = (bin.len() / 10).max(8).min(bin.len());
            let mut meds: Vec<f64> = by_flat[..keep].iter().map(|t| t.1).collect();
            let mut means: Vec<f64> = by_flat[..keep].iter().map(|t| t.0).collect();
            line.push(format!(
                "{:.4}: σ0 {:.5}",
                median(&mut means),
                median(&mut meds) / 0.6745
            ));
        }
        println!("noise curve, {name}: {}", line.join("; "));
    }
    for p in patches {
        let (x0, y0, x1, y1) = p.master;
        let (mut sum, mut rgb) = (0.0, [0.0; 3]);
        for y in y0 as usize..y1 as usize {
            for x in x0 as usize..x1 as usize {
                sum += l[y * w + x];
                for (acc, v) in rgb.iter_mut().zip(img.px[y * w + x]) {
                    *acc += v;
                }
            }
        }
        let n = ((x1 - x0) * (y1 - y0)) as f64;
        let (l, rgb) = (sum / n, rgb.map(|v| v / n));
        println!(
            "  {}: mean linear luma {l:.4}, R {:.4} G {:.4} B {:.4}, R/L {:.2}",
            p.name,
            rgb[0],
            rgb[1],
            rgb[2],
            rgb[0] / l
        );
    }
}

fn print_row(what: &str, row: &Row) {
    println!(
        "{what:<40} luma: master {:.4}, preview {:.4}, export {:.4}, export down {:.4}; \
         chroma: master {:.4}, preview {:.4}, export {:.4}, export down {:.4}",
        row.master[0],
        row.preview[0],
        row.export[0],
        row.export_down[0],
        row.master[1],
        row.preview[1],
        row.export[1],
        row.export_down[1],
    );
}

/// The crop's reach: the same pixels as `RECOMMENDED_REACH` on the whole
/// master, so each path takes the levels it takes on the full frame.
fn crop_reach() -> f32 {
    RECOMMENDED_REACH * MASTER_SHORT_SIDE / CROP as f32
}

#[test]
fn the_export_brought_down_looks_like_the_preview_and_is_never_noisier_than_the_master() {
    let mut rows = Vec::new();
    for p in &PATCHES {
        let master = std::fs::read(fixture(p.fixture)).expect("read the fixture");
        let (x0, y0, x1, y1) = p.master;
        let (cx, cy) = p.crop;
        let patch = (
            (x0 - cx) as usize,
            (y0 - cy) as usize,
            (x1 - cx) as usize,
            (y1 - cy) as usize,
        );
        let (row, lines) = both_paths(
            InputFormat::Png,
            &master,
            crop_reach(),
            Some(RECOMMENDED_MASKING),
            patch,
        );
        print_row(p.name, &row);
        println!("  preview: {}\n  export:  {}", lines[0], lines[1]);
        // Both paths ran a GradeOps node for the denoise (the graph-era
        // report line carries the node's exactness and time, not the old
        // op text).
        assert!(lines[0].starts_with("GradeOps"), "{}", lines[0]);
        assert!(lines[1].starts_with("GradeOps"), "{}", lines[1]);
        assert_bars(p.name, &row);
        rows.push(row);
    }
    assert_bright(&rows[0], &rows[1]);
}

/// Sharpening's edge mask at the recommended masking leaves a denoised flat
/// patch alone: the export with it is within 2 % of the export without any
/// sharpening, and today's default (masking 0) is printed beside it.
#[test]
fn the_recommended_masking_spares_the_denoised_flat_patches() {
    for p in &PATCHES {
        let master = std::fs::read(fixture(p.fixture)).expect("read the fixture");
        let (x0, y0, x1, y1) = p.master;
        let (cx, cy) = p.crop;
        let patch = (
            (x0 - cx) as usize,
            (y0 - cy) as usize,
            (x1 - cx) as usize,
            (y1 - cy) as usize,
        );
        let export = |masking: Option<f32>| {
            let (bytes, _) = graded(
                InputFormat::Png,
                master.clone(),
                grade(crop_reach(), masking),
                png16(),
            );
            noise(&linear(InputFormat::Png, &bytes), patch, 9)
        };
        let none = export(None);
        let masked = export(Some(RECOMMENDED_MASKING));
        let everywhere = export(Some(0.0));
        println!(
            "{}: no sharpening {none:.4?}, masking {RECOMMENDED_MASKING} {masked:.4?}, masking 0 {everywhere:.4?}",
            p.name
        );
        for k in 0..2 {
            assert!(
                masked[k] <= none[k] * 1.02,
                "{}: masking {RECOMMENDED_MASKING} sharpened the flat patch: {masked:?} against {none:?}",
                p.name
            );
        }
    }
}

/// The whole 24 MP CR2 (`noisy_raw`) through both paths as Playroom runs them, at the
/// recommended reach and masking and at today's masking 0, with the measured
/// patches; the denoise's time at 24 MP; with `PIXL_WRITE_FIXTURES=1` the
/// two crops this suite commits, and with `PIXL_EYE_REVIEW=<dir>` 8-bit
/// crops of master, preview and export to look at.
#[test]
#[ignore = "develops the whole 24 MP frame; run by hand"]
fn the_full_frame_as_playroom_renders_it() {
    let raw = noisy_raw();
    let t = Instant::now();
    let (master, _) = run(ConvertRequest {
        raw: Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: false,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        }),
        ..request(InputFormat::Raw, Source::Path(raw), tiff16())
    });
    let m = linear(InputFormat::Tiff, &master);
    println!(
        "master {}×{} in {:.1} s",
        m.w,
        m.h,
        t.elapsed().as_secs_f64()
    );
    assert_eq!((m.w, m.h), (6000, 4000));

    if std::env::var("PIXL_WRITE_FIXTURES").is_ok_and(|v| v == "1") {
        let (iw, _ih, raw) = decode_u16(InputFormat::Tiff, &master);
        for p in &PATCHES {
            let (cx, cy) = (p.crop.0 as usize, p.crop.1 as usize);
            let mut data = Vec::with_capacity(6 * (CROP * CROP) as usize);
            for y in cy..cy + CROP as usize {
                let start = (y * iw + cx) * 3;
                for &s in &raw[start..start + (CROP * 3) as usize] {
                    data.extend_from_slice(&s.to_ne_bytes());
                }
            }
            let crop = Image {
                width: CROP,
                height: CROP,
                channels: 3,
                depth: Depth::Sixteen,
                data,
                meta: Meta::default(),
            };
            let bytes = encode_png(&crop);
            let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/images")
                .join(p.fixture);
            std::fs::write(&path, &bytes).unwrap();
            println!("wrote {} ({} bytes)", path.display(), bytes.len());
        }
    }

    let mut recommended = Vec::new();
    for (label, masking) in [
        ("recommended", Some(RECOMMENDED_MASKING)),
        ("masking 0", Some(0.0)),
        ("no sharpening", None),
    ] {
        for p in &PATCHES {
            let (x0, y0, x1, y1) = p.master;
            let patch = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
            let (row, lines) = both_paths(
                InputFormat::Tiff,
                &master,
                RECOMMENDED_REACH,
                masking,
                patch,
            );
            print_row(&format!("{label}: {}", p.name), &row);
            if masking == Some(RECOMMENDED_MASKING) {
                println!("  preview: {}\n  export:  {}", lines[0], lines[1]);
                println!(
                    "  the master's bands on the patch (linear BT.709 luma, σ finest first): {}",
                    patch_bands(&m, patch, 6)
                        .iter()
                        .map(|v| format!("{v:.5}"))
                        .collect::<Vec<_>>()
                        .join("/")
                );
                assert_bars(p.name, &row);
                recommended.push(row);
            }
        }
    }
    assert_bright(&recommended[0], &recommended[1]);

    // The master's noise against its brightness (Pass 94c, finding 2): the
    // finest band's σ per brightness bin, in linear light and after √, with
    // the patches' levels, to choose between a √ stage and a noise level per
    // brightness.
    noise_curve(&m, &PATCHES);

    // The denoise alone on the 24 MP master, at the recommended reach.
    let t = Instant::now();
    let (export, _) = graded(
        InputFormat::Tiff,
        master.clone(),
        grade(RECOMMENDED_REACH, None),
        tiff16(),
    );
    println!(
        "denoise at 6000×4000, reach {RECOMMENDED_REACH}, 8 threads: {:.2} s (with decode and encode)",
        t.elapsed().as_secs_f64()
    );

    if let Ok(dir) = std::env::var("PIXL_EYE_REVIEW") {
        let proxy = down(InputFormat::Tiff, master.clone(), tiff16());
        let (preview, _) = graded(
            InputFormat::Tiff,
            proxy,
            grade(RECOMMENDED_REACH, None),
            tiff16(),
        );
        let (sharpened, _) = graded(
            InputFormat::Tiff,
            master.clone(),
            grade(RECOMMENDED_REACH, Some(RECOMMENDED_MASKING)),
            tiff16(),
        );
        let frames = [
            ("master", linear(InputFormat::Tiff, &master), 1.0),
            ("export-denoised", linear(InputFormat::Tiff, &export), 1.0),
            (
                "export-sharpened",
                linear(InputFormat::Tiff, &sharpened),
                1.0,
            ),
            (
                "preview",
                linear(InputFormat::Tiff, &preview),
                f64::from(PROXY_SCALE),
            ),
        ];
        for p in &PATCHES {
            for (name, img, k) in &frames {
                // The crop around the patch, 8-bit sRGB, untagged.
                let (cx, cy) = (p.crop.0 as f64 * k, p.crop.1 as f64 * k);
                let edge = (CROP as f64 * k).round() as usize;
                let (cx, cy) = (cx.round() as usize, cy.round() as usize);
                let mut data = Vec::with_capacity(edge * edge * 3);
                for y in cy..cy + edge {
                    for x in cx..cx + edge {
                        for v in img.px[y * img.w + x] {
                            data.push((srgb(v) * 255.0).round() as u8);
                        }
                    }
                }
                let crop = Image {
                    width: edge as u32,
                    height: edge as u32,
                    channels: 3,
                    depth: Depth::Eight,
                    data,
                    meta: Meta::default(),
                };
                let bytes = encode_png(&crop);
                let slug = p.fixture.trim_end_matches(".png");
                std::fs::write(format!("{dir}/{slug}-{name}.png"), bytes).unwrap();
            }
        }
        println!("eye-review crops written to {dir}");
    }
}

/// Pass 106a's B1: 94c's bar 1 with the preview made from the RAW's blocks
/// (`RawResolution::Binned`) instead of the full master brought down: a
/// binned proxy averages the mosaic's noise where Lanczos3 averaged the
/// demosaiced frame's. The export is the full master graded with the RAW
/// sharpening, brought down to the proxy's size, as Playroom makes it.
///
/// - the 24 MP CR2: `Binned { factor: 2 }` (which is `Cell`) brought down
///   with Lanczos3 to 2560 px, on the two measured patches; the master brought
///   down, today's preview, printed beside it.
/// - `sony_a7r4.ARW` (61 MP): `Binned { factor: 4 }` as it is (≈ 2376 px),
///   on the flattest tile of the ungraded proxy (160 px, linear luma mean
///   0.02–0.5, the least noise), chosen before either path is graded.
///
/// A measurement against 94c's bar (the export brought down within
/// [`PREVIEW_TOLERANCE`] of the preview), printed, not asserted: a binned
/// preview misses it (Pass 106a, 2026-10-07: the CR2's chroma 21.5% and
/// 18.8% apart, the a7R IV's luma 25.1% and chroma 16.6%), which is why
/// HR-0.19-1 judges noise on a Cell or Full proxy.
#[test]
#[ignore = "61 MP takes minutes; run by hand under heavy"]
fn a_binned_preview_looks_like_the_export_brought_down() {
    let noisy = noisy_raw();
    let a7r4 = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/raws/sony_a7r4.ARW")
        .to_string_lossy()
        .into_owned();
    let develop = |path: &str, resolution: RawResolution| {
        run(ConvertRequest {
            raw: Some(RawMode::Develop {
                scaling: true,
                demosaic: true,
                white_balance: true,
                calibrate: true,
                srgb_gamma: false,
                crop: DngCrop::Best,
                resolution,
                colour: CameraColour::Container,
                dng_opcodes: DngOpcodes::APPLY,
            }),
            ..request(InputFormat::Raw, Source::Path(path.to_string()), tiff16())
        })
        .0
    };
    let to = |bytes: Vec<u8>, w: usize, h: usize| {
        run(ConvertRequest {
            resize: Resize::Exact {
                width: w as u32,
                height: h as u32,
            },
            ..request(InputFormat::Tiff, Source::Bytes(bytes), tiff16())
        })
        .0
    };
    // Every case is measured and printed, each miss of the bar named.
    let misses = std::cell::RefCell::new(Vec::new());
    let check = |what: &str, preview: &Linear, export_down: &Linear, patch| {
        let (p, e) = (noise(preview, patch, 5), noise(export_down, patch, 5));
        println!(
            "{what}: binned preview luma {:.4} chroma {:.4}; the export brought down luma {:.4} chroma {:.4}; apart {:.1} % / {:.1} %",
            p[0],
            p[1],
            e[0],
            e[1],
            100.0 * (e[0] - p[0]).abs() / p[0],
            100.0 * (e[1] - p[1]).abs() / p[1]
        );
        for (k, plane) in ["luma", "chroma"].iter().enumerate() {
            if (e[k] - p[k]).abs() / p[k] > PREVIEW_TOLERANCE {
                misses.borrow_mut().push(format!(
                    "{what}, {plane}: the export brought down {:.4} against the binned preview {:.4}",
                    e[k], p[k]
                ));
            }
        }
    };
    let reach = RECOMMENDED_REACH;

    // The CR2: Binned 2 (= Cell), then Lanczos3 to the export's 2560 px.
    let master = develop(&noisy, RawResolution::Full);
    let (export, _) = graded(
        InputFormat::Tiff,
        master.clone(),
        grade(reach, Some(RECOMMENDED_MASKING)),
        tiff16(),
    );
    let export_down = linear(
        InputFormat::Tiff,
        &down(InputFormat::Tiff, export, tiff16()),
    );
    let (w, h) = (export_down.w, export_down.h);
    let binned = to(develop(&noisy, RawResolution::Binned { factor: 2 }), w, h);
    let (preview, _) = graded(InputFormat::Tiff, binned, grade(reach, None), tiff16());
    let preview = linear(InputFormat::Tiff, &preview);
    let (today, _) = graded(
        InputFormat::Tiff,
        down(InputFormat::Tiff, master, tiff16()),
        grade(reach, None),
        tiff16(),
    );
    let today = linear(InputFormat::Tiff, &today);
    println!("the CR2: the proxy {w}×{h}");
    for p in &PATCHES {
        let (x0, y0, x1, y1) = p.master;
        let small = scaled((x0 as usize, y0 as usize, x1 as usize, y1 as usize));
        let t = noise(&today, small, 5);
        println!(
            "{}: today's preview (the master brought down) luma {:.4} chroma {:.4}",
            p.name, t[0], t[1]
        );
        check(&format!("CR2 {}", p.name), &preview, &export_down, small);
    }

    // sony_a7r4: Binned 4 as it is; the export brought down to its size.
    let binned = develop(&a7r4, RawResolution::Binned { factor: 4 });
    let proxy = linear(InputFormat::Tiff, &binned);
    let (w, h) = (proxy.w, proxy.h);
    let tile = 160;
    let mut best: Option<(f64, (usize, usize, usize, usize))> = None;
    for ty in (0..h - tile).step_by(tile) {
        for tx in (0..w - tile).step_by(tile) {
            let rect = (tx, ty, tx + tile, ty + tile);
            let mean = (ty..ty + tile)
                .flat_map(|y| (tx..tx + tile).map(move |x| (x, y)))
                .map(|(x, y)| {
                    let p = proxy.px[y * w + x];
                    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
                })
                .sum::<f64>()
                / (tile * tile) as f64;
            if !(0.02..=0.5).contains(&mean) {
                continue;
            }
            let n = noise(&proxy, rect, 5)[0];
            if best.is_none_or(|(b, _)| n < b) {
                best = Some((n, rect));
            }
        }
    }
    let (_, patch) = best.expect("a flat tile of mid brightness");
    println!("sony_a7r4: the proxy {w}×{h}, the flattest tile {patch:?}");
    let (preview, _) = graded(InputFormat::Tiff, binned, grade(reach, None), tiff16());
    let preview = linear(InputFormat::Tiff, &preview);
    let master = develop(&a7r4, RawResolution::Full);
    let (export, _) = graded(
        InputFormat::Tiff,
        master,
        grade(reach, Some(RECOMMENDED_MASKING)),
        tiff16(),
    );
    let export_down = linear(InputFormat::Tiff, &to(export, w, h));
    check("sony_a7r4 flattest tile", &preview, &export_down, patch);
    println!(
        "outside 94c's {:.0} % (HR-0.19-1):\n{}",
        PREVIEW_TOLERANCE * 100.0,
        misses.into_inner().join("\n")
    );
}
