//! Pass 94b (0.18.0): Develop's highlight knee on a red-sofa RAW
//! (a private CR2, in the gitignored `.claude/samples/2026-10-06-red-sofa/`;
//! by hand, ignored). 0.17.0's rule switched hard at `max = 1`: noise
//! flipped neighbours across it (a speckle of red and white, 3.10% of the
//! crop) and brighter pixels clamped at code 65535 (25.38% of the crop).
//! The knee (`src/raw/develop.rs`; its unit tests hold K1–K4) is
//! continuous, monotone in every channel and below 1.
//!
//! Bars set before data (2026-10-07):
//! - K5, the speckle on the sofa crop (x 4600–5600, y 2300–3300): pixels
//!   whose output steps by > 0.1 in a channel to a 4-neighbour while the
//!   input (Scene, unclipped, linear sRGB: Develop's input to the rule)
//!   steps by < 0.03, ≤ 0.05% of the crop (P1 at τ 1.8: 0.021%);
//! - K6, 1 thread = 7 threads, bit for bit;
//! - K7, reported: the share the rule touches, the share at code 65535,
//!   the crop's share past 2.84 (the flat cores left), the time.
//!
//! The variants it chose among (0.17.0's rule, the ratio form, the ratio
//! form after `Scene`'s Blend or InpaintOpposed, three τ) were measured as
//! P1 and P2 behind `--features calibrate` and removed once one was
//! chosen (Pass 94b).

use pixl_engine::*;
use std::path::PathBuf;

fn sample(rel: &str) -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(".claude/samples")
        .join(rel);
    assert!(p.exists(), "missing {}", p.display());
    p
}

fn request(
    file: &std::path::Path,
    raw: RawMode,
    colour: ColourPolicy,
    threads: u32,
) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(file.to_string_lossy().into_owned()),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Bilinear,
        pixel: PixelSpec {
            depth: Some(Depth::F32),
            channels: Some(3),
        },
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        // Encode::Pixels reports its colour description (metadata.icc).
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        colour,
        raw: Some(raw),
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads,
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

/// Playroom's Develop (linear, 16-bit), read back as `f32` codes / 65535.
const DEVELOP: RawMode = RawMode::Develop {
    scaling: true,
    demosaic: true,
    white_balance: true,
    calibrate: true,
    srgb_gamma: false,
    crop: DngCrop::Best,
    resolution: RawResolution::Full,
    colour: CameraColour::Container,
    dng_opcodes: DngOpcodes::APPLY,
};

/// The frame as `(pixels, width, height)`, and the time it took in ms.
fn run(req: ConvertRequest) -> ((Vec<[f32; 3]>, usize, usize), f64) {
    let t = std::time::Instant::now();
    let report = convert(req).unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let bytes = match report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    };
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output");
    let dims = detail.split_whitespace().nth(1).expect("W×H×C");
    let mut it = dims.split('×').map(|s| s.parse::<usize>().unwrap());
    let (w, h) = (it.next().unwrap(), it.next().unwrap());
    let out = bytes
        .as_chunks::<12>()
        .0
        .iter()
        .map(|b| {
            let f = |k: usize| f32::from_ne_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            [f(0), f(4), f(8)]
        })
        .collect();
    ((out, w, h), ms)
}

const CROP: (usize, usize, usize, usize) = (4600, 2300, 5600, 3300);

/// Develop's input to the rule: Scene, unclipped, in linear sRGB.
fn scene_input(file: &std::path::Path) -> (Vec<[f32; 3]>, usize, usize) {
    let scene = RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    };
    run(request(
        file,
        scene,
        ColourPolicy::ConvertTo {
            to: ColourSpaceRef::LinearSrgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut: pixl_engine::ConvertGamut::Clip,
        },
        8,
    ))
    .0
}

#[test]
#[ignore]
fn develop_knee_keeps_the_red_sofa_smooth() {
    let sofa = sample("2026-10-06-red-sofa/IMG_2344.CR2");
    let (input, w, h) = scene_input(&sofa);
    let max = |p: [f32; 3]| p[0].max(p[1]).max(p[2]);
    let crop: Vec<usize> = (CROP.1..CROP.3)
        .flat_map(|y| (CROP.0..CROP.2).map(move |x| y * w + x))
        .collect();
    let share = |n: usize, of: usize| 100.0 * n as f64 / of as f64;
    let ((out, ow, oh), ms) = run(request(&sofa, DEVELOP, ColourPolicy::Preserve, 8));
    assert_eq!((ow, oh), (w, h), "Develop and Scene frame the same pixels");
    // K5: an output step > 0.1 where the input steps < 0.03.
    let speckle = crop
        .iter()
        .filter(|&&i| {
            [1usize, w].iter().any(|&d| {
                let j = i + d;
                (0..3).any(|c| {
                    (out[j][c] - out[i][c]).abs() > 0.1 && (input[j][c] - input[i][c]).abs() < 0.03
                })
            })
        })
        .count();
    let at_top = |idx: &mut dyn Iterator<Item = usize>| {
        let (mut n, mut all) = (0usize, 0usize);
        for i in idx {
            all += 1;
            n += usize::from(out[i].iter().any(|&v| v >= 1.0));
        }
        share(n, all)
    };
    println!(
        "K7: the knee touches {:.2}% of the frame (max > 0.8); at code 65535: frame {:.2}%, crop {:.2}%; the crop past 2.84 {:.2}%; {ms:.0} ms at 24 MP, 8 threads",
        share(input.iter().filter(|&&p| max(p) > 0.8).count(), w * h),
        at_top(&mut (0..w * h)),
        at_top(&mut crop.iter().copied()),
        share(
            crop.iter().filter(|&&i| max(input[i]) > 2.84).count(),
            crop.len()
        )
    );
    println!(
        "K5: speckle {:.3}% of the crop ({speckle} px)",
        share(speckle, crop.len())
    );
    assert!(
        share(speckle, crop.len()) <= 0.05,
        "K5: speckle {:.3}% of the crop",
        share(speckle, crop.len())
    );
    // K6.
    let ((one, ..), _) = run(request(&sofa, DEVELOP, ColourPolicy::Preserve, 1));
    let ((seven, ..), _) = run(request(&sofa, DEVELOP, ColourPolicy::Preserve, 7));
    assert!(
        one.iter()
            .zip(&seven)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())),
        "K6: 1 thread and 7 differ"
    );
}
