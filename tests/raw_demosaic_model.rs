//! Pass 95's rest, C: a learned demosaic as `RawMode::Scene`'s `demosaic`
//! (`SceneDemosaic::Model`, demosaicnet Bayer and X-Trans, the roster's
//! refs). What it must do:
//! - refuse by field what it cannot do: another filter's model
//!   (`raw.demosaic.cfa`), a resolution with no demosaic (`raw.demosaic`),
//!   windows off the filter's period (`raw.demosaic.tiling`);
//! - say through `probe` which filter a RAW has (`raw_cfa`);
//! - develop a CR2 and an X-Trans RAF, naming the model, with each
//!   channel's mean within 2% of the classic demosaic's (a bar set before
//!   data: a wrong phase or a wrong curve moves colour by far more);
//! - give the same bytes at 1 and 8 threads, a region as the full render
//!   cut, and run on a caller's `ModelSession`.
//!
//! By hand (ignored): the red sofa's highlight border against the classic
//! demosaic (the bar). The cost at 24 MP is recorded in
//! docs/engine/raw.md.

#![cfg(feature = "enhance")]

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use serde_json::{Value, json};
use std::path::PathBuf;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn existing(path: PathBuf, fetch: &str) -> String {
    assert!(path.exists(), "missing {}: {fetch}", path.display());
    path.to_string_lossy().into_owned()
}

/// `tests/images/<name>`.
fn image(name: &str) -> String {
    existing(repo("tests/images").join(name), "a committed fixture")
}

/// `tests/raws/<name>`.
fn raws(name: &str) -> String {
    existing(repo("tests/raws").join(name), "run tests/raws/fetch.sh")
}

const CR2: &str = "raw_test.CR2";
const RAF: &str = "xtrans_test.RAF";

fn runtime_library() -> String {
    let dir = repo("tests/models/onnxruntime/lib");
    [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|n| dir.join(n))
    .find(|p| p.exists())
    .unwrap_or_else(|| {
        panic!(
            "no ONNX Runtime under {}: run tests/models/fetch.sh",
            dir.display()
        )
    })
    .to_string_lossy()
    .into_owned()
}

/// `{"$file"}` and `{"$host"}` holes filled.
fn fill(value: &Value, host: &Value) -> Value {
    match value {
        Value::Object(map) if map.len() == 1 && map.contains_key("$file") => json!(existing(
            repo("tests/models").join(map["$file"].as_str().unwrap()),
            "run tests/models/fetch.sh"
        )),
        Value::Object(map) if map.len() == 1 && map.contains_key("$host") => {
            host[map["$host"].as_str().unwrap()].clone()
        }
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), fill(v, host)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(|v| fill(v, host)).collect()),
        other => other.clone(),
    }
}

/// Model `id`'s ref from the roster (`models` or `pending`), on the CPU.
fn model(id: &str) -> DemosaicModel {
    let roster: Value =
        serde_json::from_str(&std::fs::read_to_string(repo("tests/models/roster.json")).unwrap())
            .unwrap();
    let entry = ["models", "pending"]
        .iter()
        .flat_map(|list| roster[*list].as_array().unwrap())
        .find(|m| m["id"] == id)
        .unwrap_or_else(|| panic!("{id} in the roster"))
        .clone();
    let host = json!({
        "runtime_library": runtime_library(),
        "provider": "Cpu",
        "session": { "threads": 8, "optimisation": "All", "deterministic": true, "intra_op_spinning": false, "cpu_arena": true, "dimensions": [] },
    });
    serde_json::from_value(fill(&entry["ref"], &host)).unwrap()
}

/// The roster's model for a file's filter.
fn model_for(file: &str) -> DemosaicModel {
    model(if file == RAF {
        "demosaicnet-xtrans"
    } else {
        "demosaicnet-bayer"
    })
}

fn scene(highlights: Highlights, resolution: RawResolution, demosaic: SceneDemosaic) -> RawMode {
    RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights,
        crop: DngCrop::Best,
        denoise: None,
        resolution,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic,
    }
}

fn request(path: &str, raw: RawMode, threads: u32) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(path.to_string()),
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
        colour: ColourPolicy::Preserve,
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

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn sink_size(report: &ConvertGraphReport) -> (usize, usize) {
    let detail = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output");
    let dims = detail.split_whitespace().nth(1).expect("W×H×C");
    let mut it = dims.split('×').map(|s| s.parse::<usize>().unwrap());
    (it.next().unwrap(), it.next().unwrap())
}

/// The frame's samples (linear PixlRGB, `f32`), its size and the report.
fn develop(r: ConvertRequest) -> (Vec<f32>, (usize, usize), ConvertGraphReport) {
    let report = convert(r).expect("the develop");
    let size = sink_size(&report);
    let samples = written_bytes(&report)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    (samples, size, report)
}

fn refused(r: ConvertRequest) -> String {
    match convert(r).map_err(|mut e| {
        if let PixlError::InvalidRequest { field, .. } = &mut e
            && let Some(rest) = field.strip_prefix("nodes[")
            && let Some(end) = rest.find("].")
        {
            let tail = &rest[end + 2..];
            *field = match tail.strip_prefix("mode.") {
                Some(r) => format!("raw.{r}"),
                None => tail.to_string(),
            };
        }
        e
    }) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("refused by a field: {other:?}"),
    }
}

#[test]
fn what_it_cannot_do_is_refused_by_its_field() {
    let cr2 = image(CR2);
    let bayer = model("demosaicnet-bayer");
    for resolution in [RawResolution::Cell, RawResolution::Binned { factor: 4 }] {
        assert_eq!(
            refused(request(
                &cr2,
                scene(
                    Highlights::Clip,
                    resolution,
                    SceneDemosaic::Model(bayer.clone())
                ),
                8
            )),
            "raw.demosaic",
            "{resolution:?}"
        );
    }
    let off_period = |dm: &DemosaicModel, width: u32, overlap: u32| DemosaicModel {
        tiling: ModelInput::Fixed {
            width,
            height: width,
            overlap,
        },
        ..dm.clone()
    };
    let xtrans = model("demosaicnet-xtrans");
    for dm in [off_period(&bayer, 512, 33), off_period(&xtrans, 512, 32)] {
        assert_eq!(
            refused(request(
                &cr2,
                scene(
                    Highlights::Clip,
                    RawResolution::Full,
                    SceneDemosaic::Model(dm)
                ),
                8
            )),
            "raw.demosaic.tiling"
        );
    }
    let unnamed = DemosaicModel {
        input: String::new(),
        ..bayer.clone()
    };
    assert_eq!(
        refused(request(
            &cr2,
            scene(
                Highlights::Clip,
                RawResolution::Full,
                SceneDemosaic::Model(unnamed)
            ),
            8
        )),
        "raw.demosaic.input"
    );
    // Another filter's model, once the file says which it has.
    for (file, dm) in [(cr2.clone(), xtrans), (image(RAF), bayer)] {
        assert_eq!(
            refused(request(
                &file,
                scene(
                    Highlights::Clip,
                    RawResolution::Full,
                    SceneDemosaic::Model(dm)
                ),
                8
            )),
            "raw.demosaic.cfa",
            "{file}"
        );
    }
}

#[test]
fn probe_says_which_filter_a_raw_has() {
    let probed = |path: String| probe(Source::Path(path)).unwrap().raw_cfa;
    assert_eq!(probed(image(CR2)), Some(RawCfa::Bayer));
    assert_eq!(probed(image(RAF)), Some(RawCfa::XTrans));
    assert_eq!(probed(raws("pentax_kx.DNG")), Some(RawCfa::Bayer));
    assert_eq!(probed(raws("leica_monochrom.DNG")), None);
    assert_eq!(probed(image("jpeg_test.jpeg")), None);
}

#[test]
fn it_develops_a_cr2_and_an_x_trans_raf_near_the_classic_colour_and_a_region_is_the_cut() {
    for file in [CR2, RAF] {
        let path = image(file);
        let dm = model_for(file);
        let (classic, size, _) = develop(request(
            &path,
            scene(
                Highlights::Clip,
                RawResolution::Full,
                SceneDemosaic::Classic,
            ),
            8,
        ));
        let (learned, lsize, report) = develop(request(
            &path,
            scene(
                Highlights::Clip,
                RawResolution::Full,
                SceneDemosaic::Model(dm.clone()),
            ),
            8,
        ));
        assert_eq!(size, lsize, "{file}: the same frame");
        assert!(
            report.render.nodes.iter().any(|n| n.kind == "RawDevelop"),
            "{file}: RawDevelop ran"
        );
        assert!(
            learned.iter().all(|v| v.is_finite()),
            "{file}: every sample a number"
        );
        let mean = |v: &[f32], c: usize| {
            v.iter()
                .skip(c)
                .step_by(3)
                .map(|&s| f64::from(s))
                .sum::<f64>()
                / (v.len() / 3) as f64
        };
        for c in 0..3 {
            let (a, b) = (mean(&classic, c), mean(&learned, c));
            eprintln!("{file} channel {c}: classic {a:.5}, model {b:.5}");
            assert!(
                (b - a).abs() <= 0.02 * a.abs(),
                "{file} channel {c}: the model's mean {b} against the classic {a}"
            );
        }
        let ms = report
            .render
            .nodes
            .iter()
            .find(|n| n.kind == "RawDevelop")
            .map_or(0, |n| n.micros / 1000);
        eprintln!("{file}: {}×{}, develop {ms} ms", size.0, size.1);
        if file != CR2 {
            continue;
        }
        // A region is the full render, cut (the one full-frame develop
        // with the model this suite makes is the one above).
        let (cut, (rw, rh), _) = develop(region(
            &path,
            scene(
                Highlights::Clip,
                RawResolution::Full,
                SceneDemosaic::Model(dm),
            ),
            8,
        ));
        assert_eq!((rw, rh), (300, 200));
        let w = size.0;
        for y in 0..rh {
            let at = ((REGION.y as usize + y) * w + REGION.x as usize) * 3;
            assert!(
                learned[at..at + rw * 3]
                    .iter()
                    .zip(&cut[y * rw * 3..(y + 1) * rw * 3])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "region row {y} is not the full render's"
            );
        }
    }
}

/// A 300 × 200 cut of the CR2. A Scene develop runs the whole frame and the
/// cut is taken after (docs/engine/raw.md): 168 model passes for the cut as
/// for the frame (measured 2026-10-14).
const REGION: Region = Region {
    x: 1201,
    y: 803,
    width: 300,
    height: 200,
    margin: 0,
};

fn region(path: &str, raw: RawMode, threads: u32) -> ConvertRequest {
    ConvertRequest {
        region: Some(REGION),
        ..request(path, raw, threads)
    }
}

/// One develop pair on the region: 1 thread against 8, and a caller's
/// session against none (a session never changes a sample), and a token
/// counting the progress against none (counting never changes one either).
#[test]
fn threads_and_a_session_change_no_sample() {
    let path = image(CR2);
    let dm = model("demosaicnet-bayer");
    let mode = || {
        scene(
            Highlights::InpaintOpposed,
            RawResolution::Full,
            SceneDemosaic::Model(dm.clone()),
        )
    };
    // With a token (E68): the learned develop counts exactly its model
    // windows, all laid out before the first runs.
    let token = CancelToken::new();
    let (eight, _, r0) = develop(ConvertRequest {
        cancel: Some(token.clone()),
        ..region(&path, mode(), 8)
    });
    let session = ModelSession::load(dm.model.clone(), None).expect("load demosaicnet");
    let (one, _, r1) = develop(ConvertRequest {
        sessions: vec![session],
        ..region(&path, mode(), 1)
    });
    assert!(
        one.iter()
            .zip(&eight)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "1 thread on a session and 8 without differ"
    );
    let p = token.progress();
    assert!(
        p.total > 0 && p.done == p.total,
        "the token counts the develop's model windows: {p:?}"
    );
    // RawDevelop exposes no structured report (only the node report); the
    // session serves the model and changes no sample.
    assert!(r0.render.nodes.iter().any(|n| n.kind == "RawDevelop"));
    assert!(r1.render.nodes.iter().any(|n| n.kind == "RawDevelop"));
}

// ── By hand ──────────────────────────────────────────────────────────────────

/// The sofa bar (2026-10-07). On a red sofa
/// (a private CR2, gitignored `.claude/samples/2026-10-06-red-sofa/`),
/// the sofa crop, 94b's speckle metric (K5 of `tests/develop_knee.rs`: a
/// 4-neighbour output step > 0.1 where the reference steps < 0.03), with
/// **the same pipeline's reference**: Scene `Unclipped` with the model as
/// the reference, the model with `InpaintOpposed` as the output; at most
/// 0.01% of the crop. The first bar's reference was the classic demosaic's
/// render, which scores any other demosaic's noise (the record: the rule
/// 2.19%, scale-to-fit 4.09%, in Pass 95); both figures are
/// printed. The sofa's `k` is 2.228, under the cap (4): its bytes are the
/// scale-to-fit experiment's that was chosen
/// (2026-10-07). With `PIXL_EYE_REVIEW` set, two strips: the crop's 400 × 300 as classic
/// | model | their difference × 4, and its middle 200 × 150 at 2×.
#[test]
#[ignore = "by hand: a private RAW, not in the repository"]
fn the_highlight_handling_adds_no_speckle_to_the_models_own_render() {
    let sofa = existing(
        repo(".claude/samples/2026-10-06-red-sofa/IMG_2344.CR2"),
        "a private RAW belongs there",
    );
    let srgb = |highlights: Highlights, demosaic: SceneDemosaic| {
        develop(ConvertRequest {
            colour: ColourPolicy::ConvertTo {
                to: ColourSpaceRef::LinearSrgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
            ..request(&sofa, scene(highlights, RawResolution::Full, demosaic), 8)
        })
    };
    let bayer = || SceneDemosaic::Model(model("demosaicnet-bayer"));
    let (classic_ref, (w, h), _) = srgb(Highlights::Unclipped, SceneDemosaic::Classic);
    let (classic, ..) = srgb(Highlights::InpaintOpposed, SceneDemosaic::Classic);
    let (learned_ref, ..) = srgb(Highlights::Unclipped, bayer());
    let (learned, _, report) = srgb(Highlights::InpaintOpposed, bayer());
    const CROP: (usize, usize, usize, usize) = (4600, 2300, 5600, 3300);
    let crop: Vec<usize> = (CROP.1..CROP.3)
        .flat_map(|y| (CROP.0..CROP.2).map(move |x| y * w + x))
        .collect();
    let speckle = |out: &[f32], reference: &[f32]| {
        let n = crop
            .iter()
            .filter(|&&i| {
                [1usize, w].iter().any(|&d| {
                    let j = i + d;
                    (0..3).any(|c| {
                        (out[j * 3 + c] - out[i * 3 + c]).abs() > 0.1
                            && (reference[j * 3 + c] - reference[i * 3 + c]).abs() < 0.03
                    })
                })
            })
            .count();
        100.0 * n as f64 / crop.len() as f64
    };
    let classic_own = speckle(&classic, &classic_ref);
    let model_own = speckle(&learned, &learned_ref);
    let model_against_ppg = speckle(&learned, &classic_ref);
    let _ = report;
    eprintln!(
        "IMG_2344 ({w}×{h}), the sofa crop, InpaintOpposed: speckle against the same pipeline's Unclipped: classic {classic_own:.4}%, model {model_own:.4}%; the model against the classic's Unclipped (the first bar's reference, for the record) {model_against_ppg:.4}%"
    );
    if let Ok(dir) = std::env::var("PIXL_EYE_REVIEW") {
        let tone = |v: f32| ((v.max(0.0) / (1.0 + v.max(0.0))).powf(1.0 / 2.2) * 255.0) as u8;
        let diff = |a: f32, b: f32| (((a - b).abs() * 4.0).min(1.0).powf(1.0 / 2.2) * 255.0) as u8;
        // Rows of classic | model | difference over `sw × sh` at (sx, sy),
        // each pixel `zoom × zoom`.
        let strip = |(sx, sy, sw, sh): (usize, usize, usize, usize), zoom: usize| {
            let mut out = Vec::with_capacity(sw * zoom * 3 * sh * zoom * 3);
            for y in 0..sh * zoom {
                for part in 0..3 {
                    for x in 0..sw * zoom {
                        let i = ((sy + y / zoom) * w + sx + x / zoom) * 3;
                        for c in 0..3 {
                            out.push(match part {
                                0 => tone(classic[i + c]),
                                1 => tone(learned[i + c]),
                                _ => diff(classic[i + c], learned[i + c]),
                            });
                        }
                    }
                }
            }
            out
        };
        let (sx, sy) = (CROP.0 + 300, CROP.1 + 350);
        for (name, area, zoom) in [
            ("sofa_scale_to_fit.png", (sx, sy, 400, 300), 1),
            ("sofa_scale_to_fit_2x.png", (sx + 100, sy + 75, 200, 150), 2),
        ] {
            let (_, _, sw, sh) = area;
            write_png(
                &PathBuf::from(&dir).join(name),
                &strip(area, zoom),
                (sw * zoom * 3) as u32,
                (sh * zoom) as u32,
            );
        }
    }
    assert!(
        model_own <= 0.01,
        "speckle against the model's own Unclipped: {model_own:.4}% (the bar: 0.01%)"
    );
    // The model's scale and cap are not exposed on RawDevelop's NodeReport.
}

/// An 8-bit RGB PNG of `rgb`, through the engine's encoder.
fn write_png(path: &std::path::Path, rgb: &[u8], width: u32, height: u32) {
    let img = Image {
        width,
        height,
        channels: 3,
        depth: Depth::Eight,
        data: rgb.to_vec(),
        meta: Default::default(),
    };
    let mut info = png::Info::default();
    info.width = width;
    info.height = height;
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = png::BitDepth::Eight;
    let mut out = Vec::new();
    let mut encoder = png::Encoder::with_info(&mut out, info).unwrap();
    encoder.set_compression(png::Compression::Balanced);
    encoder.set_filter(png::Filter::Adaptive);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&img.data).unwrap();
    writer.finish().unwrap();
    std::fs::write(path, out).unwrap();
}
