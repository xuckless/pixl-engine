//! `CmykSeparations`, `PlateTrap`, `PlateProof`, `EncodePlates` and
//! `Preflight` on synthetic pictures and a real CMYK profile.
//!
//! The profile (`common/cmyk.rs`) is Ghostscript's `ps_cmyk.icc` ("Artifex PS
//! CMYK Profile", a small perceptual CMYK output profile): enough to hold
//! the honest claims (white separates to no ink, black to heavy CMY)
//! without asserting any press's tables, which are the caller's profile's
//! business, never this test's.

#[path = "common/cmyk.rs"]
mod cmyk;
#[path = "common/graph.rs"]
mod graph;

use cmyk::cmyk_profile;
use graph::node;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::planes::mask_raster::MaskRaster;
use pixl_engine::graph::nodes::print::cmyk_separations::CmykSeparations;
use pixl_engine::graph::nodes::print::encode_plates::EncodePlates;
use pixl_engine::graph::nodes::print::plate_proof::PlateProof;
use pixl_engine::graph::nodes::print::plate_trap::PlateTrap;
use pixl_engine::graph::nodes::print::plates::{PlateInk, PlatesValue, SpotAlternate, SpotColour};
use pixl_engine::graph::nodes::print::preflight::{Preflight, ResolutionCheck};
use pixl_engine::graph::{Graph, Node, NodeKind, Resources, Uid, Value};
use pixl_engine::*;
use std::sync::Arc;

fn png_of(colour: png::ColorType, samples: &[u8], w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(colour);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(samples).unwrap();
    writer.finish().unwrap();
    out
}

fn rgb(samples: &[u8]) -> Vec<u8> {
    png_of(png::ColorType::Rgb, samples, samples.len() as u32 / 3, 1)
}

fn grey(samples: &[u8]) -> Vec<u8> {
    png_of(png::ColorType::Grayscale, samples, samples.len() as u32, 1)
}

fn decode(uid: u128, key: &str) -> Node {
    let kind = NodeKind::DecodeFile(DecodeFile {
        source: FileSource::Key(key.to_string()),
        input: InputFormat::Png,
        colour: SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        },
        gain_map: None,
        scale: DecodeScale::Full,
    });
    node(uid, kind, &[])
}

const PICTURE: u128 = 1;
const OUT: u128 = 9;

/// What node `OUT` of `nodes` makes, from the files "picture" and "other"
/// and the profile "profile".
fn run(
    nodes: Vec<Node>,
    picture: Vec<u8>,
    other: Vec<u8>,
    profile: Vec<u8>,
    threads: u32,
) -> Result<Value, PixlError> {
    let mut res = Resources::empty();
    for (key, bytes) in [("picture", picture), ("other", other), ("profile", profile)] {
        res.files.insert(key.to_string(), Arc::new(bytes));
    }
    let graph = Graph {
        nodes,
        outputs: vec![pixl_engine::graph::Output {
            name: "out".to_string(),
            from: Uid(OUT),
        }],
    };
    let report = pixl_engine::graph::render(pixl_engine::graph::RenderRequest {
        graph: graph.into(),
        outputs: vec!["out".to_string()],
        at: Time::ZERO,
        span: pixl_engine::graph::RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: Threads::Scoped(threads),
        limits: None,
        cancel: None,
        cache: None,
        resources: res,
    })?;
    Ok(report.outputs.into_iter().next().expect("one output").1)
}

fn separations_of(spots: Vec<SpotColour>, planes: &[(&str, u128)]) -> Node {
    let kind = NodeKind::CmykSeparations(CmykSeparations {
        profile: FileSource::Key("profile".to_string()),
        spots,
    });
    let mut inputs = vec![("image", PICTURE)];
    inputs.extend_from_slice(planes);
    node(OUT, kind, &inputs)
}

fn plates(picture: Vec<u8>, threads: u32) -> Arc<PlatesValue> {
    let nodes = vec![decode(PICTURE, "picture"), separations_of(Vec::new(), &[])];
    match run(nodes, picture, Vec::new(), cmyk_profile(), threads).expect("separates") {
        Value::Plates(p) => p,
        other => panic!("not plates: {other:?}"),
    }
}

#[track_caller]
fn refused(result: Result<Value, PixlError>) -> String {
    match result {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("expected InvalidRequest, got {other:?}"),
    }
}

#[test]
fn white_separates_to_no_ink_and_black_to_heavy_cmy() {
    // Pixel 0 white, pixel 1 black.
    let p = plates(rgb(&[255, 255, 255, 0, 0, 0]), 2);
    assert_eq!((p.rect.width, p.rect.height), (2, 1));
    let names: Vec<&str> = p.plates.iter().map(|p| p.ink.name()).collect();
    let densities: Vec<f32> = p.plates.iter().map(|p| p.ink.density()).collect();
    assert_eq!(densities, [0.61, 0.40, 0.16, 1.70]);
    assert_eq!(names, ["C", "M", "Y", "K"]);
    for plate in &p.plates {
        assert_eq!(plate.samples.len(), 2);
        assert_eq!(
            plate.samples[0],
            0,
            "white carries no ink on {}",
            plate.ink.name()
        );
        assert!(matches!(plate.ink, PlateInk::Process(_)));
    }
    // Black is made of the three chromatic inks in this profile (its K
    // table is empty: black generation is the profile's business).
    for plate in &p.plates[..3] {
        assert!(
            plate.samples[1] > 200,
            "{} for black: {}",
            plate.ink.name(),
            plate.samples[1]
        );
    }
}

#[test]
fn plates_are_identical_at_any_thread_count() {
    let png = rgb(&[255, 255, 255, 0, 0, 0, 200, 30, 90, 10, 220, 60]);
    assert_eq!(*plates(png.clone(), 1), *plates(png, 4));
}

#[test]
fn a_grey_source_separates() {
    let p = plates(grey(&[128, 255]), 2);
    assert_eq!(p.plates.len(), 4);
    assert_eq!(p.plates[0].samples[1], 0, "white grey carries no ink");
    assert!(p.plates[0].samples[0] > 0, "mid grey carries ink");
}

#[test]
fn alpha_and_a_bad_profile_are_refused_by_field() {
    let rgba = png_of(png::ColorType::Rgba, &[255, 0, 0, 255], 1, 1);
    for (name, picture, profile, field) in [
        ("alpha", rgba, cmyk_profile(), "image"),
        (
            "profile",
            rgb(&[255, 255, 255]),
            b"not an icc profile".to_vec(),
            "cmyk_profile",
        ),
    ] {
        let nodes = vec![decode(PICTURE, "picture"), separations_of(Vec::new(), &[])];
        let got = refused(run(nodes, picture, Vec::new(), profile, 2));
        assert!(got.ends_with(field), "{name}: {got}");
    }
}

/// A coverage plane read from the grey file "coverage" in the frame of the
/// picture node `frame`.
fn coverage(uid: u128, frame: u128, png: Vec<u8>) -> Node {
    let kind = NodeKind::MaskRaster(MaskRaster {
        raster: RasterMask {
            source: RasterRef::PngBytes(png),
            resampler: Resampler::Nearest,
        },
    });
    node(uid, kind, &[("frame", frame)])
}

#[test]
fn spot_plates_come_from_the_callers_planes_at_frame_size() {
    let spot = SpotColour {
        name: "Signal Orange".to_string(),
        alternate: SpotAlternate::Cmyk([0.0, 0.45, 0.85, 0.0]),
    };
    let picture = rgb(&[255, 255, 255, 0, 0, 0]);
    let nodes = vec![
        decode(PICTURE, "picture"),
        coverage(2, PICTURE, grey(&[255, 128])),
        separations_of(vec![spot.clone()], &[("spots", 2)]),
    ];
    let made = run(nodes, picture.clone(), Vec::new(), cmyk_profile(), 2).expect("separates");
    let Value::Plates(p) = made else {
        panic!("not plates")
    };
    assert_eq!(p.plates.len(), 5);
    assert_eq!(p.plates[4].ink, PlateInk::Spot(spot.clone()));
    assert_eq!(p.plates[4].samples, [255, 128]);

    // A plane of another size, framed by a picture of that size.
    let nodes = vec![
        decode(PICTURE, "picture"),
        decode(3, "other"),
        coverage(2, 3, grey(&[255, 128, 0])),
        separations_of(vec![spot], &[("spots", 2)]),
    ];
    let got = refused(run(nodes, picture, grey(&[0, 0, 0]), cmyk_profile(), 2));
    assert!(got.contains("spots[0]"), "{got}");
}

fn preflight(
    picture: Vec<u8>,
    total_ink_limit: f32,
    effective_ppi: f32,
) -> Result<Value, PixlError> {
    let kind = NodeKind::Preflight(Preflight {
        profile: FileSource::Key("profile".to_string()),
        total_ink_limit,
        min_dot: 0.02,
        resolution: ResolutionCheck::Check {
            effective_ppi,
            ppi_minimum: 150.0,
        },
    });
    let nodes = vec![
        decode(PICTURE, "picture"),
        node(OUT, kind, &[("image", PICTURE)]),
    ];
    run(nodes, picture, Vec::new(), cmyk_profile(), 2)
}

fn report(value: Result<Value, PixlError>) -> PreflightReport {
    match value.expect("measures") {
        Value::Measurement(m) => m
            .downcast_ref::<PreflightReport>()
            .expect("a preflight report")
            .clone(),
        other => panic!("not a measurement: {other:?}"),
    }
}

#[test]
fn preflight_passes_white_and_fails_black_over_a_stated_limit() {
    let white = report(preflight(rgb(&[255, 255, 255]), 3.0, 300.0));
    assert!(!white.profile_description.is_empty());
    assert_eq!(white.total_ink_max, 0.0);
    assert_eq!(white.pixels_over_limit, 0);
    assert_eq!(white.effective_ppi_ok, Some(true));
    assert_eq!(white.verdict, PreflightVerdict::Pass);

    let black = report(preflight(rgb(&[0, 0, 0]), 2.5, 300.0));
    assert!(black.total_ink_max > 2.9, "{}", black.total_ink_max);
    assert_eq!(black.pixels_over_limit, 1);
    assert!(
        matches!(black.verdict, PreflightVerdict::Failures(_)),
        "{:?}",
        black.verdict
    );
}

#[test]
fn preflight_fails_a_stated_resolution_below_the_minimum() {
    let got = report(preflight(rgb(&[255, 255, 255]), 3.0, 72.0));
    assert_eq!(got.effective_ppi_ok, Some(false));
    assert!(
        matches!(got.verdict, PreflightVerdict::Failures(_)),
        "{:?}",
        got.verdict
    );
}

#[test]
fn an_out_of_range_limit_is_refused_by_its_field() {
    let got = refused(preflight(rgb(&[255, 255, 255]), 4.5, 300.0));
    assert!(got.ends_with("total_ink_limit"), "{got}");
}

/// What `kind` makes of the plates of a white `w × h` picture, whose C, M, Y
/// and K hold no ink, with one spot plate per `spots` row as stated.
fn of_spots(
    kind: NodeKind,
    [w, h]: [u32; 2],
    spots: &[(SpotAlternate, Vec<u8>)],
) -> Result<Value, PixlError> {
    let mut nodes = vec![decode(PICTURE, "picture")];
    let mut colours = Vec::new();
    let mut planes = Vec::new();
    for (i, (alternate, plane)) in spots.iter().enumerate() {
        let uid = 20 + i as u128;
        let png = png_of(png::ColorType::Grayscale, plane, w, h);
        nodes.push(coverage(uid, PICTURE, png));
        planes.push(("spots", uid));
        colours.push(SpotColour {
            name: format!("spot {i}"),
            alternate: *alternate,
        });
    }
    let mut separated = separations_of(colours, &planes);
    separated.uid = Uid(8);
    nodes.extend([separated, node(OUT, kind, &[("plates", 8)])]);
    let white = vec![255; (w * h * 3) as usize];
    let picture = png_of(png::ColorType::Rgb, &white, w, h);
    run(nodes, picture, Vec::new(), cmyk_profile(), 2)
}

/// A light ink on the middle pixel of 7 × 7 and a darker one everywhere else:
/// the light one spreads under the darker over a disc, as far as the width at
/// this scale, weighted by the difference of their densities; the darker one
/// does not move. Yellow is 0.16 dense, cyan 0.61 and black 1.70.
#[test]
fn a_trap_spreads_the_lighter_ink_under_the_darker() {
    let yellow = SpotAlternate::Cmyk([0.0, 0.0, 1.0, 0.0]);
    let cyan = SpotAlternate::Cmyk([1.0, 0.0, 0.0, 0.0]);
    let black = SpotAlternate::Cmyk([0.0, 0.0, 0.0, 1.0]);
    // Each pixel's squared distance from the middle.
    let at =
        || (0..7i32).flat_map(|y| (0..7i32).map(move |x| (x - 3) * (x - 3) + (y - 3) * (y - 3)));
    let light: Vec<u8> = at().map(|d| if d == 0 { 255 } else { 0 }).collect();
    let dark: Vec<u8> = at().map(|d| if d == 0 { 0 } else { 255 }).collect();
    // (the darker ink, min_step, width, scale, radius, the ink spread)
    for (darker, min_step, width, scale, radius, spread) in [
        // 255 × (0.61 − 0.16) = 114.75.
        (cyan, 0.0, 2.0, 1.0, 2, 115),
        // The weight stops at 1.
        (black, 0.0, 2.0, 1.0, 2, 255),
        (cyan, 0.5, 2.0, 1.0, 2, 0),
        (cyan, 0.0, 4.0, 0.25, 1, 115),
        // Thinner than a proxy pixel: nothing.
        (cyan, 0.0, 1.0, 0.25, 0, 0),
    ] {
        let kind = NodeKind::PlateTrap(PlateTrap {
            width,
            scale,
            min_step,
        });
        let spots = [(yellow, light.clone()), (darker, dark.clone())];
        let Ok(Value::Plates(p)) = of_spots(kind, [7, 7], &spots) else {
            panic!("not plates");
        };
        let trapped: Vec<u8> = at()
            .map(|d| match d {
                0 => 255,
                d if d <= radius * radius => spread,
                _ => 0,
            })
            .collect();
        let case = (darker, min_step, width, scale);
        assert_eq!(p.plates.len(), 6, "{case:?}");
        assert!(
            p.plates[..4].iter().all(|p| p.samples == [0; 49]),
            "{case:?}"
        );
        assert_eq!(p.plates[4].samples, trapped, "{case:?}");
        assert_eq!(p.plates[5].samples, dark, "{case:?}");
    }
    for (width, scale, min_step, field) in [
        (-1.0, 1.0, 0.0, "width"),
        (33.0, 1.0, 0.0, "width"),
        (1.0, 0.0, 0.0, "scale"),
        (1.0, 1.5, 0.0, "scale"),
        (1.0, 1.0, 2.5, "min_step"),
    ] {
        let kind = NodeKind::PlateTrap(PlateTrap {
            width,
            scale,
            min_step,
        });
        let got = refused(of_spots(kind, [1, 1], &[]));
        assert!(got.ends_with(field), "{got} for {field}");
    }
}

fn proof_of(w: u32) -> NodeKind {
    NodeKind::PlateProof(PlateProof {
        canvas: [w, 1],
        profile: FileSource::Key("profile".to_string()),
    })
}

/// The proof's linear PixlRGB, pixel by pixel, of `spots` over white paper.
fn proofed(spots: &[(SpotAlternate, Vec<u8>)]) -> Vec<[f32; 3]> {
    let w = spots[0].1.len() as u32;
    match of_spots(proof_of(w), [w, 1], spots).expect("proofs") {
        Value::Image(i) => i.rgb.cpu().unwrap().as_chunks::<3>().0.to_vec(),
        other => panic!("not a picture: {other:?}"),
    }
}

#[test]
fn a_proof_filters_the_paper_by_each_ink() {
    // A neutral Lab spot is a grey of CIE luminance ((L + 16) / 116)³.
    let grey = |l: f32| SpotAlternate::Lab { l, a: 0.0, b: 0.0 };
    let y = |l: f32| ((l + 16.0) / 116.0).powi(3);
    let (half, light) = (y(50.0), y(75.0));
    let got = proofed(&[
        (grey(50.0), vec![0, 255, 0, 255, 128]),
        (grey(75.0), vec![0, 0, 255, 255, 0]),
    ]);
    let paper = got[0];
    assert!(paper.iter().all(|v| (v - 1.0).abs() < 0.02), "{paper:?}");
    let s = 128.0 / 255.0;
    let factors = [1.0, half, light, half * light, 1.0 - s + s * half];
    for (i, (px, factor)) in got.iter().zip(factors).enumerate() {
        for c in 0..3 {
            let want = paper[c] * factor;
            assert!((px[c] - want).abs() < 2e-3, "{i}: {px:?} for {want}");
        }
    }

    // A CMYK spot goes through the profile: each solid takes most from the
    // light it is named against, and black from all of it.
    for (inks, absorbed) in [
        ([1.0, 0.0, 0.0, 0.0], 0),
        ([0.0, 1.0, 0.0, 0.0], 1),
        ([0.0, 0.0, 1.0, 0.0], 2),
    ] {
        let solid = proofed(&[(SpotAlternate::Cmyk(inks), vec![0, 255])])[1];
        assert!(
            (0..3).all(|c| c == absorbed || solid[absorbed] < solid[c]),
            "{inks:?}: {solid:?}"
        );
    }
    let black = proofed(&[(SpotAlternate::Cmyk([0.0, 0.0, 0.0, 1.0]), vec![0, 255])])[1];
    assert!(black.iter().all(|v| *v < 0.5), "{black:?}");

    let got = refused(of_spots(proof_of(2), [1, 1], &[]));
    assert!(got.ends_with("canvas"), "{got}");
}

#[test]
fn encoded_plates_are_the_stated_bytes() {
    let spot = (
        SpotAlternate::Cmyk([0.0, 0.5, 1.0, 0.0]),
        vec![1, 2, 3, 4, 5, 6],
    );
    let kind = NodeKind::EncodePlates(EncodePlates {});
    let Ok(Value::Encoded(got)) = of_spots(kind, [3, 2], &[spot]) else {
        panic!("not a file");
    };
    let mut want = b"PXPL".to_vec();
    // Width, height and five plates, then C, M, Y, K and the spot.
    for n in [3u32, 2, 5] {
        want.extend(n.to_le_bytes());
    }
    want.extend([0; 24]);
    want.extend([1, 2, 3, 4, 5, 6]);
    assert_eq!(*got, want);
}
