//! `CmykSeparations`, `PlateTrap`, `PlateProof`, `EncodePlates` and
//! `Preflight` on synthetic pictures and a real CMYK profile.
//!
//! The profile embedded below is Ghostscript's `ps_cmyk.icc` ("Artifex PS
//! CMYK Profile", a small perceptual CMYK output profile): enough to hold
//! the honest claims (white separates to no ink, black to heavy CMY)
//! without asserting any press's tables, which are the caller's profile's
//! business, never this test's.

#[path = "common/graph.rs"]
mod graph;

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

fn cmyk_profile() -> Vec<u8> {
    const HEX: &str = concat!(
        "000014dc000000000420000070727472434d594b58595a20000000000000000000000000616373704150504c000000000000",
        "0000000000000000000000000000000000000000f6d6000100000000d32d0000000000000000000000000000000000000000",
        "000000000000000000000000000000000000000000000000000000000000000664657363000000cc0000004c637072740000",
        "01180000005c777470740000017400000014626b70740000018800000014413242300000019c00000f00423241300000109c",
        "000004406d6c756300000000000000010000000c656e55530000002e0000001c004100720074006900660065007800200050",
        "005300200043004d0059004b002000500072006f00660069006c0065cdcd6d6c756300000000000000010000000c656e5553",
        "0000003e0000001c0043006f00700079007200690067006800740020004100720074006900660065007800200053006f0066",
        "0074007700610072006500200032003000310030cdcd58595a20000000000000f6d5000100000000d32c58595a2000000000",
        "0000000000000000000000006d66743200000000040305000001000000000000000000000000000000010000000000000000",
        "00000000000000010000000200020000ffff0000ffff0000ffff0000ffff7b6b7fff69965c905fff4f303db53fff34cb1eda",
        "1fff1a6500000000000076a57dfa51c357ca5dfa375d38ef3dfa1cf71a141dfa029200000000000071de7bf439ef53045bf4",
        "1f8934293bf405241a141dfa02920000000000006d1879ee221c4e3d59ee07b634293bf405241a141dfa0292000000000000",
        "685277e80a484e3d59ee07b634293bf405241a141dfa029200000000000074d96bfa67a455fe4bfa4d3e37232bfa32d81849",
        "0bfa1873000000000000701369f44fd0513849f4356a325d29f41b05138209f4009f0000000000006b4d67ee37fc4c7247ee",
        "1d972d9727ee0331138209f4009f000000000000668765e8202947ac45e805c32d9727ee0331138209f4009f000000000000",
        "61c063e2085547ac45e805c32d9727ee0331138209f4009f0000000000006e4757f565b14f6d37f54b4b309217f530e61849",
        "0bfa1873000000000000698155ef4ddd4aa635ef33782bcc15ef1912138209f4009f00000000000064bb53e9360a45e033e9",
        "1ba4270513e9013e138209f4009f0000000000005ff551e31e36411a31e303d1270513e9013e138209f4009f000000000000",
        "5b2f4fdd0663411a31e303d1270513e9013e138209f4009f00000000000067b643ef63be48db23ef4959309217f530e61849",
        "0bfa187300000000000062f041e94beb441521e931852bcc15ef1912138209f4009f0000000000005e293fe334173f4f1fe3",
        "19b2270513e9013e138209f4009f00000000000059633ddd1c443a881ddd01de270513e9013e138209f4009f000000000000",
        "549d3bd704703a881ddd01de270513e9013e138209f4009f00000000000061242fea61cc48db23ef4959309217f530e61849",
        "0bfa18730000000000005c5e2de449f8441521e931852bcc15ef1912138209f4009f00000000000057982bde32253f4f1fe3",
        "19b2270513e9013e138209f4009f00000000000052d229d81a513a881ddd01de270513e9013e138209f4009f000000000000",
        "4e0b27d2027d3a881ddd01de270513e9013e138209f4009f00000000000067e8760b68f7490d560b4e912a32360b342b0b57",
        "160b19c60000000000006322740551234447540536bd256c34051c580691140501f20000000000005e5b71ff39503f8151ff",
        "1eea20a631ff04840691140501f200000000000059956ff9217c3aba4ff9071620a631ff04840691140501f2000000000000",
        "54cf6df309a93aba4ff9071620a631ff04840691140501f2000000000000615662056704427b42054c9e23a02205323904c6",
        "020517d30000000000005c905fff4f303db53fff34cb1eda1fff1a6500000000000000000000000057ca5dfa375d38ef3dfa",
        "1cf71a141dfa029200000000000000000000000053045bf41f8934293bf405241a141dfa0292000000000000000000000000",
        "4e3d59ee07b634293bf405241a141dfa02920000000000000000000000005ac44e0065113bea2e004aac1d0f0e00304604c6",
        "020517d300000000000055fe4bfa4d3e37232bfa32d818490bfa1873000000000000000000000000513849f4356a325d29f4",
        "1b05138209f4009f0000000000000000000000004c7247ee1d972d9727ee0331138209f4009f000000000000000000000000",
        "47ac45e805c32d9727ee0331138209f4009f000000000000000000000000543339fa631f355819fa48b91d0f0e00304604c6",
        "020517d30000000000004f6d37f54b4b309217f530e618490bfa18730000000000000000000000004aa635ef33782bcc15ef",
        "1912138209f4009f00000000000000000000000045e033e91ba4270513e9013e138209f4009f000000000000000000000000",
        "411a31e303d1270513e9013e138209f4009f0000000000000000000000004da125f5612c355819fa48b91d0f0e00304604c6",
        "020517d300000000000048db23ef4959309217f530e618490bfa1873000000000000000000000000441521e931852bcc15ef",
        "1912138209f4009f0000000000000000000000003f4f1fe319b2270513e9013e138209f4009f000000000000000000000000",
        "3a881ddd01de270513e9013e138209f4009f00000000000000000000000054656c166857358a4c164df116af2c16338c0b57",
        "160b19c60000000000004f9f6a10508430c44a10361e11e92a101bb80691140501f20000000000004ad8680a38b02bfe480a",
        "1e4a0d23280a03e50691140501f20000000000004612660520dd2737460506770d23280a03e50691140501f2000000000000",
        "414c63ff09092737460506770d23280a03e50691140501f20000000000004dd3581166652ef838114bff101d1811319904c6",
        "020517d3000000000000490d560b4e912a32360b342b0b57160b19c60000000000000000000000004447540536bd256c3405",
        "1c580691140501f20000000000000000000000003f8151ff1eea20a631ff04840691140501f2000000000000000000000000",
        "3aba4ff9071620a631ff04840691140501f20000000000000000000000004741440b64722867240b4a0c098c040b2fa704c6",
        "020517d3000000000000427b42054c9e23a02205323904c6020517d30000000000000000000000003db53fff34cb1eda1fff",
        "1a6500000000000000000000000000000000000038ef3dfa1cf71a141dfa0292000000000000000000000000000000000000",
        "34293bf405241a141dfa029200000000000000000000000000000000000040b03006627f21d51006481a098c040b2fa704c6",
        "020517d30000000000003bea2e004aac1d0f0e00304604c6020517d300000000000000000000000037232bfa32d818490bfa",
        "1873000000000000000000000000000000000000325d29f41b05138209f4009f000000000000000000000000000000000000",
        "2d9727ee0331138209f4009f0000000000000000000000000000000000003a1e1c00608d21d51006481a098c040b2fa704c6",
        "020517d3000000000000355819fa48b91d0f0e00304604c6020517d3000000000000000000000000309217f530e618490bfa",
        "18730000000000000000000000000000000000002bcc15ef1912138209f4009f000000000000000000000000000000000000",
        "270513e9013e138209f4009f00000000000000000000000000000000000040e2622267b8220742224d5216af2c16338c0b57",
        "160b19c60000000000003c1c601c4fe41d41401c357e11e92a101bb80691140501f200000000000037555e163811187b3e16",
        "1dab0d23280a03e50691140501f2000000000000328f5c10203d13b43c1005d70d23280a03e50691140501f2000000000000",
        "2dc95a0a086a13b43c1005d70d23280a03e50691140501f20000000000003a504e1c65c51b752e1c4b5f101d1811319904c6",
        "020517d3000000000000358a4c164df116af2c16338c0b57160b19c600000000000000000000000030c44a10361e11e92a10",
        "1bb80691140501f20000000000000000000000002bfe480a1e4a0d23280a03e50691140501f2000000000000000000000000",
        "2737460506770d23280a03e50691140501f200000000000000000000000033be3a1763d214e41a17496d098c040b2fa704c6",
        "020517d30000000000002ef838114bff101d1811319904c6020517d30000000000000000000000002a32360b342b0b57160b",
        "19c6000000000000000000000000000000000000256c34051c580691140501f2000000000000000000000000000000000000",
        "20a631ff04840691140501f20000000000000000000000000000000000002d2d261161e00e520611477a098c040b2fa704c6",
        "020517d30000000000002867240b4a0c098c040b2fa704c6020517d300000000000000000000000023a02205323904c60205",
        "17d30000000000000000000000000000000000001eda1fff1a65000000000000000000000000000000000000000000000000",
        "1a141dfa0292000000000000000000000000000000000000000000000000269b120c5fed0e520611477a098c040b2fa704c6",
        "020517d300000000000021d51006481a098c040b2fa704c6020517d30000000000000000000000001d0f0e00304604c60205",
        "17d300000000000000000000000000000000000018490bfa1873000000000000000000000000000000000000000000000000",
        "138209f4009f0000000000000000000000000000000000000000000000002d5f582d6718220742224d5216af2c16338c0b57",
        "160b19c6000000000000289956274f451d41401c357e11e92a101bb80691140501f200000000000023d254213771187b3e16",
        "1dab0d23280a03e50691140501f20000000000001f0c521b1f9e13b43c1005d70d23280a03e50691140501f2000000000000",
        "1a46501507ca13b43c1005d70d23280a03e50691140501f200000000000026cd442865261b752e1c4b5f101d1811319904c6",
        "020517d3000000000000220742224d5216af2c16338c0b57160b19c60000000000000000000000001d41401c357e11e92a10",
        "1bb80691140501f2000000000000000000000000187b3e161dab0d23280a03e50691140501f2000000000000000000000000",
        "13b43c1005d70d23280a03e50691140501f2000000000000000000000000203b3022633314e41a17496d098c040b2fa704c6",
        "020517d30000000000001b752e1c4b5f101d1811319904c6020517d300000000000000000000000016af2c16338c0b57160b",
        "19c600000000000000000000000000000000000011e92a101bb80691140501f2000000000000000000000000000000000000",
        "0d23280a03e50691140501f200000000000000000000000000000000000019aa1c1d61400e520611477a098c040b2fa704c6",
        "020517d300000000000014e41a17496d098c040b2fa704c6020517d3000000000000000000000000101d1811319904c60205",
        "17d30000000000000000000000000000000000000b57160b19c6000000000000000000000000000000000000000000000000",
        "0691140501f2000000000000000000000000000000000000000000000000131808175f4e0e520611477a098c040b2fa704c6",
        "020517d30000000000000e520611477a098c040b2fa704c6020517d3000000000000000000000000098c040b2fa704c60205",
        "17d300000000000000000000000000000000000004c6020517d3000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000000ffff0000ffff0000ffffcdcdcdcdcdcdcdcd",
        "cdcd6d6674320000000003040500000213000000000000000000000000000002000200000000000000000000000000026cad",
        "000200020000ffff0000ffff0000ffffffffffffffff0000fffffe3bb8c40000fffffc7871890000fffffab42a4d0000ffff",
        "f8f000000000ffff855dffff0000ffff839ac1c50000ffff81d67a890000ffff8012334e0000ffff7e4f00000000ffff0abc",
        "ffff0000ffff08f8cac50000ffff0734838a0000ffff05713c4f0000ffff03ad00000000ffff0000ffff0000ffff0000d3c6",
        "0000ffff00008c8b0000ffff000045500000ffff000000000000ffff0000ffff0000ffff0000dcc70000ffff0000958b0000",
        "ffff00004e500000ffff00000715000086e4fffffe3a000098eaffffb6ff0000aaf0ffff6fc30000bcf5ffff28880000cefb",
        "ffff00000000adfac1c3ffff0000bfffbfffbfff0000d205be3c78c40000e40bbc7831890000f610bab400000000d50f4721",
        "ffff0000e715455ec9000000f91a439a81c50000ffff41d63a8a0000ffff401300000000fc240000ffff0000ffff0000d201",
        "0000ffff00008ac50000ffff0000438a0000ffff000000000000ffff0000ffff0000ffff0000db010000ffff000093c60000",
        "ffff00004c8b0000ffff0000055000000dcafffffc7400001fd0ffffb539000031d5ffff6dfe000043dbffff26c3000055e0",
        "ffff0000000034dffe29ffff000046e5fc65be3a000058eafaa176ff00006af0f8de2fc400007cf6f71a000000005bf48387",
        "ffff00006dfa81c3c73b0000800080007fff000092057e3c38c40000a40b7c7800000000830a08e5ffff0000950f0722d03b",
        "0000a715055e89000000b91a039a41c50000cb2001d700000000aa1f0000ffff0000bc250000d93c0000ce2a000092010000",
        "e03000004ac60000f2350000038b00000000fffffaaf00000000ffffb37400000000ffff6c3900000000ffff24fe00000000",
        "ffff000000000000ffffffff00000000ffffbc7500000000ffff753a00000000ffff2dfe000003dbffff000000000000bfed",
        "ffff00000000be29c575000006e5bc657e3a000018ebbaa236ff00002af0b8de0000000009ef454bffff00001bf54387ce76",
        "00002dfa41c4873b0000400040004000000052063e3c0000000031040000ffff0000430a0000d777000055100000903c0000",
        "6715000049000000791b000001c500000000fffff8ea00000000ffffb1af00000000ffff6a7400000000ffff233800000000",
        "ffff000000000000ffffffff00000000ffffbaaf00000000ffff737400000000ffff2c3900000000ffff000000000000fc52",
        "ffff00000000fa8fc3b000000000f8cb7c7500000000f707353a00000000f54400000000000081b1ffff000000007fedccb1",
        "000000007e298576000000007c663e3a000000007aa2000000000000070fffff00000000054bd5b20000000003878e760000",
        "000001c4473b000000000000000000000000ffff0000ffff0000ffff0000ffffcdcdcdcdcdcdcdcd"
    );
    (0..HEX.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&HEX[i..i + 2], 16).unwrap())
        .collect()
}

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
        graph,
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
    let at = || {
        (0..7i32).flat_map(|y| (0..7i32).map(move |x| (x - 3) * (x - 3) + (y - 3) * (y - 3)))
    };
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
