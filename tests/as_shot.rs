//! A RAW's as-shot white, as `probe` reports it: the camera's white-balance
//! multipliers through its colour matrix to CIE xy, and from there to the
//! temperature and tint the `WhiteBalance` grade op takes.

use pixl_engine::*;
use std::path::PathBuf;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: these tests run against real files, not synthetic ones",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

#[test]
fn a_raws_as_shot_white_is_a_plausible_daylight_or_tungsten_white() {
    let info = probe(Source::Path(fixture("raw_test.CR2"))).unwrap();
    assert!(info.is_raw_mosaic);
    let white = info
        .as_shot_white
        .expect("a Canon CR2 records its white balance and has a colour matrix");
    println!(
        "raw_test.CR2 as shot: x {:.4} y {:.4}, {:.0} K, tint {:+.4}",
        white.x, white.y, white.temperature_kelvin, white.tint
    );
    assert!(
        (2500.0..=9000.0).contains(&white.temperature_kelvin),
        "{} K is not a white a camera balances for",
        white.temperature_kelvin
    );
    assert!(white.tint.abs() < 0.05, "tint {}", white.tint);
    // xy is a chromaticity near the white locus.
    assert!((0.25..0.5).contains(&white.x) && (0.25..0.45).contains(&white.y));

    // The numbers are the op's own and inside its ranges.
    assert!((1667.0..=25000.0).contains(&white.temperature_kelvin));
    assert!(white.tint.abs() <= 0.1);
}

#[test]
fn only_a_raw_reports_an_as_shot_white() {
    for name in ["sfsfs.png", "jpeg_test.jpeg", "heic_test.heic"] {
        let info = probe(Source::Path(fixture(name))).unwrap();
        assert_eq!(info.as_shot_white, None, "{name}");
    }
}
