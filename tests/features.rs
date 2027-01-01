//! A format whose Cargo feature this build left out is refused, naming the
//! feature. In a build with every feature there is nothing to refuse; run it
//! with `--no-default-features`.

use pixl_engine::{PixlError, Source, probe};

#[test]
fn a_format_left_out_is_refused_naming_its_feature() {
    // Each format's signature, from its own specification.
    let rows: [(&str, bool, &[u8]); 4] = [
        ("jpeg", cfg!(feature = "jpeg"), &[0xFF, 0xD8, 0xFF, 0xE0]),
        ("webp", cfg!(feature = "webp"), b"RIFF\0\0\0\0WEBPVP8 "),
        ("jxl", cfg!(feature = "jxl"), &[0xFF, 0x0A]),
        ("raw", cfg!(feature = "raw"), b"FUJIFILMCCD-RAW"),
    ];
    for (feature, built, signature) in rows {
        if built {
            continue;
        }
        let refused = probe(Source::Bytes(signature.to_vec())).unwrap_err();
        assert!(
            matches!(refused, PixlError::Unsupported { .. }),
            "{feature}: {refused:?}"
        );
        assert!(
            refused
                .to_string()
                .contains(&format!("`{feature}` feature")),
            "{feature}: {refused}"
        );
    }
}
