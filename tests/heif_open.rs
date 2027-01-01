//! libheif stays open for the process once PIXL has used it (item 73).
//!
//! libheif counts `heif_init` and `heif_deinit`, loads its plugins when the
//! count leaves 0 and unloads them when it returns there. When every call
//! opened and closed it, a process converting one file at a time loaded every
//! plugin again on each call. In Fedora's dev image RPM Fusion's
//! `libheif-ffmpegdec.so` links libgomp, whose reloads exhaust glibc's static
//! TLS: the 15th AVIF export in a row failed with "Cannot open plugin
//! (dlopen)". Where no plugin needs static TLS the test passes either way;
//! where one does, it is the case that failed.
//!
//! It is a binary of its own, with one test, and it only encodes: another
//! call overlapping these would hold libheif open, and a HEIF decode left it
//! open for the rest of the process even before (libheif opens itself,
//! unmatched, when a context is made while it is closed), so either would
//! hide what the test is about.

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::*;
use std::path::PathBuf;

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn request(input: InputFormat, source: Source, encode: Encode) -> ConvertRequest {
    ConvertRequest {
        source,
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode,
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 4,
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
        limits: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

#[test]
fn twenty_avif_exports_in_a_row_each_succeed() {
    let avif = Encode::Avif {
        quality: 50,
        lossless: false,
        bit_depth: 8,
        chroma: Chroma::Yuv420,
        speed: 9,
        matrix: YCbCrMatrix::Bt709,
        gain_map: None,
        threads: 4,
        tune: AvifTune::Iq,
        tiling: AvifTiling::Single,
    };
    let mut first: Option<Vec<u8>> = None;
    for round in 0..20 {
        // An export: a PNG into an AVIF (libheif's encoder).
        let export = convert(ConvertRequest {
            resize: Resize::Exact {
                width: 674,
                height: 294,
            },
            ..request(
                InputFormat::Png,
                Source::Path(fixture("test222.png")),
                avif.clone(),
            )
        })
        .unwrap_or_else(|e| panic!("export {round}: {e}"));
        let bytes = match export.written {
            Written::Bytes(b) => b,
            Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
        };
        // The same request writes the same file every time.
        match &first {
            None => first = Some(bytes.clone()),
            Some(f) => assert_eq!(&bytes, f, "export {round} wrote another file"),
        }
    }
}
