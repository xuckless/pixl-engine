//! `suggest_encode` against real files: what `probe` reads about each format's
//! own encoding, and the `Encode` (or the refusal) it turns into.
//!
//! The JPEG, TIFF, WebP and JXL sources are made on the fly by `convert` from
//! the PNG fixtures, into a temp directory; nothing is written into
//! `tests/images/`. A missing fixture fails the test — it never skips.

use pixl_engine::*;
use std::path::PathBuf;

const PNG_SDR: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit
const PNG_16BIT: &str = "png_test.png"; // 3000x2000 RGB 16-bit
const HEIC: &str = "heic_test.heic"; // 6000x4000, HEVC
const RAW: &str = "raw_test.CR2"; // Canon Bayer mosaic

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the suggestion tests run against real images, not synthetic ones",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

/// Encode a PNG fixture into `name` with `encode`, and return the path.
fn made_from_png(source: &str, name: &str, encode: Encode, channels: Option<u8>) -> String {
    let out = scratch(name);
    let src = fixture(source);
    // An untagged synthetic file uses the old formats' sRGB fallback.
    let mut colour = ColourPolicy::Preserve;
    if let Ok(info) = probe(Source::Path(src.clone()))
        && !info.has_icc
        && !info.has_cicp
        && info.transfer == SignalTransfer::Sdr
    {
        colour = ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        };
    }
    convert(ConvertRequest {
        source: Source::Path(src),
        sink: Sink::Path(out.clone()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: None,
            channels,
        },
        encode,
        metadata: MetadataPolicy::strip_all(),
        colour,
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
    })
    .unwrap_or_else(|e| panic!("could not make {name}: {e}"));
    out
}

fn unsupported_detail(result: Result<Encode, PixlError>) -> String {
    match result {
        Err(PixlError::Unsupported { operation, detail }) => {
            assert_eq!(operation, "suggest_encode");
            detail
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

// ── JPEG ──────────────────────────────────────────────────────────────────────

#[test]
fn a_jpeg_with_standard_tables_suggests_the_quality_that_made_it() {
    let encode = Encode::Jpeg {
        quality: 73,
        subsampling: Subsampling::Yuv420,
        optimize: true,
        gain_map: None,
    };
    let path = made_from_png(PNG_SDR, "suggest_q73.jpg", encode.clone(), Some(3));
    let info = probe(Source::Path(path)).unwrap();

    let jpeg = info.jpeg.clone().expect("probe fills the JPEG record");
    assert_eq!(jpeg.quality, Some(73));
    assert_eq!(jpeg.subsampling, Some(Subsampling::Yuv420));
    assert_eq!(jpeg.components, 3);
    assert!(!jpeg.progressive);
    assert!(
        jpeg.optimized_huffman,
        "optimize: true must show up as non-standard Huffman tables"
    );
    assert_eq!(jpeg.luma_quant_table.len(), 64);
    assert!(jpeg.chroma_quant_table.is_some());
    assert!(
        info.heif.is_none()
            && info.png.is_none()
            && info.webp.is_none()
            && info.jxl.is_none()
            && info.tiff.is_none(),
        "only the source's own record is filled"
    );

    assert_eq!(suggest_encode(info, 4).unwrap(), encode);
}

#[test]
fn a_jpeg_with_custom_quantisation_tables_refuses_to_name_a_quality() {
    let path = made_from_png(
        PNG_SDR,
        "suggest_custom_dqt.jpg",
        Encode::Jpeg {
            quality: 73,
            subsampling: Subsampling::Yuv420,
            optimize: true,
            gain_map: None,
        },
        Some(3),
    );
    let mut bytes = std::fs::read(&path).unwrap();

    // Patch one luma entry in place: the DQT marker, its two length bytes, the
    // Pq/Tq byte, then the DC term. Nudging it by one leaves a valid table that
    // no libjpeg quality produces.
    let dqt = bytes
        .windows(2)
        .position(|w| w == [0xFF, 0xDB])
        .expect("the JPEG has a DQT segment");
    let entry = dqt + 5;
    bytes[entry] = if bytes[entry] == 255 {
        254
    } else {
        bytes[entry] + 1
    };

    let info = probe(Source::Bytes(bytes)).unwrap();
    assert_eq!(info.jpeg.as_ref().unwrap().quality, None);
    let detail = unsupported_detail(suggest_encode(info, 4));
    assert!(detail.contains("quant"), "{detail}");
    assert!(detail.contains("encode.quality"), "{detail}");
}

// ── HEIF ──────────────────────────────────────────────────────────────────────

#[test]
fn a_lossy_heif_says_it_cannot_know_the_quality_it_was_encoded_at() {
    let info = probe(Source::Path(fixture(HEIC))).unwrap();
    let heif = info.heif.clone().expect("probe fills the HEIF record");
    assert_eq!(heif.codec, HeifCodec::Hevc);
    assert!(matches!(heif.bit_depth, 8 | 10 | 12));
    assert_eq!(
        heif.bit_depth, info.bits,
        "hvcC and libheif must agree on the bit depth"
    );

    let detail = unsupported_detail(suggest_encode(info, 4));
    assert!(detail.contains("quality"), "{detail}");
    assert!(
        detail.contains(&format!("bit_depth: {}", heif.bit_depth)),
        "the refusal must state the depth it read: {detail}"
    );
    assert!(
        detail.contains(&format!("Chroma::{:?}", heif.chroma.unwrap())),
        "the refusal must state the chroma it read: {detail}"
    );
    // HEIC is read but not written: the literal is the AVIF one, and says why.
    assert!(detail.contains("Encode::Avif"), "{detail}");
    assert!(!detail.contains("Encode::Heic"), "{detail}");
    assert!(detail.contains("does not write HEIC"), "{detail}");
}

// ── TIFF ──────────────────────────────────────────────────────────────────────

#[test]
fn a_tiff_suggestion_reproduces_the_compression_the_source_used() {
    let path = made_from_png(
        PNG_SDR,
        "suggest_lzw.tif",
        Encode::Tiff {
            compression: TiffCompression::Lzw,
        },
        None,
    );
    let info = probe(Source::Path(path)).unwrap();
    let tiff = info.tiff.clone().expect("probe fills the TIFF record");
    assert_eq!(tiff.compression, Some(TiffCompression::Lzw));
    assert_eq!(tiff.predictor, 1);
    assert!(!tiff.planar);
    assert_eq!(
        suggest_encode(info, 4).unwrap(),
        Encode::Tiff {
            compression: TiffCompression::Lzw
        }
    );
}

// ── PNG ───────────────────────────────────────────────────────────────────────

#[test]
fn a_png_suggestion_is_the_smallest_lossless_setting() {
    let info = probe(Source::Path(fixture(PNG_16BIT))).unwrap();
    let png = info.png.clone().expect("probe fills the PNG record");
    assert_eq!(png.bit_depth, 16);
    assert_eq!(png.color_type, "Rgb");
    assert!(!png.interlaced);
    assert!(!png.has_palette);
    assert_eq!(
        suggest_encode(info, 4).unwrap(),
        Encode::Png {
            compression: PngCompression::Best,
            filter: PngFilter::Adaptive
        }
    );
}

// ── WebP ──────────────────────────────────────────────────────────────────────

#[test]
fn a_lossless_webp_is_matched_and_a_lossy_one_is_refused_by_field_name() {
    let lossless = made_from_png(
        PNG_SDR,
        "suggest_lossless.webp",
        Encode::WebP {
            quality: 100,
            lossless: true,
            method: 4,
        },
        None,
    );
    let info = probe(Source::Path(lossless)).unwrap();
    let webp = info.webp.clone().expect("probe fills the WebP record");
    assert!(webp.lossless);
    // libwebp flags alpha only when some pixel is not opaque, which is what
    // `probe` reports as the channel count too; the two must agree.
    assert_eq!(webp.has_alpha, info.channels == 4);
    assert!(!webp.animated);
    assert_eq!(
        suggest_encode(info, 4).unwrap(),
        Encode::WebP {
            quality: 100,
            lossless: true,
            method: 6
        }
    );

    let lossy = made_from_png(
        PNG_SDR,
        "suggest_lossy.webp",
        Encode::WebP {
            quality: 80,
            lossless: false,
            method: 4,
        },
        None,
    );
    let info = probe(Source::Path(lossy)).unwrap();
    assert!(!info.webp.as_ref().unwrap().lossless);
    let detail = unsupported_detail(suggest_encode(info, 4));
    assert!(detail.contains("encode.quality"), "{detail}");
}

// ── JXL ───────────────────────────────────────────────────────────────────────

#[test]
fn a_lossless_jxl_is_matched_and_a_lossy_one_is_refused_by_field_name() {
    let lossless = made_from_png(
        PNG_SDR,
        "suggest_lossless.jxl",
        Encode::JxlLossless {
            effort: 3,
            threads: 4,
        },
        None,
    );
    let info = probe(Source::Path(lossless)).unwrap();
    let jxl = info.jxl.clone().expect("probe fills the JXL record");
    assert_eq!(jxl.lossless, Some(true));
    assert!(jxl.uses_original_profile);
    assert!(!jxl.has_jpeg_reconstruction);
    assert_eq!(
        suggest_encode(info, 6).unwrap(),
        Encode::JxlLossless {
            effort: 9,
            threads: 6
        }
    );

    let lossy = made_from_png(
        PNG_SDR,
        "suggest_lossy.jxl",
        Encode::JxlLossy {
            distance: 1.5,
            effort: 3,
            threads: 4,
        },
        None,
    );
    let info = probe(Source::Path(lossy)).unwrap();
    let jxl = info.jxl.as_ref().unwrap();
    assert_eq!(jxl.lossless, None, "a lossy JXL is unknown, not 'lossy'");
    assert!(!jxl.uses_original_profile);
    let detail = unsupported_detail(suggest_encode(info, 4));
    assert!(detail.contains("encode.distance"), "{detail}");
}

// ── RAW ───────────────────────────────────────────────────────────────────────

#[test]
fn a_raw_source_has_no_same_format_encoder() {
    let info = probe(Source::Path(fixture(RAW))).unwrap();
    assert!(info.is_raw_mosaic);
    assert!(
        info.jpeg.is_none()
            && info.heif.is_none()
            && info.png.is_none()
            && info.webp.is_none()
            && info.jxl.is_none()
            && info.tiff.is_none()
    );
    let detail = unsupported_detail(suggest_encode(info, 4));
    assert!(detail.contains("Encode::Dng"), "{detail}");
}
