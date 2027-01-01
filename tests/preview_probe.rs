//! Thumbnails from a RAW's embedded preview and a JPEG (OBS-1, 0.21.0):
//!
//! - `probe` lists a RAW's previews (`SourceInfo::raw_previews`) from the
//!   container, in the order `RawMode::EmbeddedPreview` tries them, and the
//!   first decodable one is the frame `EmbeddedPreview` makes, at the size
//!   stated;
//! - `decode_reduce` decodes a JPEG source, or a camera format's JPEG
//!   preview, at `ceil(w / d) × ceil(h / d)` through libjpeg-turbo's scaled
//!   IDCT, the same bytes at any thread count, and is refused by its field
//!   wherever it cannot be honoured;
//! - a by-hand measurement (ignored) of probe against the preview's convert,
//!   full and reduced, on a folder of the caller's RAWs.

use pixl_engine::*;
use std::path::PathBuf;
use std::time::Instant;

fn images(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn raws(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/raws")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: run `sh tests/raws/fetch.sh`",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

/// `Encode::Pixels` states its colour in the report, which `metadata.icc`
/// asks for.
const PIXELS_METADATA: MetadataPolicy = MetadataPolicy {
    exif: false,
    icc: true,
    xmp: false,
    iptc: false,
};

fn request(path: &str, input: InputFormat, raw: Option<RawMode>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(path.to_string()),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Pixels {
            sample: PixelSample::U8,
        },
        metadata: PIXELS_METADATA,
        colour: ColourPolicy::Preserve,
        raw,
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

fn preview(path: &str) -> ConvertRequest {
    let mut r = request(path, InputFormat::Raw, Some(RawMode::EmbeddedPreview));
    r.colour = ColourPolicy::Assign {
        to: ColourSpaceRef::Srgb,
    };
    r
}

const REDUCTIONS: [DecodeReduce; 3] = [
    DecodeReduce::Half,
    DecodeReduce::Quarter,
    DecodeReduce::Eighth,
];

fn refused_by<T: std::fmt::Debug>(result: Result<T, PixlError>, want: &str) {
    match result {
        Err(PixlError::InvalidRequest { field, detail }) => {
            let graph_field = field.starts_with("nodes[") && field.ends_with(&format!(".{want}"));
            assert!(
                field == want || graph_field,
                "{field}, wanted {want}: {detail}"
            )
        }
        other => panic!("wanted a refusal by `{want}`, got {:?}", other.map(|_| ())),
    }
}

fn written_bytes(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    }
}

fn encode_detail(report: &ConvertGraphReport) -> &str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .expect("EncodeFile reports its output")
}

/// The output's `(width, height, channels)`, from the sink's report line.
fn output_dims(report: &ConvertGraphReport) -> (u32, u32, u8) {
    let sizes = encode_detail(report)
        .split_whitespace()
        .nth(1)
        .expect("dimensions");
    let mut parts = sizes.split('×');
    (
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
        parts.next().unwrap().parse().unwrap(),
    )
}

fn output_size(report: &ConvertGraphReport) -> (u32, u32) {
    let (w, h, _) = output_dims(report);
    (w, h)
}

/// The source node's reported rectangle: the decoded frame's size.
fn source_size(report: &ConvertGraphReport, kind: &str) -> (u32, u32) {
    let rect = report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == kind)
        .and_then(|n| n.rect)
        .unwrap_or_else(|| panic!("no {kind} node"));
    (rect.width, rect.height)
}

fn node_ms(report: &ConvertGraphReport, kind: &str) -> f64 {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == kind)
        .map_or(0.0, |n| n.micros as f64 / 1000.0)
}

// ── probe's previews ──────────────────────────────────────────────────────────

/// The first decodable preview `probe` lists is the frame `EmbeddedPreview`
/// makes, upright, at the size stated; a reducible one reduces to the
/// stated size's ceilings.
fn first_preview_is_what_embedded_preview_makes(path: &str) {
    let info = probe(Source::Path(path.to_string())).unwrap();
    assert_eq!(info.input, InputFormat::Raw, "{path}");
    let first = info
        .raw_previews
        .iter()
        .find(|p| p.decodable)
        .unwrap_or_else(|| panic!("{path}: no decodable preview in {:?}", info.raw_previews));
    assert!((1..=8).contains(&first.orientation), "{path}: {first:?}");
    assert!(first.bytes > 0, "{path}: {first:?}");
    let report = convert(preview(path)).unwrap();
    assert_eq!(
        source_size(&report, "RawEmbeddedPreview"),
        (first.width, first.height),
        "{path}: probe said {first:?}"
    );
    if first.reducible {
        assert_eq!(first.format, RawPreviewFormat::Jpeg, "{path}");
        let r = DecodeReduce::Eighth;
        let report = convert(ConvertRequest {
            decode_reduce: Some(r),
            ..preview(path)
        })
        .unwrap();
        assert_eq!(
            output_size(&report),
            (r.side(first.width), r.side(first.height)),
            "{path}"
        );
    }
}

#[test]
fn a_raws_previews_are_listed_in_the_order_embedded_preview_tries_them() {
    // The committed fixtures: a CR2 and an X-Trans RAF.
    for name in ["raw_test.CR2", "xtrans_test.RAF"] {
        first_preview_is_what_embedded_preview_makes(&images(name));
    }
    // The fetched bodies: a portrait CR2 and NEF, two ARWs, a DNG.
    for name in [
        "canon_350d_portrait.CR2",
        "nikon_df_portrait.NEF",
        "sony_a7m4.ARW",
        "sony_a7r4.ARW",
        "pentax_kx.DNG",
    ] {
        first_preview_is_what_embedded_preview_makes(&raws(name));
    }
}

#[test]
fn a_dngs_previews_are_listed_and_none_is_reducible() {
    let info = probe(Source::Path(raws("pentax_kx.DNG"))).unwrap();
    assert!(!info.raw_previews.is_empty());
    assert!(info.raw_previews.iter().all(|p| !p.reducible));
    // Its two: a 4288 × 2848 JPEG (the larger, first) and a 160 × 120 RGB
    // bitmap, both PIXL's DNG reader's to decode (sides compared long and
    // short: the frame's orientation turns them).
    let sizes: Vec<_> = info
        .raw_previews
        .iter()
        .map(|p| {
            (
                p.format,
                p.width.max(p.height),
                p.width.min(p.height),
                p.decodable,
            )
        })
        .collect();
    assert_eq!(
        sizes,
        vec![
            (RawPreviewFormat::Jpeg, 4288, 2848, true),
            (RawPreviewFormat::Bitmap, 160, 120, true),
        ]
    );
    // A cinema DNG with no preview lists none, and EmbeddedPreview refuses it.
    let path = raws("sigma_fp_12bit.DNG");
    let info = probe(Source::Path(path.clone())).unwrap();
    assert_eq!(info.raw_previews, Vec::new());
    match convert(preview(&path)) {
        Err(PixlError::Unsupported { operation, .. }) => {
            assert_eq!(operation, "raw embedded preview")
        }
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert!(field.ends_with("source"), "{field}: {detail}");
            assert!(detail.contains("preview"), "{detail}");
        }
        other => panic!("{:?}", other.map(|_| ())),
    }
}

#[test]
fn every_other_format_lists_no_preview() {
    let info = probe(Source::Path(images("jpeg_test.jpeg"))).unwrap();
    assert!(info.raw_previews.is_empty());
    let info = probe(Source::Path(images("png_test.png"))).unwrap();
    assert!(info.raw_previews.is_empty());
}

#[test]
fn a_stored_source_info_without_previews_still_reads() {
    let info = probe(Source::Path(images("raw_test.CR2"))).unwrap();
    let mut json = serde_json::to_value(&info).unwrap();
    assert!(json["raw_previews"].is_array());
    json.as_object_mut().unwrap().remove("raw_previews");
    let back: SourceInfo = serde_json::from_value(json).unwrap();
    assert!(back.raw_previews.is_empty());
}

// ── decode_reduce on a JPEG ───────────────────────────────────────────────────

#[test]
fn a_reduced_jpeg_is_the_ceiling_of_each_side_and_the_same_at_any_thread_count() {
    let path = images("jpeg_test.jpeg"); // 6000 × 4000
    for r in REDUCTIONS {
        let at = |threads: u32| {
            convert(ConvertRequest {
                decode_reduce: Some(r),
                threads,
                ..request(&path, InputFormat::Jpeg, None)
            })
            .unwrap()
        };
        let one = at(1);
        assert_eq!(output_size(&one), (r.side(6000), r.side(4000)));
        assert_eq!(source_size(&one, "DecodeFile"), output_size(&one));
        let seven = at(7);
        assert_eq!(written_bytes(one), written_bytes(seven), "{r:?}");
    }
}

#[test]
fn a_reduced_jpeg_resizes_on_from_the_reduced_frame() {
    // A thumbnail: an eighth, then an exact 256-pixel side.
    let report = convert(ConvertRequest {
        decode_reduce: Some(DecodeReduce::Eighth),
        resize: Resize::Exact {
            width: 256,
            height: 171,
        },
        ..request(&images("jpeg_test.jpeg"), InputFormat::Jpeg, None)
    })
    .unwrap();
    assert_eq!(source_size(&report, "DecodeFile"), (750, 500));
    assert_eq!(output_size(&report), (256, 171));
}

#[test]
fn limits_hold_the_reduced_frame() {
    let path = images("jpeg_test.jpeg");
    // 6000 × 4000 is refused; its quarter, 1500 × 1000 (1.5 MP), fits.
    let limits = Some(Limits {
        max_pixels: 2_000_000,
        max_side: 1600,
    });
    match convert(ConvertRequest {
        limits,
        ..request(&path, InputFormat::Jpeg, None)
    }) {
        Err(PixlError::TooLarge { .. }) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    // 1500 × 1000 fits.
    let report = convert(ConvertRequest {
        limits,
        decode_reduce: Some(DecodeReduce::Quarter),
        ..request(&path, InputFormat::Jpeg, None)
    })
    .unwrap();
    assert_eq!(output_size(&report), (1500, 1000));
}

// ── refusals ──────────────────────────────────────────────────────────────────

#[test]
fn decode_reduce_is_refused_by_its_field_wherever_it_cannot_be_honoured() {
    let reduce = Some(DecodeReduce::Half);
    // Another decoder.
    refused_by(
        convert(ConvertRequest {
            decode_reduce: reduce,
            ..request(&images("png_test.png"), InputFormat::Png, None)
        }),
        "decode_reduce",
    );
    // A RAW develop.
    refused_by(
        convert(ConvertRequest {
            decode_reduce: reduce,
            ..request(
                &images("raw_test.CR2"),
                InputFormat::Raw,
                Some(RawMode::Develop {
                    scaling: true,
                    demosaic: true,
                    white_balance: true,
                    calibrate: true,
                    srgb_gamma: true,
                    crop: DngCrop::Best,
                    resolution: RawResolution::Full,
                    colour: CameraColour::Container,
                    dng_opcodes: DngOpcodes::APPLY,
                }),
            )
        }),
        "decode_reduce",
    );
    let jpeg = images("jpeg_test.jpeg");
    // The bitstream repack decodes nothing.
    refused_by(
        transcode(ConvertRequest {
            decode_reduce: reduce,
            encode: Encode::JxlJpegRepack {
                effort: 5,
                threads: 1,
            },
            metadata: MetadataPolicy::preserve_all(),
            ..request(&jpeg, InputFormat::Jpeg, None)
        }),
        "decode_reduce",
    );
    // A master cache holds the full-size master.
    refused_by(
        convert(ConvertRequest {
            decode_reduce: reduce,
            encode: Encode::MasterCache {
                effort: 1,
                threads: 1,
            },
            ..request(&jpeg, InputFormat::Jpeg, None)
        }),
        "decode_reduce",
    );
    // A reconstruction reads the coefficients at full size.
    refused_by(
        convert(ConvertRequest {
            decode_reduce: reduce,
            enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
                iterations: 1,
                second_order: 0.0,
                fidelity: 1.0,
                chroma: None,
            })]),
            ..request(&jpeg, InputFormat::Jpeg, None)
        }),
        "decode_reduce",
    );
}

#[test]
fn a_gain_map_applied_is_refused_by_decode_reduce() {
    // The map is stored against the full-size base.
    refused_by(
        convert(ConvertRequest {
            decode_reduce: Some(DecodeReduce::Half),
            gain_map: Some(GainMapMode::Apply {
                headroom_stops: 2.0,
                signal: ColourSpaceRef::Rec2100Pq,
            }),
            ..request(&images("ultrahdr_test.jpg"), InputFormat::Jpeg, None)
        }),
        "decode_reduce",
    );
    // Its base reduces like any JPEG.
    let report = convert(ConvertRequest {
        decode_reduce: Some(DecodeReduce::Half),
        gain_map: Some(GainMapMode::Base),
        ..request(&images("ultrahdr_test.jpg"), InputFormat::Jpeg, None)
    })
    .unwrap();
    let info = probe(Source::Path(images("ultrahdr_test.jpg"))).unwrap();
    assert_eq!(
        output_size(&report),
        (
            DecodeReduce::Half.side(info.width),
            DecodeReduce::Half.side(info.height)
        )
    );
}

/// A lossless JPEG (SOF3) has no DCT to scale: refused by `decode_reduce`
/// at the decode, and decoded whole without it.
#[test]
fn a_lossless_jpeg_is_refused_by_decode_reduce() {
    let (w, h) = (40usize, 24usize);
    let px: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
    let mut comp = turbojpeg::Compressor::new().unwrap();
    comp.set_lossless(true).unwrap();
    let bytes = comp
        .compress_to_vec(turbojpeg::Image {
            pixels: &px[..],
            width: w,
            pitch: w * 3,
            height: h,
            format: turbojpeg::PixelFormat::RGB,
        })
        .unwrap();
    let lossless = |reduce| ConvertRequest {
        source: Source::Bytes(bytes.clone()),
        decode_reduce: reduce,
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        ..request("", InputFormat::Jpeg, None)
    };
    refused_by(convert(lossless(Some(DecodeReduce::Half))), "decode_reduce");
    let report = convert(lossless(None)).unwrap();
    assert_eq!(output_size(&report), (40, 24));
}

/// `limits` hold the preview's reduced frame: a cap below the full-size
/// preview refuses it whole and admits its eighth.
#[test]
fn limits_hold_a_reduced_preview() {
    let path = images("raw_test.CR2");
    let info = probe(Source::Path(path.clone())).unwrap();
    let first = info
        .raw_previews
        .iter()
        .find(|p| p.decodable)
        .cloned()
        .unwrap();
    assert!(first.reducible, "{first:?}");
    let side = first.width.max(first.height);
    assert!(side >= 64, "{first:?}");
    let limits = Some(Limits {
        max_pixels: u64::MAX,
        max_side: side - 1,
    });
    match convert(ConvertRequest {
        limits,
        ..preview(&path)
    }) {
        Err(PixlError::TooLarge { .. }) => {}
        other => panic!("{:?}", other.map(|_| ())),
    }
    let r = DecodeReduce::Eighth;
    let report = convert(ConvertRequest {
        limits,
        decode_reduce: Some(r),
        ..preview(&path)
    })
    .unwrap();
    assert_eq!(
        output_size(&report),
        (r.side(first.width), r.side(first.height))
    );
}

#[test]
fn a_dngs_preview_is_refused_by_decode_reduce() {
    refused_by(
        convert(ConvertRequest {
            decode_reduce: Some(DecodeReduce::Quarter),
            ..preview(&raws("pentax_kx.DNG"))
        }),
        "decode_reduce",
    );
}

#[test]
fn a_reduced_preview_is_the_same_at_any_thread_count() {
    let path = images("raw_test.CR2");
    let at = |threads: u32| {
        written_bytes(
            convert(ConvertRequest {
                decode_reduce: Some(DecodeReduce::Quarter),
                threads,
                ..preview(&path)
            })
            .unwrap(),
        )
    };
    assert_eq!(at(1), at(6));
}

// ── by hand ───────────────────────────────────────────────────────────────────

/// Probe against the preview's convert, full and reduced, per RAW in the
/// folder `PIXL_PREVIEW_DIR` (Playroom's 259 CR2s took 48 s for their
/// thumbnails): where a thumbnail's time goes. Prints one line per file
/// and the totals; asserts nothing beyond the calls succeeding.
#[test]
#[ignore = "by hand: PIXL_PREVIEW_DIR=<a folder of RAWs> cargo test --release --test preview_probe -- --ignored --nocapture"]
fn measure_probe_against_the_previews_convert() {
    let dir = std::env::var("PIXL_PREVIEW_DIR").expect("set PIXL_PREVIEW_DIR to a folder of RAWs");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    files.sort();
    let thumb = |r: Option<DecodeReduce>, path: &str, w: u32, h: u32| {
        // A 256-pixel long side from the preview, as Playroom's thumbnails.
        let s = 256.0 / f64::from(w.max(h));
        convert(ConvertRequest {
            decode_reduce: r,
            resize: Resize::Exact {
                width: ((f64::from(w) * s).round() as u32).max(1),
                height: ((f64::from(h) * s).round() as u32).max(1),
            },
            ..preview(path)
        })
    };
    let (mut probe_ms, mut full_ms, mut reduced_ms) = (0f64, 0f64, 0f64);
    for file in files {
        let path = file.to_string_lossy().into_owned();
        let t = Instant::now();
        let Ok(info) = probe(Source::Path(path.clone())) else {
            continue;
        };
        let p_ms = t.elapsed().as_secs_f64() * 1e3;
        let Some(first) = info.raw_previews.iter().find(|p| p.decodable).cloned() else {
            eprintln!("{path}: no decodable preview");
            continue;
        };
        let t = Instant::now();
        let full = thumb(None, &path, first.width, first.height).unwrap();
        let f_ms = t.elapsed().as_secs_f64() * 1e3;
        let reduce = first.reducible.then_some(DecodeReduce::Eighth);
        let t = Instant::now();
        let reduced = thumb(reduce, &path, first.width, first.height).unwrap();
        let r_ms = t.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "{path}: probe {p_ms:.1} ms; preview {}×{} {:?}: full {f_ms:.1} ms (decode {:.1} ms, resize {:.1} ms), 1/8 {r_ms:.1} ms (decode {:.1} ms, resize {:.1} ms)",
            first.width,
            first.height,
            first.format,
            node_ms(&full, "RawEmbeddedPreview"),
            node_ms(&full, "Resample"),
            node_ms(&reduced, "RawEmbeddedPreview"),
            node_ms(&reduced, "Resample"),
        );
        probe_ms += p_ms;
        full_ms += f_ms;
        reduced_ms += r_ms;
    }
    eprintln!(
        "total: probe {probe_ms:.0} ms, full-size preview thumbnails {full_ms:.0} ms, 1/8 preview thumbnails {reduced_ms:.0} ms"
    );
}
