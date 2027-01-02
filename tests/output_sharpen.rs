//! `ConvertRequest::output_sharpen`: sharpening for the output's size, run
//! on the resized picture before the overlays and the egress.
//!
//! After a 4× downscale it raises the output's fine detail where a grade's
//! sharpening, run at the frame's size, is mostly averaged away; masking
//! leaves the flat sky alone; an amount of 0 is byte-identical to none on
//! the same float path; a watermark composited after it is never sharpened;
//! the output is the same at any thread count; and every combination it
//! cannot honour is refused by name.
//!
//! The sources are crops of the photograph in `tests/images/`, written as
//! PNGs into the scratch directory. A missing fixture fails the test — it
//! never silently skips.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written, graph_from_convert_request};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, bare trees under a bright sky, behind a meadow
const PQ: &str = "pq_test.heic";

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the output sharpening tests run against real images, not synthetic ones",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

fn png_encode() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::NoFilter,
    }
}

fn decode_engine(input: InputFormat, bytes: &[u8]) -> Image {
    use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
    use pixl_engine::graph::nodes::pipeline::encode_file::{
        EncodeFile, OutputSignal, SdrSignal, SdrSpace,
    };
    use pixl_engine::graph::nodes::pipeline::source_metadata::SourceMetadata;
    use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
    let info = probe(Source::Bytes(bytes.to_vec())).unwrap();
    let sample = match info.depth {
        Depth::Eight => PixelSample::U8,
        Depth::Sixteen => PixelSample::U16,
        Depth::F32 => PixelSample::F32,
    };
    let (meta_uid, decode_uid, enc_uid) = (Uid(1), Uid(2), Uid(3));
    let graph = Graph {
        nodes: vec![
            Node {
                uid: meta_uid,
                name: "meta".into(),
                kind: NodeKind::SourceMetadata(SourceMetadata {
                    source: FileSource::Key("src".into()),
                    input,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: decode_uid,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: enc_uid,
                name: "encode".into(),
                kind: NodeKind::EncodeFile(EncodeFile {
                    direct: None,
                    encode: Encode::Pixels { sample },
                    signal: OutputSignal::Sdr(SdrSignal {
                        space: SdrSpace::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                        gamut: GamutMap::Clip,
                    }),
                    depth: info.depth,
                    dither: Dither::None,
                    alpha: matches!(info.channels, 2 | 4),
                    metadata: MetadataPolicy::preserve_all(),
                    reset_exif_orientation: false,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![
                    Input {
                        port: "image".into(),
                        from: decode_uid,
                    },
                    Input {
                        port: "metadata".into(),
                        from: meta_uid,
                    },
                ],
            },
        ],
        outputs: vec![Output {
            name: "file".into(),
            from: enc_uid,
        }],
    };
    let mut files = HashMap::new();
    files.insert("src".to_string(), Arc::new(bytes.to_vec()));
    let report = pixl_engine::graph::render::render(RenderRequest {
        graph: graph.into(),
        outputs: vec!["file".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: pixl_engine::graph::Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: HashMap::new(),
            plugins: HashMap::new(),
            frame_sources: HashMap::new(),
            audio_sources: HashMap::new(),
            files,
            model_sessions: Vec::new(),
            fonts: HashMap::new(),
            gpu_frames: HashMap::new(),
            meshes: HashMap::new(),
            pixels: HashMap::new(),
        },
    })
    .unwrap();
    let data = match &report.outputs[0].1 {
        Value::Encoded(b) => b.as_ref().clone(),
        other => panic!("no encoded pixels: {other:?}"),
    };
    Image {
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        data,
        meta: Meta::default(),
    }
}

fn decode_png_bytes(bytes: &[u8]) -> Image {
    let mut dec = png::Decoder::new(Cursor::new(bytes));
    dec.set_transformations(png::Transformations::EXPAND);
    let mut reader = dec.read_info().unwrap();
    let size = reader.output_buffer_size().unwrap();
    let mut buf = vec![0u8; size];
    let frame = reader.next_frame(&mut buf).unwrap();
    buf.truncate(frame.buffer_size());
    let depth = match frame.bit_depth {
        png::BitDepth::Sixteen => Depth::Sixteen,
        _ => Depth::Eight,
    };
    if depth == Depth::Sixteen {
        for pair in buf.as_chunks_mut::<2>().0 {
            pair.swap(0, 1);
        }
    }
    Image {
        width: frame.width,
        height: frame.height,
        channels: frame.color_type.samples() as u8,
        depth,
        data: buf,
        meta: Meta::default(),
    }
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut c = Vec::with_capacity(12 + data.len());
    c.extend_from_slice(&(data.len() as u32).to_be_bytes());
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    let mut crc = flate2::Crc::new();
    crc.update(kind);
    crc.update(data);
    c.extend_from_slice(&crc.sum().to_be_bytes());
    c
}

fn encode_png_bytes(img: &Image) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, img.width, img.height);
        enc.set_color(match img.channels {
            1 => png::ColorType::Grayscale,
            3 => png::ColorType::Rgb,
            4 => png::ColorType::Rgba,
            n => panic!("unsupported PNG channels {n}"),
        });
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().unwrap();
        writer.write_image_data(&img.data).unwrap();
    }
    // State sRGB as cICP: the graph refuses an untagged source and the
    // overlay card states its colour too.
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

fn photo() -> &'static Image {
    static PHOTO: OnceLock<Image> = OnceLock::new();
    PHOTO.get_or_init(|| {
        let path = fixture(JPEG);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
        decode_engine(InputFormat::Jpeg, &bytes)
    })
}

/// A `w × h` crop at `(x0, y0)` written as an untagged 8-bit PNG.
fn crop_png(name: &str, x0: u32, y0: u32, w: u32, h: u32) -> String {
    let img = photo();
    let mut data = Vec::with_capacity((w * h * 3) as usize);
    for y in y0..y0 + h {
        let start = ((y * img.width + x0) * 3) as usize;
        data.extend_from_slice(&img.data[start..start + (w * 3) as usize]);
    }
    let crop = Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta::default(),
    };
    let bytes = encode_png_bytes(&crop);
    let path = scratch(name);
    std::fs::write(&path, bytes).expect("write the crop");
    path
}

/// The forest beside the road, 2048×1536: trunks, leaves and gaps of sky.
fn forest_png() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| crop_png("sharpen_forest.png", 0, 1000, 2048, 1536))
}

/// Overcast sky with the tops of trees against it, 2048×1024.
fn sky_png() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| crop_png("sharpen_sky.png", 3500, 0, 2048, 1024))
}

fn request(source: &str) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::Scale { factor: 0.25 },
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: png_encode(),
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Preserve,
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
    }
}

fn srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn sharpen(amount: f32, masking: f32) -> Sharpen {
    Sharpen {
        amount,
        radius: 1.0,
        detail: 0.5,
        masking,
    }
}

fn output_sharpen(amount: f32, masking: f32) -> Option<OutputSharpen> {
    Some(OutputSharpen {
        space: srgb(),
        sharpen: sharpen(amount, masking),
    })
}

fn written_bytes(report: &ConvertGraphReport) -> Vec<u8> {
    match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn render(r: ConvertRequest) -> (ConvertGraphReport, Image) {
    let report = convert(r).unwrap();
    let bytes = written_bytes(&report);
    let img = decode_png_bytes(&bytes);
    (report, img)
}

fn lowered_grade(req: &ConvertRequest) -> (GradeSpace, Vec<GradeOp>) {
    let info = probe(req.source.clone()).unwrap();
    let lowered = graph_from_convert_request(req, &info, Uid(0)).unwrap();
    for n in &lowered.graph.nodes {
        if let NodeKind::GradeOps(g) = &*n.kind
            && g.ops.iter().any(|op| matches!(op, GradeOp::Sharpen(_)))
        {
            return (g.space.clone(), g.ops.clone());
        }
    }
    panic!("no sharpening GradeOps node was lowered");
}

fn luma_plane(img: &Image) -> Vec<f64> {
    img.data
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| (0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64) / 255.0)
        .collect()
}

/// The standard deviation of `L − box₁(L)`: how much detail there is at
/// the finest scale, as `tests/detail.rs` measures it.
fn fine_detail(img: &Image) -> f64 {
    let (w, h) = (img.width as usize, img.height as usize);
    let l = luma_plane(img);
    let mut d = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let (x0, x1) = (x.saturating_sub(1), (x + 2).min(w));
            let (y0, y1) = (y.saturating_sub(1), (y + 2).min(h));
            let mut sum = 0.0;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    sum += l[yy * w + xx];
                }
            }
            d.push(l[y * w + x] - sum / ((x1 - x0) * (y1 - y0)) as f64);
        }
    }
    let mean = d.iter().sum::<f64>() / d.len() as f64;
    (d.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
}

fn field_of(r: Result<ConvertGraphReport, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

#[test]
fn after_a_4x_downscale_output_sharpening_raises_the_fine_detail_a_grade_cannot() {
    let (_, plain) = render(request(forest_png()));
    let (report, sharpened) = render(ConvertRequest {
        output_sharpen: output_sharpen(1.0, 0.0),
        ..request(forest_png())
    });
    // The same sharpening in the grade, at the frame's size, before the
    // downscale averages it.
    let (_, graded) = render(ConvertRequest {
        grade: Some(Grade {
            layers: vec![GradeLayer {
                name: "capture".into(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: srgb(),
                    ops: vec![GradeOp::Sharpen(sharpen(1.0, 0.0))],
                }],
            }],
        }),
        ..request(forest_png())
    });
    assert_eq!((sharpened.width, sharpened.height), (512, 384));

    let (before, after, in_grade) = (
        fine_detail(&plain),
        fine_detail(&sharpened),
        fine_detail(&graded),
    );
    assert!(
        after > 1.3 * before,
        "fine detail {before:.5} → {after:.5}: output sharpening should raise it"
    );
    assert!(
        after - before > 3.0 * (in_grade - before),
        "sharpening at the output's size ({after:.5}) should do far more than the same in the grade before a 4× downscale ({in_grade:.5}), from {before:.5}"
    );

    // Lowered as a grade op: one Sharpen in the stated space, radius in
    // output pixels; one sink (one rounding).
    let req = ConvertRequest {
        output_sharpen: output_sharpen(1.0, 0.0),
        ..request(forest_png())
    };
    let (space, ops) = lowered_grade(&req);
    assert!(space.name().starts_with("sRGB"), "{}", space.name());
    assert_eq!(ops.len(), 1);
    match &ops[0] {
        GradeOp::Sharpen(s) => {
            assert_eq!(
                (s.amount, s.radius, s.detail, s.masking),
                (1.0, 1.0, 0.5, 0.0)
            );
        }
        other => panic!("not a sharpen: {other:?}"),
    }
    assert_eq!(
        report
            .render
            .nodes
            .iter()
            .filter(|n| n.kind == "EncodeFile")
            .count(),
        1,
        "one float pass and one rounding"
    );
}

#[test]
fn masking_leaves_the_flat_sky_of_the_output_alone() {
    let (_, plain) = render(request(sky_png()));
    let (_, open) = render(ConvertRequest {
        output_sharpen: output_sharpen(2.0, 0.0),
        ..request(sky_png())
    });
    let (_, masked) = render(ConvertRequest {
        output_sharpen: output_sharpen(2.0, 0.8),
        ..request(sky_png())
    });
    let (mut flat, mut flat_untouched, mut edges, mut edges_kept) = (0, 0, 0, 0);
    for ((p, o), m) in plain
        .data
        .as_chunks::<3>()
        .0
        .iter()
        .zip(open.data.as_chunks::<3>().0)
        .zip(masked.data.as_chunks::<3>().0)
    {
        let d_open = (o[1] as i32 - p[1] as i32).abs();
        let d_mask = (m[1] as i32 - p[1] as i32).abs();
        if d_open == 0 {
            flat += 1;
            flat_untouched += i32::from(d_mask == 0);
        } else if d_open >= 16 {
            edges += 1;
            edges_kept += i32::from(d_mask > 0);
        }
    }
    assert!(
        flat > 10_000 && edges > 500,
        "the crop has sky ({flat}) and edges ({edges})"
    );
    assert!(
        flat_untouched as f64 > 0.9 * flat as f64,
        "masking left only {flat_untouched} of {flat} flat pixels alone"
    );
    assert!(
        edges_kept as f64 > 0.8 * edges as f64,
        "masking spared {} of {edges} strong edges",
        edges - edges_kept
    );
}

#[test]
fn an_amount_of_zero_is_byte_identical_to_none_on_the_same_float_path() {
    let (_, none) = render(request(forest_png()));
    let (report, zero) = render(ConvertRequest {
        output_sharpen: output_sharpen(0.0, 0.5),
        ..request(forest_png())
    });
    assert_eq!(none.data, zero.data);
    let req = ConvertRequest {
        output_sharpen: output_sharpen(0.0, 0.5),
        ..request(forest_png())
    };
    let (_, ops) = lowered_grade(&req);
    assert!(
        matches!(ops.as_slice(), [GradeOp::Sharpen(s)] if s.amount == 0.0),
        "{ops:?}"
    );
    assert!(report.render.nodes.iter().any(|n| n.kind == "EncodeFile"));
}

#[test]
fn a_watermark_is_composited_after_the_sharpening_and_never_sharpened() {
    // A grey card with a hard-edged checker, opaque, over the middle.
    let (cw, ch) = (64u32, 32u32);
    let card: Vec<u8> = (0..ch)
        .flat_map(|y| (0..cw).map(move |x| if (x / 8 + y / 8) % 2 == 0 { 40u8 } else { 220 }))
        .collect();
    let card = Image {
        width: cw,
        height: ch,
        channels: 1,
        depth: Depth::Eight,
        data: card,
        meta: Meta::default(),
    };
    let path = scratch("sharpen_card.png");
    std::fs::write(&path, encode_png_bytes(&card)).unwrap();
    let overlays = Some(vec![Overlay {
        source: RasterRef::Png(path),
        rect: OverlayRect {
            x: 0.25,
            y: 0.25,
            width: 0.5,
        },
        opacity: 1.0,
        blend: Blend::NORMAL,
        resampler: Resampler::Nearest,
    }]);
    let (plain_report, plain) = render(ConvertRequest {
        overlays: overlays.clone(),
        ..request(forest_png())
    });
    let (_, sharpened) = render(ConvertRequest {
        overlays,
        output_sharpen: output_sharpen(3.0, 0.0),
        ..request(forest_png())
    });
    // 512×384 output: x 0.25→128, y 0.25→96, width 0.5→256, height 128.
    let placed = (128usize, 96usize, 256usize, 128usize);
    assert!(plain_report.render.nodes.iter().any(|n| n.kind == "Place"));
    assert!(
        plain_report
            .render
            .nodes
            .iter()
            .any(|n| n.kind == "Composite")
    );
    let w = plain.width as usize;
    let (mut inside_same, mut outside_moved) = (true, 0);
    for y in 0..plain.height as usize {
        for x in 0..w {
            let i = (y * w + x) * 3;
            let inside = (placed.0..placed.0 + placed.2).contains(&x)
                && (placed.1..placed.1 + placed.3).contains(&y);
            let same = plain.data[i..i + 3] == sharpened.data[i..i + 3];
            if inside {
                inside_same &= same;
            } else if !same {
                outside_moved += 1;
            }
        }
    }
    assert!(inside_same, "the watermark was sharpened");
    assert!(
        outside_moved > 10_000,
        "the picture around it was not sharpened"
    );
}

#[test]
fn output_sharpening_is_the_same_at_one_and_seven_threads() {
    let run = |threads| {
        let report = convert(ConvertRequest {
            output_sharpen: output_sharpen(1.2, 0.4),
            threads,
            limits: None,
            ..request(forest_png())
        })
        .unwrap();
        written_bytes(&report)
    };
    assert!(run(1) == run(7));
}

#[test]
fn output_sharpening_is_refused_by_name_where_it_cannot_run() {
    let base = || ConvertRequest {
        output_sharpen: output_sharpen(1.0, 0.0),
        ..request(forest_png())
    };
    // With or without a resize, the graph runs the sharpen on the resized
    // float picture before the egress.
    assert!(convert(base()).is_ok());
    assert!(
        convert(ConvertRequest {
            resize: Resize::None,
            sink: Sink::Path(scratch("sharpen_no_resize.png")),
            ..base()
        })
        .is_ok()
    );

    for r in [
        ConvertRequest {
            region: Some(Region {
                x: 0,
                y: 0,
                width: 256,
                height: 256,
                margin: 0,
            }),
            resize: Resize::None,
            ..base()
        },
        ConvertRequest {
            inspect: Some(Inspect::Headroom { stops: 2.0 }),
            metadata: MetadataPolicy::strip_all(),
            ..base()
        },
    ] {
        assert_eq!(field_of(convert(r)), "output sharpening");
    }
    assert_eq!(
        field_of(convert(ConvertRequest {
            source: Source::Path(fixture(JPEG)),
            input: InputFormat::Jpeg,
            encode: Encode::JxlJpegRepack {
                effort: 1,
                threads: 1,
            },
            resize: Resize::None,
            ..base()
        })),
        "pixel work on a bitstream copy"
    );

    // Its numbers and its space, by field.
    let numbers = |s: Sharpen| {
        field_of(convert(ConvertRequest {
            output_sharpen: Some(OutputSharpen {
                space: srgb(),
                sharpen: s,
            }),
            ..base()
        }))
    };
    assert_eq!(
        numbers(Sharpen {
            amount: 4.0,
            ..sharpen(1.0, 0.0)
        }),
        "output_sharpen.sharpen.amount"
    );
    assert_eq!(
        numbers(Sharpen {
            radius: 0.1,
            ..sharpen(1.0, 0.0)
        }),
        "output_sharpen.sharpen.radius"
    );
    let grey = GradeSpace::Encoded {
        space: ColourSpaceRef::GenericGray22,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    };
    assert_eq!(
        field_of(convert(ConvertRequest {
            pixel: PixelSpec {
                depth: None,
                channels: Some(3),
            },
            output_sharpen: Some(OutputSharpen {
                space: grey,
                sharpen: sharpen(1.0, 0.0),
            }),
            ..base()
        })),
        "output_sharpen.space"
    );
    // A PQ stage needs an HDR pipeline, as a grade stage does.
    let pq_space = GradeSpace::Encoded {
        space: ColourSpaceRef::Rec2100Pq,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    };
    assert_eq!(
        field_of(convert(ConvertRequest {
            output_sharpen: Some(OutputSharpen {
                space: pq_space,
                sharpen: sharpen(1.0, 0.0),
            }),
            ..base()
        })),
        "grade stage in an hdr space"
    );

    // A PQ source under Preserve needs the working space's white, as a
    // grade does — and with it, sharpening runs.
    let pq = |hdr| {
        convert(ConvertRequest {
            source: Source::Path(fixture(PQ)),
            input: InputFormat::Heif,
            hdr,
            pixel: PixelSpec {
                depth: Some(Depth::Sixteen),
                channels: None,
            },
            ..base()
        })
    };
    assert_eq!(field_of(pq(None)), "hdr");
    let report = pq(Some(HdrWorking {
        reference_white_nits: 203.0,
        peak_nits: 1000.0,
        limit: HdrLimit::Clip,
    }))
    .unwrap();
    assert!(report.render.nodes.iter().any(|n| n.kind == "GradeOps"));
    assert!(report.render.nodes.iter().any(|n| n.kind == "EncodeFile"));
    let info = probe(Source::Bytes(written_bytes(&report))).unwrap();
    assert!(
        info.peak_nits.is_some(),
        "the HDR output measured its light level"
    );
}
