//! Cancelling a call in flight (`ConvertRequest::cancel`,
//! `RenderRequest::cancel`): a token cancelled before the call stops it
//! before a byte is read; one cancelled from another thread during a slow
//! grade stops it between two operations and leaves no file; one that is
//! never cancelled changes nothing; and one cancelled after its call
//! returned has no effect on a later call with its own token.
//!
//! The source is a crop of the photograph in `tests/images/`, written as a
//! tagged PNG into the scratch directory. A missing fixture fails the test —
//! it never silently skips.

use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid,
    Value, render,
};
use pixl_engine::*;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000, bare trees under a bright sky, behind a meadow

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the cancel tests run against real images, not synthetic ones",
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

fn encode_rgb_png(w: u32, h: u32, data: &[u8]) -> Vec<u8> {
    let mut info = png::Info::default();
    info.width = w;
    info.height = h;
    info.color_type = png::ColorType::Rgb;
    info.bit_depth = png::BitDepth::Eight;
    let mut out = Vec::new();
    let encoder = png::Encoder::with_info(&mut out, info).unwrap();
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(data).unwrap();
    writer.finish().unwrap();
    let tail = out.split_off(8 + 25);
    out.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
    out.extend_from_slice(&tail);
    out
}

/// A 1024×768 crop of the photograph as an sRGB-tagged 8-bit PNG.
fn scene_png() -> &'static str {
    static PATH: OnceLock<String> = OnceLock::new();
    PATH.get_or_init(|| {
        let path = fixture(JPEG);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
        let photo = turbojpeg::decompress(&bytes, turbojpeg::PixelFormat::RGB)
            .unwrap_or_else(|e| panic!("cannot decode {path}: {e}"));
        let (x0, y0, w, h) = (2000u32, 1000u32, 1024u32, 768u32);
        let mut data = Vec::with_capacity((w * h * 3) as usize);
        for y in y0..y0 + h {
            let start = y as usize * photo.pitch + (x0 * 3) as usize;
            data.extend_from_slice(&photo.pixels[start..start + (w * 3) as usize]);
        }
        let bytes = encode_rgb_png(w, h, &data);
        let out = scratch("cancel_scene.png");
        std::fs::write(&out, bytes).expect("write the scene crop");
        out
    })
}

fn request(sink: Sink) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(scene_png().to_string()),
        sink,
        input: InputFormat::Png,
        resize: Resize::None,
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
        threads: 2,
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

/// A look of `n` operations in one sRGB stage.
fn grade(ops: Vec<GradeOp>) -> Grade {
    Grade {
        layers: vec![GradeLayer {
            name: "look".into(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage { space: srgb(), ops }],
        }],
    }
}

fn sharpen(amount: f32) -> GradeOp {
    GradeOp::Sharpen(Sharpen {
        amount,
        radius: 3.0,
        detail: 0.5,
        masking: 0.5,
    })
}

fn cancelled_at(r: Result<impl std::fmt::Debug, PixlError>) -> String {
    match r {
        Err(PixlError::Cancelled { stage }) => stage,
        other => panic!("expected Cancelled, got {other:?}"),
    }
}

fn source_stage() -> String {
    let ns = Uid::derive(Uid(0), "convert");
    format!("nodes[{}]", Uid::derive(ns, "source"))
}

fn measure() -> Measure {
    Measure {
        at: MeasureAt::Working,
        domain: AnalysisDomain::Linear,
        bins: 256,
        percentiles: vec![1.0, 50.0, 99.0],
        clip_low: 0.0,
        clip_high: 1.0,
        hue_bins: 12,
        stride: 1,
        transparent: TransparentPixels::Exclude,
        noise: true,
        scopes: None,
    }
}

fn measure_graph() -> Graph {
    let decode = Uid(1);
    let measure_uid = Uid(2);
    Graph {
        nodes: vec![
            Node {
                uid: decode,
                name: "source".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Path(scene_png().to_string()),
                    input: InputFormat::Png,
                    colour: SourceColour::Embedded,
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: measure_uid,
                name: "measure".into(),
                kind: NodeKind::Measure(MeasureNode {
                    measure: measure(),
                    signal: None,
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: decode,
                }],
            },
        ],
        outputs: vec![Output {
            name: "measure".into(),
            from: measure_uid,
        }],
    }
}

#[test]
fn a_token_cancelled_before_the_call_stops_it_before_a_byte_is_read() {
    let token = CancelToken::new();
    token.cancel();

    let sink = scratch("cancel_before.png");
    let _ = std::fs::remove_file(&sink);
    let stage = cancelled_at(convert(ConvertRequest {
        cancel: Some(token.clone()),
        ..request(Sink::Path(sink.clone()))
    }));
    assert_eq!(stage, source_stage());
    assert!(
        !std::path::Path::new(&sink).exists(),
        "a cancelled call wrote {sink}"
    );
    assert_eq!(token.progress().done, 0);

    // Even a source that does not exist is never opened by a byte-exact
    // transcode (which never decodes a pixel).
    let stage = cancelled_at(transcode(ConvertRequest {
        source: Source::Path("/nonexistent/photo.jpg".into()),
        input: InputFormat::Jpeg,
        encode: Encode::JxlJpegRepack {
            effort: 1,
            threads: 1,
        },
        cancel: Some(token.clone()),
        ..request(Sink::Bytes)
    }));
    assert_eq!(stage, "decode");

    // The bitstream copies look at it too.
    let stage = cancelled_at(transcode(ConvertRequest {
        source: Source::Path(fixture(JPEG)),
        input: InputFormat::Jpeg,
        encode: Encode::JxlJpegRepack {
            effort: 1,
            threads: 1,
        },
        cancel: Some(token.clone()),
        ..request(Sink::Bytes)
    }));
    assert_eq!(stage, "decode");

    // A measurement graph's source node is never evaluated either.
    let report = render(RenderRequest {
        graph: measure_graph().into(),
        outputs: vec!["measure".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(2),
        limits: None,
        cancel: Some(token),
        cache: None,
        resources: Resources::empty(),
    });
    assert_eq!(cancelled_at(report), format!("nodes[{}]", Uid(1)));
}

#[test]
fn a_cancel_from_another_thread_stops_a_slow_grade_between_operations_and_writes_nothing() {
    // A few hundred wide sharpening passes: seconds of work, cut into
    // operations the grade checks the token between.
    let slow = grade((0..400).map(|_| sharpen(0.01)).collect());
    let sink = scratch("cancel_during.png");
    let _ = std::fs::remove_file(&sink);

    let token = CancelToken::new();
    let ended = Arc::new(AtomicBool::new(false));
    let canceller = {
        let (token, ended) = (Arc::clone(&token), Arc::clone(&ended));
        std::thread::spawn(move || {
            // The grade is the one step after the decode that takes more than
            // a moment: whichever it is counted as, the count stands on it.
            let (mut last, mut since) = (token.progress(), Instant::now());
            while !ended.load(Ordering::Relaxed) {
                if last.done > 0 && since.elapsed() > Duration::from_millis(150) {
                    return token.cancel();
                }
                std::thread::sleep(Duration::from_millis(2));
                let now = token.progress();
                if now != last {
                    (last, since) = (now, Instant::now());
                }
            }
        })
    };
    let started = Instant::now();
    let result = convert(ConvertRequest {
        grade: Some(slow),
        cancel: Some(token.clone()),
        ..request(Sink::Path(sink.clone()))
    });
    let took = started.elapsed();
    ended.store(true, Ordering::Relaxed);
    canceller.join().unwrap();

    assert_eq!(cancelled_at(result), "grade");
    assert!(
        !std::path::Path::new(&sink).exists(),
        "a cancelled call wrote {sink}"
    );
    let progress = token.progress();
    assert!(progress.done <= progress.total);
    // It stopped at the next check, not at the end: one operation at most
    // ran past the cancel.
    assert!(
        took < Duration::from_secs(5),
        "the cancelled call took {took:?}"
    );
}

#[test]
fn a_token_that_is_never_cancelled_changes_nothing() {
    let look = grade(vec![
        GradeOp::Primary(Primary {
            exposure: 0.3,
            ..Primary::IDENTITY
        }),
        sharpen(0.8),
    ]);
    let run = |cancel: Option<Arc<CancelToken>>| {
        let report = convert(ConvertRequest {
            grade: Some(look.clone()),
            resize: Resize::Exact {
                width: 512,
                height: 384,
            },
            cancel,
            ..request(Sink::Bytes)
        })
        .unwrap();
        match report.written {
            Written::Bytes(bytes) => bytes,
            Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
        }
    };
    let token = CancelToken::new();
    let with = run(Some(token.clone()));
    assert_eq!(token.progress().done, token.progress().total);
    assert!(token.progress().total > 0);
    assert!(with == run(None));

    let measure = |cancel| {
        let report = convert(ConvertRequest {
            measure: Some(measure()),
            cancel,
            ..request(Sink::Bytes)
        })
        .unwrap();
        let mut stats = report
            .render
            .outputs
            .iter()
            .find_map(|(name, value)| match (name.as_str(), value) {
                ("measure", Value::Measurement(m)) => m.downcast_ref::<ImageStats>().cloned(),
                _ => None,
            })
            .expect("the measure output");
        stats.analyze_ms = 0;
        stats
    };
    assert_eq!(measure(Some(CancelToken::new())), measure(None));
}

#[test]
fn a_cancel_after_the_call_returned_touches_no_later_call() {
    let first = CancelToken::new();
    let report = convert(ConvertRequest {
        cancel: Some(first.clone()),
        ..request(Sink::Bytes)
    })
    .unwrap();
    let first_bytes = match &report.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    // Too late for that call, which has its answer.
    first.cancel();
    assert!(
        !report.render.nodes.is_empty() && !first_bytes.is_empty(),
        "the finished render is untouched"
    );

    // A later call with a token of its own runs to the end.
    let second = convert(ConvertRequest {
        cancel: Some(CancelToken::new()),
        ..request(Sink::Bytes)
    })
    .unwrap();
    let second_bytes = match &second.written {
        Written::Bytes(bytes) => bytes.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    assert_eq!(second_bytes, first_bytes);

    // The spent token stays cancelled: handing it to another call stops
    // that one at once, as documented on `CancelToken`.
    assert_eq!(
        cancelled_at(convert(ConvertRequest {
            cancel: Some(first),
            ..request(Sink::Bytes)
        })),
        source_stage()
    );
}

/// A cancel raised while the last node encodes, which no codec checks
/// inside: the call is cancelled and the sink is not written.
#[test]
fn a_cancel_during_the_encode_writes_nothing() {
    let sink = scratch("cancel_encode.jxl");
    let _ = std::fs::remove_file(&sink);
    let token = CancelToken::new();
    let canceller = {
        let token = Arc::clone(&token);
        std::thread::spawn(move || {
            loop {
                let p = token.progress();
                if p.total > 0 && p.done + 1 == p.total {
                    // Past the node's own checks and into the encoder, which
                    // takes seconds at this effort.
                    std::thread::sleep(Duration::from_millis(200));
                    return token.cancel();
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        })
    };
    let result = convert(ConvertRequest {
        encode: Encode::JxlLossless {
            effort: 9,
            threads: 1,
        },
        cancel: Some(token.clone()),
        ..request(Sink::Path(sink.clone()))
    });
    canceller.join().unwrap();
    assert_eq!(cancelled_at(result), "encode");
    assert!(
        !std::path::Path::new(&sink).exists(),
        "a cancelled call wrote {sink}"
    );
}

/// The graph's nodes are counted steps, so a plain conversion does not read
/// `0 / 0`.
#[test]
fn a_plain_conversion_counts_its_nodes() {
    let token = CancelToken::new();
    let report = convert(ConvertRequest {
        cancel: Some(token.clone()),
        ..request(Sink::Bytes)
    })
    .unwrap();
    let p = token.progress();
    assert_eq!(p.done, p.total);
    assert!(
        p.total >= report.render.nodes.len() as u64 && p.total > 0,
        "{p:?}"
    );
}
