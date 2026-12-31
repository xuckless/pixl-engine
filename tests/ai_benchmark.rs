//! `benchmark()`: per model × provider, what a device can afford.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh`; a missing
//! asset fails the test, it never skips.

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::*;
use std::path::PathBuf;
use std::time::{Duration, Instant};

fn asset(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/models")
        .join(name);
    assert!(
        path.exists(),
        "missing {}: run tests/models/fetch.sh",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn runtime_library() -> String {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/models/onnxruntime/lib");
    for name in [
        "libonnxruntime.dylib",
        "libonnxruntime.so",
        "onnxruntime.dll",
    ] {
        let candidate = dir.join(name);
        if candidate.exists() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    panic!(
        "no ONNX Runtime under {}: run tests/models/fetch.sh",
        dir.display()
    );
}

fn model(path: String, provider: ExecutionProvider) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: path,
        runtime_library: runtime_library(),
        provider,
        session: SessionSpec {
            threads: 4,
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: false,
            cpu_arena: true,
            dimensions: Vec::new(),
        },
    })
}

fn image(size: u32, conditioning: Vec<Conditioning>) -> BenchmarkFeed {
    BenchmarkFeed::Image {
        input: TensorSpec::nchw_rgb_unit("input"),
        width: size,
        height: size,
        conditioning,
    }
}

fn case(
    name: &str,
    path: String,
    provider: ExecutionProvider,
    feed: BenchmarkFeed,
) -> BenchmarkCase {
    BenchmarkCase {
        name: name.into(),
        model: model(path, provider),
        feed,
    }
}

const GENEROUS: Budgets = Budgets {
    max_load_ms: 60_000,
    max_run_ms: 60_000,
    max_memory_mb: 16_384,
};

fn synthetic(name: &str) -> String {
    asset(&format!("synthetic/{name}.onnx"))
}

#[test]
fn a_case_that_fits_reports_every_number() {
    let report = benchmark(BenchmarkRequest {
        cases: vec![case(
            "identity",
            synthetic("identity1_nchw_f32"),
            ExecutionProvider::Cpu,
            image(64, vec![]),
        )],
        repeats: 5,
        budgets: GENEROUS,
        cancel: None,
        sessions: Vec::new(),
    })
    .unwrap();
    assert!(
        report
            .runtime_version
            .as_deref()
            .is_some_and(|v| v.starts_with("1.")),
        "{:?}",
        report.runtime_version
    );
    let c = &report.cases[0];
    assert_eq!(c.name, "identity");
    assert!(c.registered && c.error.is_none(), "{c:?}");
    assert!(c.load_ms.is_some() && c.first_run_ms.is_some() && c.median_run_ms.is_some());
    assert_eq!(c.runs, 5);
    assert_eq!(c.output_shapes, vec![vec![1, 3, 64, 64]]);
    assert_eq!(c.repeatable, Some(true));
    assert!(c.peak_memory_delta_mb.is_some(), "{}", c.memory_method);
    assert!(c.fits && c.over.is_empty(), "{:?}", c.over);
}

#[test]
fn a_tight_budget_is_missed_by_name_and_a_heavy_model_shows_its_memory() {
    let report = benchmark(BenchmarkRequest {
        cases: vec![
            case(
                "general-x4 128",
                asset("realesr_general_x4v3.onnx"),
                ExecutionProvider::Cpu,
                image(128, vec![]),
            ),
            case(
                "drunet 256",
                asset("drunet_color.onnx"),
                ExecutionProvider::Cpu,
                image(
                    256,
                    vec![Conditioning::Channel {
                        value: ConditionValue::Stated { value: 8.0 / 255.0 },
                    }],
                ),
            ),
        ],
        repeats: 3,
        budgets: Budgets {
            max_load_ms: 60_000,
            max_run_ms: 0,
            max_memory_mb: 16_384,
        },
        cancel: None,
        sessions: Vec::new(),
    })
    .unwrap();
    for c in &report.cases {
        eprintln!(
            "{}: load {:?} ms, first {:?} ms, median {:?} ms, peak +{:.1} MB ({}), repeatable {:?}",
            c.name,
            c.load_ms,
            c.first_run_ms,
            c.median_run_ms,
            c.peak_memory_delta_mb.unwrap_or(-1.0),
            c.memory_method,
            c.repeatable
        );
        assert!(c.registered && c.error.is_none(), "{c:?}");
        assert!(!c.fits);
        assert!(c.over.iter().any(|o| o.starts_with("run ")), "{:?}", c.over);
    }
    assert_eq!(report.cases[0].output_shapes, vec![vec![1, 3, 512, 512]]);
    let drunet = &report.cases[1];
    assert!(
        drunet.peak_memory_delta_mb.unwrap() > 50.0,
        "a 130 MB model must show in resident memory: {:?}",
        drunet.peak_memory_delta_mb
    );
}

#[test]
fn a_provider_the_device_lacks_is_reported_not_thrown() {
    // Neither CUDA nor DirectML exists in a macOS/Linux CPU build of the
    // runtime. The missing provider comes twice: ort 2.0.0-rc.13 crashed the
    // process on a second DirectML registration after a first had failed.
    let missing = if cfg!(target_os = "windows") {
        ExecutionProvider::Cuda { device: 0 }
    } else {
        ExecutionProvider::DirectMl { device: 0 }
    };
    let identity = |name: &str, provider| {
        case(
            name,
            synthetic("identity1_nchw_f32"),
            provider,
            image(32, vec![]),
        )
    };
    let report = benchmark(BenchmarkRequest {
        cases: vec![
            identity("missing", missing.clone()),
            identity("cpu", ExecutionProvider::Cpu),
            identity("missing again", missing),
        ],
        repeats: 2,
        budgets: GENEROUS,
        cancel: None,
        sessions: Vec::new(),
    })
    .unwrap();
    for a in [&report.cases[0], &report.cases[2]] {
        assert!(!a.registered && a.error.is_some() && !a.fits, "{a:?}");
        assert_eq!(a.over, ["did not run"]);
    }
    let b = &report.cases[1];
    assert!(
        b.registered && b.fits,
        "the next case runs regardless: {b:?}"
    );
}

#[test]
fn declared_inputs_feed_a_fixed_model_and_refuse_a_dynamic_one() {
    let report = benchmark(BenchmarkRequest {
        cases: vec![
            case(
                "fixed",
                synthetic("nearest2_fixed64"),
                ExecutionProvider::Cpu,
                BenchmarkFeed::Declared,
            ),
            case(
                "dynamic",
                synthetic("identity1_nchw_f32"),
                ExecutionProvider::Cpu,
                BenchmarkFeed::Declared,
            ),
            // A σ tensor beside the image, stated.
            case(
                "sigma",
                synthetic("sigma1_nchw_f32"),
                ExecutionProvider::Cpu,
                image(
                    48,
                    vec![Conditioning::Tensor {
                        name: "sigma".into(),
                        value: ConditionValue::Stated { value: 0.1 },
                    }],
                ),
            ),
        ],
        repeats: 1,
        budgets: GENEROUS,
        cancel: None,
        sessions: Vec::new(),
    })
    .unwrap();
    let (fixed, dynamic, sigma) = (&report.cases[0], &report.cases[1], &report.cases[2]);
    assert_eq!(fixed.output_shapes, vec![vec![1, 3, 128, 128]]);
    assert!(
        fixed.fits && fixed.median_run_ms.is_none(),
        "one repeat has no steady runs"
    );
    assert!(dynamic.registered && !dynamic.fits);
    assert!(
        dynamic
            .error
            .as_deref()
            .unwrap()
            .contains("dynamic dimension"),
        "{dynamic:?}"
    );
    assert!(sigma.fits, "{sigma:?}");
}

/// A prompt decoder's per-box time: its point inputs are dynamic, so only a
/// feed that states their shapes runs it.
#[test]
fn stated_shapes_feed_a_model_with_dynamic_inputs() {
    let input = |name: &str, shape: &[u32]| FeedInput {
        name: name.into(),
        shape: shape.to_vec(),
    };
    let decoder = || {
        vec![
            input("image_embed", &[1, 3, 8, 8]),
            input("high_res_feats_0", &[1, 3, 32, 32]),
            input("high_res_feats_1", &[1, 3, 16, 16]),
            input("point_coords", &[1, 2, 2]),
            input("point_labels", &[1, 2]),
            input("mask_input", &[1, 1, 16, 16]),
            input("has_mask_input", &[1]),
        ]
    };
    let mut wrong = decoder();
    wrong[0].shape = vec![1, 3, 16, 16];
    let mut missing = decoder();
    missing.pop();
    let mut extra = decoder();
    extra.push(input("orig_im_size", &[2]));
    let cases = vec![
        ("declared", BenchmarkFeed::Declared),
        ("shapes", BenchmarkFeed::Shapes { inputs: decoder() }),
        ("wrong", BenchmarkFeed::Shapes { inputs: wrong }),
        ("missing", BenchmarkFeed::Shapes { inputs: missing }),
        ("extra", BenchmarkFeed::Shapes { inputs: extra }),
    ];
    let report = benchmark(BenchmarkRequest {
        cases: cases
            .into_iter()
            .map(|(name, feed)| {
                case(
                    name,
                    synthetic("sam_decoder_box"),
                    ExecutionProvider::Cpu,
                    feed,
                )
            })
            .collect(),
        repeats: 3,
        budgets: GENEROUS,
        cancel: None,
        sessions: Vec::new(),
    })
    .unwrap();
    let error = |i: usize| report.cases[i].error.clone().unwrap_or_default();
    assert!(error(0).contains("dynamic dimension"), "{}", error(0));
    let shapes = &report.cases[1];
    assert!(shapes.fits && shapes.repeatable == Some(true), "{shapes:?}");
    assert_eq!(shapes.output_shapes, vec![vec![1, 3, 16, 16], vec![1, 3]]);
    assert!(error(2).contains("image_embed"), "{}", error(2));
    assert!(error(3).contains("has_mask_input"), "{}", error(3));
    assert!(error(4).contains("no input `orig_im_size`"), "{}", error(4));
}

#[test]
fn a_second_call_loads_again() {
    let request = BenchmarkRequest {
        cases: vec![case(
            "x4",
            asset("realesr_general_x4v3.onnx"),
            ExecutionProvider::Cpu,
            image(64, vec![]),
        )],
        repeats: 1,
        budgets: GENEROUS,
        cancel: None,
        sessions: Vec::new(),
    };
    let first = benchmark(request.clone()).unwrap();
    let second = benchmark(request).unwrap();
    assert!(first.cases[0].load_ms.is_some() && second.cases[0].load_ms.is_some());
    assert!(second.cases[0].fits);
}

#[test]
fn every_refusal_names_its_field() {
    let field_of = |r: BenchmarkRequest| match benchmark(r) {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        other => panic!("{other:?}"),
    };
    let one = || {
        case(
            "x",
            synthetic("identity1_nchw_f32"),
            ExecutionProvider::Cpu,
            image(32, vec![]),
        )
    };
    assert_eq!(
        field_of(BenchmarkRequest {
            cases: vec![],
            repeats: 1,
            budgets: GENEROUS,
            cancel: None,
            sessions: Vec::new(),
        }),
        "cases"
    );
    assert_eq!(
        field_of(BenchmarkRequest {
            cases: vec![one()],
            repeats: 0,
            budgets: GENEROUS,
            cancel: None,
            sessions: Vec::new(),
        }),
        "repeats"
    );
    let mut other = one();
    onnx_mut(&mut other.model).runtime_library = "/elsewhere/libonnxruntime.so".into();
    assert_eq!(
        field_of(BenchmarkRequest {
            cases: vec![one(), other],
            repeats: 1,
            budgets: GENEROUS,
            cancel: None,
            sessions: Vec::new(),
        }),
        "cases[1].model.runtime_library"
    );
    assert_eq!(
        field_of(BenchmarkRequest {
            cases: vec![case(
                "x",
                synthetic("identity1_nchw_f32"),
                ExecutionProvider::Cpu,
                image(0, vec![])
            )],
            repeats: 1,
            budgets: GENEROUS,
            cancel: None,
            sessions: Vec::new(),
        }),
        "cases[0].feed.width"
    );
    let shapes = |inputs: Vec<FeedInput>| BenchmarkRequest {
        cases: vec![case(
            "x",
            synthetic("sam_decoder_box"),
            ExecutionProvider::Cpu,
            BenchmarkFeed::Shapes { inputs },
        )],
        repeats: 1,
        budgets: GENEROUS,
        cancel: None,
        sessions: Vec::new(),
    };
    let input = |name: &str, shape: Vec<u32>| FeedInput {
        name: name.into(),
        shape,
    };
    assert_eq!(field_of(shapes(vec![])), "cases[0].feed.inputs");
    assert_eq!(
        field_of(shapes(vec![input("a", vec![1]), input("a", vec![2])])),
        "cases[0].feed.inputs[1].name"
    );
    assert_eq!(
        field_of(shapes(vec![input("a", vec![1, 0])])),
        "cases[0].feed.inputs[0].shape"
    );
    assert_eq!(
        field_of(shapes(vec![input("a", vec![1 << 15, 1 << 15])])),
        "cases[0].feed.inputs[0].shape"
    );
    assert_eq!(
        field_of(BenchmarkRequest {
            cases: vec![case(
                "x",
                synthetic("plane1_nchw_f32"),
                ExecutionProvider::Cpu,
                image(
                    32,
                    vec![Conditioning::Channel {
                        value: ConditionValue::MeasuredNoise { gain: 1.0 }
                    }]
                )
            )],
            repeats: 1,
            budgets: GENEROUS,
            cancel: None,
            sessions: Vec::new(),
        }),
        "cases[0].feed.conditioning[0].value"
    );
}

// ── Cancelling ───────────────────────────────────────────────────────────────

#[test]
fn a_cancelled_benchmark_reports_nothing_and_an_uncancelled_one_changes_nothing() {
    let request = |cancel| BenchmarkRequest {
        cases: vec![case(
            "identity",
            synthetic("identity1_nchw_f32"),
            ExecutionProvider::Cpu,
            image(64, vec![]),
        )],
        repeats: 3,
        budgets: GENEROUS,
        cancel,
        sessions: Vec::new(),
    };
    let token = CancelToken::new();
    let report = benchmark(request(Some(token.clone()))).unwrap();
    let c = &report.cases[0];
    assert_eq!((c.runs, c.repeatable), (3, Some(true)));
    assert_eq!(c.output_shapes, vec![vec![1, 3, 64, 64]]);
    token.cancel();
    assert_eq!(
        benchmark(request(Some(token))),
        Err(PixlError::Cancelled {
            stage: "benchmark".into()
        })
    );
}

#[test]
fn a_cancel_stops_a_benchmark_mid_run() {
    // SAM 2.1's encoder takes a fixed 1024² image: one run is most of a
    // second on the CPU, ten runs far longer than the cancel is aimed at.
    let request = |repeats, cancel| BenchmarkRequest {
        cases: vec![case(
            "sam encoder",
            asset("sam2.1_hiera_tiny.encoder.onnx"),
            ExecutionProvider::Cpu,
            BenchmarkFeed::Declared,
        )],
        repeats,
        budgets: GENEROUS,
        cancel,
        sessions: Vec::new(),
    };
    let whole = benchmark(request(1, None)).unwrap();
    let c = &whole.cases[0];
    let (load, run) = (
        Duration::from_millis(c.load_ms.unwrap()),
        Duration::from_millis(c.first_run_ms.unwrap()),
    );
    // Aimed into the second of ten runs. A busy machine moves when that
    // is, not whether the call is still running then: ten runs outlast it.
    let at = load + run + run / 2;
    let token = CancelToken::new();
    let (got, after) = std::thread::scope(|s| {
        let t = token.clone();
        let fired = s.spawn(move || {
            std::thread::sleep(at);
            t.cancel();
            Instant::now()
        });
        let got = benchmark(request(10, Some(token.clone())));
        let back = Instant::now();
        let fired = fired.join().expect("the cancelling thread");
        (got, back.checked_duration_since(fired))
    });
    assert_eq!(
        got.map(|r| r.cases.len()),
        Err(PixlError::Cancelled {
            stage: "benchmark".into()
        })
    );
    let after = after.expect("a cancelled call comes back after its cancel");
    eprintln!(
        "SAM 2.1 encoder: load {} ms, a run {} ms; stopped {} ms after the cancel",
        load.as_millis(),
        run.as_millis(),
        after.as_millis()
    );
    // Within a run of the cancel: the run in flight was stopped, not
    // finished and followed by more.
    assert!(
        after < run.max(Duration::from_millis(500)),
        "stopped {after:?} after the cancel; a run is {run:?}"
    );
}
