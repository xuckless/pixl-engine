//! Loading ONNX Runtime, in a process of its own: a wrong runtime path must
//! be an error the caller can correct without restarting.
//!
//! ort 2.0.0-rc.13 keeps the library in a once-cell that a failed load
//! leaves marked complete and empty, so a failed `ort::init_from` followed
//! by any later load reads an uninitialised handle. The engine checks the
//! file itself before ort sees it. This file holds one test because the
//! order matters and nothing else in the process may load a runtime first.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh --runtime`; a
//! missing asset fails the test, it never skips.

#![cfg(feature = "enhance")]

use pixl_engine::*;
use std::path::PathBuf;

fn repo(path: &str) -> String {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path);
    assert!(
        p.exists(),
        "missing {}: run tests/models/fetch.sh",
        p.display()
    );
    p.to_string_lossy().into_owned()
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

/// A shared library every machine of the platform has, which is not ONNX
/// Runtime.
fn some_other_library() -> String {
    if cfg!(target_os = "macos") {
        "/usr/lib/libSystem.B.dylib".into()
    } else if cfg!(target_os = "windows") {
        "kernel32.dll".into()
    } else {
        "libc.so.6".into()
    }
}

fn request(runtime: String) -> BenchmarkRequest {
    BenchmarkRequest {
        cases: vec![BenchmarkCase {
            name: "identity".into(),
            model: ModelRef::Onnx(OnnxModel {
                model_path: repo("tests/models/synthetic/identity1_nchw_f32.onnx"),
                runtime_library: runtime,
                provider: ExecutionProvider::Cpu,
                session: SessionSpec {
                    threads: 1,
                    optimisation: GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    cpu_arena: true,
                    dimensions: Vec::new(),
                },
            }),
            feed: BenchmarkFeed::Image {
                input: TensorSpec::nchw_rgb_unit("input"),
                width: 16,
                height: 16,
                conditioning: vec![],
            },
        }],
        repeats: 2,
        budgets: Budgets {
            max_load_ms: 60_000,
            max_run_ms: 60_000,
            max_memory_mb: 16_384,
        },
        cancel: None,
        sessions: Vec::new(),
    }
}

#[test]
fn a_wrong_runtime_path_can_be_corrected_in_the_same_process() {
    let io = |runtime: String, says: &str| match benchmark(request(runtime.clone())) {
        Err(PixlError::Io { path, detail }) => {
            assert_eq!(path, runtime);
            assert!(detail.contains(says), "{detail}");
        }
        other => panic!("{runtime}: expected an Io error, got {other:?}"),
    };
    io("/nonexistent/libonnxruntime.so".into(), "could not load");
    io(repo("tests/images/jpeg_test.jpeg"), "could not load");
    io(some_other_library(), "is not ONNX Runtime");

    // The right library still loads, and serves.
    let report = benchmark(request(runtime_library())).unwrap();
    assert!(
        report
            .runtime_version
            .as_deref()
            .is_some_and(|v| v.starts_with("1.")),
        "{}",
        report.runtime_version.as_deref().unwrap_or("none")
    );
    assert!(report.cases[0].registered && report.cases[0].fits);

    // Once loaded it is the process's runtime: another is refused by field.
    match benchmark(request(some_other_library())) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "cases[0].model.runtime_library")
        }
        other => panic!("expected the swap to be refused, got {other:?}"),
    }
}
