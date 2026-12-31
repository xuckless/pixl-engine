//! The roster's per-graph `dimensions` (Pass 95c) against the graphs
//! themselves: each shipped graph is opened on the CPU (no optimisation, one
//! thread, nothing run) to read the names its inputs give their free
//! dimensions. Needs `tests/models/fetch.sh` (the graphs and ONNX Runtime);
//! the roster's other checks need nothing fetched (`tests/models_manifest.rs`).

#![cfg(feature = "enhance")]

use serde_json::Value;
use std::path::PathBuf;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn roster() -> Value {
    serde_json::from_str(&std::fs::read_to_string(repo("bindings/models/roster.json")).unwrap())
        .unwrap()
}

/// The ONNX Runtime `tests/models/fetch.sh` installs.
fn runtime_library() -> PathBuf {
    let dir = repo("tests/models/onnxruntime/lib");
    [
        "libonnxruntime.so",
        "libonnxruntime.dylib",
        "onnxruntime.dll",
    ]
    .iter()
    .map(|n| dir.join(n))
    .find(|p| p.exists())
    .unwrap_or_else(|| {
        panic!(
            "no ONNX Runtime under {}: run tests/models/fetch.sh",
            dir.display()
        )
    })
}

/// Every shipped and pending graph's `dimensions` in the roster are exactly the names its
/// inputs give their free dimensions, in the graph's order, once each (Pass
/// 95c): a host fixes them by name in `SessionSpec::dimensions` (from its
/// `Fixed` tile) without inspecting the graph, and CoreML's `static_shapes`
/// needs every one fixed. `[]` says the graph has none to fix: its inputs are
/// fixed already, or free without a name, which no override can reach.
#[test]
fn every_graphs_dimension_names_are_the_rosters() {
    if let Ok(env) = ort::init_from(runtime_library()) {
        let _ = env.commit();
    }
    let r = roster();
    let mut checked = 0;
    // The shipped and the pending: the graphs `fetch.sh` installs. On-demand
    // graphs carry no list (SAM 3's are exported by hand, not fetched; every
    // on-demand input is fixed).
    let listed_models = r["models"]
        .as_array()
        .unwrap()
        .iter()
        .chain(r["pending"].as_array().unwrap());
    for m in listed_models {
        let id = m["id"].as_str().unwrap();
        for f in m["files"].as_array().unwrap() {
            let name = f["name"].as_str().unwrap();
            if !name.ends_with(".onnx") {
                continue;
            }
            let listed: Vec<String> = f["dimensions"]
                .as_array()
                .unwrap_or_else(|| panic!("{id}: {name} has no `dimensions` list"))
                .iter()
                .map(|v| v.as_str().unwrap().to_string())
                .collect();
            let path = repo("tests/models").join(name);
            assert!(
                path.exists(),
                "missing {}: run tests/models/fetch.sh",
                path.display()
            );
            let open = || -> Result<ort::session::Session, String> {
                use ort::session::builder::GraphOptimizationLevel;
                let fail = |e: &dyn std::fmt::Display| e.to_string();
                ort::session::Session::builder()
                    .map_err(|e| fail(&e))?
                    .with_optimization_level(GraphOptimizationLevel::Disable)
                    .map_err(|e| fail(&e))?
                    .with_intra_threads(1)
                    .map_err(|e| fail(&e))?
                    .commit_from_file(&path)
                    .map_err(|e| fail(&e))
            };
            let session = open().unwrap_or_else(|e| panic!("{id}: open {name}: {e}"));
            let mut named: Vec<String> = Vec::new();
            for input in session.inputs() {
                if let ort::value::ValueType::Tensor {
                    dimension_symbols, ..
                } = input.dtype()
                {
                    for s in dimension_symbols.iter().filter(|s| !s.is_empty()) {
                        if !named.contains(s) {
                            named.push(s.clone());
                        }
                    }
                }
            }
            assert_eq!(named, listed, "{id}: {name}'s inputs name these dimensions");
            checked += 1;
        }
    }
    // 17 since SCUNet retired (2026-10-07; 18 with it).
    assert!(checked >= 17, "{checked} graphs");
}
