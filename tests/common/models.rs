//! The committed synthetic graphs on the fetched ONNX Runtime, for the suites
//! that run one.

use pixl_engine::*;
use std::path::PathBuf;

pub fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

pub fn existing(path: PathBuf, fetch: &str) -> String {
    assert!(path.exists(), "missing {}: {fetch}", path.display());
    path.to_string_lossy().into_owned()
}

pub fn synthetic(name: &str) -> String {
    existing(
        repo("tests/models/synthetic").join(format!("{name}.onnx")),
        "a committed graph (tests/models/synthetic/make.py)",
    )
}

pub fn runtime_library() -> String {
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
    .to_string_lossy()
    .into_owned()
}

pub fn model_ref(path: String) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: path,
        runtime_library: runtime_library(),
        provider: ExecutionProvider::Cpu,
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
