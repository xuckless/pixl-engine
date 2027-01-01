//! OBS-4: a CoreML compile cache the caller owns, keyed by the model file's
//! verified SHA-256 and everything else that changes the compile.
//!
//! On Linux (and Windows) the fields are refused by name before anything is
//! read, the directory and the digest are checked against the disk before
//! the runtime is loaded, and a load that passes both makes its keyed
//! subdirectory before CoreML (absent from those runtimes) fails to
//! register. On macOS, where CoreML registers, a second load finds the
//! first's compile and a request on either session gives the same bytes.
//!
//! Needs the `enhance` feature and `sh tests/models/fetch.sh` for the
//! runtime and the synthetic models; a missing asset fails the test, it
//! never skips.

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::*;
use std::path::{Path, PathBuf};

fn asset(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/models")
        .join(name);
    assert!(
        path.exists(),
        "missing {}: run tests/models/fetch.sh to download the models and ONNX Runtime",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn synthetic(name: &str) -> String {
    asset(&format!("synthetic/{name}.onnx"))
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
        "no ONNX Runtime library under {}: run tests/models/fetch.sh",
        dir.display()
    );
}

/// The SHA-256 of a file, lowercase hex.
fn sha256_of(path: &str) -> String {
    use sha2::Digest;
    let bytes = std::fs::read(path).unwrap();
    sha2::Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A fresh, empty directory for one test's cache.
fn cache_dir(test: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pixl-coreml-cache-{test}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn coreml(cache: Option<CoreMlCache>) -> ExecutionProvider {
    ExecutionProvider::CoreMl {
        units: CoreMlUnits::CpuOnly,
        format: CoreMlFormat::MlProgram,
        static_shapes: false,
        low_precision_gpu: false,
        cache,
    }
}

fn model(path: String, provider: ExecutionProvider) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: path,
        runtime_library: runtime_library(),
        provider,
        session: SessionSpec {
            threads: 2,
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: false,
            cpu_arena: true,
            dimensions: Vec::new(),
        },
    })
}

fn refused_by(result: Result<std::sync::Arc<ModelSession>, PixlError>) -> String {
    match result {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(other) => panic!("refused, but not by a field: {other:?}"),
        Ok(_) => panic!("loaded"),
    }
}

/// The fields alone, before the runtime or the file is touched: an
/// absolute directory, a digest of 64 lowercase hex digits.
#[test]
fn a_malformed_cache_is_refused_by_its_field() {
    let path = synthetic("identity1_nchw_f32");
    let good = sha256_of(&path);
    let absolute = cache_dir("fields").to_string_lossy().into_owned();
    let with = |dir: &str, sha256: &str| {
        model(
            path.clone(),
            coreml(Some(CoreMlCache {
                dir: dir.into(),
                sha256: sha256.into(),
            })),
        )
    };
    for dir in ["", "relative/cache"] {
        assert_eq!(
            refused_by(ModelSession::load(with(dir, &good), None)),
            "model.provider.CoreMl.cache.dir",
            "{dir:?}"
        );
    }
    for sha in [
        String::new(),
        good[..63].to_string(),
        good.to_uppercase(),
        format!("{}g", &good[..63]),
    ] {
        assert_eq!(
            refused_by(ModelSession::load(with(&absolute, &sha), None)),
            "model.provider.CoreMl.cache.sha256",
            "{sha:?}"
        );
    }
}

/// Against the disk: a directory that is not there, and a digest that is
/// not the file's, are refused before any provider is asked to compile.
#[test]
fn the_directory_must_exist_and_the_digest_must_be_the_files() {
    let path = synthetic("identity1_nchw_f32");
    let dir = cache_dir("disk");
    let missing = dir.join("not-made");
    let load = |dir: &Path, sha256: String| {
        ModelSession::load(
            model(
                path.clone(),
                coreml(Some(CoreMlCache {
                    dir: dir.to_string_lossy().into_owned(),
                    sha256,
                })),
            ),
            None,
        )
    };
    assert_eq!(
        refused_by(load(&missing, sha256_of(&path))),
        "model.provider.CoreMl.cache.dir"
    );
    assert!(
        !missing.exists(),
        "the engine makes no directory of the host's"
    );
    // Another model's digest: the stated file is not the one compiled.
    let other = sha256_of(&synthetic("invert1_nchw_f32"));
    assert_eq!(
        refused_by(load(&dir, other)),
        "model.provider.CoreMl.cache.sha256"
    );
    assert_eq!(
        std::fs::read_dir(&dir).unwrap().count(),
        0,
        "a refused load makes no subdirectory"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The cache's checks need no runtime, so they come before the library is
/// loaded: a cache field is refused by its name even when the runtime named
/// beside it cannot load (a runtime error never hides the field).
#[test]
fn a_cache_field_is_refused_before_the_runtime_loads() {
    let path = synthetic("identity1_nchw_f32");
    let dir = cache_dir("before-runtime");
    let missing = dir.join("not-made");
    let unloadable = |dir: &Path, sha256: String| {
        let mut m = model(
            path.clone(),
            coreml(Some(CoreMlCache {
                dir: dir.to_string_lossy().into_owned(),
                sha256,
            })),
        );
        onnx_mut(&mut m).runtime_library = dir
            .join("no-such-onnxruntime")
            .to_string_lossy()
            .into_owned();
        ModelSession::load(m, None)
    };
    assert_eq!(
        refused_by(unloadable(&missing, sha256_of(&path))),
        "model.provider.CoreMl.cache.dir"
    );
    assert_eq!(
        refused_by(unloadable(&dir, sha256_of(&synthetic("invert1_nchw_f32")))),
        "model.provider.CoreMl.cache.sha256"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A load that passes both checks makes its keyed subdirectory,
/// `<sha256>-<16 hex>`, and hands it to CoreML; a runtime without CoreML
/// then fails to register it, never runs on the CPU instead.
#[cfg(not(target_os = "macos"))]
#[test]
fn a_verified_load_makes_its_keyed_subdirectory_then_coreml_is_asked() {
    let path = synthetic("identity1_nchw_f32");
    let sha = sha256_of(&path);
    let dir = cache_dir("keyed");
    let err = ModelSession::load(
        model(
            path.clone(),
            coreml(Some(CoreMlCache {
                dir: dir.to_string_lossy().into_owned(),
                sha256: sha.clone(),
            })),
        ),
        None,
    )
    .expect_err("this runtime has no CoreML");
    assert!(
        matches!(&err, PixlError::Model { stage, .. } if stage.starts_with("register")),
        "{err:?}"
    );
    let made: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(made.len(), 1, "{made:?}");
    let (digest, config) = made[0].split_at(64);
    assert_eq!(digest, sha);
    assert!(
        config.len() == 17
            && config.starts_with('-')
            && config[1..].bytes().all(|b| b.is_ascii_hexdigit()),
        "{config}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// On the Mac: the first load makes an empty keyed subdirectory, the second
/// reuses it and reports whether a compile is there, another model gets a
/// subdirectory of its own, and
/// a request on the cached session gives the bytes of one on an uncached
/// session.
#[cfg(target_os = "macos")]
#[test]
fn a_second_load_finds_the_first_compile() {
    let path = synthetic("nearest2_nchw_f32");
    let dir = cache_dir("mac");
    let cache = CoreMlCache {
        dir: dir.to_string_lossy().into_owned(),
        sha256: sha256_of(&path),
    };
    let cached = model(path.clone(), coreml(Some(cache.clone())));
    let cold = ModelSession::load(cached.clone(), None).expect("CoreML loads");
    let cold_use = cold.coreml_cache().expect("the cache's use is reported");
    assert!(!cold_use.existed, "{cold_use:?}");
    assert!(Path::new(&cold_use.path).is_dir());
    let cold_ms = cold.load_ms();
    drop(cold);
    // What the first load left: ONNX Runtime writes a compile only for a
    // partition CoreML takes, and on the CI runner it takes none of this
    // one-node graph (0.21.0's first macOS run: an empty subdirectory).
    // `existed` reports what is there, whichever it is; a cold and warm
    // compile of a real model is measured by hand (OBS-7).
    let compiled = std::fs::read_dir(&cold_use.path).unwrap().next().is_some();
    let warm = ModelSession::load(cached.clone(), None).expect("CoreML loads");
    let warm_use = warm.coreml_cache().unwrap();
    assert_eq!(warm_use.key, cold_use.key);
    assert_eq!(warm_use.path, cold_use.path);
    assert_eq!(
        warm_use.existed, compiled,
        "existed is whether the first load left a compile: {warm_use:?}"
    );
    eprintln!(
        "CoreML cache: cold {cold_ms} ms, warm {} ms",
        warm.load_ms()
    );

    // Another file is another key, never the first's compile.
    let other = synthetic("invert1_nchw_f32");
    let third = ModelSession::load(
        model(
            other.clone(),
            coreml(Some(CoreMlCache {
                dir: cache.dir.clone(),
                sha256: sha256_of(&other),
            })),
        ),
        None,
    )
    .expect("CoreML loads");
    let third_use = third.coreml_cache().unwrap();
    assert_ne!(third_use.key, warm_use.key);
    assert!(!third_use.existed);

    // The same bytes through the cached session as through an uncached load.
    let run = |m: ModelRef, sessions: Vec<std::sync::Arc<ModelSession>>| {
        let mut r = ConvertRequest {
            source: Source::Path(
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("tests/images/test222.png")
                    .to_string_lossy()
                    .into_owned(),
            ),
            sink: Sink::Bytes,
            input: InputFormat::Png,
            resize: Resize::None,
            resampler: Resampler::Lanczos3,
            pixel: PixelSpec::keep(),
            encode: Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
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
            sessions,
            decode_reduce: None,
        };
        r.enhance = Some(vec![EnhanceStep::Upscale(UpscalerRef {
            model: m,
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            output: TensorSpec::nchw_rgb_unit("output"),
            scale: 2,
            tiling: ModelInput::Dynamic {
                tile: 256,
                overlap: 8,
                multiple: 1,
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        })]);
        let report = convert(r).expect("the model path");
        match report.written {
            Written::Bytes(b) => b,
            Written::File { path, .. } => std::fs::read(path).unwrap(),
        }
    };
    let through_cache = run(cached, vec![warm]);
    let uncached = run(model(path, coreml(None)), Vec::new());
    assert_eq!(through_cache, uncached);
    drop(third);
    let _ = std::fs::remove_dir_all(&dir);
}
