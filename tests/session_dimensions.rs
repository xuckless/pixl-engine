//! A session's input dimensions, fixed by name (`SessionSpec::dimensions`,
//! Pass 95c): refused by field, applied before the session is built, part of
//! a `ModelSession`'s identity, the same bytes at any request thread count,
//! and what fixing them changes on the CPU, measured. CoreML's
//! `static_shapes` refusal of a still-free dimension needs a Mac
//! (`tests/mac_timing.rs`). The model is NAFNet GoPro, whose export names its
//! free dimensions `height` and `width` (`tests/models/fetch.sh`).

#![cfg(feature = "enhance")]

#[path = "common/onnx.rs"]
mod onnx_model;
use onnx_model::onnx_mut;

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::*;
use std::path::PathBuf;

fn repo(path: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)
}

fn asset(name: &str) -> String {
    let path = repo("tests/models").join(name);
    assert!(
        path.exists(),
        "missing {}: run tests/models/fetch.sh",
        path.display()
    );
    path.to_string_lossy().into_owned()
}

fn runtime_library() -> String {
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

fn dims(pairs: &[(&str, u32)]) -> Vec<DimensionOverride> {
    pairs
        .iter()
        .map(|&(name, value)| DimensionOverride {
            name: name.to_string(),
            value,
        })
        .collect()
}

fn nafnet(dimensions: Vec<DimensionOverride>) -> EnhancerRef {
    EnhancerRef {
        model: ModelRef::Onnx(OnnxModel {
            model_path: asset("nafnet_gopro_w32.onnx"),
            runtime_library: runtime_library(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 4,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions,
            },
        }),
        model_space: ModelSpace::Srgb,
        input: TensorSpec::nchw_rgb_unit("input"),
        output: TensorSpec::nchw_rgb_unit("output"),
        tiling: ModelInput::Fixed {
            width: 128,
            height: 128,
            overlap: 16,
        },
        strength: 1.0,
        conditioning: vec![],
    }
}

/// The repository's photograph at 300 × 200, 8-bit RGB, as PNG bytes.
fn written_bytes(report: ConvertGraphReport) -> Vec<u8> {
    match report.written {
        Written::Bytes(bytes) => bytes,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    }
}

fn decode_png(bytes: Vec<u8>) -> Image {
    let info = probe(Source::Bytes(bytes.clone())).unwrap();
    let mut r = request(Vec::new(), None, vec![]);
    r.source = Source::Bytes(bytes);
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: None,
    };
    r.encode = Encode::Pixels {
        sample: PixelSample::U8,
    };
    r.metadata = MetadataPolicy {
        icc: true,
        ..MetadataPolicy::strip_all()
    };
    let data = written_bytes(convert(r).unwrap());
    Image {
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        data,
        meta: Meta::default(),
    }
}

fn photo() -> Vec<u8> {
    let mut r = request(
        std::fs::read(repo("tests/images/jpeg_test.jpeg")).unwrap(),
        None,
        vec![],
    );
    r.input = InputFormat::Jpeg;
    r.resize = Resize::Exact {
        width: 300,
        height: 200,
    };
    r.pixel = PixelSpec {
        depth: Some(Depth::Eight),
        channels: Some(3),
    };
    written_bytes(convert(r).unwrap())
}

fn request(
    source: Vec<u8>,
    step: Option<EnhancerRef>,
    sessions: Vec<std::sync::Arc<ModelSession>>,
) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::strip_all(),
        // The PNGs this helper writes are untagged sRGB codes (strip_all):
        // state them as sRGB rather than preserving a description they lack.
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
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
        enhance: step.map(|s| vec![EnhanceStep::Model(s)]),
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions,
        decode_reduce: None,
    }
}

/// The request's field a refusal names: a step's own checks run on the graph,
/// whose `Enhance` node holds the request's `enhance` as `steps`.
fn asked(field: &str) -> String {
    match field.split_once("].steps[") {
        Some((node, rest)) if node.starts_with("nodes[") => format!("enhance[{rest}"),
        _ => field.to_string(),
    }
}

fn refused_by(result: Result<ConvertGraphReport, PixlError>, field: &str) {
    match result {
        Err(PixlError::InvalidRequest {
            field: ref f,
            ref detail,
        }) if asked(f) == field => {
            eprintln!("{field}: {detail}")
        }
        other => panic!("{field}: {other:?}"),
    }
}

#[test]
fn a_dimension_is_refused_by_its_field() {
    let png = photo();
    let at = "enhance[0].model.session.dimensions";
    // Before a byte is read.
    refused_by(
        convert(request(
            png.clone(),
            Some(nafnet(dims(&[("", 128)]))),
            vec![],
        )),
        &format!("{at}[0].name"),
    );
    refused_by(
        convert(request(
            png.clone(),
            Some(nafnet(dims(&[("height", 128), ("height", 128)]))),
            vec![],
        )),
        &format!("{at}[1].name"),
    );
    refused_by(
        convert(request(
            png.clone(),
            Some(nafnet(dims(&[("height", 0)]))),
            vec![],
        )),
        &format!("{at}[0].value"),
    );
    refused_by(
        convert(request(
            png.clone(),
            Some(nafnet(dims(&[("width", 65537)]))),
            vec![],
        )),
        &format!("{at}[0].value"),
    );
    // When the model loads: a name the graph does not have.
    refused_by(
        convert(request(
            png.clone(),
            Some(nafnet(dims(&[("height", 128), ("rows", 128)]))),
            vec![],
        )),
        &format!("{at}[1].name"),
    );
    // A size other than the Fixed tiling's: the loader's own check.
    let err = convert(request(
        png,
        Some(nafnet(dims(&[("height", 96), ("width", 96)]))),
        vec![],
    ))
    .unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if asked(field).starts_with("enhance[0].")),
        "{err:?}"
    );
}

/// Fixing a graph's dimensions may change the model's own arithmetic: with
/// static shapes ONNX Runtime may choose other kernels and fusions, as a
/// session's `threads` may. Measured, not asserted equal: NAFNet at `Fixed`
/// 128² with `height`/`width` fixed against the same tiles with them free,
/// the 8-bit outputs' max and mean |Δ| in codes. The bound only catches a
/// wrong answer; the figure is the docs'.
#[test]
fn fixed_dimensions_may_change_the_models_arithmetic_on_the_cpu() {
    let png = photo();
    let free = convert(request(png.clone(), Some(nafnet(vec![])), vec![])).unwrap();
    let fixed = convert(request(
        png,
        Some(nafnet(dims(&[("height", 128), ("width", 128)]))),
        vec![],
    ))
    .unwrap();
    let decode = |r: ConvertGraphReport| decode_png(written_bytes(r));
    let (a, b) = (decode(free), decode(fixed));
    assert_eq!(
        (a.width, a.height, a.data.len()),
        (b.width, b.height, b.data.len())
    );
    let (mut max, mut sum, mut differ) = (0u8, 0u64, 0usize);
    for (&x, &y) in a.data.iter().zip(&b.data) {
        let d = x.abs_diff(y);
        max = max.max(d);
        sum += u64::from(d);
        differ += usize::from(d > 0);
    }
    let mean = sum as f64 / a.data.len() as f64;
    eprintln!(
        "NAFNet Fixed 128², dimensions fixed against free: max |Δ| {max} codes, mean {mean:.4}, {differ} of {} samples differ",
        a.data.len()
    );
    assert!(max <= 8 && mean < 0.5, "max {max}, mean {mean}");
}

/// The guarantee that holds (item 20): the same session spec, dimensions
/// included, gives the same bytes at any request thread count.
#[test]
fn fixed_dimensions_give_the_same_bytes_at_any_request_thread_count() {
    let png = photo();
    let at = |threads: u32| {
        let mut r = request(
            png.clone(),
            Some(nafnet(dims(&[("height", 128), ("width", 128)]))),
            vec![],
        );
        r.threads = threads;
        written_bytes(convert(r).unwrap())
    };
    assert!(
        at(1) == at(8),
        "fixed dimensions: request threads 1 and 8 differ"
    );
}

/// CoreML's `static_shapes` with a dimension still free is refused by
/// `model.provider` from a probe of the graph, before the CoreML session is
/// built: on Linux, where the CoreML provider cannot register, a refusal
/// from the real build would be its registration's error instead. With
/// both fixed, that refusal is not the answer (the provider's own is, here;
/// a Mac builds the session).
#[test]
fn coreml_static_shapes_with_a_free_dimension_is_refused_before_the_build() {
    let png = photo();
    let coreml = ExecutionProvider::CoreMl {
        units: CoreMlUnits::CpuAndGpu,
        format: CoreMlFormat::MlProgram,
        static_shapes: true,
        low_precision_gpu: false,
        cache: None,
    };
    let with = |dimensions| {
        let mut e = nafnet(dimensions);
        onnx_mut(&mut e.model).provider = coreml.clone();
        convert(request(png.clone(), Some(e), vec![]))
    };
    for free in [vec![], dims(&[("height", 128)])] {
        match with(free.clone()) {
            Err(PixlError::InvalidRequest { field, detail })
                if asked(&field) == "enhance[0].model.provider" =>
            {
                assert!(detail.contains("`width`"), "{detail}");
                eprintln!("{free:?}: {detail}");
            }
            other => panic!("{free:?}: {other:?}"),
        }
    }
    match with(dims(&[("height", 128), ("width", 128)])) {
        Err(PixlError::InvalidRequest { field, .. })
            if asked(&field) == "enhance[0].model.provider" =>
        {
            panic!("both fixed, still refused as free")
        }
        other => eprintln!("both fixed: {other:?}"),
    }
}

#[test]
fn a_sessions_dimensions_are_part_of_its_identity() {
    let png = photo();
    let fixed = nafnet(dims(&[("height", 128), ("width", 128)]));
    let session = ModelSession::load(fixed.model.clone(), None).expect("load the session");
    // The same dimensions: the caller's session runs it.
    let used = convert(request(png.clone(), Some(fixed), vec![session.clone()])).unwrap();
    let detail = used
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "Enhance")
        .and_then(|n| n.detail.as_deref())
        .expect("Enhance reports its steps");
    assert!(detail.contains("session_wait_ms: Some("), "{detail}");
    // Free dimensions are another model: the session matches nothing.
    let err = convert(request(png, Some(nafnet(vec![])), vec![session])).unwrap_err();
    assert!(
        matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "sessions[0]"),
        "{err:?}"
    );
}
