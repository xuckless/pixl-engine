//! The committed `bindings/agent/manifest/engine.schema.json` is the engine's
//! types as they are (Pass 99): a changed request, grade or report type fails
//! here until the file is regenerated with
//! `cargo run --example schema --features schema -- bindings/agent/manifest/engine.schema.json`.

#![cfg(feature = "schema")]

#[test]
fn the_committed_schema_is_the_types() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/bindings/agent/manifest/engine.schema.json"
    );
    let committed = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{path}: {e}; generate it with the example"));
    assert!(
        committed == pixl_engine::schema::engine_schema_text(),
        "{path} is not the engine's types: regenerate it with \
         `cargo run --example schema --features schema -- bindings/agent/manifest/engine.schema.json`"
    );
}

#[test]
fn every_grade_op_is_described() {
    let schema = pixl_engine::schema::engine_schema();
    let defs = schema["$defs"].as_object().unwrap();
    for name in [
        "Grade",
        "GradeLayer",
        "GradeStage",
        "GradeOp",
        "Primary",
        "Tone",
        "WhiteBalance",
        "Vibrance",
        "Dehaze",
        "Sharpen",
        "Mask",
        "MaskShape",
        "RasterMask",
    ] {
        assert!(defs.contains_key(name), "{name} is not in $defs");
    }
}

/// Decision 46, C2: every field a person moves carries an advisory hint
/// (`x-pixl`), every hint names a field that exists, and every `GradeOp`
/// variant's every field is hinted.
#[test]
fn every_moved_field_has_a_hint() {
    let schema = pixl_engine::schema::engine_schema();
    let problems = pixl_engine::schema::hint_problems(&schema);
    assert!(
        problems.is_empty(),
        "hint problems:\n{}",
        problems.join("\n")
    );
    let tone = &schema["$defs"]["Tone"]["properties"]["highlights"]["x-pixl"];
    assert_eq!(tone["identity"], 0);
    assert_eq!(tone["typical"], serde_json::json!([-1.0, 1.0]));
    let lut = &schema["$defs"]["GradeOp"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .find_map(|b| b["properties"].get("Lut"))
        .unwrap()["properties"]["amount"]["x-pixl"];
    assert_eq!(lut["unit"], "amount");
}

/// A hint's `identity` is the value at which the field changes nothing: an op
/// with every such field at it, the others at a typical value, leaves a ramp
/// bit for bit as it was (item 15).
///
/// Not covered: ops with no identity of their own (`Curves`, `GradientMap`,
/// `Threshold`, `Posterize`, `GaussianBlur`, `HighPass`, `Fill`, `Qualifier`),
/// those only a display-referred stage takes, whose own space conversion
/// moves samples (`ParametricCurve`, `Levels`, `LogWheels`,
/// `SelectiveColor`), and `Lut` and `Masked`, which need an asset.
#[test]
fn every_grade_op_at_its_hinted_identities_touches_no_sample() {
    use std::collections::HashMap;
    use std::sync::Arc;

    use pixl_engine::graph::nodes::pixel_source::{CallerPixels, PixelSamples};
    use pixl_engine::graph::{
        Graph, NodeKind, Placement, RenderRequest, RenderSpan, Resources, Value, render,
    };
    use pixl_engine::schema::hints::HINTS;
    use pixl_engine::{Rational, Threads, Time};
    use serde_json::{Value as Json, json};

    /// `value`, a `ty`, with each hinted field at its identity.
    fn at_identity(ty: &str, mut value: Json) -> Json {
        for h in HINTS.iter().filter(|h| h.ty == ty && h.identity != "null") {
            value[h.field] = serde_json::from_str(h.identity).unwrap();
        }
        value
    }

    let rgb = |v: f64| json!({ "r": v, "g": v, "b": v });
    let band = || json!({ "hue": 10.0, "saturation": 0.5, "luminance": 0.25 });
    let bands = || {
        json!({
            "red": band(), "orange": band(), "yellow": band(), "green": band(),
            "aqua": band(), "blue": band(), "purple": band(), "magenta": band(),
            "smoothing": null,
        })
    };
    let wheel = || json!({ "hue": 30.0, "saturation": 0.5, "luminance": 0.25 });
    let fringe = |centre: f64| {
        let band = json!({
            "hue": { "centre": centre, "width": 40.0, "softness": 20.0 },
            "amount": 0.5,
        });
        at_identity("FringeBand", band)
    };
    // (GradeOp variant, its hinted type, the payload at typical values).
    let rows: Vec<(&str, &str, Json)> = vec![
        (
            "Primary",
            "Primary",
            json!({
                "exposure": 1.0, "lift": rgb(0.05), "gamma": rgb(1.2), "gain": rgb(1.1),
                "contrast": 1.2, "contrast_pivot": 0.18, "saturation": 1.2, "hue_shift": 10.0,
            }),
        ),
        (
            "LumaPrimary",
            "LumaPrimary",
            json!({ "lift": 0.05, "gamma": 1.2, "gain": 1.1, "mix": 0.5 }),
        ),
        (
            "Tone",
            "Tone",
            json!({
                "highlights": 0.5, "shadows": 0.5, "whites": 0.5, "blacks": 0.5,
                "smoothing": null, "base": null,
            }),
        ),
        (
            "WhiteBalance",
            "WhiteBalance",
            json!({ "temperature_kelvin": 5000.0, "tint": 0.01 }),
        ),
        (
            "GainBalance",
            "GainBalance",
            json!({ "temperature_kelvin": 5000.0, "tint": 0.01, "hold_luminance": true }),
        ),
        (
            "Vibrance",
            "Vibrance",
            json!({ "amount": 0.5, "skin_protection": 0.5, "smoothing": null }),
        ),
        ("HslBands", "HslBands", bands()),
        ("PerceptualHsl", "HslBands", bands()),
        (
            "Cdl",
            "Cdl",
            json!({ "slope": rgb(1.2), "offset": rgb(0.05), "power": rgb(1.2), "saturation": 1.2 }),
        ),
        (
            "Sharpen",
            "Sharpen",
            json!({ "amount": 1.0, "radius": 1.0, "detail": 0.5, "masking": 0.0 }),
        ),
        (
            "LocalContrast",
            "LocalContrast",
            json!({ "amount": 0.5, "radius": 0.01, "midtones": 0.5 }),
        ),
        (
            "Dehaze",
            "Dehaze",
            json!({ "amount": 0.5, "radius": 0.01, "smoothing": null }),
        ),
        (
            "Vignette",
            "Vignette",
            json!({
                "amount": 0.5, "midpoint": 0.5, "roundness": 0.0, "feather": 0.5,
                "style": { "Exposure": { "highlights": 0.5 } },
                "centre": { "x": 0.5, "y": 0.5 }, "half_size": { "x": 0.5, "y": 0.5 },
                "rotation_degrees": 0.0,
            }),
        ),
        (
            "Grain",
            "Grain",
            json!({
                "amount": 0.5, "size": 0.002, "roughness": 0.5, "seed": 1,
                "response": "Midtones",
                "chroma": at_identity("ChromaGrain", json!({ "amount": 0.5, "size": 2.0 })),
            }),
        ),
        (
            "Halation",
            "Halation",
            json!({
                "amount": 0.5, "threshold": 0.5, "softness": 0.5, "radius": 0.01,
                "color": rgb(1.0), "space": "Srgb",
            }),
        ),
        (
            "Bloom",
            "Bloom",
            json!({
                "amount": 0.5, "radius": 0.01, "source": "All",
                "color": rgb(1.0), "space": "Srgb",
            }),
        ),
        (
            "Density",
            "Density",
            json!({
                "amount": 0.5,
                "bands": {
                    "red": 0.5, "orange": 0.5, "yellow": 0.5, "green": 0.5,
                    "aqua": 0.5, "blue": 0.5, "purple": 0.5, "magenta": 0.5,
                },
            }),
        ),
        (
            "ColorGrade",
            "ColorGrade",
            json!({
                "shadows": wheel(), "midtones": wheel(), "highlights": wheel(),
                "global": wheel(), "blending": 0.5, "balance": 0.5, "smoothing": null,
            }),
        ),
        (
            "ChannelMixer",
            "ChannelMixer",
            json!({ "red": rgb(0.5), "green": rgb(0.5), "blue": rgb(0.5) }),
        ),
        (
            "MotionBlur",
            "MotionBlur",
            json!({ "distance": 4.0, "angle_degrees": 30.0 }),
        ),
        (
            "Defringe",
            "Defringe",
            json!({
                "purple": fringe(280.0), "green": fringe(120.0),
                "edges": { "sigma": 0.002, "low": 0.03, "high": 0.1 },
            }),
        ),
        (
            "AddColor",
            "AddColor",
            json!({ "color": rgb(1.0), "space": "Srgb", "amount": 0.5 }),
        ),
    ];

    let (width, height) = (64u32, 48u32);
    let count = width * height * 3;
    let samples: Vec<f32> = (0..count).map(|i| i as f32 / count as f32).collect();
    let pixels = Arc::new(CallerPixels {
        width,
        height,
        channels: 3,
        samples: PixelSamples::F32(samples),
    });
    let made = |ops: Vec<Json>| -> Result<Vec<u32>, PixlError> {
        let source = json!({ "PixelSource": {
            "key": "ramp",
            "colour": { "WorkingLinear": { "peak_nits": 203.0 } },
            "range": "Full",
            "alpha": "None",
        }});
        let grade = json!({ "GradeOps": { "space": "LinearWorking", "ops": ops } });
        let uid = |n: u32| format!("{n:032x}");
        let node = |n: u32, kind: Json, inputs: Json| json!({ "uid": uid(n), "name": "", "kind": kind, "curves": [], "inputs": inputs });
        let graph: Graph = serde_json::from_value(json!({
            "nodes": [
                node(1, source, json!([])),
                node(2, grade, json!([{ "port": "image", "from": uid(1) }])),
            ],
            "outputs": [{ "name": "out", "from": uid(2) }],
        }))
        .unwrap();
        assert!(matches!(graph.nodes[1].kind, NodeKind::GradeOps(_)));
        let report = render(RenderRequest {
            graph,
            outputs: vec!["out".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: Threads::Scoped(1),
            limits: None,
            cancel: None,
            cache: None,
            resources: Resources {
                stills: HashMap::new(),
                plugins: HashMap::new(),
                frame_sources: HashMap::new(),
                audio_sources: HashMap::new(),
                files: HashMap::new(),
                model_sessions: Vec::new(),
                fonts: HashMap::new(),
                gpu_frames: HashMap::new(),
                meshes: HashMap::new(),
                pixels: HashMap::from([("ramp".to_string(), pixels.clone())]),
            },
        })?;
        match &report.outputs[0].1 {
            Value::Image(i) => Ok(i.rgb.cpu().unwrap().iter().map(|v| v.to_bits()).collect()),
            other => panic!("{other:?}"),
        }
    };
    let input = made(Vec::new()).unwrap();
    for (variant, ty, payload) in rows {
        let op = json!({ variant: at_identity(ty, payload) });
        assert_eq!(made(vec![op]).unwrap(), input, "{variant}");
    }
    // Denoise has no identity to run: with both amounts at theirs it is refused.
    let denoise = json!({
        "luminance": 0.5, "luminance_detail": 0.5, "color": 0.5,
        "color_detail": 0.5, "reach": 0.02,
    });
    match made(vec![json!({ "Denoise": at_identity("Denoise", denoise) })]) {
        Err(PixlError::InvalidRequest { field, .. }) => {
            assert!(field.ends_with(".ops[0]"), "{field}")
        }
        other => panic!("expected a refused Denoise, got {other:?}"),
    }
}
