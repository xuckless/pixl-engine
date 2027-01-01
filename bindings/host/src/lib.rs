//! What every PIXL binding shares. A call is a name, a JSON request in the
//! engine's own words, and the [`Objects`] that are not JSON (samples, files,
//! fonts, loaded models, a GPU, a cache, a cancel token), each under a name.
//! Its [`Reply`] is the same: a JSON report, and objects under names the next
//! call takes as they are.
//!
//! The calls are [`CALLS`], one row each; a binding adds only how JSON and
//! objects cross into its language. `docs/engine/bindings.md` lists them.
//!
//! It decides nothing: a field left out is refused by its name, and so is an
//! object the call does not take.

mod calls;
mod objects;
mod values;

pub use calls::{CALLS, Call};
pub use objects::{Object, Objects, Taken};

use pixl_engine::PixlError;
use serde_json::{Value as Json, json};

/// What a call made.
pub struct Reply {
    /// The report. Where a value crossed as an object, it holds that object's
    /// name.
    pub json: Json,
    /// In the order they were made.
    pub objects: Vec<(String, Object)>,
}

impl Reply {
    pub(crate) fn json(json: Json) -> Reply {
        Reply {
            json,
            objects: Vec::new(),
        }
    }
}

/// Make call `name`. It runs to its end on this thread. Refused by `call`
/// when no row of [`CALLS`] has the name, by the object's own name when the
/// call does not take it, by `request` when the JSON is not the call's, and
/// otherwise by the field the engine names.
pub fn call(name: &str, request: Json, objects: &Objects) -> Result<Reply, PixlError> {
    let row = CALLS
        .iter()
        .find(|c| c.name == name)
        .ok_or_else(|| PixlError::invalid("call", format!("there is no call {name:?}")))?;
    let takes = |given: &str| row.takes.iter().any(|group| named(group, given));
    if let Some(extra) = objects.names().find(|n| !takes(n)) {
        return Err(PixlError::invalid(
            extra,
            format!("{name} takes no object of this name"),
        ));
    }
    let reply = (row.run)(request, objects)?;
    // `makes` is part of the C interface's contract (bindings/c/pixl.calls.json).
    debug_assert!(
        reply.objects.iter().all(|(n, _)| named(row.makes, n)),
        "{name} made an object its row does not list"
    );
    Ok(reply)
}

/// Whether `given` is one of `names`; one that ends in `/` stands for every
/// name under it.
fn named(names: &[&str], given: &str) -> bool {
    names.iter().any(|n| match n.strip_suffix('/') {
        Some(_) => given.len() > n.len() && given.starts_with(n),
        None => given == *n,
    })
}

/// An error as every binding hands it on: `{code, message, detail}`, with
/// `code` the `PixlError` variant's name and `detail` the variant itself
/// (`{"InvalidRequest": {"field": …, "detail": …}}`).
pub fn error_json(e: &PixlError) -> Json {
    let detail = serde_json::to_value(e).unwrap_or(Json::Null);
    let code = detail.as_object().and_then(|d| d.keys().next()).cloned();
    json!({ "code": code, "message": e.to_string(), "detail": detail })
}

/// The engine's version and what this build of it has.
pub fn version() -> Json {
    json!({
        "engine": pixl_engine::VERSION,
        "enhance": cfg!(feature = "enhance"),
        "gpu": cfg!(feature = "gpu"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// A name, a kind and a field that are not the call's are each refused
    /// by their own name.
    #[test]
    fn a_wrong_call_is_refused_by_what_is_wrong() {
        let field = |e: PixlError| match e {
            PixlError::InvalidRequest { field, .. } => field,
            other => panic!("{other}"),
        };
        let none = Objects::new();
        assert_eq!(
            field(call("nothing", json!({}), &none).err().unwrap()),
            "call"
        );
        assert_eq!(
            field(call("cache", json!({ "budget": 1 }), &none).err().unwrap()),
            "request"
        );
        let mut wrong = Objects::new();
        wrong.set("clips/a", Object::Bytes(Arc::new(Vec::new())));
        assert_eq!(
            field(call("render", json!({}), &wrong).err().unwrap()),
            "clips/a"
        );
        let mut kind = Objects::new();
        kind.set("graph", Object::Bytes(Arc::new(Vec::new())));
        assert_eq!(
            field(call("graph_json", json!({}), &kind).err().unwrap()),
            "graph"
        );
    }

    /// The `InvalidRequest` field a call was refused by, if it was.
    fn refused_by(answer: Result<Reply, PixlError>) -> Option<String> {
        match answer {
            Err(PixlError::InvalidRequest { field, .. }) => Some(field),
            _ => None,
        }
    }

    /// What is left on the GPU must be kept: nothing else could hand it back.
    #[test]
    fn an_output_left_on_the_gpu_is_one_that_is_kept() {
        let ask = |keep: Json| {
            call(
                "render",
                json!({"outputs": ["page"], "keep": keep, "at": {"ticks": 0, "timescale": 1},
                    "span": "Instant", "roi": null, "scale": {"num": 1, "den": 1},
                    "placement": {"Gpu": {"fast": [], "device_outputs": ["page"]}},
                    "threads": {"Scoped": 1}, "limits": null}),
                &Objects::new(),
            )
        };
        assert_eq!(
            refused_by(ask(json!([]))).as_deref(),
            Some("placement.device_outputs[0]")
        );
        assert_eq!(refused_by(ask(json!(["page"]))).as_deref(), Some("gpu"));
    }

    /// The JSON pointer of every object in `value`.
    fn objects_in(value: &Json, at: String, found: &mut Vec<String>) {
        match value {
            Json::Object(map) => {
                for (key, inner) in map {
                    objects_in(inner, format!("{at}/{key}"), found);
                }
                found.push(at);
            }
            Json::Array(items) => {
                for (i, inner) in items.iter().enumerate() {
                    objects_in(inner, format!("{at}/{i}"), found);
                }
            }
            _ => {}
        }
    }

    /// An unknown key is refused by `request` wherever in the request it is.
    #[test]
    fn an_unknown_field_is_refused_at_every_depth() {
        let tensor = json!({
            "name": "x", "layout": "Nchw", "order": "Rgb", "element": "F32",
            "mean": { "r": 0.0, "g": 0.0, "b": 0.0 }, "std": { "r": 1.0, "g": 1.0, "b": 1.0 },
        });
        let onnx = json!({ "Onnx": {
            "model_path": "/no/model", "runtime_library": "/no/library",
            "provider": { "Cuda": { "device": 0 } },
            "session": {
                "threads": 1, "optimisation": "All", "deterministic": true,
                "intra_op_spinning": false, "cpu_arena": true,
                "dimensions": [{ "name": "height", "value": 8 }],
            },
        } });
        let client = json!({ "Client": { "id": "m", "version": "1" } });
        let png = json!({ "compression": "Fast", "filter": "NoFilter" });
        let convert = json!({
            "source": { "Path": "/no/picture" }, "sink": "Bytes", "input": "Png",
            "resize": "None", "resampler": "Lanczos3",
            "pixel": { "depth": "Eight", "channels": null },
            "encode": { "Png": png },
            "metadata": { "exif": false, "icc": true, "xmp": false, "iptc": false },
            "colour": "Preserve", "dither": "None", "threads": 1,
            "upscaler": {
                "model": onnx, "model_space": "Srgb", "input": tensor, "output": tensor,
                "scale": 2, "tiling": { "Dynamic": { "tile": 64, "overlap": 8, "multiple": 8 } },
                "then": null, "alpha": { "Resample": "Lanczos3" },
            },
        });
        let segment = json!({
            "decoder": {
                "model": client, "encoder": client,
                "point_coords": "a", "point_labels": "b", "mask_input": "c",
                "has_mask_input": "d", "masks": "e", "iou_predictions": "f",
            },
            "prompt": {
                "rect": { "x": 0.0, "y": 0.0, "width": 0.5, "height": 0.5 },
                "points": [{ "at": { "x": 0.5, "y": 0.5 }, "label": "Foreground" }],
            },
            "candidates": "All", "activation": "Sigmoid",
            "upsample": { "Resample": { "kernel": "Lanczos3" } },
            "bounds_at": null, "png": png, "threads": 1, "plane_longest": null,
        });
        let benchmark = json!({
            "cases": [{
                "name": "a", "model": client,
                "feed": { "Image": {
                    "input": tensor, "width": 8, "height": 8, "conditioning": [],
                } },
            }],
            "repeats": 1,
            "budgets": { "max_load_ms": 1, "max_run_ms": 1, "max_memory_mb": 1 },
        });
        let none = Objects::new();
        for (name, request) in [
            ("convert", convert),
            ("segment_prompt", segment),
            ("benchmark", benchmark),
        ] {
            let whole = refused_by(call(name, request.clone(), &none));
            assert_ne!(whole.as_deref(), Some("request"), "{name}");
            let mut at = Vec::new();
            objects_in(&request, String::new(), &mut at);
            for pointer in at {
                let mut extra = request.clone();
                if let Some(object) = extra.pointer_mut(&pointer).and_then(Json::as_object_mut) {
                    object.insert("unknown".to_string(), json!(0));
                }
                assert_eq!(
                    refused_by(call(name, extra, &none)).as_deref(),
                    Some("request"),
                    "{name}{pointer}"
                );
            }
        }
    }

    /// A sound's start is a time: its timescale is at least 1.
    #[test]
    fn a_sound_with_no_timescale_is_refused_by_start() {
        let mut samples = Objects::new();
        samples.set("samples", Object::Floats(Arc::new(vec![0.0])));
        for (timescale, refused) in [(0, Some("start")), (1, None)] {
            let request = json!({
                "rate": 48000, "channels": 1,
                "start": { "ticks": 5, "timescale": timescale },
            });
            assert_eq!(
                refused_by(call("sound", request, &samples)).as_deref(),
                refused,
                "{timescale}"
            );
        }
    }
}
