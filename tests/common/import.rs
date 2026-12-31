//! Rendering an imported graph, for the import suites.
#![allow(dead_code)]

use std::sync::Arc;

use pixl_engine::graph::{
    Graph, ImageValue, Placement, RenderRequest, RenderSpan, Resources, Value, render,
};
use pixl_engine::{Rational, Threads, Time};

pub fn picture(graph: Graph, resources: Resources, at: Time) -> Arc<ImageValue> {
    output("picture", graph, resources, at)
}

pub fn output(name: &str, graph: Graph, resources: Resources, at: Time) -> Arc<ImageValue> {
    let report = render(RenderRequest {
        graph,
        outputs: vec![name.into()],
        at,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .unwrap();
    match &report.outputs[0].1 {
        Value::Image(i) => i.clone(),
        other => panic!("expected an image, got {other:?}"),
    }
}

pub fn none() -> Resources {
    Resources {
        stills: Default::default(),
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources: Default::default(),
        files: Default::default(),
        model_sessions: Vec::new(),
        fonts: Default::default(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    }
}

/// The alpha at `(x, y)`, y down.
pub fn alpha(i: &ImageValue, x: usize, y: usize) -> f32 {
    i.alpha
        .as_ref()
        .map_or(1.0, |a| a.cpu().unwrap()[y * 20 + x])
}
