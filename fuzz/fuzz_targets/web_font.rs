//! A font of each format: the WOFF readers, ttf-parser on what they unpack,
//! and, for a font that parses, the text graph on it: shaping, layout,
//! outlines and colour glyphs (`web_font_graph.json`).

#![no_main]

use std::collections::HashMap;
use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::{render, Graph, Placement, RenderRequest, RenderSpan, Resources};
use pixl_engine::{FontData, FontFormat, Rational, Threads, Time};
use pixl_engine_fuzz::{LIMITS, THREADS};

/// What a font may unpack to.
const MOST: u64 = 1 << 24;

fn draw(font: FontData) {
    let Ok(graph) = serde_json::from_str::<Graph>(include_str!("web_font_graph.json")) else {
        panic!("web_font_graph.json is not a graph");
    };
    let font = Arc::new(font);
    // Apart, so a refusal by one does not keep the other from running.
    for output in ["outlines", "colour"] {
        let _ = render(RenderRequest {
            graph: graph.clone().into(),
            outputs: vec![output.into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: Threads::Scoped(THREADS),
            limits: Some(LIMITS),
            cancel: None,
            cache: None,
            resources: Resources {
                stills: HashMap::new(),
                plugins: HashMap::new(),
                frame_sources: HashMap::new(),
                audio_sources: HashMap::new(),
                files: HashMap::new(),
                model_sessions: Vec::new(),
                fonts: HashMap::from([("f".to_string(), font.clone())]),
                gpu_frames: HashMap::new(),
                meshes: HashMap::new(),
                pixels: HashMap::new(),
            },
        });
    }
}

fuzz_target!(|data: &[u8]| {
    for format in [
        FontFormat::OpenType,
        FontFormat::Woff { max_bytes: MOST },
        FontFormat::Woff2 { max_bytes: MOST },
    ] {
        for index in [0, 1] {
            if let Ok(font) = FontData::parse(data.to_vec(), format, index) {
                draw(font);
            }
        }
    }
});
