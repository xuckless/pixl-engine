//! Bring your own generative model: port C (`maker::Maker`).
//!
//! The port asks which asks the maker accepts and, for one it accepts, named
//! parts, bottom first. PIXL checks the answer against the ask (`make`) and
//! turns it into edits that add layers under UIDs (`place`). The caller
//! applies them; from then on they are ordinary nodes, edited and rendered
//! with no model in sight.
//!
//! The "model" is procedural: it answers a white square and a black dot over
//! it.
//!
//! `cargo run --example port_maker [directory]`

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pixl_engine::frame::{FrameLayout, FrameSample, RgbOrder};
use pixl_engine::graph::nodes::memory_frame::EncodeFrame;
use pixl_engine::graph::nodes::pipeline::encode_file::{OutputSignal, SdrSignal, SdrSpace};
use pixl_engine::graph::nodes::pixel_source::{PixelAlpha, SignalRange};
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, Edit, Graph, Input, Node, NodeKind, Output, Placement, Rect, Referred,
    RenderRequest, RenderSpan, Resources, Uid, Value, apply_edits, render,
};
use pixl_engine::maker::{
    Ask, Content, Cover, Form, Maker, Over, Part, Task, Words, WordsRole, make, place,
};
use pixl_engine::{
    Blend, CancelToken, Cicp, Depth, Dither, GamutMap, Image, Meta, PixlError, Rational,
    RenderingIntent, Resampler, Threads, Time,
};

const WIDTH: u32 = 8;
const HEIGHT: u32 = 8;
const CANVAS: Uid = Uid(1);

/// A flat square of one sRGB code, `side` pixels, at `at` on the canvas.
fn square(name: &str, code: u8, side: u32, at: [f64; 2]) -> Part {
    Part {
        name: name.into(),
        content: Content::Picture {
            image: Arc::new(Image {
                width: side,
                height: side,
                channels: 3,
                depth: Depth::Eight,
                data: vec![code; (side * side * 3) as usize],
                // A part states its colour.
                meta: Meta {
                    cicp: Some(Cicp {
                        primaries: 1,
                        transfer: 13,
                        matrix: 0,
                        full_range: true,
                    }),
                    ..Meta::default()
                },
            }),
            cover: Cover {
                at,
                size: [f64::from(side); 2],
                resampler: Resampler::Bilinear,
                blend: Blend::NORMAL,
                opacity: 1.0,
            },
        },
    }
}

/// The client's generative model.
struct Squares;

impl Maker for Squares {
    fn id(&self) -> &str {
        "squares"
    }

    fn version(&self) -> &str {
        "1"
    }

    fn accepts(&self, ask: &Ask) -> Result<(), PixlError> {
        if !matches!(
            ask.task,
            Task::Picture {
                form: Form::Layers,
                ..
            }
        ) {
            return Err(PixlError::invalid_public("task", "makes picture layers"));
        }
        Ok(())
    }

    fn make(&self, _ask: &Ask, _cancel: &CancelToken) -> Result<Vec<Part>, PixlError> {
        Ok(vec![
            square("square", 255, 4, [2.0, 2.0]),
            square("dot", 0, 2, [3.0, 3.0]),
        ])
    }
}

/// A black canvas and, reading it, the 8-bit sRGB picture to write.
fn graph() -> Graph {
    let canvas = Node {
        uid: CANVAS,
        name: String::new(),
        kind: NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, WIDTH, HEIGHT),
            rgb: [0.0; 3],
            alpha: 1.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        }),
        curves: Vec::new(),
        inputs: Vec::new(),
    };
    let write = Node {
        uid: Uid(2),
        name: String::new(),
        kind: NodeKind::EncodeFrame(EncodeFrame {
            layout: FrameLayout::Rgb {
                order: RgbOrder::Rgb,
                sample: FrameSample::U8,
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            },
            signal: OutputSignal::Sdr(SdrSignal {
                space: SdrSpace::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: GamutMap::Clip,
            }),
            dither: Dither::None,
        }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: CANVAS,
        }],
    };
    Graph {
        nodes: vec![canvas, write],
        outputs: vec![Output {
            name: "rgb".into(),
            from: Uid(2),
        }],
    }
}

/// Asks for layers, places them over the canvas, fades the top one to half and
/// writes the picture as `port_maker.ppm`.
pub fn run(dir: &Path) -> Result<String, Box<dyn Error>> {
    let ask = Ask {
        task: Task::Picture {
            size: (WIDTH, HEIGHT),
            form: Form::Layers,
        },
        words: vec![Words {
            role: WordsRole::Make,
            text: "a square with a dot".into(),
        }],
        references: Vec::new(),
        seed: None,
        settings: serde_json::Value::Null,
    };
    let answer = make(&Squares, &ask, &CancelToken::new())?;
    let over = Over {
        picture: Some(CANVAS),
        sound: None,
    };
    // A new namespace for each answer: the new nodes' UIDs derive from it.
    let placed = place(&answer, &graph(), &over, Uid(100))?;
    // Each `apply_edits` also returns the edits that undo it.
    let (with_layers, _undo) = apply_edits(&graph(), &placed.edits)?;
    let (_, dot) = placed.layers[1];
    let (edited, _undo) = apply_edits(
        &with_layers,
        &[Edit::SetParam {
            uid: dot,
            path: "/opacity".into(),
            value: serde_json::json!(0.5),
        }],
    )?;
    let mut resources = Resources {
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
    };
    placed.supply(&mut resources);
    let report = render(RenderRequest {
        graph: edited,
        outputs: vec!["rgb".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })?;
    let Value::Encoded(rgb) = &report.outputs[0].1 else {
        return Err("EncodeFrame made no bytes".into());
    };
    let path = dir.join("port_maker.ppm");
    let header = format!("P6 {WIDTH} {HEIGHT} 255\n").into_bytes();
    std::fs::write(&path, [header, rgb.to_vec()].concat())?;
    Ok(format!(
        "{} layers from {} {}, one edited, in {}",
        placed.layers.len(),
        placed.by.maker,
        placed.by.version,
        path.display()
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .map_or_else(std::env::temp_dir, PathBuf::from);
    println!("{}", run(&dir)?);
    Ok(())
}
