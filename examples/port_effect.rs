//! Bring your own effect: the node port (`PluginOp` and `Op`), in Rust.
//!
//! The port asks for the node's input ports and output type, the rectangle it
//! can make, the input rectangle an output rectangle needs (its reach), and
//! the pixels. PIXL gives it parameters already resolved at the render's time
//! (so a curve on `/params/...` animates it), inputs covering at least its
//! reach, the render's thread count and cancel token, and plans, caches and
//! checks it like any node. A stated reach is what makes a region the full
//! render, cut.
//!
//! The effect is a colour fringe: red is read `offset` pixels to the right.
//!
//! `cargo run --example port_effect [directory]`

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::{
    Arity, Curve, EvalCx, Graph, ImageValue, Input, Inputs, Interp, Key, Node, NodeKind, Op,
    Output, ParamCurve, Pixels, Placement, PlanCx, PluginNode, PluginOp, PortSpec, Reach, Rect,
    RenderRequest, RenderSpan, Resources, Uid, Value, ValueType, render,
};
use pixl_engine::{PixlError, Rational, Threads, Time};

const WIDTH: u32 = 16;
const HEIGHT: u32 = 4;

/// The plug-in the host registers under an id.
struct Fringe;

/// The node's parameters, as its JSON states them.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Params {
    /// Full-resolution pixels, `0..=4096`.
    offset: f64,
}

impl PluginOp for Fringe {
    fn build(&self, params: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError> {
        let p: Params = serde::Deserialize::deserialize(params)
            .map_err(|e| PixlError::invalid_public("offset", e))?;
        if !(0.0..=4096.0).contains(&p.offset) {
            return Err(PixlError::invalid_public("offset", "must be 0..=4096"));
        }
        Ok(Arc::new(Shift { offset: p.offset }))
    }
}

/// The op for one render's parameters.
struct Shift {
    offset: f64,
}

impl Shift {
    /// The shift in the render's pixels: a proxy render scales it.
    fn pixels(&self, cx: &PlanCx) -> u32 {
        (self.offset * cx.scale.to_f64()).round() as u32
    }
}

impl Op for Shift {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        Reach::Rect(Rect::new(
            out.x,
            out.y,
            out.width + self.pixels(cx),
            out.height,
        ))
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let missing = || PixlError::invalid_public("image", "needs a picture");
        let input = inputs.image(0).ok_or_else(missing)?;
        let rect = cx.rect.ok_or_else(missing)?;
        // The picture's own right edge, not the region's: past it, the last
        // column repeats.
        let edge = cx.plan.input_extent(0).ok_or_else(missing)?.right() - 1;
        let shift = i64::from(self.pixels(&cx.plan));
        let channels = usize::from(input.channels);
        let held = input.rect;
        let source = input.rgb.cpu()?;
        // Alpha, colour state and the other channels are the input's.
        let cut = ImageValue::cut(input, rect)?;
        let mut rgb = cut.rgb.cpu()?.to_vec();
        let row = rect.width as usize * channels;
        let rows = (rect.height as usize).div_ceil(cx.threads.workers());
        // Every row is its own, so the thread count changes no sample.
        std::thread::scope(|scope| {
            for (band, out) in rgb.chunks_mut(rows * row).enumerate() {
                let top = (rect.y - held.y) as usize + band * rows;
                scope.spawn(move || {
                    for (y, line) in out.chunks_mut(row).enumerate() {
                        for (x, pixel) in line.chunks_mut(channels).enumerate() {
                            let from = (rect.x + x as i64 + shift).min(edge) - held.x;
                            let at = (top + y) * held.width as usize + from as usize;
                            pixel[0] = source[at * channels];
                        }
                    }
                });
            }
        });
        cx.cancel.check(&cx.field)?;
        Ok(Value::Image(Arc::new(ImageValue {
            rgb: Pixels::Cpu(rgb),
            ..(*cut).clone()
        })))
    }
}

/// A grey ramp, `x / 16`, with the fringe over it, its offset running from 0
/// to 4 pixels over the first second.
fn graph() -> Graph {
    let source = Node {
        uid: Uid(1),
        name: String::new(),
        kind: NodeKind::PixelSource(PixelSource {
            key: "ramp".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::None,
        }),
        curves: Vec::new(),
        inputs: Vec::new(),
    };
    let effect = Node {
        uid: Uid(2),
        name: String::new(),
        kind: NodeKind::Plugin(PluginNode {
            id: "fringe".into(),
            params: serde_json::json!({ "offset": 0.0 }),
        }),
        curves: vec![ParamCurve {
            path: "/params/offset".into(),
            curve: Curve::Keys(
                [(0, 0.0), (1, 4.0)]
                    .map(|(seconds, value)| Key {
                        at: Time {
                            ticks: seconds,
                            timescale: 1,
                        },
                        value,
                        interp: Interp::Linear,
                    })
                    .to_vec(),
            ),
        }],
        inputs: vec![Input {
            port: "image".into(),
            from: Uid(1),
        }],
    };
    Graph {
        nodes: vec![source, effect],
        outputs: vec![Output {
            name: "picture".into(),
            from: Uid(2),
        }],
    }
}

/// The picture half a second in (an offset of 2), whole or a region of it.
fn picture(roi: Option<Rect>) -> Result<Arc<ImageValue>, Box<dyn Error>> {
    let samples = (0..WIDTH * HEIGHT)
        .flat_map(|i| [(i % WIDTH) as f32 / WIDTH as f32; 3])
        .collect();
    let ramp = CallerPixels {
        width: WIDTH,
        height: HEIGHT,
        channels: 3,
        samples: PixelSamples::F32(samples),
    };
    let fringe: Arc<dyn PluginOp> = Arc::new(Fringe);
    let report = render(RenderRequest {
        graph: graph(),
        outputs: vec!["picture".into()],
        at: Time {
            ticks: 1,
            timescale: 2,
        },
        span: RenderSpan::Instant,
        roi,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: Default::default(),
            plugins: [("fringe".to_string(), fringe)].into(),
            frame_sources: Default::default(),
            audio_sources: Default::default(),
            files: Default::default(),
            model_sessions: Vec::new(),
            fonts: Default::default(),
            gpu_frames: Default::default(),
            meshes: Default::default(),
            pixels: [("ramp".to_string(), Arc::new(ramp))].into(),
        },
    })?;
    let Value::Image(image) = &report.outputs[0].1 else {
        return Err("the effect made no picture".into());
    };
    Ok(image.clone())
}

/// Writes the whole picture as `port_effect.pfm` (linear floats), after
/// checking that a region of it is the same samples.
pub fn run(dir: &Path) -> Result<String, Box<dyn Error>> {
    let whole = picture(None)?;
    let region = picture(Some(Rect::new(4, 1, 6, 2)))?;
    let cut = ImageValue::cut(&whole, region.rect)?;
    assert_eq!(
        region.rgb.cpu()?,
        cut.rgb.cpu()?,
        "region is the whole, cut"
    );
    let mut pfm = format!("PF\n{WIDTH} {HEIGHT}\n-1.0\n").into_bytes();
    // PFM stores its rows bottom up.
    for line in whole.rgb.cpu()?.chunks(WIDTH as usize * 3).rev() {
        pfm.extend(line.iter().flat_map(|v| v.to_le_bytes()));
    }
    let path = dir.join("port_effect.pfm");
    std::fs::write(&path, pfm)?;
    Ok(format!(
        "a red fringe of 2 pixels, a region equal to the whole, in {}",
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
