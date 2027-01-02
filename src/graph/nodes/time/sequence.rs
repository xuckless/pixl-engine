//! `Sequence`: a timeline track — a table of clips on rational time, one
//! input port per clip (`clip0`, `clip1`, …). At the render's time only the
//! ports of clips that cover it (`start <= at < start + duration`) are
//! planned, so a clip off the playhead costs nothing. The active clips are
//! composited in row order (later over earlier, source-over in linear
//! light) over a transparent canvas; outside every clip the output is
//! transparent.
//!
//! Every input is asked at the track's own time. What a clip shows from its
//! source (offset, speed, reverse, freeze) is the clip's own chain
//! (`FrameSourceRead` → `Retime` → `Place`), so its opacity, geometry and
//! curves, which run in track time, share a clock with the table. A clip's
//! `opacity` multiplies its alpha and is a payload leaf, so a
//! [`crate::graph::ParamCurve`] on `/clips/3/opacity` animates it. Each end
//! of a clip states its own [`EdgeTransition`]: a linear ramp from its edge
//! over its `duration` (the alpha is the lower of the two ramps), and a dip
//! puts a solid colour under the clip at `1 − ramp` of **its own end only**. A
//! wipe, a slide and a zoom move the clip's picture by their ramp instead,
//! a zoom after the rest.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::color::grade::Blend;
use crate::error::PixlError;
use crate::graph::nodes::composite::{Composite, joined_colour};
use crate::graph::nodes::document::Proxy;
use crate::graph::nodes::place::warp_image;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, NodeKind, Op, Pixels, PlanCx, PortSpec, Reach,
    Rect, Stated, Value, ValueType,
};
use crate::request::Resampler;
use crate::time::{Rational, Time};
use crate::video::Side;

/// What happens at one end of a clip.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum EdgeTransition {
    /// The clip starts (or stops) at full strength.
    Cut,
    /// The clip's alpha ramps linearly over `duration` from its edge.
    Crossfade {
        /// Above 0 and at most the clip's duration.
        duration: Time,
    },
    /// As a crossfade, and a solid colour shows through as the clip fades.
    DipToColour {
        /// Above 0 and at most the clip's duration.
        duration: Time,
        /// The colour, linear PixlRGB.
        colour: [f32; 3],
    },
    /// An edge crosses the canvas and the clip shows behind it; at a tail it
    /// runs back.
    Wipe {
        /// Above 0 and at most the clip's duration.
        duration: Time,
        /// Which way the edge runs: 0 from the left, 90 from the top.
        degrees: f32,
        /// How wide the edge is, in pixels, at least 0; under one it is one.
        softness: f32,
    },
    /// The clip comes in from a side whole, by whole pixels, and at a tail
    /// leaves by it. Two overlapping clips that slide by opposite sides over
    /// the same time are a push.
    Slide {
        /// Above 0 and at most the clip's duration.
        duration: Time,
        /// The side of the canvas it comes from, or leaves by.
        side: Side,
    },
    /// The clip grows from `scale` of its size about the canvas's centre while
    /// its alpha ramps; at a tail it goes back.
    Zoom {
        /// Above 0 and at most the clip's duration.
        duration: Time,
        /// Above 0; over 1 the clip shrinks into place.
        scale: f32,
        /// `Ai` is refused.
        resampler: Resampler,
    },
}

impl EdgeTransition {
    fn duration(&self) -> Option<Time> {
        match self {
            EdgeTransition::Cut => None,
            EdgeTransition::Crossfade { duration }
            | EdgeTransition::DipToColour { duration, .. }
            | EdgeTransition::Wipe { duration, .. }
            | EdgeTransition::Slide { duration, .. }
            | EdgeTransition::Zoom { duration, .. } => Some(*duration),
        }
    }

    /// The ramp `since` seconds from this edge, 0..=1.
    fn ramp(&self, since: f64) -> f64 {
        self.duration()
            .map_or(1.0, |d| (since / d.to_f64()).clamp(0.0, 1.0))
    }

    /// What that ramp does to the clip's alpha.
    fn fade(&self, ramp: f64) -> f64 {
        match self {
            EdgeTransition::Cut
            | EdgeTransition::Crossfade { .. }
            | EdgeTransition::DipToColour { .. }
            | EdgeTransition::Zoom { .. } => ramp,
            EdgeTransition::Wipe { .. } | EdgeTransition::Slide { .. } => 1.0,
        }
    }

    /// What this end does to the clip's picture at `ramp` (below 1), beside
    /// fading it.
    fn motion(&self, ramp: f64, canvas: [u32; 2]) -> Option<Motion> {
        match self {
            EdgeTransition::Cut
            | EdgeTransition::Crossfade { .. }
            | EdgeTransition::DipToColour { .. } => None,
            EdgeTransition::Slide { side, .. } => {
                let left = |size: u32| ((1.0 - ramp) * f64::from(size)).round() as i64;
                Some(Motion::Shift(match side {
                    Side::Left => [-left(canvas[0]), 0],
                    Side::Right => [left(canvas[0]), 0],
                    Side::Top => [0, -left(canvas[1])],
                    Side::Bottom => [0, left(canvas[1])],
                }))
            }
            EdgeTransition::Wipe {
                degrees, softness, ..
            } => {
                let (sin, cos) = f64::from(*degrees).to_radians().sin_cos();
                let [w, h] = canvas.map(f64::from);
                // The canvas along the edge's way: where it begins, how long.
                let begin = (w * cos).min(0.0) + (h * sin).min(0.0);
                let long = (w * cos).abs() + (h * sin).abs();
                let soft = f64::from(*softness).max(1.0);
                Some(Motion::Wipe {
                    way: [cos, sin],
                    edge: begin + ramp * (long + soft),
                    soft,
                })
            }
            EdgeTransition::Zoom {
                scale, resampler, ..
            } => Some(Motion::Zoom {
                scale: f64::from(*scale) + (1.0 - f64::from(*scale)) * ramp,
                centre: canvas.map(|v| f64::from(v) / 2.0),
                resampler: *resampler,
            }),
        }
    }

    fn dip(&self) -> Option<[f32; 3]> {
        match self {
            EdgeTransition::DipToColour { colour, .. } => Some(*colour),
            EdgeTransition::Cut
            | EdgeTransition::Crossfade { .. }
            | EdgeTransition::Wipe { .. }
            | EdgeTransition::Slide { .. }
            | EdgeTransition::Zoom { .. } => None,
        }
    }
}

/// How a clip's picture stands moved at one time, in canvas pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Motion {
    /// By whole pixels.
    Shift([i64; 2]),
    /// Shown where `x · way[0] + y · way[1]` is below `edge`, by a ramp
    /// `soft` pixels long.
    Wipe { way: [f64; 2], edge: f64, soft: f64 },
    /// `scale` of its size about `centre`.
    Zoom {
        scale: f64,
        centre: [f64; 2],
        resampler: Resampler,
    },
}

impl Motion {
    /// `img` so moved; a zoom makes only `out`.
    fn moved(
        self,
        img: Arc<ImageValue>,
        out: Rect,
        threads: &crate::par::Threads,
    ) -> Result<Arc<ImageValue>, PixlError> {
        match self {
            Motion::Shift([dx, dy]) => {
                let r = img.rect;
                Ok(Arc::new(ImageValue::new(
                    Rect::new(r.x + dx, r.y + dy, r.width, r.height),
                    img.channels,
                    img.rgb.clone(),
                    img.alpha.clone(),
                    img.colour,
                )))
            }
            Motion::Wipe {
                way: [cos, sin],
                edge,
                soft,
            } => {
                let r = img.rect;
                let own = match &img.alpha {
                    Some(a) => Some(a.cpu()?),
                    None => None,
                };
                let width = r.width as usize;
                let alpha = (0..r.pixels()).map(|i| {
                    let x = r.x as f64 + (i % width) as f64 + 0.5;
                    let y = r.y as f64 + (i / width) as f64 + 0.5;
                    let shown = ((edge - (x * cos + y * sin)) / soft).clamp(0.0, 1.0);
                    own.map_or(1.0, |a| a[i]) * shown as f32
                });
                Ok(Arc::new(ImageValue::new(
                    r,
                    img.channels,
                    img.rgb.clone(),
                    Some(Pixels::Cpu(alpha.collect())),
                    img.colour,
                )))
            }
            Motion::Zoom {
                scale: s,
                centre: [cx, cy],
                resampler,
            } => warp_image(&img, out, resampler, threads, |x, y| {
                let from = (cx + (x - cx) / s, cy + (y - cy) / s);
                (from, (1.0 / s, 1.0 / s))
            }),
        }
    }
}

/// One row of the table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SequenceClip {
    /// The track time the clip starts (seconds, may be negative).
    pub start: Time,
    /// How long the clip covers (above 0).
    pub duration: Time,
    /// `0..=1`, multiplies the clip's alpha.
    pub opacity: f32,
    /// What happens at the clip's head.
    pub transition_in: EdgeTransition,
    /// What happens at the clip's tail.
    pub transition_out: EdgeTransition,
}

impl SequenceClip {
    /// The track time the clip stops covering.
    pub fn end(&self) -> Time {
        self.start + self.duration
    }

    fn covers(&self, at: Time) -> bool {
        at >= self.start && at < self.end()
    }

    /// The two ends, and their ramps at `at`.
    fn ends(&self, at: Time) -> [(&EdgeTransition, f64); 2] {
        [
            (&self.transition_in, (at - self.start).to_f64()),
            (&self.transition_out, (self.end() - at).to_f64()),
        ]
        .map(|(t, since)| (t, t.ramp(since)))
    }

    /// How the ends move the clip's picture at `at`, a zoom last: it makes no
    /// more than it is asked for.
    pub(crate) fn moves(&self, at: Time, canvas: [u32; 2]) -> Vec<Motion> {
        let [head, tail] = self.ends(at);
        let ends = if matches!(head.0, EdgeTransition::Zoom { .. }) {
            [tail, head]
        } else {
            [head, tail]
        };
        ends.into_iter()
            .filter(|(_, ramp)| *ramp < 1.0)
            .filter_map(|(t, ramp)| t.motion(ramp, canvas))
            .collect()
    }

    /// At `at`: the alpha factor of the two ramps and the dip showing
    /// through (colour, weight), the stronger end's when both dip.
    pub(crate) fn at(&self, at: Time) -> (f32, Option<([f32; 3], f32)>) {
        let ends = self.ends(at);
        let dip = ends
            .iter()
            .filter_map(|(t, r)| t.dip().map(|c| (c, (1.0 - r) as f32)))
            .filter(|(_, w)| *w > 0.0)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        let fades = ends.map(|(t, r)| t.fade(r));
        (fades[0].min(fades[1]) as f32, dip)
    }
}

/// A track: transparent where no clip plays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Sequence {
    /// The track's frame in pixels; the output's extent.
    pub canvas: [u32; 2],
    /// What the transparent canvas and a dip mean by their colour; the
    /// clips must agree with it.
    pub colour: ColourState,
    /// The clips, bottom first; port `clip{i}` feeds `clips[i]`.
    pub clips: Vec<SequenceClip>,
}

/// An image as three channels (grey replicated).
fn rgb3(img: &Arc<ImageValue>) -> Result<Arc<ImageValue>, PixlError> {
    if img.channels == 3 {
        return Ok(img.clone());
    }
    let rgb = img.rgb.cpu()?.iter().flat_map(|g| [*g; 3]).collect();
    Ok(Arc::new(ImageValue::new(
        img.rect,
        3,
        Pixels::Cpu(rgb),
        img.alpha.clone(),
        img.colour,
    )))
}

/// `top` source-over `acc` at `opacity`, in linear light. With no `acc`, the
/// first layer, it is laid on nothing, no clear canvas being made to lay it
/// on; `canvas` is the colour state that canvas would have had.
fn over(
    cx: &mut EvalCx,
    acc: Option<&Value>,
    canvas: ColourState,
    top: Arc<ImageValue>,
    opacity: f32,
) -> Result<Value, PixlError> {
    let colour = match acc {
        None => Some(joined_colour(Some(canvas), top.colour)?),
        Some(_) => None,
    };
    let top = Value::Image(top);
    let items = acc.map(|acc| (0, acc)).into_iter().chain([(1, &top)]);
    let mut made = Composite {
        blend: Blend::NORMAL,
        opacity,
    }
    .eval(
        cx,
        &Inputs {
            items: items.collect(),
        },
    )?;
    if let (Some(colour), Value::Image(img)) = (colour, &mut made) {
        Arc::make_mut(img).colour = colour;
    }
    Ok(made)
}

impl Op for Sequence {
    fn ports(&self) -> Vec<PortSpec> {
        (0..self.clips.len())
            .map(|i| PortSpec::new(&format!("clip{i}"), ValueType::Image, Arity::Optional))
            .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        let mut scaled = self.clone();
        let to = Proxy::of(self.canvas, scale).rect();
        scaled.canvas = [to.width, to.height];
        for c in &mut scaled.clips {
            for t in [&mut c.transition_in, &mut c.transition_out] {
                if let EdgeTransition::Wipe { softness, .. } = t {
                    *softness = (f64::from(*softness) * scale.to_f64()) as f32;
                }
            }
        }
        Some(NodeKind::Sequence(scaled))
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.canvas.contains(&0) {
            return Err(PixlError::invalid("canvas", "must be at least 1x1"));
        }
        for (i, c) in self.clips.iter().enumerate() {
            let f = format!("clips[{i}]");
            c.start.validate(&format!("{f}.start"))?;
            c.duration.validate(&format!("{f}.duration"))?;
            if c.duration.to_rational().num <= 0 {
                return Err(PixlError::invalid(
                    &format!("{f}.duration"),
                    "must be above 0",
                ));
            }
            if !(0.0..=1.0).contains(&c.opacity) {
                return Err(PixlError::invalid(
                    &format!("{f}.opacity"),
                    "must be in 0..=1",
                ));
            }
            if let (
                EdgeTransition::Zoom { duration: head, .. },
                EdgeTransition::Zoom { duration: tail, .. },
            ) = (&c.transition_in, &c.transition_out)
                && *head + *tail > c.duration
            {
                return Err(PixlError::invalid(
                    &format!("{f}.transition_out.duration"),
                    "two zooms on one clip may not run at the same time",
                ));
            }
            for (name, t) in [
                ("transition_in", &c.transition_in),
                ("transition_out", &c.transition_out),
            ] {
                let field = format!("{f}.{name}");
                if let Some(d) = t.duration() {
                    d.validate(&format!("{field}.duration"))?;
                    if d.to_rational().num <= 0 || d > c.duration {
                        return Err(PixlError::invalid(
                            &format!("{field}.duration"),
                            "must be above 0 and at most the clip's duration",
                        ));
                    }
                }
                match t {
                    EdgeTransition::Wipe {
                        degrees, softness, ..
                    } if !degrees.is_finite() || !(0.0..=1e6).contains(softness) => {
                        return Err(PixlError::invalid(
                            &format!("{field}.softness"),
                            "a wipe needs finite degrees and a softness in 0..=1000000",
                        ));
                    }
                    EdgeTransition::Zoom {
                        scale, resampler, ..
                    } if !(1e-3..=1e3).contains(scale) || *resampler == Resampler::Ai => {
                        return Err(PixlError::invalid(
                            &format!("{field}.scale"),
                            "a zoom needs a scale in 0.001..=1000 and a kernel, not a model",
                        ));
                    }
                    EdgeTransition::Cut
                    | EdgeTransition::Crossfade { .. }
                    | EdgeTransition::DipToColour { .. }
                    | EdgeTransition::Wipe { .. }
                    | EdgeTransition::Slide { .. }
                    | EdgeTransition::Zoom { .. } => {}
                }
                if t.dip().is_some_and(|d| d.iter().any(|v| !v.is_finite())) {
                    return Err(PixlError::invalid(
                        &format!("{field}.colour"),
                        "must be finite",
                    ));
                }
            }
        }
        Ok(())
    }

    fn times(&self, at: Time, port: usize, _span: crate::graph::RenderSpan) -> Option<Vec<Time>> {
        match self.clips.get(port) {
            Some(c) if c.covers(at) => None,
            _ => Some(Vec::new()),
        }
    }

    fn time_varying(&self) -> bool {
        true
    }

    /// The canvas, grown to the clips' pictures where they leave it.
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let canvas = Rect::new(0, 0, self.canvas[0], self.canvas[1]);
        Ok(Some(cx.inputs_union().map_or(canvas, |u| u.union(canvas))))
    }

    fn reach(&self, out: Rect, port: usize, cx: &PlanCx) -> Reach {
        let mut from = out;
        let moves = self.clips.get(port).map(|c| c.moves(cx.at, self.canvas));
        for motion in moves.into_iter().flatten() {
            match motion {
                Motion::Zoom { .. } => return Reach::Whole,
                Motion::Shift([dx, dy]) => {
                    from = Rect::new(from.x - dx, from.y - dy, from.width, from.height);
                }
                Motion::Wipe { .. } => {}
            }
        }
        Reach::Rect(from)
    }

    /// With every playing clip at full strength, unmoved and with no dip, and
    /// alpha 0 or 1: alpha 0 or 1 too, and opaque where the largest clip is.
    fn states(&self, cx: &PlanCx, inputs: &[Option<Stated>]) -> Option<Stated> {
        let mut colour = self.colour;
        let mut opaque = Rect::new(0, 0, 0, 0);
        for (input, of) in cx.inputs.iter().zip(inputs) {
            let (c, of) = (self.clips.get(input.port)?, (*of)?);
            let (fade, dip) = c.at(cx.at);
            if dip.is_some() || c.opacity * fade != 1.0 || !c.moves(cx.at, self.canvas).is_empty() {
                return None;
            }
            colour = joined_colour(Some(colour), of.colour).ok()?;
            opaque = [opaque, of.opaque].into_iter().max_by_key(|r| r.pixels())?;
        }
        Some(Stated {
            channels: 3,
            colour,
            opaque,
        })
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(rect) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to make"));
        };
        let n = rect.pixels();
        let layer = |rgb: Vec<f32>, alpha: Vec<f32>| {
            Arc::new(ImageValue::new(
                rect,
                3,
                Pixels::Cpu(rgb),
                Some(Pixels::Cpu(alpha)),
                self.colour,
            ))
        };
        let mut acc: Option<Value> = None;
        let mut active: Vec<(usize, &Value)> = inputs.items.clone();
        active.sort_by_key(|(p, _)| *p);
        for (port, value) in active {
            let (Some(c), Value::Image(img)) = (self.clips.get(port), value) else {
                return Err(PixlError::invariant(
                    &cx.field,
                    "a clip port holds no image",
                ));
            };
            let (fade, dip) = c.at(cx.plan.at);
            if let Some((colour, weight)) = dip {
                let solid = layer(colour.repeat(n), vec![1.0; n]);
                acc = Some(over(cx, acc.as_ref(), self.colour, solid, weight)?);
            }
            let mut img = rgb3(img)?;
            for motion in c.moves(cx.plan.at, self.canvas) {
                img = motion.moved(img, rect, &cx.threads)?;
            }
            let opacity = c.opacity * fade;
            acc = Some(over(cx, acc.as_ref(), self.colour, img, opacity)?);
        }
        // With no clip playing, the clear canvas itself.
        Ok(acc.unwrap_or_else(|| Value::Image(layer(vec![0.0; n * 3], vec![0.0; n]))))
    }
}
