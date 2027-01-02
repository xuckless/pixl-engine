//! `RampFill`: a colour ramp in a space of its own, with alpha.

use serde::{Deserialize, Serialize};

use super::{Proxy, check_canvas, colour_image};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The colour ramp a vector file states: straight or between two circles, in
/// a space any affine map takes the canvas to (so a radial ramp may be an
/// ellipse), with an alpha per stop, hard stops, and a stated rule past its
/// ends. Colours are linear PixlRGB and are mixed there, straight alpha beside
/// them. The `transform` input, where there is one, moves the ramp on the
/// canvas, as it moves the shape painted with it; one that collapses to
/// nothing leaves one colour.
///
/// Refused by `inputs` (a transform with a perspective), `to_ramp` (not a number), `shape` (a radius that is not
/// positive, a focus circle not inside the outer one) and `stops[i]` (none,
/// one out of `0.0..=1.0`, one before the stop ahead of it, an alpha out of
/// `0.0..=1.0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RampFill {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// The rows of the map from canvas pixels to the ramp's own space:
    /// `x' = r[0][0]·x + r[0][1]·y + r[0][2]`, and `y'` by `r[1]`.
    pub to_ramp: [[f32; 3]; 2],
    /// What the ramp runs along.
    pub shape: RampShape,
    /// What is painted past the ends.
    pub spread: RampSpread,
    /// In order; two at one position are a hard edge, the later one's colour
    /// from there on.
    pub stops: Vec<RampStop>,
}

/// What a [`RampFill`] runs along, in the ramp's own space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum RampShape {
    /// From `from` to `to`, the same across it. Two equal points paint the
    /// last stop.
    Linear {
        /// Where position 0 is, in ramp space.
        from: [f32; 2],
        /// Where position 1 is, in ramp space.
        to: [f32; 2],
    },
    /// From the circle `focus_radius` round `focus` out to the circle
    /// `radius` round `centre`. The first lies inside the second; a plain
    /// radial ramp has its focus at the centre and a `focus_radius` of 0.
    Radial {
        /// The outer circle's centre, in ramp space.
        centre: [f32; 2],
        /// Above 0.
        radius: f32,
        /// The inner circle's centre, in ramp space.
        focus: [f32; 2],
        /// 0 or more.
        focus_radius: f32,
    },
}

/// What a [`RampFill`] paints past its ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RampSpread {
    /// The end stops' colours.
    Pad,
    /// The ramp again, back and forth.
    Reflect,
    /// The ramp again from its start.
    Repeat,
}

/// One stop of a [`RampFill`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RampStop {
    /// `0.0..=1.0` along the ramp.
    pub position: f32,
    /// Linear PixlRGB, finite.
    pub colour: [f32; 3],
    /// `0.0..=1.0`.
    pub alpha: f32,
}

/// The numbers [`RampFill::along`] solves a radial ramp with.
pub(crate) struct Cone {
    pub(crate) focus: [f64; 2],
    /// From the focus to the centre.
    pub(crate) axis: [f64; 2],
    pub(crate) focus_radius: f64,
    /// How much wider the outer circle is.
    pub(crate) growth: f64,
    /// `growth² − |axis|²`, above 0 where one circle lies in the other.
    pub(crate) lead: f64,
}

impl Cone {
    pub(crate) fn of(centre: [f32; 2], radius: f32, focus: [f32; 2], focus_radius: f32) -> Cone {
        let focus = focus.map(f64::from);
        let axis = [0, 1].map(|i| f64::from(centre[i]) - focus[i]);
        let growth = f64::from(radius) - f64::from(focus_radius);
        Cone {
            focus,
            axis,
            focus_radius: f64::from(focus_radius),
            growth,
            lead: growth * growth - axis[0] * axis[0] - axis[1] * axis[1],
        }
    }
}

impl RampFill {
    /// The rows of the map from canvas pixels to the ramp's space, `to_ramp`
    /// after the `transform` input undone.
    pub(crate) fn rows(&self, cx: &PlanCx) -> Result<[[f64; 3]; 2], PixlError> {
        let own = self.to_ramp.map(|r| r.map(f64::from));
        let Some(m) = cx.transform(0) else {
            return Ok(own);
        };
        if [m[3], m[7], m[15]] != [0.0, 0.0, 1.0] {
            return Err(PixlError::invalid(
                "inputs",
                "a ramp is moved by an affine transform: this one has a perspective",
            ));
        }
        let placed = [m[0], m[1], m[4], m[5], m[12], m[13]];
        let Some([a, b, c, d, e, f]) = crate::text::colour::inverse(placed) else {
            return Ok([[0.0; 3]; 2]);
        };
        Ok(own.map(|[x, y, k]| [x * a + y * b, x * c + y * d, x * e + y * f + k]))
    }

    /// How far along the ramp the point `p` of its own space lies: 0 at its
    /// start and 1 at its end. What the tests hold [`Painter`] to.
    #[cfg(test)]
    fn along(&self, p: [f64; 2]) -> f64 {
        Course::of(self.shape).along(p)
    }

    /// Whether every sample of it is a finite colour and an alpha in `0..=1`:
    /// no difference of two stops overflows.
    pub(crate) fn sound(&self) -> bool {
        let held = |v: &f32| v.abs() <= f32::MAX / 4.0;
        self.stops.iter().all(|s| s.colour.iter().all(held))
    }

    /// `t` brought within the ramp by its `spread`.
    fn spread_of(&self, t: f64) -> f64 {
        match self.spread {
            RampSpread::Pad => t.clamp(0.0, 1.0),
            RampSpread::Repeat => t - t.floor(),
            RampSpread::Reflect => 1.0 - (t - 2.0 * (t / 2.0).floor() - 1.0).abs(),
        }
    }

    /// The straight colour and alpha at `t`, which `next` stops lie at or
    /// before.
    fn between(&self, next: usize, t: f64) -> [f32; 4] {
        let of = |s: &RampStop| [s.colour[0], s.colour[1], s.colour[2], s.alpha];
        match (
            next.checked_sub(1).map(|i| &self.stops[i]),
            self.stops.get(next),
        ) {
            (Some(a), Some(b)) => {
                let from = f64::from(a.position);
                let u = ((t - from) / (f64::from(b.position) - from)) as f32;
                let (a, b) = (of(a), of(b));
                [0, 1, 2, 3].map(|c| a[c] + u * (b[c] - a[c]))
            }
            (Some(end), None) | (None, Some(end)) => of(end),
            (None, None) => [0.0; 4],
        }
    }

    /// The straight colour and alpha `t` along, likewise.
    #[cfg(test)]
    fn at(&self, t: f64) -> [f32; 4] {
        let t = self.spread_of(t);
        let next = self.stops.partition_point(|s| f64::from(s.position) <= t);
        self.between(next, t)
    }

    /// The ramp painted point after point through `rows` ([`RampFill::rows`]).
    pub(crate) fn painter(&self, rows: [[f64; 3]; 2]) -> Painter<'_> {
        Painter {
            ramp: self,
            course: Course::of(self.shape),
            rows,
            next: 0,
            held: None,
        }
    }
}

/// A [`RampShape`] with what [`RampFill::along`] takes from it once.
enum Course {
    Line {
        from: [f64; 2],
        run: [f64; 2],
        /// `|run|²`.
        whole: f64,
    },
    Cone(Cone),
}

impl Course {
    fn of(shape: RampShape) -> Course {
        match shape {
            RampShape::Linear { from, to } => {
                let from = from.map(f64::from);
                let run = [0, 1].map(|i| f64::from(to[i]) - from[i]);
                let whole = run[0] * run[0] + run[1] * run[1];
                Course::Line { from, run, whole }
            }
            RampShape::Radial {
                centre,
                radius,
                focus,
                focus_radius,
            } => Course::Cone(Cone::of(centre, radius, focus, focus_radius)),
        }
    }

    /// On a radial ramp `t` names the circle of radius `r0 + t·k` round
    /// `focus + t·axis` that `p` is on: with `d = p − focus`,
    /// `lead·t² + 2(d·axis + r0·k)·t − (d² − r0²) = 0`, and the greater root is
    /// the circle drawn last.
    #[inline]
    fn along(&self, p: [f64; 2]) -> f64 {
        match self {
            Course::Line { from, run, whole } => {
                if *whole > 0.0 {
                    ((p[0] - from[0]) * run[0] + (p[1] - from[1]) * run[1]) / whole
                } else {
                    1.0
                }
            }
            Course::Cone(c) => {
                let d = [0, 1].map(|i| p[i] - c.focus[i]);
                let half = d[0] * c.axis[0] + d[1] * c.axis[1] + c.focus_radius * c.growth;
                let out = d[0] * d[0] + d[1] * d[1] - c.focus_radius * c.focus_radius;
                ((half * half + c.lead * out).max(0.0).sqrt() - half) / c.lead
            }
        }
    }
}

/// A [`RampFill`] painted point after point: each answer is what
/// [`RampFill::at`] of [`RampFill::along`] gives there. Neighbours lie close
/// along the ramp, so the stop is walked to from the last one, and a point as
/// far along as the last (a row across the ramp, a padded end) takes its
/// colour.
pub(crate) struct Painter<'a> {
    ramp: &'a RampFill,
    course: Course,
    rows: [[f64; 3]; 2],
    /// The stops at or before the last point.
    next: usize,
    /// The last point's place along the ramp, by its bits, and its colour.
    held: Option<(u64, [f32; 4])>,
}

impl Painter<'_> {
    /// The straight colour and alpha at the canvas point `p`.
    #[inline]
    pub(crate) fn at(&mut self, p: [f64; 2]) -> [f32; 4] {
        let q = self.rows.map(|r| r[0] * p[0] + r[1] * p[1] + r[2]);
        let t = self.ramp.spread_of(self.course.along(q));
        if let Some((bits, colour)) = self.held
            && bits == t.to_bits()
        {
            return colour;
        }
        let stops = &self.ramp.stops;
        while stops
            .get(self.next)
            .is_some_and(|s| f64::from(s.position) <= t)
        {
            self.next += 1;
        }
        // Back past every stop that lies after `t`; all of them for a `t` that
        // is not a number, as the search has it.
        while self.next > 0 && (t.is_nan() || f64::from(stops[self.next - 1].position) > t) {
            self.next -= 1;
        }
        let colour = self.ramp.between(self.next, t);
        self.held = Some((t.to_bits(), colour));
        colour
    }
}

impl Op for RampFill {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "transform",
            ValueType::Transform,
            Arity::Optional,
        )]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if !self.to_ramp.iter().flatten().all(|v| v.is_finite()) {
            return Err(PixlError::invalid("to_ramp", "must be finite numbers"));
        }
        match self.shape {
            RampShape::Linear { from, to } => {
                if ![from, to].iter().flatten().all(|v| v.is_finite()) {
                    return Err(PixlError::invalid("shape", "must be finite numbers"));
                }
            }
            RampShape::Radial {
                centre,
                radius,
                focus,
                focus_radius,
            } => {
                let numbers = [
                    centre[0],
                    centre[1],
                    radius,
                    focus[0],
                    focus[1],
                    focus_radius,
                ];
                if !numbers.iter().all(|v| v.is_finite()) || radius <= 0.0 || focus_radius < 0.0 {
                    return Err(PixlError::invalid(
                        "shape",
                        "must be finite numbers, radius above 0 and focus_radius not negative",
                    ));
                }
                let c = Cone::of(centre, radius, focus, focus_radius);
                if c.growth <= 0.0 || c.lead <= 0.0 {
                    return Err(PixlError::invalid(
                        "shape",
                        "the focus circle must lie inside the outer one, not touching it",
                    ));
                }
            }
        }
        if self.stops.is_empty() {
            return Err(PixlError::invalid("stops", "state at least one stop"));
        }
        let mut before = 0.0;
        for (i, s) in self.stops.iter().enumerate() {
            let in_order = s.position >= before && s.position <= 1.0;
            if !in_order
                || !(0.0..=1.0).contains(&s.alpha)
                || !s.colour.iter().all(|c| c.is_finite())
            {
                return Err(PixlError::invalid(
                    &format!("stops[{i}]"),
                    format!(
                        "position must be within {before}..=1, alpha within 0..=1 and the colour finite, got {s:?}"
                    ),
                ));
            }
            before = s.position;
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Proxy::of(self.canvas, cx.scale).rect()))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let rect = cx
            .rect
            .ok_or_else(|| PixlError::invariant(&cx.field, "no rectangle"))?;
        let rows = self.rows(&cx.plan)?;
        Ok(colour_image(
            None,
            rect,
            &Proxy::of(self.canvas, cx.plan.scale),
            &cx.threads,
            || {
                let mut painter = self.painter(rows);
                move |p| painter.at(p)
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(shape: RampShape, spread: RampSpread) -> RampFill {
        let stop = |position, red, alpha| RampStop {
            position,
            colour: [red, 0.0, 0.0],
            alpha,
        };
        RampFill {
            canvas: [8, 8],
            to_ramp: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            shape,
            spread,
            stops: vec![
                stop(0.0, 0.0, 0.0),
                stop(0.5, 1.0, 1.0),
                stop(0.5, 0.0, 1.0),
                stop(1.0, 1.0, 1.0),
            ],
        }
    }

    /// Along a unit ramp: the middle of the first half, the hard edge (the
    /// later stop's), and what lies past the end under each rule.
    #[test]
    fn a_ramp_mixes_breaks_and_spreads() {
        let line = RampShape::Linear {
            from: [0.0, 0.0],
            to: [4.0, 0.0],
        };
        for (spread, x, want) in [
            (RampSpread::Pad, 1.0, [0.5, 0.5]),
            (RampSpread::Pad, 2.0, [0.0, 1.0]),
            (RampSpread::Pad, 9.0, [1.0, 1.0]),
            (RampSpread::Repeat, 5.0, [0.5, 0.5]),
            (RampSpread::Reflect, 5.0, [0.5, 1.0]),
        ] {
            let r = ramp(line, spread);
            let got = r.at(r.along([x, 3.0]));
            assert_eq!([got[0], got[3]], want, "{spread:?} {x}");
        }
    }

    /// Walked from point to point, the painter gives what each point gives by
    /// itself: runs of one place, jumps both ways over hard stops, every shape
    /// and spread.
    #[test]
    fn a_painter_is_every_points_own() {
        let shapes = [
            RampShape::Linear {
                from: [1.0, 2.0],
                to: [9.0, 2.0],
            },
            RampShape::Linear {
                from: [2.0, 1.0],
                to: [2.0, 7.0],
            },
            RampShape::Linear {
                from: [3.0, 3.0],
                to: [3.0, 3.0],
            },
            RampShape::Radial {
                centre: [20.0, 12.0],
                radius: 14.0,
                focus: [24.0, 10.0],
                focus_radius: 1.5,
            },
        ];
        let rows = [[0.7, 0.2, -3.0], [-0.1, 1.3, 0.5]];
        let level = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for shape in shapes {
            for spread in [RampSpread::Pad, RampSpread::Repeat, RampSpread::Reflect] {
                for rows in [rows, level] {
                    let r = ramp(shape, spread);
                    let mut painter = r.painter(rows);
                    for y in 0..40 {
                        for x in 0..64 {
                            // Every third row from the right.
                            let x = if y % 3 == 0 { 63 - x } else { x };
                            let p = [f64::from(x) - 7.5, f64::from(y) - 5.5];
                            let q = rows.map(|m| m[0] * p[0] + m[1] * p[1] + m[2]);
                            let want = r.at(r.along(q)).map(f32::to_bits);
                            let got = painter.at(p).map(f32::to_bits);
                            assert_eq!(got, want, "{shape:?} {spread:?} {p:?}");
                        }
                    }
                }
            }
        }
    }

    /// Every ray from an off-centre focus reaches 1 on the outer circle.
    #[test]
    fn a_focus_reaches_the_circle() {
        let r = ramp(
            RampShape::Radial {
                centre: [0.0, 0.0],
                radius: 2.0,
                focus: [1.0, 0.0],
                focus_radius: 0.0,
            },
            RampSpread::Pad,
        );
        r.validate().unwrap();
        for p in [[2.0, 0.0], [-2.0, 0.0], [0.0, 2.0]] {
            assert!((r.along(p) - 1.0).abs() < 1e-12, "{p:?}");
        }
        assert_eq!(r.along([1.0, 0.0]), 0.0);
        assert!((r.along([-0.5, 0.0]) - 0.5).abs() < 1e-12);
    }
}
