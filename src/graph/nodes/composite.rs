//! `Composite`: `over` source-over `under`, through a blend mode (the 27
//! formulas of `crate::color::grade`, evaluated in the blend's space by
//! `grade_run::blended`), weighted by `opacity × over's alpha × mask`.
//! Straight alpha, alpha in its own plane:
//!
//! ```text
//! s     = opacity · αover · mask          ab = αunder (0 where there is none)
//! αout  = s + ab · (1 − s)
//! C     = (s(1 − ab)·Cover + s·ab·B(Cunder, Cover) + (1 − s)·ab·Cunder) / αout
//! ```
//!
//! `Dissolve` makes `s` 0 or 1, by `dissolve_fraction` of the pixel's place
//! in the node's extent.
//!
//! `LayerMix` is the other form: a layer's or a masked group's result over the
//! picture it was given (`grade_run::composite`), colour only, the alpha the
//! under's.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::grade_ops::hdr_scale;
use crate::color::grade::{Blend, BlendMode, dissolve_fraction};
use crate::color::grade_run;
use crate::error::PixlError;
use crate::graph::value::{copy_on, copy_overlap_on};
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PlaneRole, PlaneValue,
    PortSpec, Reach, Rect, Stated, Value, ValueType,
};
use crate::par;

/// One picture laid over another: a blend mode, an opacity and an optional mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Composite {
    /// How the colour laid over meets the colour under it.
    pub blend: Blend,
    /// `0..=1`; 0 is a wire from `under`.
    pub opacity: f32,
}

pub(crate) const UNDER: usize = 0;
pub(crate) const OVER: usize = 1;
pub(crate) const MASK: usize = 2;

fn check_opacity(opacity: f32) -> Result<(), PixlError> {
    if !(0.0..=1.0).contains(&opacity) {
        return Err(PixlError::invalid("opacity", "must be in 0..=1"));
    }
    Ok(())
}

/// `Dissolve`'s `s` at canvas pixel `(x, y)` of `frame`, from `w`: 0 or 1, by
/// the pixel's place in the frame. A fraction only where `over` is, inside the
/// frame: a step of a stack is made past it, where `w` is 0.
pub(crate) fn dissolved(w: f32, frame: Rect, x: i64, y: i64) -> f32 {
    if !(w > 0.0 && w < 1.0) {
        return w;
    }
    let at = (y - frame.y) as u64 * u64::from(frame.width) + (x - frame.x) as u64;
    if dissolve_fraction(at) < w { 1.0 } else { 0.0 }
}

/// Refused unless the mask is coverage.
pub(crate) fn check_coverage(m: &PlaneValue) -> Result<(), PixlError> {
    if m.role != PlaneRole::Coverage {
        return Err(PixlError::invalid(
            "inputs",
            format!(
                "the mask is a {:?} plane; a composite takes Coverage",
                m.role
            ),
        ));
    }
    Ok(())
}

/// The mask on port [`MASK`] over `out`, refused unless it is coverage.
fn coverage(inputs: &Inputs, out: Rect) -> Result<Option<Arc<PlaneValue>>, PixlError> {
    let mask = inputs.plane(MASK);
    mask.map(|m| check_coverage(m).map(|()| PlaneValue::cut(m, out)))
        .transpose()
}

/// One pixel of source-over (the module's formula) of `cs`, blended `bl`, by
/// `s`, on `px` under it of alpha `ab`: the colour into `px`, the alpha
/// returned. At `s` 0 both are the under's.
#[inline]
pub(crate) fn lay_over(px: &mut [f32], cs: &[f32], bl: &[f32], s: f32, ab: f32) -> f32 {
    if s <= 0.0 {
        return ab;
    }
    let a_out = s + ab * (1.0 - s);
    if a_out > 0.0 {
        for ((v, &cs), &bl) in px.iter_mut().zip(cs).zip(bl) {
            *v = (s * (1.0 - ab) * cs + s * ab * bl + (1.0 - s) * ab * *v) / a_out;
        }
    }
    a_out
}

/// [`lay_over`] of `cs`, unblended (`bl` is `cs`), by `s` on a run of pixels of
/// alpha `alpha`, every slice as long: eight lanes at a time, each the same
/// operations in the same order, and eight laid whole on alphas of 0 or 1 are
/// `cs` copied. Gives how many were laid (`s` not at or under 0) and whether
/// each of those holds a finite colour and an alpha in `0..=1`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn lay_over_run(
    px: &mut [[f32; 3]],
    alpha: &mut [f32],
    cs: &[[f32; 3]],
    s: &[f32],
) -> (usize, bool) {
    const LANES: usize = 8;
    // Over an alpha of 0 or 1, opaque, the source-over is the colour to the
    // bit, but for a -0.0.
    let minus_zero = (-0.0f32).to_bits();
    let sound_px = |px: &[f32; 3], a: f32| {
        px.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&a)
    };
    let (mut laid, mut sound) = (0, true);
    let (px, px_rest) = px.as_chunks_mut::<LANES>();
    let (alpha, alpha_rest) = alpha.as_chunks_mut::<LANES>();
    let (cs, cs_rest) = cs.as_chunks::<LANES>();
    let (s, s_rest) = s.as_chunks::<LANES>();
    for (((px, ab), cs), s) in px.iter_mut().zip(alpha).zip(cs).zip(s) {
        if s.iter().all(|&s| s == 1.0)
            && ab.iter().all(|&a| a == 0.0 || a == 1.0)
            && cs
                .as_flattened()
                .iter()
                .all(|v| v.is_finite() && v.to_bits() != minus_zero)
        {
            *px = *cs;
            *ab = [1.0; LANES];
            laid += LANES;
            continue;
        }
        let skip: [bool; LANES] = std::array::from_fn(|i| s[i] <= 0.0);
        let a_out: [f32; LANES] = std::array::from_fn(|i| s[i] + ab[i] * (1.0 - s[i]));
        for c in 0..3 {
            for i in 0..LANES {
                let (s, ab, v) = (s[i], ab[i], px[i][c]);
                let made =
                    (s * (1.0 - ab) * cs[i][c] + s * ab * cs[i][c] + (1.0 - s) * ab * v) / a_out[i];
                px[i][c] = if !skip[i] && a_out[i] > 0.0 { made } else { v };
            }
        }
        for i in 0..LANES {
            ab[i] = if skip[i] { ab[i] } else { a_out[i] };
            laid += usize::from(!skip[i]);
            sound &= skip[i] || sound_px(&px[i], ab[i]);
        }
    }
    for (((px, ab), cs), &s) in px_rest.iter_mut().zip(alpha_rest).zip(cs_rest).zip(s_rest) {
        if s <= 0.0 {
            continue;
        }
        *ab = lay_over(px, cs, cs, s, *ab);
        laid += 1;
        sound &= sound_px(px, *ab);
    }
    (laid, sound)
}

/// The refusal of `under` and `over` whose channels do not go together.
pub(crate) fn unlike_channels() -> PixlError {
    PixlError::invalid(
        "inputs",
        "under and over have different channel counts; make both grey or both RGB",
    )
}

/// The colour state of `over` laid on or mixed into `under` (`over`'s with no
/// `under`): the larger headroom, unbounded if either is; scene and display
/// are refused by `inputs`.
pub(crate) fn joined_colour(
    under: Option<ColourState>,
    over: ColourState,
) -> Result<ColourState, PixlError> {
    Ok(match under {
        Some(u) if u.referred != over.referred => {
            return Err(PixlError::invalid(
                "inputs",
                "a scene-referred and a display-referred image do not composite; tone map one first",
            ));
        }
        Some(u) => ColourState {
            headroom_nits: match (u.headroom_nits, over.headroom_nits) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (a, b) => a.or(b),
            },
            referred: u.referred,
            unbounded: u.unbounded || over.unbounded,
        },
        None => over,
    })
}

impl Composite {
    /// Laid plainly: Normal at opacity 1. Only such a one states anything, or
    /// hides its `under`; neither with a mask.
    pub(crate) fn plain(&self) -> bool {
        self.blend.mode == BlendMode::Normal && self.opacity == 1.0
    }

    /// Of one laid plainly with no mask: what its `under`, if it has one, and
    /// its `over` state, and the colour state they join in. `None` unless both
    /// are stated, with one channel count and colours that join.
    fn joined(
        &self,
        cx: &PlanCx,
        inputs: &[Option<Stated>],
    ) -> Option<(Option<Stated>, Stated, ColourState)> {
        if !self.plain() {
            return None;
        }
        let (mut under, mut over) = (None, None);
        for (input, stated) in cx.inputs.iter().zip(inputs) {
            match input.port {
                UNDER => under = Some((*stated)?),
                OVER => over = *stated,
                _ => return None,
            }
        }
        let over = over?;
        if under.is_some_and(|u| u.channels != over.channels) {
            return None;
        }
        let colour = joined_colour(under.map(|u| u.colour), over.colour).ok()?;
        Some((under, over, colour))
    }

    /// Whether `over` hides all of `under` on `asked`, so that the composite
    /// makes the same picture without reading `under`: laid plainly, `over`
    /// opaque over all of it, `under`'s alpha 0 or 1 and its colour state
    /// adding nothing to `over`'s. Then `s = 1` and `ab` is 0 or 1, so
    /// `(1 − ab)·Cover + ab·Cover` is `Cover` and `αout` is 1, as with no
    /// `under` (equal as numbers; a `-0.0` of `over` on a negative sample may
    /// keep its sign only without it). At an `ab` between, the sum may round
    /// away from `Cover`.
    pub(crate) fn covers(&self, cx: &PlanCx, inputs: &[Option<Stated>], asked: Rect) -> bool {
        matches!(
            self.joined(cx, inputs),
            Some((Some(_), over, colour))
                if colour == over.colour && over.opaque.intersect(asked) == asked
        )
    }
}

impl Op for Composite {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("under", ValueType::Image, Arity::Optional),
            PortSpec::new("over", ValueType::Image, Arity::Required),
            PortSpec::new("mask", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        check_opacity(self.opacity)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok([cx.input_extent(UNDER), cx.input_extent(OVER)]
            .into_iter()
            .flatten()
            .reduce(Rect::union))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.opacity == 0.0).then_some(UNDER)
    }

    // `s` and `ab` are each 0 or 1, and so is `αout`; it is 1 where either
    // picture is opaque.
    fn states(&self, cx: &PlanCx, inputs: &[Option<Stated>]) -> Option<Stated> {
        let (under, over, colour) = self.joined(cx, inputs)?;
        let opaque = [under.map(|u| u.opaque), Some(over.opaque)]
            .into_iter()
            .flatten()
            .max_by_key(|r| r.pixels())?;
        Some(Stated {
            channels: over.channels,
            colour,
            opaque,
        })
    }

    // Where neither picture lies, `s` is 0 and `under` is the zeros a cut
    // pads with.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::Laid)
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(over), Some(whole)) = (inputs.image(OVER), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image over"));
        };
        let under = inputs.image(UNDER);
        // Past the picture laid on it, `under` is kept as it is.
        let out = match under {
            Some(_) => whole.intersect(over.rect),
            None => whole,
        };
        // A grey `over` on a colour `under` is three equal channels; a
        // colour `over` on a grey `under` is refused. The output takes the
        // under's channels (the over's, with no under).
        let out_ch = under.map_or_else(|| over.channels, |u| u.channels);
        if over.channels != out_ch && !(over.channels == 1 && out_ch == 3) {
            return Err(unlike_channels());
        }
        let ch = out_ch;
        let colour = joined_colour(under.map(|u| u.colour), over.colour)?;
        let mask = coverage(inputs, out)?;
        let n = out.pixels();
        let ch_n = ch as usize;
        let over = ImageValue::cut_on(over, out, &cx.threads)?;
        // A grey over, expanded to the colour output's three channels.
        let expanded: Vec<f32>;
        let src: &[f32] = if over.channels == 1 && ch == 3 {
            expanded = over.rgb.cpu()?.iter().flat_map(|&v| [v, v, v]).collect();
            &expanded
        } else {
            over.rgb.cpu()?
        };
        let over_alpha = over.alpha.as_ref().map(Pixels::cpu).transpose()?;
        let mask = mask.as_ref().map(|m| m.data.as_slice());
        let dissolve = match self.blend.mode == BlendMode::Dissolve {
            true => Some(
                cx.plan
                    .extent
                    .ok_or_else(|| PixlError::invariant(&cx.field, "no frame to dissolve in"))?,
            ),
            false => None,
        };
        // Pixel `k`'s `s`.
        let weight = |k: usize| {
            let mut w = self.opacity;
            if let Some(a) = over_alpha {
                w *= a[k];
            }
            if let Some(m) = mask {
                w *= m[k];
            }
            match dissolve {
                Some(frame) => {
                    let x = (k as u64 % u64::from(out.width)) as i64;
                    let y = (k as u64 / u64::from(out.width)) as i64;
                    dissolved(w, frame, out.x + x, out.y + y)
                }
                None => w,
            }
        };
        let below = under
            .map(|u| ImageValue::cut_on(u, out, &cx.threads))
            .transpose()?;
        // `ab` is the under's alpha, or `bare` where it has no plane.
        let (mut rgb, ab, bare) = match &below {
            Some(u) => (
                copy_on(u.rgb.cpu()?, &cx.threads),
                u.alpha.as_ref().map(Pixels::cpu).transpose()?,
                1.0,
            ),
            None => (vec![0.0; n * ch_n], None, 0.0),
        };
        let plan = grade_run::plan_blend(&self.blend, "blend", ch == 1, hdr_scale(&colour))?;
        let blended = grade_run::blended(&plan, &rgb, src, ch, cx.threads.workers())?;
        let b: &[f32] = &blended;
        let alpha: Vec<f32> = par::map_runs_min(
            &mut rgb,
            ch_n,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                let mut a_run = Vec::with_capacity(run.len() / ch_n);
                for (i, px) in run.chunks_exact_mut(ch_n).enumerate() {
                    let k = first + i;
                    let (s, ab) = (weight(k), ab.map_or(bare, |a| a[k]));
                    let at = k * ch_n..(k + 1) * ch_n;
                    a_run.push(lay_over(px, &src[at.clone()], &b[at], s, ab));
                }
                a_run
            },
        )
        .concat();
        let (rgb, alpha) = match under {
            Some(u) if out != whole => {
                let u = ImageValue::cut_on(u, whole, &cx.threads)?;
                let mut all = copy_on(u.rgb.cpu()?, &cx.threads);
                copy_overlap_on(&rgb, out, &mut all, whole, ch_n, &cx.threads);
                let mut all_alpha = match &u.alpha {
                    Some(a) => copy_on(a.cpu()?, &cx.threads),
                    None => vec![1.0; whole.pixels()],
                };
                copy_overlap_on(&alpha, out, &mut all_alpha, whole, 1, &cx.threads);
                (all, all_alpha)
            }
            _ => (rgb, alpha),
        };
        Ok(Value::Image(Arc::new(ImageValue::new(
            whole,
            ch,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            colour,
        ))))
    }
}

/// A layer's or a masked group's result mixed over the picture it was given:
/// `under + opacity · mask · (blend(under, over) − under)`, the under's alpha
/// kept. The over's alpha is not read: alpha never enters the colour mix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LayerMix {
    /// How the result meets the picture it was given.
    pub blend: Blend,
    /// `0..=1`; 0 is a wire from `under`.
    pub opacity: f32,
}

impl Op for LayerMix {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("under", ValueType::Image, Arity::Required),
            PortSpec::new("over", ValueType::Image, Arity::Required),
            PortSpec::new("mask", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        check_opacity(self.opacity)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(UNDER))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.opacity == 0.0).then_some(UNDER)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(under), Some(over), Some(out), Some(frame)) = (
            inputs.image(UNDER),
            inputs.image(OVER),
            cx.rect,
            cx.plan.extent,
        ) else {
            return Err(PixlError::invariant(&cx.field, "no layer to mix"));
        };
        if under.channels != over.channels {
            return Err(PixlError::invalid(
                "inputs",
                "under and over have different channel counts; make both grey or both RGB",
            ));
        }
        let under = ImageValue::cut_on(under, out, &cx.threads)?;
        let over = ImageValue::cut_on(over, out, &cx.threads)?;
        let mask = coverage(inputs, out)?;
        let plan = grade_run::plan_blend(
            &self.blend,
            "blend",
            under.channels == 1,
            hdr_scale(&under.colour),
        )?;
        let mut rgb = copy_on(over.rgb.cpu()?, &cx.threads);
        grade_run::composite(
            &mut rgb,
            under.rgb.cpu()?,
            under.channels,
            &plan,
            self.opacity,
            mask.as_ref().map(|m| m.data.as_slice()),
            cx.threads.workers(),
            (
                frame.width,
                out.width,
                (out.x - frame.x) as u32,
                (out.y - frame.y) as u32,
            ),
        )?;
        Ok(Value::Image(Arc::new(ImageValue::new(
            out,
            under.channels,
            Pixels::Cpu(rgb),
            under.alpha.as_ref().map(|a| a.copied(&cx.threads)),
            under.colour,
        ))))
    }
}
