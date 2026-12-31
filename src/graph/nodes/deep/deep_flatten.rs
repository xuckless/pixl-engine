//! `DeepFlatten`: a deep picture composited → an Image.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::super::grade_ops::hdr_scale;
use super::super::scene::scene_render::{hold_headroom, straight};
use super::{DeepFragment, DeepValue, deeps};
use crate::color::grade_run::{self, BlendPlan};
use crate::error::PixlError;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::par;

/// Ports `deep`, `under` (optional, an RGB Image behind it all, for a blend to
/// meet). Each sample's fragments composite farthest to nearest by their
/// blends, and a pixel is the mean of its samples (premultiplied), as
/// `SceneRender` does. The extent is the deep picture's and `under`'s.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeepFlatten {
    /// What the output's numbers mean. A value past the stated headroom (past
    /// 1.0 when `headroom_nits` is `None`) is refused by
    /// `colour.headroom_nits`.
    pub colour: ColourState,
}

const UNDER: usize = 1;

/// Rows composited at once.
const BAND: usize = 16;

/// One flattening, as its bands read it.
struct Flat<'a> {
    deep: &'a DeepValue,
    per_pixel: usize,
    /// Straight colour and alpha on `rect`.
    under: Option<(&'a [f32], Option<&'a [f32]>)>,
    plans: Vec<BlendPlan>,
    rect: Rect,
}

impl Flat<'_> {
    /// `rows` rows from `row` on, premultiplied RGBA pushed onto `out`.
    fn band(&self, row: usize, rows: usize, out: &mut Vec<f32>) -> Result<(), PixlError> {
        let width = self.rect.width as usize;
        let first = row * width;
        let count = rows * width;
        let seen = |k: usize| {
            let pixel = first + k / self.per_pixel;
            let at = (
                self.rect.x + (pixel % width) as i64,
                self.rect.y + (pixel / width) as i64,
            );
            self.deep.seen(self.per_pixel, at, k % self.per_pixel)
        };
        let mut over: Vec<[f32; 4]> = (0..count * self.per_pixel)
            .map(|k| {
                let pixel = first + k / self.per_pixel;
                self.under.map_or([0.0; 4], |(rgb, alpha)| {
                    let a = alpha.map_or(1.0, |a| a[pixel]);
                    let c = &rgb[pixel * 3..pixel * 3 + 3];
                    [c[0] * a, c[1] * a, c[2] * a, a]
                })
            })
            .collect();
        // Samples that only cover are done at once; the rest go fragment by
        // fragment, all of them together, so each blend runs over a buffer.
        let mut blending: Vec<usize> = Vec::new();
        for (k, over) in over.iter_mut().enumerate() {
            let fragments = seen(k);
            if fragments.iter().any(|f| f.blend != 0) {
                blending.push(k);
                continue;
            }
            for f in fragments.iter().rev() {
                *over = covered(*over, f, f.rgb);
            }
        }
        let mut depth = 0;
        while !blending.is_empty() {
            blending.retain(|k| seen(*k).len() > depth);
            let of = |k: usize| {
                let fragments = seen(k);
                &fragments[fragments.len() - 1 - depth]
            };
            for (b, plan) in self.plans.iter().enumerate() {
                let here: Vec<usize> = blending
                    .iter()
                    .copied()
                    .filter(|k| usize::from(of(*k).blend) == b)
                    .collect();
                let behind: Vec<f32> = here
                    .iter()
                    .flat_map(|k| {
                        let [r, g, b, a] = over[*k];
                        let by = if a > 0.0 { 1.0 / a } else { 0.0 };
                        [r * by, g * by, b * by]
                    })
                    .collect();
                let own: Vec<f32> = here.iter().flat_map(|k| of(*k).rgb).collect();
                let weights: Vec<f32> = here.iter().map(|k| of(*k).alpha).collect();
                let (mixed, _) = grade_run::blended(plan, &behind, &own, 3, &weights, 1)?;
                for (k, mixed) in here.iter().zip(mixed.as_chunks::<3>().0) {
                    let f = of(*k);
                    let ab = over[*k][3];
                    let seen = [0, 1, 2].map(|c| f.rgb[c] * (1.0 - ab) + mixed[c] * ab);
                    over[*k] = covered(over[*k], f, seen);
                }
            }
            depth += 1;
        }
        let share = 1.0 / self.per_pixel as f32;
        for samples in over.chunks_exact(self.per_pixel) {
            let mut px = [0f32; 4];
            for s in samples {
                for (v, o) in px.iter_mut().zip(s) {
                    *v += o * share;
                }
            }
            out.extend(px);
        }
        Ok(())
    }
}

/// `over` (premultiplied) with `f` in front, `rgb` its colour there.
fn covered(over: [f32; 4], f: &DeepFragment, rgb: [f32; 3]) -> [f32; 4] {
    let a = f.alpha;
    [
        rgb[0] * a + over[0] * (1.0 - a),
        rgb[1] * a + over[1] * (1.0 - a),
        rgb[2] * a + over[2] * (1.0 - a),
        a + over[3] * (1.0 - a),
    ]
}

impl DeepFlatten {
    /// What its report says.
    pub(crate) fn line(per_pixel: usize) -> String {
        format!("{per_pixel} samples a pixel")
    }
}

impl Op for DeepFlatten {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("deep", ValueType::Deep, Arity::Required),
            PortSpec::new("under", ValueType::Image, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        match self.colour.headroom_nits {
            Some(n) if !(n.is_finite() && n > 0.0) => Err(PixlError::invalid(
                "colour.headroom_nits",
                "must be finite and above 0",
            )),
            Some(_) | None => Ok(()),
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.inputs_union())
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let deep = deeps(inputs, 0, "inputs")?;
        let (Some(deep), Some(rect)) = (deep.first(), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no deep input"));
        };
        let under = match inputs.image(UNDER) {
            Some(u) if u.channels != 3 => {
                return Err(PixlError::invalid(
                    "inputs",
                    "the picture under a deep one has three channels",
                ));
            }
            Some(u) => Some(ImageValue::cut(u, rect)?),
            None => None,
        };
        let hdr = hdr_scale(&self.colour);
        let plans = deep
            .blends
            .iter()
            .map(|b| grade_run::plan_blend(b, "inputs", false, hdr))
            .collect::<Result<Vec<_>, _>>()?;
        let flat = Flat {
            deep,
            per_pixel: deep.per_pixel(),
            under: match &under {
                Some(u) => Some((
                    u.rgb.cpu()?,
                    match &u.alpha {
                        Some(a) => Some(a.cpu()?),
                        None => None,
                    },
                )),
                None => None,
            },
            plans,
            rect,
        };
        let bands = par::map_ranges_min(rect.height as usize, 4, &cx.threads, |first, count| {
            let mut out = Vec::with_capacity(count * rect.width as usize * 4);
            // Few rows at once: a band holds every sample of its pixels.
            for row in (first..first + count).step_by(BAND) {
                cx.cancel.check(&cx.field)?;
                flat.band(row, BAND.min(first + count - row), &mut out)?;
            }
            Ok::<_, PixlError>(out)
        });
        let mut rgb = Vec::with_capacity(rect.pixels() * 3);
        let mut alpha = Vec::with_capacity(rect.pixels());
        for band in bands {
            for px in band?.as_chunks::<4>().0 {
                rgb.extend_from_slice(&px[..3]);
                alpha.push(px[3]);
            }
        }
        straight(&mut rgb, &alpha, 1.0, &cx.threads);
        hold_headroom(&rgb, &self.colour, &cx.threads)?;
        cx.detail = Some(DeepFlatten::line(flat.per_pixel));
        Ok(Value::Image(Arc::new(ImageValue::new(
            rect,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(
                alpha.into_iter().map(|a| a.clamp(0.0, 1.0)).collect(),
            )),
            self.colour,
        ))))
    }
}
