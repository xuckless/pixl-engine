//! `DeepLayer`: a deep picture as one layer of a composite.

use serde::{Deserialize, Serialize};

use super::{DeepFragment, build, deeps, from_shares};
use crate::color::grade::{Blend, BlendMode};
use crate::color::grade_run::{HdrScale, plan_blend};
use crate::color::master::{EFFECTS_PEAK_NITS, WHITE_NITS};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PlaneRole, PortSpec, Reach, Rect, Value, ValueType,
};

/// Ports `deep`, `mask` (optional, a Coverage Plane in the output's pixels: a
/// matte; nothing past it). Every fragment takes the blend, and what it adds
/// to the layer flattened alone is multiplied by the opacity and by the
/// pixel's mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DeepLayer {
    /// How the layer meets what `DeepFlatten` finds behind it. `Dissolve` is
    /// refused: its grain has no meaning at a depth.
    pub blend: Blend,
    /// `0..=1`.
    pub opacity: f32,
}

const DEEP: usize = 0;
const MASK: usize = 1;

impl Op for DeepLayer {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("deep", ValueType::Deep, Arity::Required),
            PortSpec::new("mask", ValueType::Plane, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Deep
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid("opacity", "must be in 0..=1"));
        }
        if self.blend.mode == BlendMode::Dissolve {
            return Err(PixlError::invalid(
                "blend.mode",
                "Dissolve is not a deep blend",
            ));
        }
        // Whether the picture has headroom is `DeepFlatten`'s to know, and to
        // refuse by: here a blend in an HDR space is planned as if it had.
        let nominal = HdrScale {
            white_nits: WHITE_NITS,
            peak_nits: WHITE_NITS,
            effects_peak_nits: EFFECTS_PEAK_NITS,
        };
        plan_blend(&self.blend, "blend", false, Some(nominal)).map(|_| ())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(DEEP))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let deep = deeps(inputs, DEEP, "inputs")?;
        let (Some(deep), Some(rect)) = (deep.first(), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no deep input"));
        };
        let mask = match inputs.plane(MASK) {
            Some(m) if m.role != PlaneRole::Coverage => {
                return Err(PixlError::invalid(
                    "inputs",
                    format!("the mask is a {:?} plane; a layer takes Coverage", m.role),
                ));
            }
            m => m,
        };
        let shown = |(x, y): (i64, i64)| {
            mask.map_or(1.0, |m| {
                let r = m.rect;
                if (r.x..r.right()).contains(&x) && (r.y..r.bottom()).contains(&y) {
                    m.data[(y - r.y) as usize * r.width as usize + (x - r.x) as usize]
                } else {
                    0.0
                }
            })
        };
        let (blends, blend) = if self.blend.mode == BlendMode::Normal {
            (vec![Blend::NORMAL], 0)
        } else {
            (vec![Blend::NORMAL, self.blend.clone()], 1)
        };
        let per_pixel = deep.per_pixel();
        build(
            rect,
            deep.pattern,
            blends,
            &cx.threads,
            cx.cancel,
            &cx.field,
            |pixel, s, out: &mut Vec<DeepFragment>| {
                let by = self.opacity * shown(pixel);
                if by <= 0.0 {
                    return;
                }
                let seen = deep.seen(per_pixel, pixel, s).iter();
                let seen = seen.map(|f| DeepFragment { blend, ..*f });
                if by == 1.0 {
                    out.extend(seen);
                    return;
                }
                // The shares are scaled, not the alphas: behind a fragment a
                // share is kept by what the ones in front leave open.
                let mut clear = 1.0f32;
                let shares = seen.map(|f| {
                    let share = clear * f.alpha * by;
                    clear *= 1.0 - f.alpha;
                    (f, share)
                });
                from_shares(shares, out);
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::GradeSpace;
    use crate::color::{ColourSpaceRef, RenderingIntent};

    /// The headroom a blend in PQ needs is stated on `DeepFlatten`, not here.
    #[test]
    fn a_blend_in_an_hdr_space_is_not_refused_before_the_headroom_is_known() {
        let layer = DeepLayer {
            blend: Blend {
                mode: BlendMode::Multiply,
                space: GradeSpace::Encoded {
                    space: ColourSpaceRef::Rec2100Pq,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                },
            },
            opacity: 1.0,
        };
        assert_eq!(layer.validate().map_err(|e| e.to_string()), Ok(()));
    }
}
