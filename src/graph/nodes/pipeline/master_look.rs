//! `MasterLook`: the base look a RAW's master starts from — PIXL's look
//! (its hue/saturation table, and on a scene-referred image its contrast
//! curve) or a DCP camera profile's tone curve (in ProPhoto, its hue kept)
//! — on linear PixlRGB before the grade, guarded as a grade stage is: a
//! colour pushed past the visible range is pulled back, what was outside
//! before is left. Per pixel. Replaces the master's `look` and `dcp_tone`
//! (`apply::run_float`).

use serde::{Deserialize, Serialize};

use super::{image_in, recoloured};
use crate::color::pixlrgb;
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Referred, Value, ValueType,
};
use crate::raw::look::{Look, ProfileTone};

/// Which look.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum MasterLookKind {
    /// PIXL's look at `version` (the contrast curve runs on a
    /// scene-referred image only).
    Pixl {
        /// Which version of PIXL's look.
        version: u32,
    },
    /// A DCP's `ProfileToneCurve` (`DcpProfile`'s points, `0..=1` pairs,
    /// increasing).
    ProfileTone {
        /// `[input, output]` pairs in `0..=1`, at least two, inputs increasing;
        /// refused by `look.points`.
        points: Vec<[f32; 2]>,
    },
}

/// The base look a RAW starts from, before the grade: PIXL's own or a DCP profile's curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MasterLook {
    /// Which look is applied.
    pub look: MasterLookKind,
}

impl Op for MasterLook {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        match &self.look {
            MasterLookKind::Pixl { version } => Look::version(*version)
                .map(|_| ())
                .map_err(|e| super::renamed(e, "colour.look", "look")),
            MasterLookKind::ProfileTone { points } => {
                let ordered = points.array_windows().all(|[a, b]| a[0] < b[0]);
                let inside = points
                    .iter()
                    .all(|p| (0.0..=1.0).contains(&p[0]) && (0.0..=1.0).contains(&p[1]));
                match (points.len() >= 2, ordered, inside) {
                    (true, true, true) => Ok(()),
                    (false, _, _) | (true, false, _) | (true, true, false) => {
                        Err(PixlError::invalid(
                            "look.points",
                            "at least two points in 0..=1, increasing in their input",
                        ))
                    }
                }
            }
        }
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        match &self.look {
            MasterLookKind::Pixl { .. } => None,
            MasterLookKind::ProfileTone { points } => {
                ProfileTone::new(points).is_none().then_some(0)
            }
        }
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        let c = img.channels as usize;
        let mut rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let guard = (c == 3).then(pixlrgb::Guard::new);
        let before = guard
            .as_ref()
            .map(|g| g.colours(&rgb, cx.threads.workers()));
        let changed = match &self.look {
            MasterLookKind::Pixl { version } => Look::version(*version)?.apply(
                &mut rgb,
                c,
                img.colour.referred == Referred::Scene,
                cx.threads.workers(),
            ),
            MasterLookKind::ProfileTone { points } => match ProfileTone::new(points) {
                Some(tone) => tone.apply(&mut rgb, c, cx.threads.workers()),
                None => 0,
            },
        };
        let pulled = match (&guard, before) {
            (Some(g), Some(b)) if changed > 0 => g.after(&mut rgb, &b, cx.threads.workers()).1,
            (Some(_), Some(_)) | (Some(_), None) | (None, _) => 0,
        };
        cx.detail = Some(format!("{changed} pixels changed, {pulled} pulled back"));
        recoloured(img, rgb, img.colour, cx)
    }
}
