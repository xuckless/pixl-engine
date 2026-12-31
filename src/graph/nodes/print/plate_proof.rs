//! `PlateProof`: plates as the picture the press would make of them.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::plates::{PlateInk, PlatesValue, ProcessInk, SpotAlternate};
use crate::error::PixlError;
use crate::graph::nodes::document::{DOCUMENT_COLOUR, Proxy, canvas_rect, check_canvas};
use crate::graph::nodes::pipeline::FileSource;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, NodeKind, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value,
    ValueType,
};
use crate::print::{cmyk_profile, inks_to_linear, lab_to_linear};
use crate::time::Rational;

/// A soft proof of plates. The process plates go through the CMYK `profile`
/// (perceptual, with black-point compensation, as they were separated); each
/// spot then filters that light as a transparent ink does:
///
/// ```text
/// out = process · (1 − s + s · spot)       per channel of linear PixlRGB
/// ```
///
/// with `s` the spot plate and `spot` its alternate's colour (a CMYK one
/// through the same profile). So overprinted inks darken each other, which is
/// what an overprint is checked for; how opaque a real spot ink is, no profile
/// states, and it is not modelled. A process plate that is missing is no ink.
/// Refused by `canvas` when the plates cover anything else.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlateProof {
    /// `[width, height]` of the plates; the picture's extent.
    pub canvas: [u32; 2],
    /// The CMYK ICC profile of the press.
    pub profile: FileSource,
}

impl PlateProof {
    fn proof(&self, plates: &PlatesValue, rect: Rect, cx: &EvalCx) -> Result<Vec<f32>, PixlError> {
        const PROCESS: [ProcessInk; 4] = [
            ProcessInk::Cyan,
            ProcessInk::Magenta,
            ProcessInk::Yellow,
            ProcessInk::Black,
        ];
        let bytes = self.profile.bytes(cx.plan.resources, "profile")?;
        let (cmyk, _) = cmyk_profile(&bytes)?;
        let width = plates.rect.width as usize;
        // The samples of `rect`, row by row, as places in a plate.
        let places = || {
            (0..rect.height as usize).flat_map(move |y| {
                let row = (rect.y - plates.rect.y) as usize + y;
                let from = row * width + (rect.x - plates.rect.x) as usize;
                from..from + rect.width as usize
            })
        };
        let of = |ink: ProcessInk| {
            let mut all = plates.plates.iter();
            all.find(|p| p.ink == PlateInk::Process(ink))
        };
        let process = PROCESS.map(of);
        let mut inks = Vec::with_capacity(rect.pixels() * 4);
        for i in places() {
            inks.extend(process.map(|p| p.map_or(0.0, |p| f32::from(p.samples[i]) / 255.0)));
        }
        let mut rgb = inks_to_linear(&inks, &cmyk, cx.threads.workers())?;
        for plate in &plates.plates {
            let PlateInk::Spot(spot) = &plate.ink else {
                continue;
            };
            cx.cancel.check(&cx.field)?;
            let colour = match spot.alternate {
                SpotAlternate::Cmyk(c) => inks_to_linear(&c, &cmyk, 1)?,
                SpotAlternate::Lab { l, a, b } => lab_to_linear(&[l, a, b].map(f64::from))?,
            };
            for (px, i) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(places()) {
                let s = f32::from(plate.samples[i]) / 255.0;
                for (v, c) in px.iter_mut().zip(&colour) {
                    *v *= 1.0 - s + s * c;
                }
            }
        }
        Ok(rgb)
    }
}

impl Op for PlateProof {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("plates", ValueType::Plates, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        let to = Proxy::of(self.canvas, scale).rect();
        Some(NodeKind::PlateProof(PlateProof {
            canvas: [to.width, to.height],
            ..self.clone()
        }))
    }

    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(canvas_rect(self.canvas)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(plates), Some(rect)) = (inputs.plates(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no plates"));
        };
        if plates.rect != canvas_rect(self.canvas) {
            return Err(PixlError::invalid(
                "canvas",
                format!("the plates cover {:?}", plates.rect),
            ));
        }
        let rgb = self.proof(plates, rect, cx)?;
        Ok(Value::Image(Arc::new(ImageValue::new(
            rect,
            3,
            Pixels::Cpu(rgb),
            None,
            DOCUMENT_COLOUR,
        ))))
    }
}
