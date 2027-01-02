//! `Mixer`: a loaded colour mixed with the backdrop along brush strokes.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::smudge::backdrop_rgb;
use super::{canvas_rect, check_canvas, image_of_rgba};
use crate::color::mask::BrushStrokes;
use crate::document::{
    PickupCanvas, PickupInit, pickup_sample_rect, stroke_pickup_content, validate_pickup,
};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Like `Smudge`'s pickup model, but the pickup starts at `colour` (the
/// loaded paint, laid down whole at the first segment) and after each
/// segment moves toward the backdrop at that segment's end dab by
/// `mix_strength` (`0` paints `colour` undiluted along the whole stroke, `1`
/// paints the backdrop's own colour from the second segment on). **Serial
/// along the stroke, by nature**; the backdrop is asked only where the
/// pickup samples it (every dab's bilinear neighbours,
/// [`pickup_sample_rect`]), so a segment before the rectangle still
/// evolves the pickup it lays down inside it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Mixer {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// Linear PixlRGB.
    pub colour: [f32; 3],
    /// The brush paths, in fractions of the canvas.
    pub strokes: BrushStrokes,
    /// `0.0..=1.0`.
    pub mix_strength: f32,
}

impl Op for Mixer {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("backdrop", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if !(0.0..=1.0).contains(&self.mix_strength) {
            return Err(PixlError::invalid("mix_strength", "must be in 0..=1"));
        }
        validate_pickup(&self.strokes, self.canvas)
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "Mixer")?;
        Ok(Some(canvas_rect(self.canvas)))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(pickup_sample_rect(
            &self.strokes,
            self.canvas[0],
            self.canvas[1],
        ))
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(back)) = (cx.rect, inputs.image(0)) else {
            return Err(PixlError::invariant(&cx.field, "no backdrop to mix with"));
        };
        let (rgb, back_rect) = backdrop_rgb(back)?;
        let rgba = stroke_pickup_content(
            &self.strokes,
            PickupInit::Colour(self.colour),
            self.mix_strength,
            PickupCanvas {
                width: self.canvas[0],
                height: self.canvas[1],
                backdrop: &rgb,
                rect: back_rect,
            },
            rect,
            (cx.cancel, &cx.field),
        )?;
        Ok(Value::Image(Arc::new(image_of_rgba(
            &rgba,
            rect,
            &cx.threads,
        ))))
    }
}
