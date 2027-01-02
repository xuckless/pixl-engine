//! `Smudge`: the backdrop's colour dragged along brush strokes.

use std::borrow::Cow;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{canvas_rect, check_canvas, image_of_rgba, strokes_ink};
use crate::color::mask::BrushStrokes;
use crate::document::{
    PickupCanvas, PickupInit, pickup_sample_rect, stroke_pickup_content, validate_pickup,
};
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};

/// A pickup colour that starts at the `backdrop` under each stroke's first
/// dab, is laid down segment by segment at the segment's coverage, then moves
/// toward the backdrop at the segment's end dab by `strength` (`0..=1`; 1
/// takes the end dab's colour whole, 0 drags the start colour undiluted).
/// The output is the dragged paint's content (alpha = accumulated coverage);
/// composite it over the backdrop for the smudge.
///
/// **Serial along the stroke, by nature:** each segment's colour depends on
/// the one before, so the node's strokes run in order on one thread. The
/// backdrop is asked only where the pickup samples it — every dab's
/// edge-clamped bilinear neighbours ([`pickup_sample_rect`]): a segment
/// before the rectangle still evolves the pickup, so its end dab's sample
/// is asked even when it paints nothing in the rectangle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Smudge {
    /// The document's `[width, height]`; the node's extent.
    pub canvas: [u32; 2],
    /// The drag paths, in fractions of the canvas.
    pub strokes: BrushStrokes,
    /// `0.0..=1.0`.
    pub strength: f32,
}

/// The backdrop's colour on the input's own rectangle, 3 channels, for
/// the pickup: no cut to the canvas (zero-padding lived there), so a
/// region's backdrop is sampled at its own origin. Returns the samples
/// (borrowed, but for a grey picture's) and the rectangle they cover.
pub(crate) fn backdrop_rgb(img: &Arc<ImageValue>) -> Result<(Cow<'_, [f32]>, Rect), PixlError> {
    let rgb = img.rgb.cpu()?;
    let rgb = match img.channels {
        1 => Cow::Owned(rgb.iter().flat_map(|&g| [g, g, g]).collect()),
        3 => Cow::Borrowed(rgb),
        n => {
            return Err(PixlError::invariant(
                "backdrop",
                format!("a picture has {n} channels; 1 or 3 are the graph's"),
            ));
        }
    };
    Ok((rgb, img.rect))
}

impl Op for Smudge {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("backdrop", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if !(0.0..=1.0).contains(&self.strength) {
            return Err(PixlError::invalid("strength", "must be in 0..=1"));
        }
        validate_pickup(&self.strokes, self.canvas)
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        super::unit_scale(cx.scale, "Smudge")?;
        Ok(Some(canvas_rect(self.canvas)))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(pickup_sample_rect(
            &self.strokes,
            self.canvas[0],
            self.canvas[1],
        ))
    }
    // The dragged paint lies under the strokes. The backdrop is read for its
    // colour, clear or not, so it is not taken short.
    fn ink(&self) -> Option<Ink> {
        Some(strokes_ink(&self.strokes, self.canvas, [1.0, 0.0]))
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(back)) = (cx.rect, inputs.image(0)) else {
            return Err(PixlError::invariant(&cx.field, "no backdrop to smudge"));
        };
        let (rgb, back_rect) = backdrop_rgb(back)?;
        let rgba = stroke_pickup_content(
            &self.strokes,
            PickupInit::Backdrop,
            self.strength,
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
