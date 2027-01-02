//! `LumaToPlane`: a picture's luminance times its alpha as a Coverage
//! plane, with PixlRGB's own luma weights (`color::pixlrgb::luma`, the Y
//! row of its RGB→XYZ matrix — not Rec.709's, which describe other
//! primaries). The luma is of the straight (unpremultiplied) colour. A
//! luma above 1 (HDR) is clamped to the plane's range.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::color::pixlrgb;
use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach,
    Rect, Value, ValueType,
};
use crate::par;

/// The luma matte of an image. No parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LumaToPlane {}

impl Op for LumaToPlane {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    // The luma is times the alpha.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        Some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        let img = ImageValue::cut_on(img, rect, &cx.threads)?;
        let rgb = img.rgb.cpu()?;
        let alpha = img.alpha.as_ref().map(|a| a.cpu()).transpose()?;
        let w = pixlrgb::luma();
        let ch = img.channels as usize;
        let mut data = vec![0f32; rect.pixels()];
        let cancel = cx.cancel;
        let field = cx.field.as_str();
        cancel.check(field)?;
        par::for_each_run_min(
            &mut data,
            1,
            par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |first, run| {
                if cancel.requested() {
                    return;
                }
                for (i, v) in run.iter_mut().enumerate() {
                    let k = first + i;
                    let y = if ch == 1 {
                        rgb[k]
                    } else {
                        w[0] * rgb[k * 3] + w[1] * rgb[k * 3 + 1] + w[2] * rgb[k * 3 + 2]
                    };
                    *v = (y * alpha.map_or(1.0, |a| a[k])).clamp(0.0, 1.0);
                }
            },
        );
        cancel.check(field)?;
        Ok(Value::Plane(Arc::new(PlaneValue {
            rect,
            data,
            role: PlaneRole::Coverage,
        })))
    }
}
