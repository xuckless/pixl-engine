//! `GlyphOutlines`: placed glyphs as Bézier geometry.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::document::{FillRule, VectorPath};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::text::outline::placed_paths;

/// The font's own contours (quadratic ones raised to cubic, variations
/// applied) of every glyph `TextLayout` placed, in canvas pixels, as one
/// `Geometry` with the non-zero rule. Glyphs come in placed order, each
/// glyph's contours together (a space has none), so `TextAnimator`, which
/// reads the same glyphs, can transform per glyph about its anchor. Fill it
/// with `VectorFill`, stroke it with `VectorStroke`.
///
/// Refused by `glyphs` (not laid out, a font missing from the resources, or a
/// colour glyph: COLR, bitmap and SVG glyphs have no single outline, and
/// PIXL draws no stand-in).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GlyphOutlines {}

impl Op for GlyphOutlines {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("glyphs", ValueType::Glyphs, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Geometry
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(Value::Glyphs(g)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no glyphs to outline"));
        };
        let subpaths = placed_paths(g, &cx.plan.resources.fonts, cx.cancel)?
            .into_iter()
            .flat_map(|p| p.subpaths)
            .collect();
        Ok(Value::Geometry(Arc::new(VectorPath {
            subpaths,
            fill_rule: FillRule::NonZero,
            inverted: false,
        })))
    }
}
