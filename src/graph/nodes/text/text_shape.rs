//! `TextShape`: styled spans to shaped glyphs.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::text::shape::{Direction, Span, shape};

/// Shapes `spans` (their texts concatenated into one paragraph run) with
/// the fonts in `Resources::fonts`: OpenType substitution and positioning
/// (kerning, ligatures, marks, the `features` rows), variable-font `variations`,
/// bidirectional runs by UAX #9, and per-character fallback through each
/// span's `fallback_fonts`. The output is `Glyphs`, unpositioned; connect
/// `TextLayout`.
///
/// Refused by `spans[i].font` / `fallback_fonts[j]` (no such font),
/// `spans[i].fallback_fonts` (a character no stated font covers, named),
/// `spans[i].variations[j]` (an axis the font lacks, a value outside it),
/// `spans[i].features[j].tag`, `spans[i].script`, `spans[i].language`,
/// `spans[i].text`, `spans[i].size_px`.
///
/// Spans are shaped separately: kerning and ligatures do not cross a span
/// boundary. Every number is a plain payload leaf, so sizes, spacings and
/// axis values animate through `Node.curves`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextShape {
    /// The paragraph direction (`TopToBottom` makes vertical columns).
    pub direction: Direction,
    /// At least one span.
    pub spans: Vec<Span>,
}

impl Op for TextShape {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Glyphs
    }
    fn validate(&self) -> Result<(), PixlError> {
        if self.spans.is_empty() {
            return Err(PixlError::invalid("spans", "state at least one span"));
        }
        Ok(())
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let g = shape(&self.spans, self.direction, &cx.plan.resources.fonts)?;
        cx.detail = Some(format!("{} glyphs", g.glyphs.len()));
        Ok(Value::Glyphs(Arc::new(g)))
    }
}
