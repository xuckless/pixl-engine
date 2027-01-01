//! `TextLayout`: shaped glyphs positioned in a frame.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::document::flatten;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::text::layout::{
    Alignment, BlockAlign, BoxHeight, FlowFrame, LineHeight, Overflow, Polyline, TabStops,
    TextBox, TextLayoutSpec, lay_out_flow, lay_out_on_path,
};

/// Where the text is set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Frame {
    /// No wrapping; lines end at line-break characters. `origin` is the
    /// top-left of the first line (vertical text: its top-right).
    Point {
        /// Canvas pixels, y down.
        origin: [f32; 2],
    },
    /// Wrapped at `width` (vertical: at a `Fixed` height) from `origin`,
    /// the top-left corner. A vertical box's `width` bounds its columns.
    Box {
        /// The top left corner, in canvas pixels.
        origin: [f32; 2],
        /// Pixels, above 0.
        width: f32,
        /// Fixed, or as tall as the text needs.
        height: BoxHeight,
    },
    /// Boxes in order; text that fills one flows on into the next
    /// (threaded text).
    Chain {
        /// The boxes, in flow order.
        boxes: Vec<TextBox>,
    },
    /// One line along the `path` input: the line's start, middle or end (by
    /// `align`) sits `start_offset` pixels of arc length from the path's
    /// start; each glyph turns with the tangent.
    Path {
        /// Pixels of arc length from the path's start, finite.
        start_offset: f32,
    },
}

/// Lays shaped `glyphs` out: line breaks by UAX #14, reordering by UAX #9
/// (L2, trailing spaces hung), alignment and justification, tab stops,
/// paragraph spacing and a first-line indent, in a point, a box, a chain
/// of boxes, or along the `path` Geometry input (open or closed subpaths
/// are joined end to start by straight segments). Kerning is whatever the
/// shaper made. The `overflow` field says what text that does not fit
/// does; `TextMetrics` lists what overflowed and where every line is.
///
/// Refused by `frame` (a `Path` frame with no `path` edge, or a `path` edge
/// on any other frame; vertical text on a path; a malformed box),
/// `align` (`Justify` on a point or a path, or with no bounded line length),
/// `block_align` (on a point, a path or a box with no bound that way),
/// `line_height`, `paragraph_spacing`, `first_line_indent`, `tabs`,
/// `overflow` (`Refuse`: text that does not fit), `glyphs` (already laid
/// out), `text` (line breaks on a path).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextLayout {
    /// Where the text is set.
    pub frame: Frame,
    /// Where each line sits along the flow.
    pub align: Alignment,
    /// Where the lines stand in their box: `Centre` and `End` need a `Box` or
    /// `Chain` whose height is `Fixed` (vertical text: its width).
    pub block_align: BlockAlign,
    /// The distance from line to line.
    pub line_height: LineHeight,
    /// Pixels before every paragraph but a box's first; at least 0.
    pub paragraph_spacing: f32,
    /// Pixels the first line of every paragraph starts in; at least 0.
    pub first_line_indent: f32,
    /// Where tab characters advance to.
    pub tabs: TabStops,
    /// What text that does not fit does.
    pub overflow: Overflow,
}

impl Op for TextLayout {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("glyphs", ValueType::Glyphs, Arity::Required),
            PortSpec::new("path", ValueType::Geometry, Arity::Optional),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Glyphs
    }
    fn validate(&self) -> Result<(), PixlError> {
        self.spec().validate()
    }
    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(Value::Glyphs(g)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no glyphs to lay out"));
        };
        let spec = self.spec();
        let path = inputs.one(1);
        let laid = match (&self.frame, path) {
            (Frame::Path { start_offset }, Some(Value::Geometry(p))) => {
                let mut points = Vec::new();
                for (i, f) in flatten(p).into_iter().enumerate() {
                    if f.closed {
                        return Err(PixlError::invalid(
                            "path",
                            format!("subpath {i} is closed; text runs along open subpaths"),
                        ));
                    }
                    points.extend(f.pts);
                }
                lay_out_on_path(g, &Polyline { points }, *start_offset, &spec)?
            }
            (Frame::Path { .. }, _) => {
                return Err(PixlError::invalid(
                    "frame",
                    "a Path frame needs the `path` edge",
                ));
            }
            (_, Some(_)) => {
                return Err(PixlError::invalid(
                    "frame",
                    "a `path` edge is connected but the frame is not Path",
                ));
            }
            (Frame::Point { origin }, None) => {
                lay_out_flow(g, &FlowFrame::Point { origin: *origin }, &spec)?
            }
            (
                Frame::Box {
                    origin,
                    width,
                    height,
                },
                None,
            ) => lay_out_flow(
                g,
                &FlowFrame::Box(TextBox {
                    origin: *origin,
                    width: *width,
                    height: *height,
                }),
                &spec,
            )?,
            (Frame::Chain { boxes }, None) => {
                lay_out_flow(g, &FlowFrame::Chain(boxes.clone()), &spec)?
            }
        };
        Ok(Value::Glyphs(Arc::new(laid)))
    }
}

impl TextLayout {
    fn spec(&self) -> TextLayoutSpec {
        TextLayoutSpec {
            align: self.align,
            block_align: self.block_align,
            line_height: self.line_height,
            paragraph_spacing: self.paragraph_spacing,
            first_line_indent: self.first_line_indent,
            tabs: self.tabs.clone(),
            overflow: self.overflow,
        }
    }
}
