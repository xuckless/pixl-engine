//! `TextAnimator`: per-glyph transforms of a text's outline, in the shape of
//! After Effects' text animators (`anim::TextAnimator`, `anim::char_weights`).
//! Ports: `path`, the outline `GlyphOutlines` made, and `glyphs`, the laid
//! text it was made from. The outline's contours belong to glyphs in the
//! placed order (`text::outline::placed_paths` is the one definition), and
//! each glyph takes the selector weight of the first character of its
//! cluster: a smooth band over the characters between `range_start` and
//! `range_end`, softened by `feather` characters, blends each property from
//! its identity: offset `offset·w`, rotation `rotation_degrees·w`, scale
//! `lerp(1, scale, w)`, applied to the glyph as `R(θ)(S·(p − a)) + a + offset`
//! with `a` the glyph's anchor (its outline origin as laid out, rotated
//! glyphs on a path included). Every number is a payload leaf, so a curve on
//! `/range_start` animates the selection.
//!
//! A path carries no alpha, so the old animator's per-glyph `opacity`
//! multiplier is the separate `TextAnimatorOpacity` node (a per-glyph
//! coverage plane beside the filled outline). The outline is re-derived from the glyphs only
//! to learn how many contours each glyph owns, once a layout; the path itself is what is
//! transformed, so geometry edits between the two nodes survive as long as
//! they keep the contour count.
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::anim::char_weights;
use crate::document::{Knot, Subpath, VectorPath, finite2};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::text::outline::contour_counts;

/// The animator's selector and per-glyph properties.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextAnimator {
    /// The selection's start, a fraction of the characters, 0..=1.
    pub range_start: f32,
    /// The selection's end, 0..=1 and above `range_start`.
    pub range_end: f32,
    /// Soft-edge width in characters, at least 0 (0 is a hard band).
    pub feather: f32,
    /// Pixels a fully selected glyph moves.
    pub offset: [f32; 2],
    /// Degrees a fully selected glyph turns about its anchor.
    pub rotation_degrees: f32,
    /// What a fully selected glyph's size is multiplied by, per axis.
    pub scale: [f32; 2],
}

impl Op for TextAnimator {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("path", ValueType::Geometry, Arity::Required),
            PortSpec::new("glyphs", ValueType::Glyphs, Arity::Required),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Geometry
    }
    fn validate(&self) -> Result<(), PixlError> {
        finite2("offset", self.offset)?;
        finite2("scale", self.scale)?;
        if !self.rotation_degrees.is_finite() {
            return Err(PixlError::invalid("rotation_degrees", "must be finite"));
        }
        char_weights(1, self.range_start, self.range_end, self.feather)
            .map(|_| ())
            .map_err(|e| match e {
                PixlError::InvalidRequest { field, detail } => PixlError::invalid(
                    match field.as_str() {
                        "start" => "range_start",
                        "end" => "range_end",
                        _ => "feather",
                    },
                    &detail,
                ),
                other => other,
            })
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(super::no_extent(cx))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(Value::Geometry(path)), Some(Value::Glyphs(g))) = (inputs.one(0), inputs.one(1))
        else {
            return Err(PixlError::invariant(&cx.field, "no path or glyphs"));
        };
        let mut subpaths = Vec::with_capacity(path.subpaths.len());
        for glyph in glyph_contours(
            path,
            g,
            &cx.plan.resources.fonts,
            self.selection(),
            cx.cancel,
        )? {
            let anchor = glyph.anchor.map(f64::from);
            subpaths.extend(
                glyph
                    .subpaths
                    .iter()
                    .map(|s| self.glyph(s, glyph.weight, anchor)),
            );
        }
        Ok(VectorPath {
            subpaths,
            fill_rule: path.fill_rule,
            inverted: path.inverted,
        }
        .into())
    }
}

/// The selector shared by the animator nodes: `range_start`, `range_end`,
/// `feather` (see [`TextAnimator`]).
pub(crate) type Selection = (f32, f32, f32);

/// One glyph's contours (from the connected outline), its selector weight
/// and its anchor.
pub(crate) struct GlyphContours<'a> {
    pub(crate) subpaths: &'a [Subpath],
    pub(crate) weight: f64,
    pub(crate) anchor: [f32; 2],
}

/// `path`'s contours grouped by the glyph that owns them (placed order, the
/// one definition is `placed_paths`), each with the selector weight of the
/// first character of its cluster. Refused by `path` when the contour count
/// is not the glyphs' own.
pub(crate) fn glyph_contours<'a>(
    path: &'a VectorPath,
    g: &crate::text::GlyphsValue,
    fonts: &std::collections::HashMap<String, Arc<crate::text::FontData>>,
    (start, end, feather): Selection,
    cancel: crate::cancel::Cancel<'_>,
) -> Result<Vec<GlyphContours<'a>>, PixlError> {
    let (laid, counts) = contour_counts(g, fonts, cancel)?;
    let owned: usize = counts.iter().sum();
    if owned != path.subpaths.len() {
        return Err(PixlError::invalid(
            "path",
            format!(
                "holds {} contours but the glyphs own {owned}; connect the GlyphOutlines of these glyphs",
                path.subpaths.len()
            ),
        ));
    }
    // Where each character begins: a byte's character is how many begin
    // before it.
    let begins: Vec<usize> = g.text.char_indices().map(|(at, _)| at).collect();
    let weights = char_weights(begins.len(), start, end, feather)?;
    let mut next = 0;
    Ok(laid
        .placed
        .iter()
        .zip(counts)
        .map(|(placed, &n)| {
            let first = g.glyphs[placed.glyph].cluster.start;
            let weight = f64::from(
                weights
                    .get(begins.partition_point(|&at| at < first))
                    .copied()
                    .unwrap_or(0.0),
            );
            next += n;
            GlyphContours {
                subpaths: &path.subpaths[next - n..next],
                weight,
                anchor: placed.origin,
            }
        })
        .collect())
}

impl TextAnimator {
    fn selection(&self) -> Selection {
        (self.range_start, self.range_end, self.feather)
    }

    /// `s` moved as a glyph of weight `w` whose anchor is `a`.
    fn glyph(&self, s: &Subpath, w: f64, a: [f64; 2]) -> Subpath {
        let theta = (f64::from(self.rotation_degrees) * w).to_radians();
        let (sin, cos) = theta.sin_cos();
        let scale = self.scale.map(|v| 1.0 + (f64::from(v) - 1.0) * w);
        let off = self.offset.map(|v| f64::from(v) * w);
        let at = |p: [f32; 2]| {
            let (x, y) = (
                (f64::from(p[0]) - a[0]) * scale[0],
                (f64::from(p[1]) - a[1]) * scale[1],
            );
            [
                (cos * x - sin * y + a[0] + off[0]) as f32,
                (sin * x + cos * y + a[1] + off[1]) as f32,
            ]
        };
        Subpath {
            knots: s
                .knots
                .iter()
                .map(|k| Knot {
                    anchor: at(k.anchor),
                    in_ctrl: at(k.in_ctrl),
                    out_ctrl: at(k.out_ctrl),
                })
                .collect(),
            closed: s.closed,
            op: s.op,
        }
    }
}
