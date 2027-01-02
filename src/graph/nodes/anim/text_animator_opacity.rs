//! `TextAnimatorOpacity`: the per-glyph opacity of a text animator, as a
//! plane beside the filled outline.
//!
//! A path carries no alpha, so `TextAnimator` cannot fade a glyph. This node
//! takes the same two inputs (the animated `path` and the laid `glyphs`) and
//! the same selector, and makes a Coverage plane on the canvas: where a
//! glyph's outline covers a pixel the value is `lerp(1, opacity, w)` for that
//! glyph's selector weight `w`; where several glyphs cover it, the
//! coverage-weighted mean of theirs; elsewhere 1. Composite the filled text
//! with this plane on its `mask` port (the mask multiplies the fill's alpha),
//! which is the old animator's `opacity` multiplier.

use serde::{Deserialize, Serialize};

use super::text_animator::glyph_contours;
use crate::document::{NOWHERE, VectorPath, flatten, union};
use crate::error::PixlError;
use crate::graph::nodes::document::{Proxy, check_canvas, plane_value};
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::par;
use crate::vector_tiles::{Fill, Scratch};

/// The selector of `TextAnimator` and the opacity a fully selected glyph
/// takes. Every number is a payload leaf, so curves animate them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextAnimatorOpacity {
    /// The document's `[width, height]`; the plane's extent.
    pub canvas: [u32; 2],
    /// The selection's start, a fraction of the characters, 0..=1.
    pub range_start: f32,
    /// The selection's end, 0..=1 and above `range_start`.
    pub range_end: f32,
    /// Soft-edge width in characters, at least 0.
    pub feather: f32,
    /// The opacity of a fully selected glyph, 0..=1 (1 changes nothing).
    pub opacity: f32,
}

/// One glyph's outline filed by tile, the pixels its box reaches, the box and
/// its opacity multiplier.
struct Glyph {
    fill: Fill,
    area: Rect,
    bounds: [f64; 4],
    multiplier: f64,
}

impl Op for TextAnimatorOpacity {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("path", ValueType::Geometry, Arity::Required),
            PortSpec::new("glyphs", ValueType::Glyphs, Arity::Required),
        ]
    }
    fn output(&self) -> ValueType {
        ValueType::Plane
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid("opacity", "must lie in 0..=1"));
        }
        char_weights_fields(self)
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Proxy::of(self.canvas, cx.scale).rect()))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(Value::Geometry(path)), Some(Value::Glyphs(g))) =
            (cx.rect, inputs.one(0), inputs.one(1))
        else {
            return Err(PixlError::invariant(&cx.field, "no path or glyphs"));
        };
        let selection = (self.range_start, self.range_end, self.feather);
        let proxy = Proxy::of(self.canvas, cx.plan.scale);
        let mut scratch = Scratch::default();
        let mut glyphs = Vec::new();
        for c in glyph_contours(path, g, &cx.plan.resources.fonts, selection, cx.cancel)? {
            let own = VectorPath {
                subpaths: c.subpaths.to_vec(),
                fill_rule: path.fill_rule,
                inverted: false,
            };
            let flats = flatten(&own);
            let [lo, hi] = flats.iter().map(|f| f.bounds).fold(NOWHERE, union);
            let bounds = [lo[0], lo[1], hi[0], hi[1]];
            let area = proxy.pixels(bounds).intersect(rect);
            if area.is_empty() {
                continue;
            }
            glyphs.push(Glyph {
                fill: Fill::new(
                    &flats,
                    path.fill_rule,
                    false,
                    (area, proxy.per_canvas),
                    &cx.threads,
                    cx.cancel,
                    &cx.field,
                    &mut scratch,
                )?,
                area,
                bounds,
                multiplier: 1.0 + (f64::from(self.opacity) - 1.0) * c.weight,
            });
        }
        let half = proxy.half();
        let w = rect.width as usize;
        let mut plane = vec![1.0f32; rect.pixels()];
        if w > 0 {
            par::for_each_run_min(
                &mut plane,
                w,
                par::min_rows(w),
                &cx.threads,
                |first, rows| {
                    let height = (rows.len() / w) as u32;
                    let run = Rect::new(rect.x, rect.y + first as i64, rect.width, height);
                    // Each pixel's weighted and plain sums, glyph by glyph in order.
                    let mut held = vec![(0.0f64, 0.0f64); rows.len()];
                    for glyph in &glyphs {
                        let area = glyph.area.intersect(run);
                        let b = glyph.bounds;
                        for y in area.y..area.bottom() {
                            let line = (y - run.y) as usize * w;
                            for x in area.x..area.right() {
                                let p = proxy.point([x as f64 + 0.5, y as f64 + 0.5]);
                                // A pixel whose square misses the box holds none of
                                // the glyph.
                                if p[0] < b[0] - half[0]
                                    || p[0] > b[2] + half[0]
                                    || p[1] < b[1] - half[1]
                                    || p[1] > b[3] + half[1]
                                {
                                    continue;
                                }
                                let c = f64::from(glyph.fill.coverage(p));
                                let (sum, total) = &mut held[line + (x - run.x) as usize];
                                *sum += c * glyph.multiplier;
                                *total += c;
                            }
                        }
                    }
                    for (v, (sum, total)) in rows.iter_mut().zip(held) {
                        if total > 0.0 {
                            *v = (sum / total) as f32;
                        }
                    }
                },
            );
        }
        Ok(plane_value(rect, plane))
    }
}

/// The selector's own refusals, named by this node's fields.
fn char_weights_fields(n: &TextAnimatorOpacity) -> Result<(), PixlError> {
    crate::anim::char_weights(1, n.range_start, n.range_end, n.feather)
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
