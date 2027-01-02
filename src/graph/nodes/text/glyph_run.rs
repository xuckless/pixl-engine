//! `GlyphRun`: glyphs a file already placed (a PDF's own positions).

use std::ops::Range;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::text::layout::{Baseline, Laid, LaidLine, PlacedGlyph};
use crate::text::{Flow, Glyph, GlyphStyle, GlyphTurn, GlyphsValue, Paragraph, Stage};

/// The most glyphs one run may hold.
const MAX_GLYPHS: usize = 1 << 20;

/// What stands for each glyph in the run's text (a PDF's glyph codes carry no
/// Unicode here; layout and the animators address glyphs by cluster).
const PLACEHOLDER: char = '\u{FFFC}';

/// One glyph of a run, already placed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RunGlyph {
    /// The `Resources::fonts` key.
    pub font: String,
    /// The font's own glyph index (no cmap lookup, no shaping).
    pub glyph_id: u16,
    /// Where the outline's origin goes, canvas pixels, y down.
    pub origin: [f32; 2],
    /// The em size in pixels, above 0.
    pub size_px: f32,
    /// Radians clockwise (y down) about the origin.
    pub rotation_radians: f32,
}

/// Glyphs placed by the file they come from, as the laid `Glyphs` the rest of
/// the text family reads (`GlyphOutlines`, `TextMetrics`, `TextAnimator`).
/// The importer for PDF uses it: a PDF states glyph indices and positions, so
/// nothing is shaped or broken. The run's text is one U+FFFC per glyph; the
/// one laid line's bounds are the glyph origins' box grown by the fonts'
/// ascent and descent and the last glyph's em (a box, not the ink).
///
/// Refused by `glyphs` (more than 1M glyphs, a size that is not finite and
/// above 0, an origin or rotation that is not finite) and, at render, by
/// `glyphs` when a font key is not in `Resources::fonts`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GlyphRun {
    /// The placed glyphs, at most 1048576.
    pub glyphs: Vec<RunGlyph>,
}

impl Op for GlyphRun {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }
    fn output(&self) -> ValueType {
        ValueType::Glyphs
    }
    fn validate(&self) -> Result<(), PixlError> {
        if self.glyphs.len() > MAX_GLYPHS {
            return Err(PixlError::invalid(
                "glyphs",
                format!("{} glyphs; at most {MAX_GLYPHS}", self.glyphs.len()),
            ));
        }
        for (i, g) in self.glyphs.iter().enumerate() {
            if !g.size_px.is_finite()
                || g.size_px <= 0.0
                || !g.origin.iter().all(|v| v.is_finite())
                || !g.rotation_radians.is_finite()
            {
                return Err(PixlError::invalid(
                    &format!("glyphs[{i}]"),
                    "size_px must be finite and above 0, origin and rotation_radians finite",
                ));
            }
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
        let fonts = &cx.plan.resources.fonts;
        let mut styles: Vec<GlyphStyle> = Vec::new();
        let mut style_of: Vec<(String, u32, usize)> = Vec::new();
        let mut glyphs = Vec::with_capacity(self.glyphs.len());
        let mut placed = Vec::with_capacity(self.glyphs.len());
        let width = PLACEHOLDER.len_utf8();
        let mut bounds = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        let (mut ascent, mut descent) = (0.0f32, 0.0f32);
        for (i, g) in self.glyphs.iter().enumerate() {
            let key = (g.font.clone(), g.size_px.to_bits());
            let style = match style_of.iter().find(|(f, s, _)| *f == key.0 && *s == key.1) {
                Some((_, _, idx)) => *idx,
                None => {
                    let data = fonts.get(&g.font).ok_or_else(|| {
                        PixlError::invalid(
                            "glyphs",
                            format!("no font {:?} in the request's resources", g.font),
                        )
                    })?;
                    let face = data.face()?;
                    let k = g.size_px / f32::from(data.units_per_em());
                    styles.push(GlyphStyle {
                        font: g.font.clone(),
                        size_px: g.size_px,
                        variations: Vec::new(),
                        ascent: f32::from(face.ascender()) * k,
                        descent: -f32::from(face.descender()) * k,
                        line_gap: f32::from(face.line_gap()).max(0.0) * k,
                        hyphen: None,
                    });
                    style_of.push((key.0, key.1, styles.len() - 1));
                    styles.len() - 1
                }
            };
            let s = &styles[style];
            ascent = ascent.max(s.ascent);
            descent = descent.max(s.descent);
            bounds = [
                bounds[0].min(g.origin[0]),
                bounds[1].min(g.origin[1] - s.ascent),
                bounds[2].max(g.origin[0] + g.size_px),
                bounds[3].max(g.origin[1] + s.descent),
            ];
            let cluster: Range<usize> = i * width..(i + 1) * width;
            glyphs.push(Glyph {
                glyph_id: g.glyph_id,
                style,
                advance: 0.0,
                offset: [0.0, 0.0],
                cluster,
                level: 0,
                orientation: GlyphTurn::Upright,
            });
            placed.push(PlacedGlyph {
                glyph: i,
                origin: g.origin,
                rotation_radians: g.rotation_radians,
            });
        }
        let text: String = std::iter::repeat_n(PLACEHOLDER, self.glyphs.len()).collect();
        let lines = if glyphs.is_empty() {
            Vec::new()
        } else {
            vec![LaidLine {
                frame: 0,
                text: 0..text.len(),
                placed: 0..placed.len(),
                bounds,
                baseline: Baseline::Horizontal(self.glyphs[0].origin[1]),
                ascent,
                descent,
                width: bounds[2] - bounds[0],
                rtl: false,
            }]
        };
        Ok(Value::Glyphs(Arc::new(GlyphsValue {
            paragraphs: vec![Paragraph {
                text: 0..text.len(),
                rtl: false,
            }],
            text,
            styles,
            flow: Flow::Horizontal,
            glyphs,
            stage: Stage::Laid(Laid {
                lines,
                placed,
                overflow: Vec::new(),
                contours: OnceLock::new(),
            }),
        })))
    }
}
