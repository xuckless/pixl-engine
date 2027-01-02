//! Glyph outlines as the document's Bézier [`Subpath`]s: the font's own
//! contours (quadratic ones raised to cubic), variations applied, placed by
//! layout.

use std::collections::HashMap;
use std::sync::Arc;

use rustybuzz::ttf_parser::{self, GlyphId};

use super::colour::Affine;
use super::font::{FontData, set_variations};
use super::layout::{Laid, PlacedGlyph};
use super::{GlyphsValue, Stage};
use crate::cancel::Cancel;
use crate::document::{Knot, PathOp, Subpath};
use crate::error::PixlError;

/// One placed glyph's contours, in layout space.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphPath {
    /// Index into `GlyphsValue::glyphs`.
    pub glyph: usize,
    /// Where its outline origin was put (the anchor).
    pub anchor: [f32; 2],
    /// No contours for a space.
    pub subpaths: Vec<Subpath>,
}

pub(super) struct Contours {
    out: Vec<Subpath>,
    knots: Vec<Knot>,
    map: Box<dyn Fn(f32, f32) -> [f32; 2]>,
}

impl Contours {
    pub(super) fn into_subpaths(self) -> Vec<Subpath> {
        self.out
    }
    fn point(&self, x: f32, y: f32) -> [f32; 2] {
        (self.map)(x, y)
    }
    fn cur(&self) -> [f32; 2] {
        self.knots.last().map_or([0.0; 2], |k| k.anchor)
    }
    fn cubic(&mut self, c1: [f32; 2], c2: [f32; 2], p: [f32; 2]) {
        if let Some(k) = self.knots.last_mut() {
            k.out_ctrl = c1;
        }
        self.knots.push(Knot {
            anchor: p,
            in_ctrl: c2,
            out_ctrl: p,
        });
    }
}

impl ttf_parser::OutlineBuilder for Contours {
    fn move_to(&mut self, x: f32, y: f32) {
        self.close();
        let p = self.point(x, y);
        self.knots.push(Knot {
            anchor: p,
            in_ctrl: p,
            out_ctrl: p,
        });
    }
    fn line_to(&mut self, x: f32, y: f32) {
        let (a, p) = (self.cur(), self.point(x, y));
        self.cubic(a, p, p);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (a, q, p) = (self.cur(), self.point(x1, y1), self.point(x, y));
        let lift = |from: [f32; 2]| {
            [
                from[0] + 2.0 / 3.0 * (q[0] - from[0]),
                from[1] + 2.0 / 3.0 * (q[1] - from[1]),
            ]
        };
        self.cubic(lift(a), lift(p), p);
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (c1, c2, p) = (self.point(x1, y1), self.point(x2, y2), self.point(x, y));
        self.cubic(c1, c2, p);
    }
    fn close(&mut self) {
        let mut knots = std::mem::take(&mut self.knots);
        if knots.len() > 1 {
            let first = knots[0];
            if let Some(last) = knots.last().copied()
                && last.anchor == first.anchor
            {
                knots[0].in_ctrl = last.in_ctrl;
                knots.pop();
            }
        }
        if !knots.is_empty() {
            // A glyph's contours are one component filled together (non-zero winding, the
            // font's own directions), so a counter cuts its hole.
            let op = if self.out.is_empty() {
                PathOp::Combine
            } else {
                PathOp::Join
            };
            self.out.push(Subpath {
                closed: true,
                knots,
                op,
            });
        }
    }
}

/// The most knots one call's glyphs may hold in all, about 400 MB of them: a
/// text of a million ordinary glyphs, or sixteen of the busiest a font may
/// have.
const MAX_TEXT_KNOTS: usize = 1 << 24;

/// The knots of `subpaths`.
pub(super) fn knots(subpaths: &[Subpath]) -> usize {
    subpaths.iter().map(|s| s.knots.len()).sum()
}

/// The layout of `g`; refused by `glyphs` when it is only shaped.
fn laid_of(g: &GlyphsValue) -> Result<&Laid, PixlError> {
    match &g.stage {
        Stage::Laid(laid) => Ok(laid),
        Stage::Shaped => Err(PixlError::invalid(
            "glyphs",
            "the glyphs are not laid out yet; connect a TextLayout",
        )),
    }
}

/// `g`'s layout, and how many contours each of its placed glyphs owns, in
/// placed order: counted by outlining them once and kept on the layout.
pub(crate) fn contour_counts<'g>(
    g: &'g GlyphsValue,
    fonts: &HashMap<String, Arc<FontData>>,
    cancel: Cancel<'_>,
) -> Result<(&'g Laid, &'g [usize]), PixlError> {
    let laid = laid_of(g)?;
    if let Some(counts) = laid.contours.0.get() {
        return Ok((laid, counts));
    }
    let made: Box<[usize]> = placed_paths(g, fonts, cancel)?
        .iter()
        .map(|p| p.subpaths.len())
        .collect();
    Ok((laid, laid.contours.0.get_or_init(|| made)))
}

/// Each placed glyph of a laid value with its opened face (variations
/// applied), glyph and style, mapped by `each` into one result, in placed
/// order. `each` also says how many knots its result holds. Cancel is
/// checked between glyphs.
pub(super) fn each_placed<'f, T>(
    g: &GlyphsValue,
    fonts: &'f HashMap<String, Arc<FontData>>,
    cancel: Cancel<'_>,
    mut each: impl FnMut(
        &PlacedGlyph,
        &ttf_parser::Face<'f>,
        &super::Glyph,
        &super::GlyphStyle,
    ) -> Result<(T, usize), PixlError>,
) -> Result<Vec<T>, PixlError> {
    let laid = laid_of(g)?;
    let mut faces: Vec<Option<ttf_parser::Face<'f>>> = (0..g.styles.len()).map(|_| None).collect();
    let mut out = Vec::with_capacity(laid.placed.len());
    let mut held = 0usize;
    for placed in &laid.placed {
        cancel.check("glyphs")?;
        let gl = &g.glyphs[placed.glyph];
        let style = &g.styles[gl.style];
        if faces[gl.style].is_none() {
            let data = fonts.get(&style.font).ok_or_else(|| {
                PixlError::invalid(
                    "glyphs",
                    format!("no font {:?} in the request's resources", style.font),
                )
            })?;
            let mut f = data.face()?;
            set_variations(&mut f, &style.variations);
            faces[gl.style] = Some(f);
        }
        let Some(face) = faces[gl.style].as_ref() else {
            return Err(PixlError::invariant("glyphs", "a face was not opened"));
        };
        let (made, knots) = each(placed, face, gl, style)?;
        held = held.saturating_add(knots);
        if held > MAX_TEXT_KNOTS {
            return Err(PixlError::invalid(
                "glyphs",
                format!(
                    "their outlines hold more than {MAX_TEXT_KNOTS} knots; draw less text at once"
                ),
            ));
        }
        out.push(made);
    }
    Ok(out)
}

/// A glyph's contours through `build`; none for a space, which is no error.
pub(super) fn outline_of(
    face: &ttf_parser::Face<'_>,
    id: GlyphId,
    mut build: Contours,
) -> Vec<Subpath> {
    let _ = face.outline_glyph(id, &mut build);
    ttf_parser::OutlineBuilder::close(&mut build);
    build.into_subpaths()
}

/// A builder taking font units, through `own`, to layout space for one placed
/// glyph.
pub(super) fn contours_for(
    face: &ttf_parser::Face<'_>,
    style: &super::GlyphStyle,
    placed: &PlacedGlyph,
    own: Affine,
) -> Contours {
    let k = style.size_px / f32::from(face.units_per_em());
    let (o, (sn, c)) = (placed.origin, placed.rotation_radians.sin_cos());
    let own = own.map(|v| v as f32);
    Contours {
        out: Vec::new(),
        knots: Vec::new(),
        map: Box::new(move |x, y| {
            let (x, y) = (
                own[0] * x + own[2] * y + own[4],
                own[1] * x + own[3] * y + own[5],
            );
            let (lx, ly) = (x * k, -y * k);
            [o[0] + lx * c - ly * sn, o[1] + lx * sn + ly * c]
        }),
    }
}

fn is_colour(face: &ttf_parser::Face<'_>, id: GlyphId) -> bool {
    face.is_color_glyph(id)
        || face.glyph_raster_image(id, u16::MAX).is_some()
        || face.glyph_svg_image(id).is_some()
}

/// The contours of every placed glyph of a laid value, in placed order.
/// A colour glyph (COLR, bitmap or SVG) is refused by `glyphs`: only
/// monochrome outlines are made here ([`super::color::placed_colour`] has the rest).
pub fn placed_paths(
    g: &GlyphsValue,
    fonts: &HashMap<String, Arc<FontData>>,
    cancel: Cancel<'_>,
) -> Result<Vec<GlyphPath>, PixlError> {
    each_placed(g, fonts, cancel, |placed, face, gl, style| {
        let id = GlyphId(gl.glyph_id);
        if is_colour(face, id) {
            return Err(PixlError::invalid(
                "glyphs",
                format!(
                    "{:?} in font {:?} is a colour glyph (COLR, bitmap or SVG); only monochrome outlines are made (GlyphColourLayers paints it)",
                    &g.text[gl.cluster.clone()],
                    style.font
                ),
            ));
        }
        let build = contours_for(face, style, placed, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let subpaths = outline_of(face, id, build);
        let held = knots(&subpaths);
        let path = GlyphPath {
            glyph: placed.glyph,
            anchor: placed.origin,
            subpaths,
        };
        Ok((path, held))
    })
}
