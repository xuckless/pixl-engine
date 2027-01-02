//! Canvas expansion (outpainting geometry): make a graph's canvas bigger and
//! move everything already on it by the margins, so the new area is empty for
//! whatever the caller puts there next (a generative fill model they supply,
//! a classical fill, or nothing). This module moves geometry only: it runs no
//! model, fills nothing and touches no sample but a raster mask plane, so it
//! takes no thread count.
//!
//! - [`expand_canvas_edits`] is the edits; [`on_graph`] states what moves, by
//!   node kind, and what is refused.
//! - [`margin_mask`] (as plane nodes,
//!   [`margin_mask_nodes`](crate::graph::lower::document::margin_mask_nodes))
//!   selects exactly the new area: composite a fill's answer through it and
//!   the old pixels stay bit-identical. The model-free fill is a retouch
//!   [`RetouchStep::Fill`](crate::retouch::RetouchStep::Fill) over the same
//!   area; a model's is [`RetouchStep::Remove`](crate::retouch::RetouchStep::Remove).
//!
//! A raster mask's plane is re-embedded: decoded, resized to the new frame's
//! aspect at its own scale and placed at the margins over zero ("not
//! selected"), the same depth, as in-memory PNG bytes. A depth plane is
//! refused: no "no depth" sample exists to fill the margins with.

use crate::color::grade::{GradeLayer, GradeOp};
use crate::color::mask::{
    BrushStrokes, Contour, Feather, Mask, MaskMode, MaskShape, Point, Polygon, RasterMask,
    RasterRef, Refine,
};
use crate::color::mask_run;
use crate::document::{VectorPaint, VectorPath};
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::metadata::Meta;
use crate::request::{Depth, PngCompression, PngFilter};

/// The new canvas area around the old picture, in pixels on each side.
/// Every side is `≥ 0` (they are counts); at least one must be greater
/// than 0 for an expansion — an all-zero value expands nothing and is
/// refused by [`expand_canvas_edits`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Margins {
    /// Pixels added on the left.
    pub left: u32,
    /// Pixels added at the top.
    pub top: u32,
    /// Pixels added on the right.
    pub right: u32,
    /// Pixels added at the bottom.
    pub bottom: u32,
}

impl Margins {
    fn total_x(self) -> u64 {
        u64::from(self.left) + u64::from(self.right)
    }

    fn total_y(self) -> u64 {
        u64::from(self.top) + u64::from(self.bottom)
    }

    fn is_zero(self) -> bool {
        self.total_x() == 0 && self.total_y() == 0
    }

    fn validate(self, field: &str) -> Result<(), PixlError> {
        if self.is_zero() {
            return Err(PixlError::invalid(
                field,
                "every margin is 0, so the canvas would not grow — state at least one margin greater than 0, or do not expand",
            ));
        }
        Ok(())
    }
}

/// Everything one expansion needs to know about the two frames.
#[derive(Clone, Copy)]
struct Ctx {
    old_w: u32,
    old_h: u32,
    new_w: u32,
    new_h: u32,
    left: u32,
    top: u32,
    limits: Option<Limits>,
}

impl Ctx {
    /// `old_w` as an `f64`, the arithmetic every fraction conversion runs in.
    fn ow(self) -> f64 {
        f64::from(self.old_w)
    }

    fn oh(self) -> f64 {
        f64::from(self.old_h)
    }

    /// A fraction of the old frame's width, at the same pixel in the new
    /// frame: `(f × old_w + left) / new_w`.
    fn fx(self, f: f32) -> f32 {
        ((f64::from(f) * self.ow() + f64::from(self.left)) / f64::from(self.new_w)) as f32
    }

    /// As [`Ctx::fx`], on the height axis.
    fn fy(self, f: f32) -> f32 {
        ((f64::from(f) * self.oh() + f64::from(self.top)) / f64::from(self.new_h)) as f32
    }

    fn point(self, p: Point) -> Point {
        Point {
            x: self.fx(p.x),
            y: self.fy(p.y),
        }
    }

    /// The factor that keeps a shorter-side fraction at the same pixel
    /// size: `old_shorter / new_shorter` (≤ 1 under expansion).
    fn shorter_ratio(self) -> f32 {
        (self.old_w.min(self.old_h) as f64 / self.new_w.min(self.new_h) as f64) as f32
    }

    fn shorter(self, v: f32) -> f32 {
        v * self.shorter_ratio()
    }
}

/// The mask that selects exactly the area [`expand_canvas_edits`] added:
/// everything in the new frame except the old picture's rectangle, which
/// sits at (`margins.left`, `margins.top`) with the old size. Built as
/// `Add` the whole new frame, then `Subtract` the old rectangle; it needs
/// no colour space (polygons read no pixels), carries no edge controls,
/// and is not inverted: 1 in the margins, 0 inside the old picture.
/// Compositing a layer through it touches the
/// margins only — use it to lay a fill model's answer over the expanded
/// area while the old pixels stay bit-identical.
///
/// `old_width`/`old_height` are the pre-expansion dimensions, each at
/// least 1; the new frame they are fractions of is
/// `old + left + right` by `old + top + bottom`.
pub fn margin_mask(old_width: u32, old_height: u32, margins: Margins) -> Mask {
    let new_w = f64::from(old_width) + margins.total_x() as f64;
    let new_h = f64::from(old_height) + margins.total_y() as f64;
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64| Polygon {
        contours: vec![Contour {
            points: vec![
                Point {
                    x: x0 as f32,
                    y: y0 as f32,
                },
                Point {
                    x: x1 as f32,
                    y: y0 as f32,
                },
                Point {
                    x: x1 as f32,
                    y: y1 as f32,
                },
                Point {
                    x: x0 as f32,
                    y: y1 as f32,
                },
            ],
        }],
        fill_rule: crate::color::mask::FillRule::NonZero,
    };
    let component = |shape: MaskShape, mode: MaskMode| crate::color::mask::MaskComponent {
        shape,
        mode,
        opacity: 1.0,
        invert: false,
        feather: Feather::NONE,
        refine: None,
        smooth: 0.0,
        contrast: 0.0,
        shift: 0.0,
    };
    Mask {
        components: vec![
            component(MaskShape::Polygon(rect(0.0, 0.0, 1.0, 1.0)), MaskMode::Add),
            component(
                MaskShape::Polygon(rect(
                    f64::from(margins.left) / new_w,
                    f64::from(margins.top) / new_h,
                    (f64::from(margins.left) + f64::from(old_width)) / new_w,
                    (f64::from(margins.top) + f64::from(old_height)) / new_h,
                )),
                MaskMode::Subtract,
            ),
        ],
        edge: None,
        invert: false,
        space: None,
    }
}

// ── Layers ───────────────────────────────────────────────────────────────────

fn finite2(field: impl std::fmt::Display, v: [f32; 2]) -> Result<(), PixlError> {
    for (i, x) in v.iter().enumerate() {
        if !x.is_finite() {
            return Err(PixlError::invalid(
                &format!("{field}[{i}]"),
                format!("must be finite, got {x}"),
            ));
        }
    }
    Ok(())
}

/// A layer-space point moved by the margins, in pixels.
fn move_pt(p: &mut [f32; 2], ctx: &Ctx, field: &str) -> Result<(), PixlError> {
    p[0] += ctx.left as f32;
    p[1] += ctx.top as f32;
    finite2(field, *p)
}

fn shift_path(path: &mut VectorPath, ctx: &Ctx, field: &str) -> Result<(), PixlError> {
    for (si, sp) in path.subpaths.iter_mut().enumerate() {
        for (ki, k) in sp.knots.iter_mut().enumerate() {
            let kf = format!("{field}.subpaths[{si}].knots[{ki}]");
            move_pt(&mut k.anchor, ctx, &format!("{kf}.anchor"))?;
            move_pt(&mut k.in_ctrl, ctx, &format!("{kf}.in_ctrl"))?;
            move_pt(&mut k.out_ctrl, ctx, &format!("{kf}.out_ctrl"))?;
        }
    }
    Ok(())
}

fn shift_paint(paint: &mut VectorPaint, ctx: &Ctx, field: &str) -> Result<(), PixlError> {
    match paint {
        VectorPaint::Solid(_) | VectorPaint::Pattern { .. } => Ok(()),
        VectorPaint::LinearGradient { start, end, .. } => {
            move_pt(start, ctx, &format!("{field}.start"))?;
            move_pt(end, ctx, &format!("{field}.end"))
        }
        VectorPaint::RadialGradient { centre, .. } => {
            move_pt(centre, ctx, &format!("{field}.centre"))
        }
    }
}

/// Brush dabs, frame fractions on the document frame: centres move with
/// the margins and renormalise, radii keep their pixel size.
fn shift_strokes(strokes: &mut BrushStrokes, ctx: &Ctx) -> Result<(), PixlError> {
    for stroke in &mut strokes.strokes {
        for dab in &mut stroke.dabs {
            dab.x = ctx.fx(dab.x);
            dab.y = ctx.fy(dab.y);
            dab.radius = ctx.shorter(dab.radius);
        }
    }
    Ok(())
}

// ── Grades (an adjustment layer's insides) ───────────────────────────────────

fn shift_grade_layer(gl: &mut GradeLayer, field: &str, ctx: &Ctx) -> Result<(), PixlError> {
    if let Some(mask) = &mut gl.mask {
        shift_mask(mask, &format!("{field}.mask"), ctx)?;
    }
    for (si, stage) in gl.stages.iter_mut().enumerate() {
        for (oi, op) in stage.ops.iter_mut().enumerate() {
            shift_op(op, &format!("{field}.stages[{si}].ops[{oi}]"), ctx)?;
        }
    }
    Ok(())
}

fn shift_op(op: &mut GradeOp, field: &str, ctx: &Ctx) -> Result<(), PixlError> {
    match op {
        GradeOp::Masked { mask, ops, .. } => {
            shift_mask(mask, &format!("{field}.mask"), ctx)?;
            for (i, sub) in ops.iter_mut().enumerate() {
                shift_op(sub, &format!("{field}.ops[{i}]"), ctx)?;
            }
            Ok(())
        }
        GradeOp::Vignette(v) => {
            // Placed in normalised frame coordinates, like a polygon: the
            // centre moves and renormalises, the half-extents keep their
            // pixel size on each axis.
            v.centre = ctx.point(v.centre);
            v.half_size.x = (f64::from(v.half_size.x) * ctx.ow() / f64::from(ctx.new_w)) as f32;
            v.half_size.y = (f64::from(v.half_size.y) * ctx.oh() / f64::from(ctx.new_h)) as f32;
            Ok(())
        }
        GradeOp::Defringe(d) => {
            // The one op parameter stated like a mask's edge key: a
            // shorter-side fraction, rescaled to its pixel size and
            // refused below its stated minimum rather than clamped.
            d.edges.sigma = ctx.shorter(d.edges.sigma);
            if !(0.0001..=0.05).contains(&d.edges.sigma) {
                return Err(PixlError::invalid(
                    &format!("{field}.edges.sigma"),
                    format!(
                        "expansion rescales this shorter-side fraction to keep its pixel size, giving {}, below the 0.0001 minimum — state a larger sigma or smaller margins",
                        d.edges.sigma
                    ),
                ));
            }
            Ok(())
        }
        // Every other op states colours, curves, pixel radii or strengths.
        // A pixel radius keeps its pixels on the new frame by staying as
        // stated; colours and curves have no geometry to move.
        GradeOp::Lut { .. }
        | GradeOp::Primary { .. }
        | GradeOp::LumaPrimary { .. }
        | GradeOp::Qualifier { .. }
        | GradeOp::Tone { .. }
        | GradeOp::WhiteBalance { .. }
        | GradeOp::GainBalance { .. }
        | GradeOp::Vibrance { .. }
        | GradeOp::Curves { .. }
        | GradeOp::ParametricCurve { .. }
        | GradeOp::HslBands { .. }
        | GradeOp::PerceptualHsl { .. }
        | GradeOp::Cdl { .. }
        | GradeOp::Denoise { .. }
        | GradeOp::Sharpen { .. }
        | GradeOp::LocalContrast { .. }
        | GradeOp::Dehaze { .. }
        | GradeOp::Grain { .. }
        | GradeOp::Halation { .. }
        | GradeOp::Bloom { .. }
        | GradeOp::Density { .. }
        | GradeOp::Levels { .. }
        | GradeOp::Threshold { .. }
        | GradeOp::Posterize { .. }
        | GradeOp::GradientMap { .. }
        | GradeOp::SelectiveColour { .. }
        | GradeOp::GaussianBlur { .. }
        | GradeOp::MotionBlur { .. }
        | GradeOp::HighPass { .. }
        | GradeOp::ColourGrade { .. }
        | GradeOp::LogWheels { .. }
        | GradeOp::ChannelMixer { .. }
        | GradeOp::AddColour { .. }
        | GradeOp::Fill { .. } => Ok(()),
    }
}

// ── Masks ────────────────────────────────────────────────────────────────────

fn shift_refine(r: &mut Refine, ctx: &Ctx) {
    match r {
        Refine::Guided(g) => g.radius = ctx.shorter(g.radius),
        Refine::EdgeSnap(s) => s.distance = ctx.shorter(s.distance),
        Refine::BilateralSolver(s) => s.sigma_spatial = ctx.shorter(s.sigma_spatial),
        Refine::Matting(m) => m.band = ctx.shorter(m.band),
    }
}

/// Reframe one mask from the old frame to the new one (module docs). The
/// shifted mask is validated under its own field path before it returns,
/// so a quantity rescaled below its type's bound — or a component the old
/// frame already stated invalidly — refuses expansion by name here rather
/// than handing back a graph the render would refuse.
fn shift_mask(mask: &mut Mask, field: &str, ctx: &Ctx) -> Result<(), PixlError> {
    for (i, comp) in mask.components.iter_mut().enumerate() {
        let cf = format!("{field}.components[{i}]");
        comp.feather.radius = ctx.shorter(comp.feather.radius);
        comp.smooth = ctx.shorter(comp.smooth);
        comp.shift = ctx.shorter(comp.shift);
        if let Some(r) = &mut comp.refine {
            shift_refine(r, ctx);
        }
        match &mut comp.shape {
            MaskShape::Polygon(p) => {
                for contour in &mut p.contours {
                    for pt in &mut contour.points {
                        *pt = ctx.point(*pt);
                    }
                }
            }
            // Colour keys read the pixels wherever they now sit.
            MaskShape::Range(_) => {}
            MaskShape::Wand(w) => {
                w.seed[0] = ctx.fx(w.seed[0]);
                w.seed[1] = ctx.fy(w.seed[1]);
            }
            MaskShape::Raster(r) => {
                reembed_raster(r, &format!("{cf}.shape.Raster"), ctx)?;
            }
            MaskShape::Edges(e) => {
                e.sigma = ctx.shorter(e.sigma);
            }
            MaskShape::LinearGradient(g) => {
                g.from = ctx.point(g.from);
                g.to = ctx.point(g.to);
            }
            MaskShape::RadialGradient(g) => {
                g.centre = ctx.point(g.centre);
                g.radii.x = ctx.shorter(g.radii.x);
                g.radii.y = ctx.shorter(g.radii.y);
            }
            MaskShape::BidirectionalGradient(g) => {
                g.from = ctx.point(g.from);
                g.centre = ctx.point(g.centre);
                g.to = ctx.point(g.to);
            }
            MaskShape::DepthRange(_) => {
                return Err(PixlError::invalid(
                    &format!("{cf}.shape.DepthRange"),
                    "a depth plane has no sample for 'no depth', so no value filled into the new margins is guaranteed to fall outside near..far — remove this component, or replace it with a Raster mask of coverage you expanded yourself",
                ));
            }
            MaskShape::Strokes(s) => {
                shift_strokes(s, ctx)?;
            }
        }
    }
    if let Some(e) = &mut mask.edge {
        e.grow = ctx.shorter(e.grow);
        e.smooth = ctx.shorter(e.smooth);
        e.feather.radius = ctx.shorter(e.feather.radius);
        e.shift = ctx.shorter(e.shift);
        if let Some(r) = &mut e.refine {
            shift_refine(r, ctx);
        }
    }
    mask.validate(field, false)
}

/// Re-embed a raster mask's plane into the new frame (module docs): same
/// depth, zero outside the placed old rectangle, in-memory PNG bytes.
fn reembed_raster(r: &mut RasterMask, field: &str, ctx: &Ctx) -> Result<(), PixlError> {
    let cap = Cap::new(ctx.limits.as_ref(), field);
    let (img, _) = mask_run::read_raster_image(&r.source, field, cap)?;
    if img.channels != 1 {
        return Err(PixlError::invalid(
            field,
            format!(
                "a raster mask is one grey plane, and this one has {} channels — restate its source as an 8- or 16-bit greyscale image, then expand again",
                img.channels
            ),
        ));
    }
    // F32 was refused by the read; the match keeps the refusal total.
    let max_code = match img.depth {
        Depth::Eight => 255.0,
        Depth::Sixteen => 65535.0,
        Depth::F32 => {
            return Err(PixlError::invalid(
                field,
                "a raster mask plane is 8- or 16-bit integers — restate its source at 8 or 16 bits, then expand again",
            ));
        }
    };
    let depth_bytes = img.depth.bytes();
    let sample = |x: usize, y: usize| -> f64 {
        let k = y * img.width as usize + x;
        match img.depth {
            Depth::Eight => f64::from(img.data[k]),
            Depth::Sixteen => {
                let b = &img.data[k * 2..k * 2 + 2];
                f64::from(u16::from_ne_bytes([b[0], b[1]]))
            }
            Depth::F32 => 0.0,
        }
    };

    // The plane at the new frame's aspect, at its own scale: its pixel
    // size in frame pixels is unchanged on each axis, rounded to whole
    // plane pixels (the aspect tolerance the mask plan states covers the
    // rounding, and is checked below).
    let new_pw = ((f64::from(img.width) * f64::from(ctx.new_w) / ctx.ow()).round() as u32).max(1);
    let new_ph = ((f64::from(img.height) * f64::from(ctx.new_h) / ctx.oh()).round() as u32).max(1);
    cap.check(u64::from(new_pw), u64::from(new_ph))?;
    mask_run::check_aspect_ref(
        new_pw,
        new_ph,
        ctx.new_w,
        ctx.new_h,
        &format!("{field}.source"),
    )?;

    let pw = f64::from(img.width);
    let ph = f64::from(img.height);
    let mut data = vec![0u8; new_pw as usize * new_ph as usize * depth_bytes];
    for y in 0..new_ph as usize {
        // The new plane pixel's centre in old-frame pixels, margins removed.
        let oy = (y as f64 + 0.5) * f64::from(ctx.new_h) / f64::from(new_ph) - f64::from(ctx.top);
        for x in 0..new_pw as usize {
            let ox =
                (x as f64 + 0.5) * f64::from(ctx.new_w) / f64::from(new_pw) - f64::from(ctx.left);
            let code = if ox < 0.0 || oy < 0.0 || ox >= ctx.ow() || oy >= ctx.oh() {
                0.0
            } else {
                // Bilinear over the old plane's pixel centres.
                let u = (ox * pw / ctx.ow() - 0.5).clamp(0.0, pw - 1.0);
                let v = (oy * ph / ctx.oh() - 0.5).clamp(0.0, ph - 1.0);
                let i0 = u.floor() as usize;
                let j0 = v.floor() as usize;
                let i1 = (i0 + 1).min(img.width as usize - 1);
                let j1 = (j0 + 1).min(img.height as usize - 1);
                let fu = u - i0 as f64;
                let fv = v - j0 as f64;
                let top = sample(i0, j0) * (1.0 - fu) + sample(i1, j0) * fu;
                let bot = sample(i0, j1) * (1.0 - fu) + sample(i1, j1) * fu;
                top * (1.0 - fv) + bot * fv
            };
            let q = code.round().clamp(0.0, max_code);
            let k = (y * new_pw as usize + x) * depth_bytes;
            match img.depth {
                Depth::Eight => data[k] = q as u8,
                Depth::Sixteen => {
                    data[k..k + 2].copy_from_slice(&(q as u16).to_ne_bytes());
                }
                Depth::F32 => {}
            }
        }
    }
    let plane = Image {
        width: new_pw,
        height: new_ph,
        channels: 1,
        depth: img.depth,
        data,
        meta: Meta::default(),
    };
    let bytes = crate::encode::png::encode(
        &plane,
        PngCompression::Fast,
        PngFilter::NoFilter,
        &Meta::default(),
    )?;
    r.source = RasterRef::PngBytes(bytes);
    Ok(())
}

// ── On the graph ─────────────────────────────────────────────────────────────

/// Canvas expansion as edits on a graph.
///
/// [`expand_canvas_edits`] makes the canvas bigger by [`Margins`] and moves
/// everything already on it: the pictures stay at the same pixels relative to
/// the old picture, which now sits at `(left, top)` of the new canvas. What
/// moves, by node kind (a kind not in [`MOVERS`] states no position):
///
/// - **`canvas` fields** become the new size (every document content node).
/// - **Pixel positions** (path knots and gradient points in a vector paint,
///   a gradient fill's `start`/`end`/`centre`, text `at`, a `Solid` or
///   `Crop` rectangle) move by the margins; a `Solid` or `Crop` that covers
///   exactly the old canvas covers the new one.
/// - **Frame fractions** (brush dabs, polygon and gradient mask points, a
///   wand seed, `MaskRect`/`MaskEllipse`) become `(f × old + margin) / new`;
///   **shorter-side fractions** (feather, smooth, shift, grow, edge sigma,
///   refine radii, dab radii) are multiplied by `old_shorter / new_shorter`
///   so they keep their pixel size; a raster mask plane is re-embedded at
///   the margins over zero. The masks, vignettes and defringe edges inside an
///   `Adjustment` or a `GradeOps` move by the same rules.
/// - **`Sprites`** take the new size, and each sprite's place moves by the
///   margins.
/// - **`Shapes`** take the new size; their paths and gradient points move.
/// - **Layer transforms**: a `Transform3` that feeds a `Place`'s `transform`
///   port (and takes no parent) has its `translate` moved by the margins,
///   its keys too when `translate` is animated by keys.
/// - **Pictures at the origin** (`Still`, `RasterImage`) read by anything but
///   a `Place`'s `image` port (or a `Sprites`' `pictures`) get a `Place`
///   through a `Transform3` of the margins inserted before those readers.
/// - **`Subgraph`s** are expanded inside, the same way, except a `TileImage`'s
///   cell (a canvas of its own): the lattice `origin` moves instead.
///
/// Refused by field: a `MaskDepthRange` (a depth plane has no sample for "no
/// depth"; bake a coverage plane and use `MaskRaster`), a `translate`
/// animated by an expression or a driver (an edit would be overridden), a
/// mask whose rescaled quantity falls outside what its type states, margins
/// that are all zero or overflow. The new area is empty for whatever the
/// caller fills it with: [`margin_mask_nodes`](crate::graph::lower::document::margin_mask_nodes)
/// is its selection.
pub mod on_graph {
    use std::collections::HashSet;

    use super::{
        Ctx, Margins, reembed_raster, shift_grade_layer, shift_op, shift_paint, shift_path,
        shift_refine, shift_strokes,
    };
    use crate::error::PixlError;
    use crate::graph::curve::Curve;
    use crate::graph::edit::Edit;
    use crate::graph::nodes::place::Place;
    use crate::graph::nodes::transform3::Transform3;
    use crate::graph::{Graph, Input, Node, NodeKind, Rect, Uid};
    use crate::request::Resampler;

    type Mover = fn(&mut NodeKind, &Ctx) -> Result<(), PixlError>;

    fn canvas(c: &mut [u32; 2], ctx: &Ctx) {
        *c = [ctx.new_w, ctx.new_h];
    }

    fn pt(p: &mut [f32; 2], ctx: &Ctx) {
        p[0] += ctx.left as f32;
        p[1] += ctx.top as f32;
    }

    /// A rectangle covering exactly the old canvas covers the new one; any
    /// other moves by the margins.
    fn rect(r: &mut Rect, ctx: &Ctx) {
        *r = if *r == Rect::new(0, 0, ctx.old_w, ctx.old_h) {
            Rect::new(0, 0, ctx.new_w, ctx.new_h)
        } else {
            Rect::new(
                r.x + i64::from(ctx.left),
                r.y + i64::from(ctx.top),
                r.width,
                r.height,
            )
        };
    }

    fn fraction_pt(p: &mut crate::color::mask::Point, ctx: &Ctx) {
        *p = ctx.point(*p);
    }

    macro_rules! mover {
        ($name:ident, $variant:ident, |$p:ident, $ctx:ident| $body:block) => {
            fn $name(kind: &mut NodeKind, $ctx: &Ctx) -> Result<(), PixlError> {
                let NodeKind::$variant($p) = kind else {
                    return Ok(());
                };
                $body
                Ok(())
            }
        };
    }

    mover!(solid, Solid, |p, ctx| { rect(&mut p.rect, ctx) });
    mover!(paint_fill, PaintFill, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_paint(&mut p.paint, ctx, "paint")?;
    });
    // The cell keeps its own canvas (`expanded` leaves it alone); its
    // lattice moves.
    mover!(tile_image, TileImage, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        p.origin[0] += f64::from(ctx.left);
        p.origin[1] += f64::from(ctx.top);
    });
    mover!(plate_proof, PlateProof, |p, ctx| {
        canvas(&mut p.canvas, ctx)
    });
    mover!(glyph_colour_layers, GlyphColourLayers, |p, ctx| {
        canvas(&mut p.canvas, ctx)
    });
    mover!(text_animator_opacity, TextAnimatorOpacity, |p, ctx| {
        canvas(&mut p.canvas, ctx)
    });
    mover!(sequence, Sequence, |p, ctx| { canvas(&mut p.canvas, ctx) });
    mover!(crop, Crop, |p, ctx| { rect(&mut p.rect, ctx) });
    mover!(linear_fill, LinearGradientFill, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        pt(&mut p.start, ctx);
        pt(&mut p.end, ctx);
    });
    mover!(radial_fill, RadialGradientFill, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        pt(&mut p.centre, ctx);
    });
    mover!(ramp_fill, RampFill, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        for row in &mut p.to_ramp {
            row[2] -= row[0] * ctx.left as f32 + row[1] * ctx.top as f32;
        }
    });
    mover!(vector_fill, VectorFill, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_paint(&mut p.paint, ctx, "paint")?;
    });
    mover!(vector_stroke, VectorStroke, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_paint(&mut p.stroke.paint, ctx, "stroke.paint")?;
    });
    mover!(path_literal, PathLiteral, |p, ctx| {
        shift_path(&mut p.path, ctx, "path")?;
    });
    mover!(text_layout, TextLayout, |p, ctx| {
        use crate::graph::nodes::text::text_layout::Frame;
        match &mut p.frame {
            Frame::Point { origin } | Frame::Box { origin, .. } => pt(origin, ctx),
            Frame::Chain { boxes } => boxes.iter_mut().for_each(|b| pt(&mut b.origin, ctx)),
            // Along the path input: the path moves, the offset is arc length.
            Frame::Path { .. } => {}
        }
    });
    mover!(paint_strokes, PaintStrokes, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_strokes(&mut p.strokes, ctx)?;
    });
    mover!(erase_strokes, EraseStrokes, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_strokes(&mut p.strokes, ctx)?;
    });
    mover!(pattern_paint, PatternPaint, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_strokes(&mut p.strokes, ctx)?;
    });
    mover!(smudge, Smudge, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_strokes(&mut p.strokes, ctx)?;
    });
    mover!(mixer, Mixer, |p, ctx| {
        canvas(&mut p.canvas, ctx);
        shift_strokes(&mut p.strokes, ctx)?;
    });
    mover!(mask_rect, MaskRect, |p, ctx| {
        (p.x0, p.x1) = (ctx.fx(p.x0), ctx.fx(p.x1));
        (p.y0, p.y1) = (ctx.fy(p.y0), ctx.fy(p.y1));
    });
    mover!(mask_ellipse, MaskEllipse, |p, ctx| {
        fraction_pt(&mut p.centre, ctx);
        p.radii.x = ctx.shorter(p.radii.x);
        p.radii.y = ctx.shorter(p.radii.y);
    });
    mover!(mask_polygon, MaskPolygon, |p, ctx| {
        for c in &mut p.polygon.contours {
            c.points.iter_mut().for_each(|q| fraction_pt(q, ctx));
        }
    });
    mover!(mask_linear, MaskLinearGradient, |p, ctx| {
        fraction_pt(&mut p.gradient.from, ctx);
        fraction_pt(&mut p.gradient.to, ctx);
    });
    mover!(mask_bidirectional, MaskBidirectionalGradient, |p, ctx| {
        fraction_pt(&mut p.gradient.from, ctx);
        fraction_pt(&mut p.gradient.centre, ctx);
        fraction_pt(&mut p.gradient.to, ctx);
    });
    mover!(mask_radial, MaskRadialGradient, |p, ctx| {
        fraction_pt(&mut p.gradient.centre, ctx);
        p.gradient.radii.x = ctx.shorter(p.gradient.radii.x);
        p.gradient.radii.y = ctx.shorter(p.gradient.radii.y);
    });
    mover!(mask_strokes, MaskStrokes, |p, ctx| {
        shift_strokes(&mut p.strokes, ctx)?;
    });
    mover!(mask_wand, MaskWand, |p, ctx| {
        p.key.seed = [ctx.fx(p.key.seed[0]), ctx.fy(p.key.seed[1])];
    });
    mover!(mask_edges, MaskEdges, |p, ctx| {
        p.key.sigma = ctx.shorter(p.key.sigma)
    });
    mover!(mask_raster, MaskRaster, |p, ctx| {
        reembed_raster(&mut p.raster, "raster", ctx)?;
    });
    fn mask_depth(kind: &mut NodeKind, _ctx: &Ctx) -> Result<(), PixlError> {
        let NodeKind::MaskDepthRange(_) = kind else {
            return Ok(());
        };
        Err(PixlError::invalid(
            "MaskDepthRange",
            "a depth plane has no sample for 'no depth', so no value filled into the new margins is guaranteed to fall outside near..far — remove this node, or replace it with a MaskRaster of coverage you expanded yourself",
        ))
    }
    mover!(plane_grow, PlaneGrow, |p, ctx| {
        p.grow = ctx.shorter(p.grow)
    });
    mover!(plane_smooth, PlaneSmooth, |p, ctx| {
        p.smooth = ctx.shorter(p.smooth)
    });
    mover!(plane_shift, PlaneShift, |p, ctx| {
        p.shift = ctx.shorter(p.shift)
    });
    mover!(plane_feather, PlaneFeather, |p, ctx| {
        p.feather.radius = ctx.shorter(p.feather.radius)
    });
    mover!(plane_refine, PlaneRefine, |p, ctx| {
        shift_refine(&mut p.refine, ctx)
    });
    mover!(adjustment, Adjustment, |p, ctx| {
        shift_grade_layer(&mut p.layer, "layer", ctx)?;
    });
    mover!(grade_ops, GradeOps, |p, ctx| {
        for (i, op) in p.ops.iter_mut().enumerate() {
            shift_op(op, &format!("ops[{i}]"), ctx)?;
        }
    });

    // Its pictures keep their own canvases; what moves is where they are laid.
    mover!(sprites, Sprites, |p, ctx| {
        (p.width, p.height) = (ctx.new_w, ctx.new_h);
        for s in &mut p.sprites {
            s.transform[4] += f64::from(ctx.left);
            s.transform[5] += f64::from(ctx.top);
        }
    });

    mover!(shapes, Shapes, |p, ctx| {
        (p.width, p.height) = (ctx.new_w, ctx.new_h);
        for (i, s) in p.shapes.iter_mut().enumerate() {
            shift_path(&mut s.path, ctx, &format!("shapes[{i}].path"))?;
            if let Some(fill) = &mut s.fill {
                shift_paint(fill, ctx, &format!("shapes[{i}].fill"))?;
            }
            if let Some(stroke) = &mut s.stroke {
                shift_paint(&mut stroke.paint, ctx, &format!("shapes[{i}].stroke.paint"))?;
            }
        }
    });

    /// Every node kind that states a position, and what moves it.
    const MOVERS: &[(&str, Mover)] = &[
        ("Solid", solid),
        ("Sprites", sprites),
        ("Shapes", shapes),
        ("PaintFill", paint_fill),
        ("TileImage", tile_image),
        ("PlateProof", plate_proof),
        ("GlyphColourLayers", glyph_colour_layers),
        ("TextAnimatorOpacity", text_animator_opacity),
        ("Sequence", sequence),
        ("Crop", crop),
        ("LinearGradientFill", linear_fill),
        ("RadialGradientFill", radial_fill),
        ("RampFill", ramp_fill),
        ("VectorFill", vector_fill),
        ("VectorStroke", vector_stroke),
        ("PathLiteral", path_literal),
        ("TextLayout", text_layout),
        ("PaintStrokes", paint_strokes),
        ("EraseStrokes", erase_strokes),
        ("PatternPaint", pattern_paint),
        ("Smudge", smudge),
        ("Mixer", mixer),
        ("MaskRect", mask_rect),
        ("MaskEllipse", mask_ellipse),
        ("MaskPolygon", mask_polygon),
        ("MaskLinearGradient", mask_linear),
        ("MaskBidirectionalGradient", mask_bidirectional),
        ("MaskRadialGradient", mask_radial),
        ("MaskStrokes", mask_strokes),
        ("MaskWand", mask_wand),
        ("MaskEdges", mask_edges),
        ("MaskRaster", mask_raster),
        ("MaskDepthRange", mask_depth),
        ("PlaneGrow", plane_grow),
        ("PlaneSmooth", plane_smooth),
        ("PlaneShift", plane_shift),
        ("PlaneFeather", plane_feather),
        ("PlaneRefine", plane_refine),
        ("Adjustment", adjustment),
        ("GradeOps", grade_ops),
    ];

    /// The kinds that are a picture at the canvas origin.
    const ORIGIN_PICTURES: &[&str] = &["Still", "RasterImage"];

    /// A curve of one `translate` component shifted by `by`.
    fn shift_curve(curve: &mut Curve, by: f64, field: &str) -> Result<(), PixlError> {
        match curve {
            Curve::Constant(v) => *v += by,
            Curve::Keys(keys) => keys.iter_mut().for_each(|k| k.value += by),
            Curve::Expr { .. } | Curve::Driven(_) => {
                return Err(PixlError::invalid(
                    field,
                    "an expression or driver animates this position; an edit would be overridden — bake it to keys first",
                ));
            }
        }
        Ok(())
    }

    fn expanded(graph: &Graph, ctx: &Ctx) -> Result<Graph, PixlError> {
        let mut g = graph.clone();
        // A tile's cell is drawn on a canvas of its own: nothing in it moves.
        let cells: HashSet<Uid> = g
            .nodes
            .iter()
            .filter(|n| matches!(*n.kind, NodeKind::TileImage(_)))
            .flat_map(|n| n.inputs.iter().map(|i| i.from))
            .collect();
        for node in &mut g.nodes {
            let name = node.kind.name();
            if let Some((_, mover)) = MOVERS.iter().find(|(n, _)| *n == name) {
                mover(&mut node.kind, ctx)
                    .map_err(|e| crate::graph::under(e, &format!("nodes[{}]", node.uid)))?;
            }
            // A look before the `&mut`: taking one drops what the node has
            // written.
            if matches!(*node.kind, NodeKind::Subgraph(_))
                && !cells.contains(&node.uid)
                && let NodeKind::Subgraph(sub) = &mut *node.kind
            {
                *sub.graph = expanded(&sub.graph, ctx)
                    .map_err(|e| crate::graph::under(e, &format!("nodes[{}].graph", node.uid)))?;
            }
        }
        // Layer transforms: the Transform3 behind a Place.
        let transforms: HashSet<Uid> = g
            .nodes
            .iter()
            .filter(|n| matches!(*n.kind, NodeKind::Place(_)))
            .flat_map(|n| {
                n.inputs
                    .iter()
                    .filter(|i| i.port == "transform")
                    .map(|i| i.from)
            })
            .collect();
        for node in g.nodes.iter_mut().filter(|n| transforms.contains(&n.uid)) {
            if let NodeKind::Transform3(t) = &mut *node.kind
                && node.inputs.is_empty()
            {
                for (axis, by) in [(0usize, ctx.left), (1, ctx.top)] {
                    let by = f64::from(by);
                    let path = format!("/translate/{axis}");
                    // A curve's value replaces the leaf: it carries the margin.
                    match node.curves.iter_mut().find(|c| c.path == path) {
                        Some(c) => {
                            shift_curve(&mut c.curve, by, &format!("nodes[{}].curves", node.uid))?
                        }
                        None => t.translate[axis] += by,
                    }
                }
            }
        }
        // Origin pictures read by anything but a Place's `image` port (or a
        // Sprites' `pictures`, drawn in their own pixels).
        let origin: Vec<Uid> = g
            .nodes
            .iter()
            .filter(|n| ORIGIN_PICTURES.contains(&n.kind.name()))
            .map(|n| n.uid)
            .collect();
        for from in origin {
            let loose = |n: &Node| {
                n.inputs.iter().any(|i| i.from == from)
                    && !n.inputs.iter().filter(|i| i.from == from).all(|i| {
                        matches!(
                            (&*n.kind, i.port.as_str()),
                            (NodeKind::Place(_) | NodeKind::TileImage(_), "image")
                                | (NodeKind::Sprites(_), "pictures")
                        )
                    })
            };
            if !g.nodes.iter().any(loose) && !g.outputs.iter().any(|o| o.from == from) {
                continue;
            }
            let (t, p) = (
                Uid::derive(from, "expand/transform"),
                Uid::derive(from, "expand/place"),
            );
            let readers: Vec<usize> = (0..g.nodes.len()).filter(|&i| loose(&g.nodes[i])).collect();
            for i in readers {
                for e in g.nodes[i].inputs.iter_mut().filter(|e| e.from == from) {
                    e.from = p;
                }
            }
            for o in g.outputs.iter_mut().filter(|o| o.from == from) {
                o.from = p;
            }
            let at = g.nodes.len();
            g.nodes.insert(
                at,
                Node {
                    uid: t,
                    name: "expand/transform".to_string(),
                    kind: NodeKind::Transform3(Transform3 {
                        translate: [f64::from(ctx.left), f64::from(ctx.top), 0.0],
                        rotate: [0.0; 3],
                        scale: [1.0; 3],
                        anchor: [0.0; 3],
                    })
                    .into(),
                    curves: Vec::new(),
                    inputs: Vec::new(),
                },
            );
            g.nodes.insert(
                at + 1,
                Node {
                    uid: p,
                    name: "expand/place".to_string(),
                    kind: NodeKind::Place(Place {
                        resampler: Resampler::Nearest,
                    })
                    .into(),
                    curves: Vec::new(),
                    inputs: vec![
                        Input {
                            port: "image".to_string(),
                            from,
                        },
                        Input {
                            port: "transform".to_string(),
                            from: t,
                        },
                    ],
                },
            );
        }
        Ok(g)
    }

    /// The edits that expand `graph`'s canvas by `margins` from
    /// `old_canvas` (see the module docs for what moves). Pure: apply with
    /// `apply_edits`; the inverse undoes it.
    pub fn expand_canvas_edits(
        graph: &Graph,
        old_canvas: [u32; 2],
        margins: Margins,
    ) -> Result<Vec<Edit>, PixlError> {
        if old_canvas[0] == 0 || old_canvas[1] == 0 {
            return Err(PixlError::invalid("old_canvas", "must be at least 1 × 1"));
        }
        margins.validate("margins")?;
        let new_w = u64::from(old_canvas[0]) + margins.total_x();
        let new_h = u64::from(old_canvas[1]) + margins.total_y();
        let (Ok(new_w), Ok(new_h)) = (u32::try_from(new_w), u32::try_from(new_h)) else {
            return Err(PixlError::invalid(
                "margins",
                "the expanded canvas passes the largest representable dimension — shrink the margins",
            ));
        };
        let ctx = Ctx {
            old_w: old_canvas[0],
            old_h: old_canvas[1],
            new_w,
            new_h,
            left: margins.left,
            top: margins.top,
            limits: None,
        };
        let after = expanded(graph, &ctx)?;
        let mut edits = Vec::new();
        for (index, n) in after.nodes.iter().enumerate() {
            if !graph.nodes.iter().any(|o| o.uid == n.uid) {
                edits.push(Edit::AddNode {
                    node: n.clone(),
                    index,
                });
            }
        }
        for old in &graph.nodes {
            if let Some(new) = after.nodes.iter().find(|n| n.uid == old.uid)
                && new != old
            {
                edits.push(Edit::ReplaceNode {
                    uid: old.uid,
                    node: new.clone(),
                });
            }
        }
        if after.outputs != graph.outputs {
            edits.push(Edit::SetOutputs {
                outputs: after.outputs,
            });
        }
        Ok(edits)
    }

    #[cfg(test)]
    mod tests {
        use super::MOVERS;

        /// Every node that states a `canvas` has a mover: read from the
        /// sources, so a new one cannot be forgotten.
        #[test]
        fn every_node_with_a_canvas_has_a_mover() {
            let mut dirs =
                vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/graph/nodes")];
            let mut found = 0;
            while let Some(dir) = dirs.pop() {
                for entry in std::fs::read_dir(dir).unwrap() {
                    let path = entry.unwrap().path();
                    if path.is_dir() {
                        dirs.push(path);
                        continue;
                    }
                    let text = std::fs::read_to_string(&path).unwrap();
                    let mut name = "";
                    for line in text.lines() {
                        if let Some(rest) = line.strip_prefix("pub struct ") {
                            name = rest.split([' ', '<', '(']).next().unwrap();
                        }
                        if line.trim_start().starts_with("pub canvas: [u32; 2]") {
                            found += 1;
                            assert!(MOVERS.iter().any(|(n, _)| *n == name), "{name}");
                        }
                    }
                }
            }
            assert!(found > 10, "only {found} canvas fields found");
        }
    }
}

pub use on_graph::expand_canvas_edits;
