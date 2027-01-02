//! The mask executor: resolve a [`Mask`] into a plan with every raster already
//! read, decoded and brought to the frame's geometry, then evaluate it into
//! one `f32` coverage plane.
//!
//! The algebra is stated on [`MaskMode`] and the component order on
//! [`MaskComponent`]; this module is the code for those statements. Geometry
//! that the model could not check without knowing the frame — a raster whose
//! aspect does not match, a feather that would need a blur wider than the
//! picture — is checked here, in [`plan`], still before any pixel of the image
//! is touched.
//!
//! Memory: one plane per mask, plus one scratch plane while a component is
//! being combined, plus a 64 K-pixel window when a component keys the pixels.
//! Never a second copy of the image.

use crate::color::grade::{GradeSpace, HslKey};
use crate::color::grade_run::{Ctx, HdrScale, HeldRun, key_weight};
use crate::color::mask::{
    BidirectionalGradient, DepthRange, DepthSource, EdgeKey, Feather, FeatherEdge, LinearGradient,
    Mask, MaskBounds, MaskComponent, MaskEdge, MaskMode, MaskReport, MaskShape, Polygon,
    RadialGradient, Ramp, RasterRef, Refine, RefineGuide, WandKey,
};
use std::sync::Arc;

use crate::color::{ColourSpaceRef, cms, hdr, pixlrgb};
use crate::color::{mask_raster, mask_snap, mask_stroke};
use crate::error::PixlError;
use crate::framing::Window;
use crate::image::Image;
use crate::limits::Cap;
use crate::request::{Depth, Resampler};

/// Pixels transformed at a time when a component keys the pixels. 64 K of RGB
/// `f32` is 768 KB — small enough to stay warm, large enough that the per-call
/// cost of a Little CMS transform disappears.
const KEY_CHUNK: usize = 65_536;

/// A mask with every file read and every plane sized to the frame.
pub struct MaskPlan {
    pub components: Vec<ComponentPlan>,
    /// [`Mask::edge`] resolved, with its report line.
    edge: Option<(EdgePlan, String)>,
    /// [`refine_key`] of the whole mask's edge, when its refine reads the
    /// whole frame (E62).
    edge_key: Option<RefineKey>,
    pub invert: bool,
    /// How to reach the space a keyed component reads, when there is one.
    space: Option<SpacePlan>,
    pub width: u32,
    pub height: u32,
}

pub(crate) struct SpacePlan {
    /// The move into the key's space, built once: analytic for the spaces
    /// PIXL defines, a shared Little CMS transform for a caller's profile.
    /// `None` for the working space itself and for an HDR space.
    pub(crate) into: Option<cms::SpaceMove>,
    /// Set for `Rec2100Pq` / `Rec2100Hlg`: the transfer code and the nits
    /// scale that take the working space into that encoding.
    pub(crate) hdr: Option<(u8, HdrScale)>,
    pub(crate) luma: [f32; 3],
}

impl SpacePlan {
    /// The way into the key's space as the device's move; `None` through
    /// Little CMS.
    pub(crate) fn device_move(&self) -> Option<cms::AnalyticParts> {
        match (&self.into, self.hdr) {
            (Some(m), _) => m.analytic_parts(),
            (None, Some((transfer, s))) => {
                let [enter, _] = cms::AnalyticParts::signal(transfer, s.white_nits, s.peak_nits)?;
                Some(enter)
            }
            (None, None) => Some(cms::AnalyticParts::SAME),
        }
    }
}

pub struct ComponentPlan {
    shape: ShapePlan,
    mode: MaskMode,
    opacity: f32,
    invert: bool,
    /// Smooth, feather, refine, contrast and shift, in this frame's pixels.
    edge: EdgePlan,
    /// One line for the report, built here so the executor need not.
    line: String,
    /// [`refine_key`] of this component, when its refine reads the whole
    /// frame (E62).
    key: Option<RefineKey>,
}

enum ShapePlan {
    Polygon(Polygon),
    Range(Box<HslKey>),
    /// Already decoded, already at the frame's geometry — a raster mask's
    /// plane, or a depth range's coverage keyed and resampled.
    Raster(Arc<Vec<f32>>),
    /// The key, and its `σ` in the frame's pixels.
    Edges(EdgeKey, f32),
    /// A gradient, placed in the frame's pixels.
    Gradient(Gradient),
    /// Brush strokes, placed in the frame's pixels and binned (E36).
    Strokes(Box<mask_stroke::StrokePlan>),
    /// The magic wand, with its full-frame plane cached on the first
    /// full-frame evaluation (see [`WandKey`]): the seed colour is known
    /// only once pixels are, which plan time has none of.
    Wand(WandPlan),
}

struct WandPlan {
    key: WandKey,
    /// The full frame's plane, once a full-frame evaluation has made it.
    full: std::sync::OnceLock<Arc<Vec<f32>>>,
}

/// A gradient with its geometry resolved into the frame's pixels, in `f64`.
/// The maths is stated on [`LinearGradient`], [`BidirectionalGradient`] and
/// [`RadialGradient`]; [`Gradient::at`] is the code for it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Gradient {
    /// `t = (P − F)·D / |D|²`, `u = 1 − t`.
    Linear {
        from: (f64, f64),
        d: (f64, f64),
        dd: f64,
        ramp: Ramp,
    },
    /// `s` as `t` above, `k` the centre's `s`.
    Bidirectional {
        from: (f64, f64),
        d: (f64, f64),
        dd: f64,
        k: f64,
        ramp: Ramp,
    },
    /// The ellipse's centre, its rotation's sine and cosine, its half-axes
    /// in pixels, and the feather.
    Radial {
        centre: (f64, f64),
        sin: f64,
        cos: f64,
        a: f64,
        b: f64,
        feather: f64,
        ramp: Ramp,
    },
}

impl Gradient {
    /// The coverage at the frame pixel whose centre is `(x, y)`.
    #[inline]
    fn at(&self, x: f64, y: f64) -> f32 {
        match *self {
            Gradient::Linear { from, d, dd, ramp } => {
                let t = ((x - from.0) * d.0 + (y - from.1) * d.1) / dd;
                ramp.at(1.0 - t)
            }
            Gradient::Bidirectional {
                from,
                d,
                dd,
                k,
                ramp,
            } => {
                let s = ((x - from.0) * d.0 + (y - from.1) * d.1) / dd;
                let u = if s <= k { s / k } else { (1.0 - s) / (1.0 - k) };
                ramp.at(u)
            }
            Gradient::Radial {
                centre,
                sin,
                cos,
                a,
                b,
                feather,
                ramp,
            } => {
                let (vx, vy) = (x - centre.0, y - centre.1);
                let xr = vx * cos + vy * sin;
                let yr = -vx * sin + vy * cos;
                let d = ((xr / a).powi(2) + (yr / b).powi(2)).sqrt();
                if feather == 0.0 {
                    if d <= 1.0 { 1.0 } else { 0.0 }
                } else {
                    ramp.at((1.0 - d) / feather)
                }
            }
        }
    }

    /// Points whose box holds every pixel of a `width × height` frame the
    /// gradient covers at all: the ellipse's box, or the corners of the
    /// frame cut to where the ramp is above 0.
    fn corners(&self, width: u32, height: u32) -> Vec<(f64, f64)> {
        // `d · p` at the line `t = 0` through `from`.
        let along = |from: (f64, f64), d: (f64, f64)| d.0 * from.0 + d.1 * from.1;
        match *self {
            // `t < 1`.
            Gradient::Linear { from, d, dd, .. } => {
                cut_frame(width, height, &[(d, along(from, d) + dd)])
            }
            // `0 < s < 1`.
            Gradient::Bidirectional { from, d, dd, .. } => cut_frame(
                width,
                height,
                &[((-d.0, -d.1), -along(from, d)), (d, along(from, d) + dd)],
            ),
            Gradient::Radial {
                centre,
                sin,
                cos,
                a,
                b,
                ..
            } => {
                let (x, y) = ((a * cos).hypot(b * sin), (a * sin).hypot(b * cos));
                vec![(centre.0 - x, centre.1 - y), (centre.0 + x, centre.1 + y)]
            }
        }
    }
}

/// The corners of what is left of a `width × height` frame inside every
/// half-plane `n · p ≤ bound`, each let out by one pixel.
fn cut_frame(width: u32, height: u32, planes: &[((f64, f64), f64)]) -> Vec<(f64, f64)> {
    let (w, h) = (f64::from(width), f64::from(height));
    let mut corners = vec![(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];
    for &(n, bound) in planes {
        let bound = bound + n.0.hypot(n.1);
        let past = |p: (f64, f64)| n.0 * p.0 + n.1 * p.1 - bound;
        let mut kept = Vec::with_capacity(corners.len() + 1);
        for (i, &p) in corners.iter().enumerate() {
            let q = corners[(i + 1) % corners.len()];
            let (a, b) = (past(p), past(q));
            if a <= 0.0 {
                kept.push(p);
            }
            if (a <= 0.0) != (b <= 0.0) {
                let t = a / (a - b);
                kept.push((p.0 + t * (q.0 - p.0), p.1 + t * (q.1 - p.1)));
            }
        }
        corners = kept;
    }
    corners
}

/// A point of the frame in its pixels.
fn in_pixels(p: crate::color::mask::Point, width: u32, height: u32) -> (f64, f64) {
    (p.x as f64 * width as f64, p.y as f64 * height as f64)
}

pub(crate) fn plan_linear(g: &LinearGradient, width: u32, height: u32) -> (Gradient, String) {
    let from = in_pixels(g.from, width, height);
    let to = in_pixels(g.to, width, height);
    let d = (to.0 - from.0, to.1 - from.1);
    (
        Gradient::Linear {
            from,
            d,
            dd: d.0 * d.0 + d.1 * d.1,
            ramp: g.ramp,
        },
        format!(
            "linear gradient: ({:.4}, {:.4}) → ({:.4}, {:.4}), {} px, {}",
            g.from.x,
            g.from.y,
            g.to.x,
            g.to.y,
            (d.0 * d.0 + d.1 * d.1).sqrt().round(),
            g.ramp.name()
        ),
    )
}

pub(crate) fn plan_bidirectional(
    g: &BidirectionalGradient,
    field: &str,
    width: u32,
    height: u32,
) -> Result<(Gradient, String), PixlError> {
    let from = in_pixels(g.from, width, height);
    let to = in_pixels(g.to, width, height);
    let c = in_pixels(g.centre, width, height);
    let d = (to.0 - from.0, to.1 - from.1);
    let dd = d.0 * d.0 + d.1 * d.1;
    let k = ((c.0 - from.0) * d.0 + (c.1 - from.1) * d.1) / dd;
    // Strictly between: on either end line one side would have no width.
    if !(k > 0.0 && k < 1.0) {
        return Err(PixlError::invalid(
            &format!("{field}.centre"),
            format!(
                "on a {width}x{height} frame the centre projects to {k:.4} of the way from from to to — it must lie strictly between them (0–1), or one side has no width"
            ),
        ));
    }
    Ok((
        Gradient::Bidirectional {
            from,
            d,
            dd,
            k,
            ramp: g.ramp,
        },
        format!(
            "bidirectional gradient: ({:.4}, {:.4}) → centre ({:.4}, {:.4}) → ({:.4}, {:.4}), sides {} and {} px, {}",
            g.from.x,
            g.from.y,
            g.centre.x,
            g.centre.y,
            g.to.x,
            g.to.y,
            (k * dd.sqrt()).round(),
            ((1.0 - k) * dd.sqrt()).round(),
            g.ramp.name()
        ),
    ))
}

pub(crate) fn plan_radial(g: &RadialGradient, width: u32, height: u32) -> (Gradient, String) {
    let shorter = width.min(height) as f64;
    let (sin, cos) = (g.rotation as f64).to_radians().sin_cos();
    let (a, b) = (g.radii.x as f64 * shorter, g.radii.y as f64 * shorter);
    (
        Gradient::Radial {
            centre: in_pixels(g.centre, width, height),
            sin,
            cos,
            a,
            b,
            feather: g.feather as f64,
            ramp: g.ramp,
        },
        format!(
            "radial gradient: centre ({:.4}, {:.4}), radii {:.4} × {:.4} ({} × {} px), turned {:.2}°, feathered {:.3} inward, {}",
            g.centre.x,
            g.centre.y,
            g.radii.x,
            g.radii.y,
            a.round(),
            b.round(),
            g.rotation,
            g.feather,
            g.ramp.name()
        ),
    )
}

/// Read a depth map, key the range on its own pixels, and bring the
/// coverage to the frame — the order [`DepthRange`] states and why.
fn plan_depth(
    d: &DepthRange,
    field: &str,
    width: u32,
    height: u32,
    cap: Cap<'_>,
) -> Result<(Vec<f32>, String), PixlError> {
    let (map, rw, rh, source) = match &d.depth {
        DepthSource::Raster(source) => {
            let at = format!("{field}.depth.Raster");
            let (map, rw, rh) = read_raster_ref(source, &at, cap)?;
            check_aspect_ref(rw, rh, width, height, &at)?;
            (map, rw, rh, "raster")
        }
    };
    let (lo, hi) = d.band();
    let keyed: Vec<f32> = map
        .iter()
        .map(|&v| DepthRange::coverage(lo, hi, d.softness, v))
        .collect();
    let plane = to_frame(keyed, rw, rh, width, height, d.resampler)?;
    Ok((
        plane,
        format!(
            "depth range: {source} {rw}x{rh} → {width}x{height} ({}), {} {:.4}–{:.4}, softness {:.4}",
            resampler_name(d.resampler),
            d.quantity.name(),
            d.near,
            d.far,
            d.softness
        ),
    ))
}

/// A plane at its own geometry brought to the frame's with `resampler` and
/// closed to `0..=1`: a ringing kernel (Catmull-Rom, Lanczos) overshoots a
/// hard edge by several percent, and a coverage outside `0..=1` would push a
/// blend past the layer, or pull pixels outside the shape the other way —
/// and, being below zero, outside the support a masked group crops to.
fn to_frame(
    plane: Vec<f32>,
    rw: u32,
    rh: u32,
    width: u32,
    height: u32,
    resampler: Resampler,
) -> Result<Vec<f32>, PixlError> {
    // Plan time has no thread count; one band is the same arithmetic.
    let mut plane = crate::resize::resize_f32(plane, rw, rh, 1, width, height, resampler, 1)?;
    for v in plane.iter_mut() {
        *v = v.clamp(0.0, 1.0);
    }
    Ok(plane)
}

/// A refine resolved for the frame, its lengths in pixels.
#[derive(Debug, Clone, Copy)]
enum RefinePlan {
    Guided {
        radius_px: usize,
        epsilon: f32,
        colour: bool,
    },
    EdgeSnap {
        distance_px: usize,
    },
    Solver(mask_snap::SolverPlan),
    Matting {
        band_px: usize,
        epsilon: f32,
        iterations: u32,
    },
}

impl RefinePlan {
    fn of(r: &Refine, width: u32, height: u32) -> RefinePlan {
        let shorter = width.min(height);
        match r {
            Refine::Guided(g) => RefinePlan::Guided {
                radius_px: g.radius_px(shorter),
                epsilon: g.epsilon,
                colour: g.guide == RefineGuide::Colour,
            },
            Refine::EdgeSnap(e) => RefinePlan::EdgeSnap {
                distance_px: e.distance_px(shorter),
            },
            Refine::BilateralSolver(b) => RefinePlan::Solver(mask_snap::SolverPlan {
                sigma_px: b.sigma_spatial_px(shorter),
                sigma_luma: b.sigma_luma as f64,
                sigma_chroma: b.sigma_chroma as f64,
                lambda: b.lambda as f64,
                iterations: b.iterations,
            }),
            Refine::Matting(m) => RefinePlan::Matting {
                band_px: m.band_px(shorter),
                epsilon: m.epsilon,
                iterations: m.iterations,
            },
        }
    }

    /// How far the refine reads: the fast guided filter's reach, or the
    /// whole frame (`usize::MAX`) for the methods that solve over it.
    fn reach(&self) -> usize {
        match self {
            RefinePlan::Guided { radius_px, .. } => {
                crate::color::detail::fast_guided_reach(*radius_px)
            }
            _ => usize::MAX,
        }
    }

    /// Whether it solves over the frame: what one pixel comes to can depend
    /// on any other (EdgeSnap, the solver, Matting).
    fn whole_frame(&self) -> bool {
        !matches!(self, RefinePlan::Guided { .. })
    }

    /// Whether it reads the picture's three channels (else its luminance).
    fn colour(&self) -> bool {
        !matches!(self, RefinePlan::Guided { colour: false, .. })
    }

    /// The report's words for it; `scope` follows a method that reads past
    /// its reach (" (whole frame)" on a grade mask).
    fn describe(&self, scope: &str) -> String {
        match *self {
            RefinePlan::Guided {
                radius_px,
                epsilon,
                colour,
            } => {
                let (sub, coarse) = crate::color::detail::fast_guided_geometry(radius_px);
                format!(
                    "guided by the {} over {radius_px} px (subsampled {sub}×, coarse radius {coarse}), ε {epsilon}",
                    if colour { "colour" } else { "luminance" }
                )
            }
            RefinePlan::EdgeSnap { distance_px } => {
                format!("snapped to the colour edges within {distance_px} px{scope}")
            }
            RefinePlan::Solver(p) => format!(
                "solved on a bilateral grid of {} px, luma {}, chroma {}, λ {}, {} rounds{scope}",
                p.sigma_px,
                p.sigma_luma as f32,
                p.sigma_chroma as f32,
                p.lambda as f32,
                p.iterations
            ),
            RefinePlan::Matting {
                band_px,
                epsilon,
                iterations,
            } => format!(
                "matted over a band of {band_px} px, ε {epsilon}, {iterations} rounds{scope}"
            ),
        }
    }
}

/// The edge controls resolved for a `width × height` frame — a component's,
/// or the whole mask's ([`Mask::edge`]) — in the order stated on
/// [`MaskComponent`], with the whole mask's grow first: grow → smooth →
/// feather → refine → contrast → shift. A component's grow is `0`.
#[derive(Debug, Clone, Copy)]
struct EdgePlan {
    /// The grow's fraction, its half-side in pixels, and its way (`true`
    /// dilates).
    grow: f32,
    grow_px: usize,
    grow_dilate: bool,
    smooth: f32,
    smooth_px: usize,
    feather: Feather,
    feather_px: usize,
    refine: Option<(Refine, RefinePlan)>,
    contrast: f32,
    shift: f32,
    /// `|shift|` in pixels, `n + f`, and its way.
    shift_n: usize,
    shift_f: f32,
    shift_grow: bool,
}

impl EdgePlan {
    #[expect(clippy::too_many_arguments)]
    fn of(
        grow: f32,
        smooth: f32,
        feather: Feather,
        refine: Option<Refine>,
        contrast: f32,
        shift: f32,
        width: u32,
        height: u32,
    ) -> EdgePlan {
        let shorter = width.min(height) as f64;
        // To 1/256 of a pixel, so a shift that is a whole number of pixels
        // in f32 (0.002 of 4000) is one, not 8.0000004.
        let d = (shift.abs() as f64 * shorter * 256.0).round() / 256.0;
        let n = d.floor();
        EdgePlan {
            grow,
            grow_px: (grow.abs() as f64 * shorter).round() as usize,
            grow_dilate: grow > 0.0,
            smooth,
            smooth_px: (smooth as f64 * shorter).round() as usize,
            feather,
            feather_px: feather.pixels(width, height),
            refine: refine.map(|r| (r, RefinePlan::of(&r, width, height))),
            contrast,
            shift,
            shift_n: n as usize,
            shift_f: (d - n) as f32,
            shift_grow: shift > 0.0,
        }
    }

    /// How far the edge controls carry weight and read, added along the run
    /// (item 82): the grow's square, three box passes each for the smooth
    /// and the feather, the refine's reach, and the shift's larger disc.
    /// Contrast reads no neighbour. A refine that solves over the frame
    /// makes it `usize::MAX`.
    fn reach(&self) -> usize {
        self.grow_px
            .saturating_add(self.smooth_px * 3)
            .saturating_add(self.feather_px * 3)
            .saturating_add(self.refine.as_ref().map_or(0, |(_, p)| p.reach()))
            .saturating_add(self.shift_n)
            .saturating_add(usize::from(self.shift_f > 0.0))
    }

    /// Whether its refine reads the whole frame, so a render can hold its
    /// plane (E62).
    fn whole_frame_refine(&self) -> bool {
        self.refine.as_ref().is_some_and(|(_, p)| p.whole_frame())
    }

    /// How far the controls after the refine read (E62): contrast reads no
    /// neighbour, the shift its larger disc. What a held plane still reaches.
    fn tail_reach(&self) -> usize {
        self.shift_n.saturating_add(usize::from(self.shift_f > 0.0))
    }

    /// The report's words for these controls, each one only when it is not
    /// at its identity (the feather is always stated).
    fn describe(&self) -> String {
        let mut s = String::new();
        if self.grow != 0.0 {
            s += &format!(", grow {:+.4} ({} px)", self.grow, self.grow_px);
        }
        if self.smooth > 0.0 {
            s += &format!(", smooth {:.4} ({} px)", self.smooth, self.smooth_px);
        }
        s += &format!(
            ", feather {:.4} ({} px, {} edge)",
            self.feather.radius,
            self.feather_px,
            match self.feather.edge {
                FeatherEdge::Zero => "zero",
                FeatherEdge::Extend => "extend",
            }
        );
        if let Some((_, p)) = &self.refine {
            s += &format!(", refine: {}", p.describe(" (whole frame)"));
        }
        if self.contrast > 0.0 {
            s += &format!(", contrast {:.2}", self.contrast);
        }
        if self.shift != 0.0 {
            let px = self.shift_n as f64 + self.shift_f as f64;
            s += &format!(
                ", shift {:+.4} ({}{px:.2} px)",
                self.shift,
                if self.shift_grow { "+" } else { "−" }
            );
        }
        s
    }
}

/// A feather radius past half the frame's shorter side, in the pixels the
/// executor would use, refused by `field`. The model caps the fraction at
/// half; this is the same bound after rounding.
fn check_feather(feather: &Feather, field: &str, width: u32, height: u32) -> Result<(), PixlError> {
    let px = feather.pixels(width, height);
    if px > (width.min(height) as usize) / 2 {
        return Err(PixlError::invalid(
            &format!("{field}.feather.radius"),
            format!(
                "{} of the shorter side is {px} px on a {width}x{height} frame, more than half of it — lower it",
                feather.radius
            ),
        ));
    }
    Ok(())
}

fn component_edge(c: &MaskComponent, width: u32, height: u32) -> EdgePlan {
    EdgePlan::of(
        0.0, c.smooth, c.feather, c.refine, c.contrast, c.shift, width, height,
    )
}

fn mask_edge(e: &MaskEdge, width: u32, height: u32) -> EdgePlan {
    EdgePlan::of(
        e.grow, e.smooth, e.feather, e.refine, e.contrast, e.shift, width, height,
    )
}

/// A shape's own reach, in the frame's pixels. A wand measures the whole
/// frame (its seed colour and flood), so it is `usize::MAX` whatever a
/// cached plane later makes exact.
fn shape_reach(shape: &MaskShape, shorter: u32) -> usize {
    match shape {
        MaskShape::Edges(key) => crate::color::detail::edge_reach(key.sigma_px(shorter)),
        MaskShape::Wand(_) => usize::MAX,
        _ => 0,
    }
}

impl ComponentPlan {
    /// How far this component's own weight can travel from where its shape is,
    /// and how far it reads: an edge key's own reach, then its edge controls'.
    fn feather_support(&self) -> usize {
        let shape = match &self.shape {
            ShapePlan::Edges(_, sigma_px) => crate::color::detail::edge_reach(*sigma_px),
            ShapePlan::Wand(_) => usize::MAX,
            _ => 0,
        };
        shape.saturating_add(self.edge.reach())
    }
}

/// Where in a mask a whole-frame refine sits (E62): a component's, or the
/// whole mask's edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RefineAt {
    Component(usize),
    Edge,
}

/// The digest a held refine plane is keyed by (E62): everything the plane
/// depends on but the picture and the frame size. A component's: its shape,
/// smooth, feather and refine, and [`Mask::space`] (the picture the refine
/// reads is in it). The edge's: every component, whole, then the edge's
/// smooth, feather and refine, and the space. A raster shape (a raster
/// mask, a depth range's map) is compared by its decoded plane as well, in
/// [`plan`] ([`RefineKey`]'s second half, `rasters_digest`), so a file
/// rewritten under the same path is another mask.
pub(crate) fn refine_key(mask: &Mask, at: RefineAt) -> Option<u64> {
    match at {
        RefineAt::Component(i) => {
            let c = mask.components.get(i)?;
            Some(crate::held::digest(&(
                &c.shape,
                c.smooth,
                &c.feather,
                &c.refine,
                &mask.space,
            )))
        }
        RefineAt::Edge => {
            let e = mask.edge.as_ref()?;
            Some(crate::held::digest(&(
                &mask.components,
                e.grow,
                e.smooth,
                &e.feather,
                &e.refine,
                &mask.space,
            )))
        }
    }
}

/// What a held refine plane is keyed by (E62): [`refine_key`] from the
/// request, which `validate_held` checks before a pixel is decoded, and
/// [`rasters_digest`] of the decoded raster planes it was made from, checked
/// where the plane is taken.
pub(crate) type RefineKey = (u64, u64);

/// A digest of the decoded raster planes of `components` (E62): the
/// samples' bits, in order, so a raster whose file changed under the same
/// path keys another plane. Shapes that are not rasters add nothing; over no
/// raster it is 0.
fn rasters_digest<'a>(components: impl Iterator<Item = &'a ComponentPlan>) -> u64 {
    use std::hash::Hasher;
    let mut hasher: Option<std::collections::hash_map::DefaultHasher> = None;
    for (i, c) in components.enumerate() {
        if let ShapePlan::Raster(plane) = &c.shape {
            let h = hasher.get_or_insert_with(std::collections::hash_map::DefaultHasher::new);
            h.write_usize(i);
            h.write_usize(plane.len());
            let mut bytes = [0u8; 4096];
            for chunk in plane.chunks(1024) {
                for (b, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                    b.copy_from_slice(&v.to_bits().to_le_bytes());
                }
                h.write(&bytes[..chunk.len() * 4]);
            }
        }
    }
    hasher.map_or(0, |h| h.finish())
}

/// The field path a refine's held plane has under the mask's own `field`.
pub(crate) fn refine_path(field: &str, at: RefineAt) -> String {
    match at {
        RefineAt::Component(i) => format!("{field}.components[{i}].refine"),
        RefineAt::Edge => format!("{field}.edge.refine"),
    }
}

/// Whether `held` holds a refined plane at `at` of the mask at `field`.
fn holds(held: Option<&crate::held::HeldMeasurements>, field: &str, at: RefineAt) -> bool {
    held.is_some_and(|h| h.holds_refine(&refine_path(field, at)))
}

/// [`MaskPlan::feather_support`] from the request's own mask, on a
/// `width × height` frame, without planning it (no raster is read): the
/// same pixel conversions the plan makes (Pass 129's `region_reach`).
#[cfg(test)]
pub(crate) fn support_of(mask: &Mask, width: u32, height: u32) -> usize {
    support_of_held(mask, width, height, "", None)
}

/// [`support_of`] with the refined planes `held` holds for the mask at
/// `field` (E62): a held refine's part reads only what its contrast and
/// shift reach; a held edge refine stands for every component before it.
/// The same as [`MaskPlan::feather_support_held`].
pub(crate) fn support_of_held(
    mask: &Mask,
    width: u32,
    height: u32,
    field: &str,
    held: Option<&crate::held::HeldMeasurements>,
) -> usize {
    let shorter = width.min(height);
    if let Some(e) = &mask.edge {
        let plan = mask_edge(e, width, height);
        if plan.whole_frame_refine() && holds(held, field, RefineAt::Edge) {
            return plan.tail_reach();
        }
    }
    let components = mask
        .components
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let edge = component_edge(c, width, height);
            if edge.whole_frame_refine() && holds(held, field, RefineAt::Component(i)) {
                edge.tail_reach()
            } else {
                shape_reach(&c.shape, shorter).saturating_add(edge.reach())
            }
        })
        .max()
        .unwrap_or(0);
    components.saturating_add(
        mask.edge
            .as_ref()
            .map_or(0, |e| mask_edge(e, width, height).reach()),
    )
}

/// Resolve every component. Reads and decodes any raster (an unreadable path
/// is an `Io` error before a single pixel is decoded into the working space),
/// brings it to the frame, builds the keying profile, and refuses whatever the
/// frame's geometry and channel count make impossible.
///
/// `hdr` is what the working space's `1.0` means in cd/m² when the pipeline
/// has one; a mask keyed in `Rec2100Pq` / `Rec2100Hlg` needs it and is refused
/// without it, exactly as a grade stage in one is.
pub(crate) fn plan(
    mask: &Mask,
    field: &str,
    width: u32,
    height: u32,
    grey: bool,
    hdr_scale: Option<HdrScale>,
    cap: Cap<'_>,
) -> Result<MaskPlan, PixlError> {
    let space = match &mask.space {
        None => None,
        Some(space) => Some(plan_space(
            space,
            &format!("{field}.space"),
            grey,
            hdr_scale,
        )?),
    };

    let mut components = Vec::with_capacity(mask.components.len());
    for (i, c) in mask.components.iter().enumerate() {
        let at = format!("{field}.components[{i}]");
        // What the model refuses of a shape at this channel count: a request
        // that stated no channels could not be refused before the decode.
        c.shape.validate(&format!("{at}.shape"), grey)?;
        let mut planned = plan_component(c, &at, width, height, cap)?;
        if planned.edge.whole_frame_refine() {
            planned.key = refine_key(mask, RefineAt::Component(i))
                .map(|k| (k, rasters_digest(std::iter::once(&planned))));
        }
        components.push(planned);
    }

    let edge = match &mask.edge {
        None => None,
        Some(e) => {
            check_feather(&e.feather, &format!("{field}.edge"), width, height)?;
            let plan = mask_edge(e, width, height);
            let line = format!("whole mask{}", plan.describe());
            Some((plan, line))
        }
    };

    let edge_key = edge
        .as_ref()
        .filter(|(e, _)| e.whole_frame_refine())
        .and_then(|_| refine_key(mask, RefineAt::Edge))
        .map(|k| (k, rasters_digest(components.iter())));
    Ok(MaskPlan {
        components,
        edge,
        edge_key,
        invert: mask.invert,
        space,
        width,
        height,
    })
}

pub(crate) fn plan_space(
    space: &GradeSpace,
    field: &str,
    grey: bool,
    hdr_scale: Option<HdrScale>,
) -> Result<SpacePlan, PixlError> {
    let luma_for = |s: &ColourSpaceRef| {
        if grey {
            [1.0, 0.0, 0.0]
        } else {
            hdr::luma_weights(s).unwrap_or([0.2126, 0.7152, 0.0722])
        }
    };
    match space {
        GradeSpace::LinearWorking => Ok(SpacePlan {
            into: None,
            hdr: None,
            luma: if grey {
                [1.0, 0.0, 0.0]
            } else {
                pixlrgb::luma()
            },
        }),
        GradeSpace::Encoded {
            space,
            intent,
            black_point_compensation,
        } => {
            if !space.holds_channels(grey) {
                return Err(PixlError::color(
                    "mask space",
                    format!(
                        "{field}: {} does not describe a {}-channel image; pick a space with the image's channel count, or set pixel.channels",
                        space.name(),
                        if grey { 1 } else { 3 }
                    ),
                ));
            }
            if let Some(transfer) = space.hdr_transfer() {
                let Some(scale) = hdr_scale else {
                    return Err(PixlError::unsupported(
                        "mask keyed in an hdr space",
                        format!(
                            "{field}: {} needs the working space's white in cd/m², which only an HDR pipeline has — a PQ/HLG source with hdr set, a ToneMap or an Expand; this conversion is SDR throughout",
                            space.name()
                        ),
                    ));
                };
                return Ok(SpacePlan {
                    into: None,
                    hdr: Some((transfer, scale)),
                    luma: luma_for(space),
                });
            }
            let into = cms::SpaceMove::into_named(
                space,
                if grey { 1 } else { 3 },
                *intent,
                *black_point_compensation,
            )?;
            Ok(SpacePlan {
                into: Some(into),
                hdr: None,
                luma: luma_for(space),
            })
        }
    }
}

fn plan_component(
    c: &MaskComponent,
    field: &str,
    width: u32,
    height: u32,
    cap: Cap<'_>,
) -> Result<ComponentPlan, PixlError> {
    check_feather(&c.feather, field, width, height)?;

    let (shape, what) = match &c.shape {
        MaskShape::Polygon(p) => {
            let points: usize = p.contours.iter().map(|c| c.points.len()).sum();
            let rule = match p.fill_rule {
                crate::color::mask::FillRule::NonZero => "non-zero",
                crate::color::mask::FillRule::EvenOdd => "even-odd",
            };
            (
                ShapePlan::Polygon(p.clone()),
                format!(
                    "polygon: {} contour{}, {points} points, {rule}",
                    p.contours.len(),
                    if p.contours.len() == 1 { "" } else { "s" }
                ),
            )
        }
        MaskShape::Range(key) => (
            ShapePlan::Range(Box::new(*key)),
            format!("range: {}", describe_key(key)),
        ),
        MaskShape::Wand(key) => {
            let (sx, sy) = key.seed_pixel(width, height);
            (
                ShapePlan::Wand(WandPlan {
                    key: *key,
                    full: std::sync::OnceLock::new(),
                }),
                format!(
                    "wand: seed ({:.4}, {:.4}) px ({sx}, {sy}), tolerance {:.4}, {}",
                    key.seed[0],
                    key.seed[1],
                    key.tolerance,
                    if key.contiguous {
                        "contiguous"
                    } else {
                        "non-contiguous"
                    }
                ),
            )
        }
        MaskShape::Edges(key) => {
            let sigma_px = key.sigma_px(width.min(height));
            (
                ShapePlan::Edges(*key, sigma_px),
                format!(
                    "edges: σ {:.4} ({sigma_px:.2} px), steps {:.3}–{:.3}",
                    key.sigma, key.low, key.high
                ),
            )
        }
        MaskShape::Raster(r) => {
            // The same path the model's own refusals use, so a caller sees one
            // spelling of the field whichever check fires.
            let field = format!("{field}.shape.Raster");
            let (plane, rw, rh) = read_raster(&r.source, &field, cap)?;
            check_aspect(rw, rh, width, height, &field)?;
            let plane = to_frame(plane, rw, rh, width, height, r.resampler)?;
            (
                ShapePlan::Raster(Arc::new(plane)),
                format!(
                    "raster: {rw}x{rh} → {width}x{height} ({})",
                    resampler_name(r.resampler)
                ),
            )
        }
        MaskShape::Strokes(s) => {
            let field = format!("{field}.shape.Strokes");
            let strokes = mask_stroke::plan(s, &field, width, height, mask_stroke::Brush::ROUND)?;
            let what = strokes.describe();
            (ShapePlan::Strokes(Box::new(strokes)), what)
        }
        MaskShape::LinearGradient(g) => {
            let (g, what) = plan_linear(g, width, height);
            (ShapePlan::Gradient(g), what)
        }
        MaskShape::RadialGradient(g) => {
            let (g, what) = plan_radial(g, width, height);
            (ShapePlan::Gradient(g), what)
        }
        MaskShape::BidirectionalGradient(g) => {
            let (g, what) = plan_bidirectional(
                g,
                &format!("{field}.shape.BidirectionalGradient"),
                width,
                height,
            )?;
            (ShapePlan::Gradient(g), what)
        }
        MaskShape::DepthRange(d) => {
            let (plane, what) =
                plan_depth(d, &format!("{field}.shape.DepthRange"), width, height, cap)?;
            (ShapePlan::Raster(Arc::new(plane)), what)
        }
    };

    let edge = component_edge(c, width, height);
    let line = format!(
        "{what}{}{}{}, {}",
        edge.describe(),
        if c.invert { ", inverted" } else { "" },
        if c.opacity < 1.0 {
            format!(", opacity {:.2}", c.opacity)
        } else {
            String::new()
        },
        c.mode.name().to_lowercase()
    );

    Ok(ComponentPlan {
        shape,
        mode: c.mode,
        opacity: c.opacity,
        invert: c.invert,
        edge,
        line,
        key: None,
    })
}

fn resampler_name(r: Resampler) -> &'static str {
    match r {
        Resampler::Nearest => "nearest",
        Resampler::Bilinear => "bilinear",
        Resampler::CatmullRom => "catmull-rom",
        Resampler::Lanczos3 => "lanczos3",
        Resampler::Ai => "ai",
    }
}

/// Decode a raster mask into `0.0..=1.0` at its own geometry. `field` names
/// the record whose `source` it is.
pub(crate) fn read_raster(
    source: &RasterRef,
    field: &str,
    cap: Cap<'_>,
) -> Result<(Vec<f32>, u32, u32), PixlError> {
    read_raster_ref(source, &format!("{field}.source"), cap)
}

/// As [`read_raster`], with `at` naming the [`RasterRef`] itself.
pub(crate) fn read_raster_ref(
    source: &RasterRef,
    at: &str,
    cap: Cap<'_>,
) -> Result<(Vec<f32>, u32, u32), PixlError> {
    let bytes = raster_bytes(source)?;
    decode_raster(source, &bytes, at, cap)
}

/// A raster's bytes, already read (`bytes` is [`raster_bytes`] of `source`),
/// decoded into `0.0..=1.0` at its own geometry, refused by `<at>.<variant>`
/// as [`read_raster_ref`] refuses it.
pub(crate) fn decode_raster(
    source: &RasterRef,
    bytes: &[u8],
    at: &str,
    cap: Cap<'_>,
) -> Result<(Vec<f32>, u32, u32), PixlError> {
    let (img, what) = decode_raster_image(source, bytes, at, cap)?;
    if img.channels != 1 {
        return Err(PixlError::invalid(
            &what,
            format!(
                "a mask is one plane, and this {} has {} channels — write an 8- or 16-bit greyscale image",
                source.format_name(),
                img.channels
            ),
        ));
    }
    // Exact at both depths: the full range maps onto 0..=1 with no rounding
    // either way.
    let plane = match img.depth {
        Depth::Eight => img.data.iter().map(|&v| v as f32 / 255.0).collect(),
        Depth::Sixteen => img
            .as_u16()
            .iter()
            .map(|&v| v as f32 / 65535.0)
            .collect::<Vec<f32>>(),
        // Refused by `read_raster_image`; never reached.
        Depth::F32 => {
            return Err(PixlError::invalid(
                &what,
                "a mask raster is an 8- or 16-bit greyscale image",
            ));
        }
    };
    Ok((plane, img.width, img.height))
}

/// Read and decode a [`RasterRef`] at its own geometry, with the field that
/// names the variant (`<at>.Png`, `<at>.TiffBytes` …), which is what every
/// later refusal of this raster names. One reader for every raster a request
/// carries — a mask's plane, a depth map, an overlay, a flat-field — so each
/// takes the same formats; the caller keeps its own channel checks.
///
/// The format is the variant's, never sniffed into another: bytes that are
/// not what the variant names are refused by its field before a decoder sees
/// them. Every format reads the same way: 8- or 16-bit integer samples,
/// exactly as stored (a lossless JPEG XL or a TIFF of a PNG's pixels is the
/// same `Image`), one picture. A float sample (a float TIFF or JPEG XL) is
/// refused — a raster's codes map onto `0..=1` and a float has no full scale
/// to map — and so is a TIFF of more than one page, whose plane PIXL will
/// not pick.
pub(crate) fn read_raster_image(
    source: &RasterRef,
    at: &str,
    cap: Cap<'_>,
) -> Result<(Image, String), PixlError> {
    let bytes = raster_bytes(source)?;
    decode_raster_image(source, &bytes, at, cap)
}

/// A [`RasterRef`]'s bytes: its file's, read now, or the caller's.
pub(crate) fn raster_bytes(source: &RasterRef) -> Result<std::borrow::Cow<'_, [u8]>, PixlError> {
    Ok(match source {
        RasterRef::Png(path) | RasterRef::Tiff(path) | RasterRef::Jxl(path) => {
            std::borrow::Cow::Owned(std::fs::read(path).map_err(|e| PixlError::io(path, e))?)
        }
        RasterRef::PngBytes(bytes) | RasterRef::TiffBytes(bytes) | RasterRef::JxlBytes(bytes) => {
            std::borrow::Cow::Borrowed(bytes.as_slice())
        }
    })
}

/// [`read_raster_image`] of bytes already read ([`raster_bytes`]).
pub(crate) fn decode_raster_image(
    source: &RasterRef,
    bytes: &[u8],
    at: &str,
    cap: Cap<'_>,
) -> Result<(Image, String), PixlError> {
    let what = format!("{at}.{}", source.variant_name());
    let name = source.format_name();
    let detected = crate::decode::sniff(bytes);
    let expected = match source {
        RasterRef::Png(_) | RasterRef::PngBytes(_) => "png",
        // A plain TIFF and a TIFF-rooted RAW share a signature.
        RasterRef::Tiff(_) | RasterRef::TiffBytes(_) => "tiff-or-raw",
        RasterRef::Jxl(_) | RasterRef::JxlBytes(_) => "jxl",
    };
    if detected != expected {
        return Err(PixlError::invalid(
            &what,
            format!(
                "the bytes are not a {name} (they read as {detected}) — name the variant of the format they are"
            ),
        ));
    }
    let decoded = match source {
        RasterRef::Png(_) | RasterRef::PngBytes(_) => {
            crate::decode::png::decode_png_capped(bytes, cap.at(&what))
        }
        RasterRef::Tiff(_) | RasterRef::TiffBytes(_) => {
            crate::decode::tiff::decode_tiff_raster(bytes, cap.at(&what), &what)
        }
        // Plan time has no thread count; libjxl's samples are the same at any.
        RasterRef::Jxl(_) | RasterRef::JxlBytes(_) => {
            crate::decode::jxl::decode_jxl_capped(bytes, 1, cap.at(&what))
        }
    };
    // A raster the decoder cannot read (a corrupt file, an animated or
    // 16-bit-float JXL, a TIFF layout PIXL does not read) is the variant's
    // field to change: refused by it, never by the decoder's own name.
    // `TooLarge` (the caller's limits) and `Io` (the path) keep their own.
    let img = decoded.map_err(|e| match e {
        PixlError::Decode { detail, .. } | PixlError::Unsupported { detail, .. } => {
            PixlError::invalid(
                &what,
                format!("this {name} cannot be read as a raster: {detail}"),
            )
        }
        other => other,
    })?;
    if img.depth == Depth::F32 {
        return Err(PixlError::invalid(
            &what,
            format!(
                "this {name} holds 32-bit float samples, and a raster is 8- or 16-bit integers (its codes map onto 0..=1) — write it at 8 or 16 bits"
            ),
        ));
    }
    Ok((img, what))
}

/// A mask painted on a preview describes the same picture, so its aspect must
/// be the frame's.
///
/// Cross-multiplied, so there is no division and no epsilon on a ratio. The
/// tolerance is one pixel of rounding in the raster's own geometry: being one
/// pixel out in its height moves `rh × width` by `width`, and one pixel out in
/// its width moves `rw × height` by `height`, so `max(width, height)` covers
/// either. That admits the ordinary 6000×4000 → 1600×1067 preview (0.33 px of
/// rounding) and still refuses 4:3 against 3:2 by two orders of magnitude.
pub(crate) fn check_aspect(
    rw: u32,
    rh: u32,
    width: u32,
    height: u32,
    field: &str,
) -> Result<(), PixlError> {
    check_aspect_ref(rw, rh, width, height, &format!("{field}.source"))
}

/// As [`check_aspect`], with `at` naming the [`RasterRef`] itself.
pub(crate) fn check_aspect_ref(
    rw: u32,
    rh: u32,
    width: u32,
    height: u32,
    at: &str,
) -> Result<(), PixlError> {
    let lhs = rw as i64 * height as i64;
    let rhs = rh as i64 * width as i64;
    if (lhs - rhs).abs() > width.max(height) as i64 {
        return Err(PixlError::invalid(
            at,
            format!(
                "a {rw}x{rh} mask does not describe a {width}x{height} frame — paint it at the frame's aspect ratio, at whatever resolution suits"
            ),
        ));
    }
    Ok(())
}

fn describe_key(key: &HslKey) -> String {
    let band = |b: &Option<crate::color::grade::KeyBand>, unit: &str| match b {
        Some(b) => format!(
            "{:.3}{unit} ±{:.3}{unit} soft {:.3}{unit}",
            b.centre,
            b.width / 2.0,
            b.softness
        ),
        None => "any".to_string(),
    };
    format!(
        "hue {}, sat {}, luma {}",
        band(&key.hue, "°"),
        band(&key.saturation, ""),
        band(&key.luma, "")
    )
}

// ── Evaluate ─────────────────────────────────────────────────────────────────

/// Build the mask's coverage plane for `buf`, which must be the pixels the
/// mask is evaluated on — the layer's input, or the stage's values as a masked
/// group begins — interleaved, in the linear working space.
///
/// `buf` is `window` of the frame the plan was made for, and so is the plane:
/// polygons are rasterised in frame pixels and the window's rectangle kept, a
/// raster (brought to the frame at plan time) is cut to it, a `Range` keys
/// each pixel of `buf`, and a feather keeps its radius in frame pixels and
/// runs over the window — the frame's [`FeatherEdge`] where the window meets
/// the frame's edge, the average of the taps it has where it does not (see
/// [`mask_raster::Edges`]). With `window` the whole frame this is the plane a
/// full render uses, sample for sample, on any number of `threads`.
pub fn evaluate(
    plan: &MaskPlan,
    buf: &[f32],
    channels: u8,
    window: &Window,
    threads: usize,
    ctx: &mut Ctx,
) -> Result<Evaluated, PixlError> {
    evaluate_held(plan, buf, channels, window, threads, ctx, None)
}

/// What a mask's evaluation does with held refine planes (E62): the mask's
/// own field path (`grade.layers[0].mask`, a group's `….ops[2].mask`) and
/// the grade run's held measurements.
pub(crate) struct MaskHold<'a, 'h> {
    pub field: &'a str,
    pub run: &'a mut HeldRun<'h>,
}

/// [`evaluate`], with held refine planes (E62). A whole-frame refine
/// (EdgeSnap, the solver, Matting) whose plane `hold.run.given` holds is
/// not run: the held plane, cut to `window`, stands for its shape, smooth,
/// feather and refine (a held edge refine for every component as well), and
/// only the contrast and the shift run on it. A refine `given` has no plane
/// for runs as always. When the run asks to hold refines
/// (`hold_refines`), carries nothing, and `window` is the whole frame, every
/// whole-frame refine's plane is kept in `hold.run.made` — the edge's alone
/// when the edge refines over the whole frame, since it stands for the
/// components.
pub(crate) fn evaluate_held(
    plan: &MaskPlan,
    buf: &[f32],
    channels: u8,
    window: &Window,
    threads: usize,
    ctx: &mut Ctx,
    mut hold: Option<MaskHold<'_, '_>>,
) -> Result<Evaluated, PixlError> {
    if (window.frame_width, window.frame_height) != (plan.width, plan.height)
        || window.x.saturating_add(window.width) > plan.width
        || window.y.saturating_add(window.height) > plan.height
    {
        return Err(PixlError::grade(
            "mask",
            format!(
                "the mask was planned for a {}x{} frame and asked for {}x{} at {},{} of a {}x{} one",
                plan.width,
                plan.height,
                window.width,
                window.height,
                window.x,
                window.y,
                window.frame_width,
                window.frame_height
            ),
        ));
    }
    let (w, h) = (window.width as usize, window.height as usize);
    let pixels = w * h;
    let mut mask = vec![0f32; pixels];
    let mut scratch = vec![0f32; pixels];
    // The picture a refine reads, each form made once, by the first that asks.
    let mut guide = Guides::default();
    let mut lines = Vec::with_capacity(plan.components.len());

    let frame = (plan.width, plan.height);
    let given = hold.as_ref().and_then(|h| h.run.given);
    let record = hold
        .as_ref()
        .is_some_and(|h| h.run.hold_refines && h.run.given.is_none())
        && window.is_full();
    let field = hold.as_ref().map_or(String::new(), |h| h.field.to_string());
    let edge_refines = plan
        .edge
        .as_ref()
        .is_some_and(|(e, _)| e.whole_frame_refine());
    let edge_held = match (&plan.edge, plan.edge_key) {
        (Some(_), Some(key)) if edge_refines => {
            held_plane(given, &refine_path(&field, RefineAt::Edge), key, frame)?
        }
        _ => None,
    };
    let mut edge_line = plan.edge.as_ref().map(|(_, line)| line.clone());

    if let (Some((bounds, held)), Some((e, _))) = (edge_held, &plan.edge) {
        // The held plane stands for every component and the edge's controls
        // up to its refine.
        cut_held(bounds, held, window, &mut mask);
        lines.extend(plan.components.iter().map(|c| c.line.clone()));
        apply_edge_tail(&mut mask, e, window, threads);
        if let Some(l) = edge_line.as_mut() {
            l.push_str("; refine held from an earlier render");
        }
    } else {
        evaluate_components(
            plan,
            buf,
            channels,
            window,
            threads,
            ctx,
            &mut guide,
            &mut mask,
            &mut scratch,
            &mut lines,
            given,
            &field,
            record && !edge_refines,
            &mut hold,
        )?;
        if let Some((e, _)) = &plan.edge {
            apply_edge_head(
                &mut mask, e, window, &mut guide, plan, buf, channels, threads,
            )?;
            if record
                && edge_refines
                && let (Some(h), Some(key)) = (hold.as_mut(), plan.edge_key)
            {
                h.run.made.push(held_entry(
                    refine_path(&field, RefineAt::Edge),
                    frame,
                    key,
                    &mask,
                    window,
                ));
            }
            apply_edge_tail(&mut mask, e, window, threads);
        }
    }
    if plan.invert {
        for v in mask.iter_mut() {
            *v = 1.0 - *v;
        }
    }

    let m = measure(&mask, w, h);
    // The report speaks in the frame's pixels, whatever part of it this was.
    let in_frame = |b: MaskBounds| MaskBounds {
        x: b.x + window.x,
        y: b.y + window.y,
        ..b
    };
    Ok(Evaluated {
        plane: mask,
        support: m.support,
        report: MaskReport {
            components: lines,
            edge: edge_line,
            coverage: m.coverage,
            weighted_coverage: m.weighted,
            bounds: m.bounds.map(in_frame),
            // Filled in by whoever decides how much of the buffer to run
            // over; until then, all of it.
            ran_over: MaskBounds {
                x: window.x,
                y: window.y,
                width: window.width,
                height: window.height,
            },
        },
    })
}

/// The components of [`evaluate_held`], each combined into `mask` by its
/// mode; a component whose refined plane `given` holds takes it, and with
/// `record` each whole-frame refine's plane is kept.
#[expect(clippy::too_many_arguments)]
fn evaluate_components(
    plan: &MaskPlan,
    buf: &[f32],
    channels: u8,
    window: &Window,
    threads: usize,
    ctx: &mut Ctx,
    guide: &mut Guides,
    mask: &mut [f32],
    scratch: &mut Vec<f32>,
    lines: &mut Vec<String>,
    given: Option<&crate::held::HeldMeasurements>,
    field: &str,
    record: bool,
    hold: &mut Option<MaskHold<'_, '_>>,
) -> Result<(), PixlError> {
    let frame = (plan.width, plan.height);
    for (i, c) in plan.components.iter().enumerate() {
        let path = refine_path(field, RefineAt::Component(i));
        let held = match c.key {
            Some(key) => held_plane(given, &path, key, frame)?,
            None => None,
        };
        if let Some((bounds, plane)) = held {
            cut_held(bounds, plane, window, scratch);
            apply_edge_tail(scratch, &c.edge, window, threads);
            lines.push(format!("{}; refine held from an earlier render", c.line));
        } else {
            component_plane(plan, c, buf, channels, window, threads, ctx, scratch)?;
            apply_edge_head(
                scratch, &c.edge, window, guide, plan, buf, channels, threads,
            )?;
            if record && let (Some(hd), Some(key)) = (hold.as_mut(), c.key) {
                hd.run
                    .made
                    .push(held_entry(path, frame, key, scratch, window));
            }
            apply_edge_tail(scratch, &c.edge, window, threads);
            lines.push(c.line.clone());
        }
        // shape → smooth → feather → refine → contrast → shift → invert →
        // opacity → mode, as stated on the type.
        if c.invert {
            for v in scratch.iter_mut() {
                *v = 1.0 - *v;
            }
        }
        if c.opacity < 1.0 {
            for v in scratch.iter_mut() {
                *v *= c.opacity;
            }
        }
        for (m, &s) in mask.iter_mut().zip(scratch.iter()) {
            *m = c.mode.combine(*m, s);
        }
    }
    Ok(())
}

/// Cut a full frame's plane (`fw` wide) to `window` into `scratch`.
fn cut_to_window(plane: &[f32], fw: usize, window: &Window, scratch: &mut [f32]) {
    let w = window.width as usize;
    if window.is_full() {
        scratch.copy_from_slice(plane);
    } else {
        let (x0, y0) = (window.x as usize, window.y as usize);
        for (y, row) in scratch.chunks_exact_mut(w).enumerate() {
            let start = (y0 + y) * fw + x0;
            row.copy_from_slice(&plane[start..start + w]);
        }
    }
}

/// A wand's shape over `window`, into `scratch`: the cached full-frame
/// plane cut if one exists; a plane made from a full-frame buffer cached
/// and used whole; otherwise a plane made over the window itself (see
/// [`WandKey`]: a wand measures what it is shown until a full render has
/// cached its plane, and a window holding no seed pixel selects nothing).
#[allow(clippy::too_many_arguments)]
fn wand_plane_into(
    plan: &MaskPlan,
    wand: &WandPlan,
    buf: &[f32],
    channels: u8,
    window: &Window,
    threads: usize,
    scratch: &mut [f32],
) -> Result<(), PixlError> {
    if let Some(full) = wand.full.get() {
        cut_to_window(full, plan.width as usize, window, scratch);
        return Ok(());
    }
    let plane = wand_plane(plan, &wand.key, buf, channels, window, threads)?;
    if window.is_full() {
        let shared = Arc::new(plane);
        match wand.full.set(shared.clone()) {
            Ok(()) => scratch.copy_from_slice(&shared),
            Err(_) => {
                // Another evaluation set it first; cut from theirs.
                let full = wand.full.get().unwrap_or(&shared);
                scratch.copy_from_slice(full);
            }
        }
    } else {
        scratch.copy_from_slice(&plane);
    }
    Ok(())
}

/// A wand's plane over `window` of its frame, from `buf` (the window's
/// pixels, in the linear working space), as stated on [`WandKey`]: the
/// pixels moved into the mask's space once (the flood needs random access
/// to the whole buffer, so unlike a `Range` it is not moved a window at a
/// time), then the seed colour's RMS distance per pixel, and for a
/// contiguous wand a 4-connected flood from the seed through the pixels
/// within tolerance of the seed colour. A stack and a visited plane, one
/// sample at a time in a fixed order: the same plane on any thread count.
fn wand_plane(
    plan: &MaskPlan,
    key: &WandKey,
    buf: &[f32],
    channels: u8,
    window: &Window,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    let ch = channels as usize;
    let mut plane = vec![0f32; w * h];
    if w == 0 || h == 0 || ch == 0 {
        return Ok(plane);
    }
    let mut moved = vec![0f32; w * h * ch];
    read_in_space(plan, buf, channels, &mut moved, ch, threads, |px, slot| {
        slot.copy_from_slice(px);
    })?;
    let (sx, sy) = key.seed_pixel(plan.width, plan.height);
    if sx < window.x as usize
        || sx >= window.x as usize + w
        || sy < window.y as usize
        || sy >= window.y as usize + h
    {
        return Ok(plane);
    }
    let (lx, ly) = (sx - window.x as usize, sy - window.y as usize);
    let seed_at = (ly * w + lx) * ch;
    let seed: Vec<f32> = moved[seed_at..seed_at + ch].to_vec();
    let within = |px: &[f32]| -> bool {
        let mut sum = 0f32;
        for (a, b) in px.iter().zip(&seed) {
            let d = a - b;
            sum += d * d;
        }
        (sum / ch as f32).sqrt() <= key.tolerance
    };
    if key.contiguous {
        let mut visited = vec![false; w * h];
        let start = ly * w + lx;
        visited[start] = true;
        plane[start] = 1.0;
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            let mut visit = |j: usize, plane: &mut [f32], stack: &mut Vec<usize>| {
                if !visited[j] {
                    visited[j] = true;
                    let at = j * ch;
                    if within(&moved[at..at + ch]) {
                        plane[j] = 1.0;
                        stack.push(j);
                    }
                }
            };
            if x > 0 {
                visit(i - 1, &mut plane, &mut stack);
            }
            if x + 1 < w {
                visit(i + 1, &mut plane, &mut stack);
            }
            if y > 0 {
                visit(i - w, &mut plane, &mut stack);
            }
            if y + 1 < h {
                visit(i + w, &mut plane, &mut stack);
            }
        }
    } else {
        for (i, px) in moved.chunks_exact(ch).enumerate() {
            if within(px) {
                plane[i] = 1.0;
            }
        }
    }
    Ok(plane)
}

/// A component's shape over `window`, into `scratch`.
#[expect(clippy::too_many_arguments)]
fn component_plane(
    plan: &MaskPlan,
    c: &ComponentPlan,
    buf: &[f32],
    channels: u8,
    window: &Window,
    threads: usize,
    ctx: &mut Ctx,
    scratch: &mut Vec<f32>,
) -> Result<(), PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    match &c.shape {
        ShapePlan::Polygon(p) => mask_raster::rasterise(p, window, scratch, threads),
        ShapePlan::Raster(plane) => cut_to_window(plane, plan.width as usize, window, scratch),
        ShapePlan::Wand(wand) => {
            wand_plane_into(plan, wand, buf, channels, window, threads, scratch)?;
        }
        ShapePlan::Range(key) => range_plane(plan, key, buf, channels, ctx, scratch, threads)?,
        ShapePlan::Edges(key, sigma_px) => {
            luma_plane(plan, buf, channels, scratch, threads)?;
            *scratch = crate::color::detail::edge_plane(
                scratch, w, h, *sigma_px, key.low, key.high, threads,
            );
        }
        ShapePlan::Gradient(g) => gradient_plane(g, window, scratch, threads),
        ShapePlan::Strokes(s) => s.render(window, scratch, threads),
    }
    Ok(())
}

/// The picture as a refine reads it, in the mask's space: its luminance, its
/// three channels interleaved; each made by the first refine that asks.
#[derive(Default)]
struct Guides {
    luma: Option<Vec<f32>>,
    colour: Option<Vec<f32>>,
}

/// The edge controls on `plane`, a `window` of the frame, in their stated
/// order: grow → smooth → feather → refine here, then
/// [`apply_edge_tail`]'s contrast → shift. Each at its identity touches no
/// sample. The picture a refine reads is made once, by the first that
/// asks, into `guide`. A held refine plane (E62) is the plane this leaves
/// (the grow included, which its key digests).
#[expect(clippy::too_many_arguments)]
fn apply_edge_head(
    plane: &mut [f32],
    e: &EdgePlan,
    window: &Window,
    guide: &mut Guides,
    plan: &MaskPlan,
    buf: &[f32],
    channels: u8,
    threads: usize,
) -> Result<(), PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    mask_raster::grow(
        plane,
        w,
        h,
        e.grow_px,
        e.grow_dilate,
        mask_raster::Edges::of(window, crate::color::mask::FeatherEdge::Zero),
        threads,
    );
    mask_raster::smooth(plane, w, h, e.smooth_px, threads);
    if e.feather_px > 0 {
        mask_raster::feather(
            plane,
            w,
            h,
            e.feather_px,
            mask_raster::Edges::of(window, e.feather.edge),
            threads,
        );
    }
    if let Some((_, r)) = &e.refine {
        let g = if r.colour() {
            match &mut guide.colour {
                Some(g) => g,
                none => none.insert(colour_planes(plan, buf, channels, w * h, threads)?),
            }
        } else {
            match &mut guide.luma {
                Some(g) => g,
                none => {
                    let mut g = vec![0f32; w * h];
                    luma_plane(plan, buf, channels, &mut g, threads)?;
                    none.insert(g)
                }
            }
        };
        let luma = plan.space.as_ref().map_or([0.0; 3], |s| s.luma);
        refine(plane, g, window, r, luma, threads);
    }
    Ok(())
}

/// The edge controls after the refine: contrast → shift.
fn apply_edge_tail(plane: &mut [f32], e: &EdgePlan, window: &Window, threads: usize) {
    let (w, h) = (window.width as usize, window.height as usize);
    mask_raster::contrast(plane, e.contrast, threads);
    mask_raster::shift(plane, w, h, e.shift_n, e.shift_f, e.shift_grow, threads);
}

/// A held refined plane: its non-zero box and the samples over it.
type HeldPlane<'g> = (Option<MaskBounds>, &'g [f32]);

/// The refined plane `given` holds at `path` (E62), as its non-zero box and
/// the samples over it; `None` when it holds none there (the refine runs).
/// Refused by `held` and the path when the entry is another op's, was made
/// on another frame size, or was refined for another mask (`key`).
fn held_plane<'g>(
    given: Option<&'g crate::held::HeldMeasurements>,
    path: &str,
    key: RefineKey,
    frame: (u32, u32),
) -> Result<Option<HeldPlane<'g>>, PixlError> {
    let Some(h) = given.filter(|h| h.at(path).is_some()) else {
        return Ok(None);
    };
    match h.take(path, "Refine", frame)? {
        crate::held::Held::Refine {
            key: k,
            rasters,
            bounds,
            plane,
        } if (*k, *rasters) == key => Ok(Some((*bounds, plane))),
        crate::held::Held::Refine { .. } => Err(crate::held::refused(path, REFINED_FOR_ANOTHER)),
        other => Err(crate::held::refused(
            path,
            format!("holds a {}'s measurement", other.kind()),
        )),
    }
}

/// Why a held plane whose key disagrees is refused.
pub(crate) const REFINED_FOR_ANOTHER: &str = "was refined for another mask (its shape, a raster's pixels, its smooth, feather or refine, or the mask's space changed); render without held to refine again";

/// A held plane over its non-zero box, cut to `window` into `out`: exactly
/// the frame's plane there, 0 outside the box.
fn cut_held(bounds: Option<MaskBounds>, plane: &[f32], window: &Window, out: &mut [f32]) {
    out.fill(0.0);
    let Some(b) = bounds else {
        return;
    };
    let x0 = b.x.max(window.x);
    let x1 = (b.x + b.width).min(window.x + window.width);
    let y0 = b.y.max(window.y);
    let y1 = (b.y + b.height).min(window.y + window.height);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let n = (x1 - x0) as usize;
    for y in y0..y1 {
        let from = ((y - b.y) as usize) * b.width as usize + (x0 - b.x) as usize;
        let to = ((y - window.y) as usize) * window.width as usize + (x0 - window.x) as usize;
        out[to..to + n].copy_from_slice(&plane[from..from + n]);
    }
}

/// The entry that holds `plane` (the whole frame's, `window` full) at
/// `path`: its non-zero box (a sample whose bits are not all 0, so a −0.0
/// stays inside) and the samples over it.
fn held_entry(
    path: String,
    frame: (u32, u32),
    key: RefineKey,
    plane: &[f32],
    window: &Window,
) -> crate::held::HeldEntry {
    let w = window.width as usize;
    let mut b: Option<(usize, usize, usize, usize)> = None;
    for (y, row) in plane.chunks_exact(w.max(1)).enumerate() {
        let first = row.iter().position(|v| v.to_bits() != 0);
        let last = row.iter().rposition(|v| v.to_bits() != 0);
        if let (Some(f), Some(l)) = (first, last) {
            b = Some(match b {
                None => (f, y, l, y),
                Some((x0, y0, x1, _)) => (x0.min(f), y0, x1.max(l), y),
            });
        }
    }
    let (bounds, kept) = match b {
        None => (None, Vec::new()),
        Some((x0, y0, x1, y1)) => {
            let bw = x1 - x0 + 1;
            let mut kept = Vec::with_capacity(bw * (y1 - y0 + 1));
            for y in y0..=y1 {
                kept.extend_from_slice(&plane[y * w + x0..y * w + x0 + bw]);
            }
            (
                Some(MaskBounds {
                    x: x0 as u32,
                    y: y0 as u32,
                    width: bw as u32,
                    height: (y1 - y0 + 1) as u32,
                }),
                kept,
            )
        }
    };
    crate::held::HeldEntry {
        path,
        frame,
        value: crate::held::Held::Refine {
            key: key.0,
            rasters: key.1,
            bounds,
            plane: kept.into_boxed_slice(),
        },
    }
}

/// A refine, as stated on [`crate::color::mask::Refine`], by `guide` (the
/// luminance, or the three channels interleaved, as [`RefinePlan::colour`]
/// says), closed to `0..=1`. The guided filter's every step is exact and
/// placed on the frame, so a window gets the frame's plane wherever it holds
/// the refine's reach; the others read all of the buffer (`mask_snap`).
fn refine(
    plane: &mut [f32],
    guide: &[f32],
    window: &Window,
    r: &RefinePlan,
    luma: [f32; 3],
    threads: usize,
) {
    let (w, h) = (window.width as usize, window.height as usize);
    let at = (window.x as usize, window.y as usize);
    match *r {
        RefinePlan::Guided {
            radius_px,
            epsilon,
            colour: false,
        } => crate::color::detail::fast_guided(guide, plane, w, h, at, radius_px, epsilon, threads),
        RefinePlan::Guided {
            radius_px, epsilon, ..
        } => crate::color::detail::fast_guided_colour(
            guide, plane, w, h, at, radius_px, epsilon, threads,
        ),
        RefinePlan::EdgeSnap { distance_px } => {
            return mask_snap::edge_snap(plane, guide, w, h, distance_px, threads);
        }
        RefinePlan::Solver(p) => {
            return mask_snap::bilateral_solver(plane, guide, w, h, luma, &p, threads);
        }
        RefinePlan::Matting {
            band_px,
            epsilon,
            iterations,
        } => return mask_snap::matting(plane, guide, w, h, band_px, epsilon, iterations, threads),
    }
    crate::par::for_each_run(plane, 1, threads, |_, run| {
        for v in run.iter_mut() {
            // NaN cannot come out of a finite guide and plane; if it did, it
            // would select nothing.
            *v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        }
    });
}

/// A [`Refine`] over a `w × h` plane that is not a grade mask's (Pass 127b:
/// a retouch step's hole, a `segment` plane), run as a mask's refine is and
/// closed to `0..=1`. `colour` is the picture the method reads, interleaved
/// RGB (`3 w h`); `luma` the weights the luminance guide takes from it;
/// `at` the plane's top-left pixel in a `frame`-sized frame, whose shorter
/// side the method's lengths are fractions of.
#[expect(clippy::too_many_arguments)]
pub(crate) fn refine_plane(
    plane: &mut [f32],
    colour: &[f32],
    luma: [f32; 3],
    (w, h): (usize, usize),
    at: (usize, usize),
    frame: (u32, u32),
    r: &Refine,
    threads: usize,
) {
    let plan = RefinePlan::of(r, frame.0, frame.1);
    let window = Window {
        frame_width: frame.0,
        frame_height: frame.1,
        x: at.0 as u32,
        y: at.1 as u32,
        width: w as u32,
        height: h as u32,
    };
    if plan.colour() {
        refine(plane, colour, &window, &plan, luma, threads);
    } else {
        let y: Vec<f32> = colour
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| luma[0] * p[0] + luma[1] * p[1] + luma[2] * p[2])
            .collect();
        refine(plane, &y, &window, &plan, luma, threads);
    }
}

/// How far past a plane's support a refine can select, on a `frame`-sized
/// frame (Pass 127b): the guided filter's reach; EdgeSnap's distance and a
/// pixel; matting's band and two (its 3×3 windows); for the bilateral
/// solver, which has no bound of its own, `⌈3 σ_s⌉` — where it is run on a
/// part of the frame (a retouch step), nothing past that is selected.
pub(crate) fn refine_bound(r: &Refine, frame: (u32, u32)) -> usize {
    match RefinePlan::of(r, frame.0, frame.1) {
        RefinePlan::Guided { radius_px, .. } => crate::color::detail::fast_guided_reach(radius_px),
        RefinePlan::EdgeSnap { distance_px } => distance_px + 1,
        RefinePlan::Matting { band_px, .. } => band_px + 2,
        RefinePlan::Solver(p) => (3.0 * p.sigma_px).ceil() as usize,
    }
}

/// How far a refine reads past each pixel it makes on a `frame`-sized frame
/// (`usize::MAX`: the whole frame), for the graph's `PlaneRefine`.
pub(crate) fn refine_reach(r: &Refine, frame: (u32, u32)) -> usize {
    RefinePlan::of(r, frame.0, frame.1).reach()
}

/// The picture as a refine reads it, for the graph's `PlaneRefine`: its three
/// channels interleaved in the stated `space` (the one sample three times on
/// one channel), and that space's luma weights.
pub(crate) fn refine_guide(
    space: &GradeSpace,
    buf: &[f32],
    channels: u8,
    hdr_scale: Option<HdrScale>,
    threads: usize,
) -> Result<(Vec<f32>, [f32; 3]), PixlError> {
    let sp = plan_space(space, "space", channels == 1, hdr_scale)?;
    let luma = sp.luma;
    let plan = MaskPlan {
        components: Vec::new(),
        edge: None,
        edge_key: None,
        invert: false,
        space: Some(sp),
        width: 0,
        height: 0,
    };
    let pixels = buf.len() / channels.max(1) as usize;
    Ok((colour_planes(&plan, buf, channels, pixels, threads)?, luma))
}

/// A refine's words for a report, on a `frame`-sized frame.
pub(crate) fn describe_refine(r: &Refine, frame: (u32, u32)) -> String {
    RefinePlan::of(r, frame.0, frame.1).describe("")
}

/// A gradient over `window` of the frame: each sample the gradient at its
/// pixel's centre in frame pixels, so a window gets exactly the values the
/// full frame has there, and any split into runs of rows the same values.
fn gradient_plane(g: &Gradient, window: &Window, out: &mut [f32], threads: usize) {
    let w = window.width as usize;
    if w == 0 {
        return;
    }
    let (x0, y0) = (window.x as usize, window.y as usize);
    crate::par::for_each_run_min(
        out,
        w,
        crate::par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = (y0 + first + r) as f64 + 0.5;
                for (i, v) in row.iter_mut().enumerate() {
                    *v = g.at((x0 + i) as f64 + 0.5, y);
                }
            }
        },
    );
}

/// A mask, evaluated.
pub struct Evaluated {
    /// One weight per pixel, in `0.0..=1.0`.
    pub plane: Vec<f32>,
    /// Where the plane is non-zero **at all**, or `None` when it is zero
    /// everywhere — in the buffer's own pixels, since it is what the buffer
    /// is cropped by (the report's `bounds` are in the frame's).
    ///
    /// Not the same as `report.bounds`, which uses the reporting threshold:
    /// this one is exact, and that is what makes it safe to crop by. Outside
    /// it the blend weight is exactly zero, so the samples there are
    /// bit-identical to the input whether the work ran over them or not.
    pub support: Option<MaskBounds>,
    pub report: MaskReport,
}

/// The key weight of every pixel, read in the mask's own space.
///
/// The transform runs a window at a time rather than on the whole frame: a
/// keyed mask then costs one plane and 768 KB, not a second copy of the image.
fn range_plane(
    plan: &MaskPlan,
    key: &HslKey,
    buf: &[f32],
    channels: u8,
    ctx: &mut Ctx,
    out: &mut [f32],
    threads: usize,
) -> Result<(), PixlError> {
    let space = plan.space.as_ref().ok_or_else(|| {
        PixlError::invalid(
            "grade.layers[].mask.space",
            "a component keys the pixels but the mask names no space to key in",
        )
    })?;
    let ch = channels as usize;
    if buf.len() != out.len() * ch {
        return Err(PixlError::grade(
            "mask",
            format!(
                "a keyed component needs {} samples to key {} pixels, the buffer holds {}",
                out.len() * ch,
                out.len(),
                buf.len()
            ),
        ));
    }
    let keyed = Ctx {
        luma: space.luma,
        clamped: 0,
    };

    // Runs of whole pixels on the caller's threads; inside a run, windows of
    // `KEY_CHUNK` pixels are moved into the key's space in a scratch copy, so
    // the image is never copied whole. Each weight depends on its own pixel
    // only, so the plane is the same whatever the split.
    // Only what the runs read crosses into them (a `Profile` is not `Sync`).
    let (into, hdr_move) = (space.into.as_ref(), space.hdr);
    let to_2020 = pixlrgb::to_rec2020();
    let results = crate::par::map_runs(out, 1, threads, |first, slots| {
        let mut moved: Vec<f32> = Vec::new();
        for (ci, slot) in slots.chunks_mut(KEY_CHUNK).enumerate() {
            let start = (first + ci * KEY_CHUNK) * ch;
            let chunk = &buf[start..start + slot.len() * ch];
            let view: &[f32] = if let Some(into) = into {
                moved.clear();
                moved.extend_from_slice(chunk);
                into.apply(&mut moved, 1)?;
                &moved
            } else if let Some((transfer, scale)) = hdr_move {
                // Into the Rec.2100 signal as a grade stage enters it:
                // Rec.2020's primaries first.
                moved.clear();
                moved.extend_from_slice(chunk);
                pixlrgb::apply(&mut moved, ch, &to_2020);
                for v in moved.iter_mut() {
                    *v = (*v * scale.white_nits).max(0.0);
                }
                hdr::nits_to_signal(&mut moved, channels, transfer, scale.peak_nits)?;
                for v in moved.iter_mut() {
                    *v = v.clamp(0.0, 1.0);
                }
                &moved
            } else {
                chunk
            };
            for (px, m) in view.chunks_exact(ch).zip(slot.iter_mut()) {
                *m = key_weight(px, key, &keyed);
            }
        }
        Ok::<(), PixlError>(())
    });
    for r in results {
        r?;
    }

    ctx.clamped += keyed.clamped;
    Ok(())
}

/// The luminance of every pixel in the mask's own space (its luma weights;
/// the sample itself on one channel), moved a window at a time as
/// [`range_plane`] moves them.
fn luma_plane(
    plan: &MaskPlan,
    buf: &[f32],
    channels: u8,
    out: &mut [f32],
    threads: usize,
) -> Result<(), PixlError> {
    let luma = plan.space.as_ref().map_or([0.0; 3], |s| s.luma);
    let ch = channels as usize;
    read_in_space(plan, buf, channels, out, 1, threads, |px, slot| {
        slot[0] = if ch == 1 {
            px[0]
        } else {
            luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2]
        };
    })
}

/// Every pixel's three samples in the mask's own space, interleaved (the one
/// sample three times on one channel): the guide of a colour refine
/// (Pass 127).
fn colour_planes(
    plan: &MaskPlan,
    buf: &[f32],
    channels: u8,
    pixels: usize,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let mut out = vec![0f32; pixels * 3];
    let ch = channels as usize;
    read_in_space(plan, buf, channels, &mut out, 3, threads, |px, slot| {
        if ch == 1 {
            slot.fill(px[0]);
        } else {
            slot.copy_from_slice(&px[..3]);
        }
    })?;
    Ok(out)
}

/// Move `buf` into the mask's space a window at a time, as [`range_plane`]
/// moves it, and hand each pixel to `write` with its `unit` samples of `out`.
fn read_in_space<F>(
    plan: &MaskPlan,
    buf: &[f32],
    channels: u8,
    out: &mut [f32],
    unit: usize,
    threads: usize,
    write: F,
) -> Result<(), PixlError>
where
    F: Fn(&[f32], &mut [f32]) + Sync,
{
    let space = plan.space.as_ref().ok_or_else(|| {
        PixlError::invalid(
            "grade.layers[].mask.space",
            "a component reads the pixels but the mask names no space to read them in",
        )
    })?;
    let ch = channels as usize;
    if buf.len() * unit != out.len() * ch {
        return Err(PixlError::grade(
            "mask",
            format!(
                "reading the pixels needs {} samples for {} pixels, the buffer holds {}",
                out.len() / unit * ch,
                out.len() / unit,
                buf.len()
            ),
        ));
    }
    let (into, hdr_move) = (space.into.as_ref(), space.hdr);
    let to_2020 = pixlrgb::to_rec2020();
    let results = crate::par::map_runs(out, unit, threads, |first, slots| {
        let mut moved: Vec<f32> = Vec::new();
        for (ci, slot) in slots.chunks_mut(KEY_CHUNK * unit).enumerate() {
            let start = (first + ci * KEY_CHUNK) * ch;
            let chunk = &buf[start..start + slot.len() / unit * ch];
            let view: &[f32] = if let Some(into) = into {
                moved.clear();
                moved.extend_from_slice(chunk);
                into.apply(&mut moved, 1)?;
                &moved
            } else if let Some((transfer, scale)) = hdr_move {
                // Into the Rec.2100 signal as a grade stage enters it:
                // Rec.2020's primaries first.
                moved.clear();
                moved.extend_from_slice(chunk);
                pixlrgb::apply(&mut moved, ch, &to_2020);
                for v in moved.iter_mut() {
                    *v = (*v * scale.white_nits).max(0.0);
                }
                hdr::nits_to_signal(&mut moved, channels, transfer, scale.peak_nits)?;
                for v in moved.iter_mut() {
                    *v = v.clamp(0.0, 1.0);
                }
                &moved
            } else {
                chunk
            };
            for (px, m) in view.chunks_exact(ch).zip(slot.chunks_exact_mut(unit)) {
                write(px, m);
            }
        }
        Ok::<(), PixlError>(())
    });
    for r in results {
        r?;
    }
    Ok(())
}

struct Measured {
    coverage: f32,
    weighted: f32,
    bounds: Option<MaskBounds>,
    support: Option<MaskBounds>,
}

/// What the finished plane selects: the fraction it touches meaningfully, its
/// mean, the box around what it selects, and the exact box outside which it is
/// zero.
fn measure(mask: &[f32], w: usize, h: usize) -> Measured {
    let mut touched = 0usize;
    let mut total = 0f64;
    let (mut bx0, mut by0, mut bx1, mut by1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let (mut sx0, mut sy0, mut sx1, mut sy1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    let mut any = false;
    for y in 0..h {
        for x in 0..w {
            let m = mask[y * w + x];
            total += m as f64;
            if m > 0.0 {
                any = true;
                sx0 = sx0.min(x);
                sy0 = sy0.min(y);
                sx1 = sx1.max(x);
                sy1 = sy1.max(y);
            }
            if m > 0.001 {
                touched += 1;
                bx0 = bx0.min(x);
                by0 = by0.min(y);
                bx1 = bx1.max(x);
                by1 = by1.max(y);
            }
        }
    }
    let n = (w * h).max(1);
    let box_of = |x0: usize, y0: usize, x1: usize, y1: usize| MaskBounds {
        x: x0 as u32,
        y: y0 as u32,
        width: (x1 - x0 + 1) as u32,
        height: (y1 - y0 + 1) as u32,
    };
    Measured {
        coverage: touched as f32 / n as f32,
        weighted: (total / n as f64) as f32,
        bounds: (touched > 0).then(|| box_of(bx0, by0, bx1, by1)),
        support: any.then(|| box_of(sx0, sy0, sx1, sy1)),
    }
}

impl MaskPlan {
    /// Whether a component or a refine reads the picture (the mask then
    /// states the space it reads it in).
    pub(crate) fn reads_picture(&self) -> bool {
        self.space.is_some()
    }

    /// [`MaskPlan::feather_support`] with the refined planes `held` holds for
    /// this mask at `field` (E62): a held refine's part reaches only what its
    /// contrast and shift do; a held edge refine stands for every component.
    /// The same as [`support_of_held`] from the request.
    pub(crate) fn feather_support_held(
        &self,
        field: &str,
        held: Option<&crate::held::HeldMeasurements>,
    ) -> usize {
        if let Some((e, _)) = &self.edge
            && e.whole_frame_refine()
            && holds(held, field, RefineAt::Edge)
        {
            return e.tail_reach();
        }
        let components = self
            .components
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if c.edge.whole_frame_refine() && holds(held, field, RefineAt::Component(i)) {
                    c.edge.tail_reach()
                } else {
                    c.feather_support()
                }
            })
            .max()
            .unwrap_or(0);
        components.saturating_add(self.edge.as_ref().map_or(0, |(e, _)| e.reach()))
    }

    /// The rectangle of a `width × height` buffer a masked run has to cover
    /// to be indistinguishable from a run over all of it, given where the
    /// mask is actually non-zero (`support`, in the buffer's pixels) and how
    /// far the operations inside read.
    ///
    /// Outside `support` the blend weight is exactly zero, so those samples
    /// come out bit-identical to the input whether or not the operations saw
    /// them; inside it, every operation has its full context because the
    /// rectangle is grown by `pad` on every side. `None` means the answer is
    /// the whole frame — which is what `pad` saturating (a denoiser, which
    /// *measures* what it is shown and cannot be made local at any padding)
    /// comes to.
    pub fn work_rect(
        &self,
        support: Option<MaskBounds>,
        pad: usize,
        width: u32,
        height: u32,
    ) -> Option<MaskBounds> {
        let rect = support?.grown(pad, width, height);
        // Cropping costs a copy in and a copy out; below about a third of the
        // frame saved it is not worth making. Either answer produces the same
        // pixels, so this is a speed choice and not a decision about the
        // picture — `MaskReport::ran_over` says which was taken.
        let area = rect.width as u64 * rect.height as u64;
        let whole = width as u64 * height as u64;
        (area * 10 < whole * 7).then_some(rect)
    }

    /// A rectangle of `window`, in its own pixels, outside which this mask's
    /// plane over it is exactly 0, from what the shapes state: no pixel of
    /// the picture is read, so a device can crop by it before it has made
    /// the plane ([`MaskPlan::work_rect`] takes it as the CPU's measured
    /// support). `None` where the mask can mark nothing in the window. The
    /// whole window where only the pixels could tell (a key, a wand, edges,
    /// a refine) and under any inversion.
    pub(crate) fn marks(&self, window: &Window) -> Option<MaskBounds> {
        let (width, height) = (self.width, self.height);
        let all = MaskBounds {
            x: 0,
            y: 0,
            width,
            height,
        };
        let mut acc: Option<MaskBounds> = None;
        for c in &self.components {
            let own = match c.invert || c.edge.refine.is_some() {
                true => Some(all),
                false => c
                    .shape
                    .marks(width, height)
                    .map(|b| b.grown(c.feather_support(), width, height)),
            };
            // `MaskMode::combine`: where the result can be above 0.
            acc = match c.mode {
                MaskMode::Add => match (acc, own) {
                    (Some(a), Some(b)) => Some(a.union(b)),
                    (a, b) => a.or(b),
                },
                MaskMode::Subtract => acc,
                MaskMode::Intersect => acc.zip(own).and_then(|(a, b)| a.intersect(b)),
            };
        }
        acc = match &self.edge {
            Some((e, _)) if e.refine.is_some() => Some(all),
            Some((e, _)) => acc.map(|b| b.grown(e.reach(), width, height)),
            None => acc,
        };
        if self.invert {
            acc = Some(all);
        }
        let seen = MaskBounds {
            x: window.x,
            y: window.y,
            width: window.width,
            height: window.height,
        };
        acc?.intersect(seen).map(|b| MaskBounds {
            x: b.x - window.x,
            y: b.y - window.y,
            ..b
        })
    }
}

impl MaskBounds {
    /// Grown by `pad` on every side, held to a `width × height` buffer.
    fn grown(self, pad: usize, width: u32, height: u32) -> MaskBounds {
        let grow = u32::try_from(pad).unwrap_or(u32::MAX);
        let x = self.x.saturating_sub(grow);
        let y = self.y.saturating_sub(grow);
        let right = self.x.saturating_add(self.width).saturating_add(grow);
        let bottom = self.y.saturating_add(self.height).saturating_add(grow);
        MaskBounds {
            x,
            y,
            width: right.min(width) - x,
            height: bottom.min(height) - y,
        }
    }

    fn union(self, o: MaskBounds) -> MaskBounds {
        let (x, y) = (self.x.min(o.x), self.y.min(o.y));
        MaskBounds {
            x,
            y,
            width: (self.x + self.width).max(o.x + o.width) - x,
            height: (self.y + self.height).max(o.y + o.height) - y,
        }
    }

    /// `None` where the two share no pixel.
    fn intersect(self, o: MaskBounds) -> Option<MaskBounds> {
        let (x, y) = (self.x.max(o.x), self.y.max(o.y));
        let right = (self.x + self.width).min(o.x + o.width);
        let bottom = (self.y + self.height).min(o.y + o.height);
        (right > x && bottom > y).then(|| MaskBounds {
            x,
            y,
            width: right - x,
            height: bottom - y,
        })
    }
}

impl ShapePlan {
    /// A rectangle of the `width × height` frame outside which the shape's
    /// coverage is exactly 0; the whole frame for a shape read off the
    /// picture; `None` for a shape that covers none of it.
    fn marks(&self, width: u32, height: u32) -> Option<MaskBounds> {
        match self {
            ShapePlan::Range(_) | ShapePlan::Edges(..) | ShapePlan::Wand(_) => Some(MaskBounds {
                x: 0,
                y: 0,
                width,
                height,
            }),
            ShapePlan::Polygon(p) => around(
                p.contours
                    .iter()
                    .flat_map(|c| &c.points)
                    .map(|q| in_pixels(*q, width, height)),
                width,
                height,
            ),
            // The device uploads this very plane, so its own zeros are exact.
            ShapePlan::Raster(plane) => around(
                plane
                    .chunks_exact(width as usize)
                    .enumerate()
                    .filter_map(|(y, row)| {
                        let first = row.iter().position(|v| *v > 0.0)?;
                        let last = row.iter().rposition(|v| *v > 0.0)?;
                        Some([
                            (first as f64, y as f64),
                            ((last + 1) as f64, (y + 1) as f64),
                        ])
                    })
                    .flatten(),
                width,
                height,
            ),
            ShapePlan::Gradient(g) => around(g.corners(width, height), width, height),
            ShapePlan::Strokes(s) => around(s.corners(), width, height),
        }
    }
}

/// The pixels of a `width × height` frame in the box around `points` (frame
/// pixels), and one more each way for the rounding of a kernel in `f32`;
/// `None` when that holds none.
fn around(
    points: impl IntoIterator<Item = (f64, f64)>,
    width: u32,
    height: u32,
) -> Option<MaskBounds> {
    let (x0, y0, x1, y1) = points
        .into_iter()
        .map(|(x, y)| (x, y, x, y))
        .reduce(|a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)))?;
    let low = |v: f64, n: u32| (v.floor() - 1.0).clamp(0.0, f64::from(n)) as u32;
    let high = |v: f64, n: u32| (v.ceil() + 1.0).clamp(0.0, f64::from(n)) as u32;
    let (x, y) = (low(x0, width), low(y0, height));
    let (right, bottom) = (high(x1, width), high(y1, height));
    (right > x && bottom > y).then(|| MaskBounds {
        x,
        y,
        width: right - x,
        height: bottom - y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::GradeSpace;
    use crate::color::mask::{
        BilateralSolver, Contour, EdgeSnap, FillRule, GuidedRefine, MaskComponent, MaskEdge,
        Matting, Point, Radii, Refine, RefineGuide,
    };

    fn rect_polygon(x0: f32, y0: f32, x1: f32, y1: f32) -> Polygon {
        Polygon {
            contours: vec![Contour {
                points: vec![
                    Point { x: x0, y: y0 },
                    Point { x: x1, y: y0 },
                    Point { x: x1, y: y1 },
                    Point { x: x0, y: y1 },
                ],
            }],
            fill_rule: FillRule::NonZero,
        }
    }

    fn component(p: Polygon, mode: MaskMode) -> MaskComponent {
        MaskComponent {
            shape: MaskShape::Polygon(p),
            mode,
            opacity: 1.0,
            invert: false,
            feather: Feather::NONE,
            refine: None,
            smooth: 0.0,
            contrast: 0.0,
            shift: 0.0,
        }
    }

    fn mask_of(components: Vec<MaskComponent>) -> Mask {
        Mask {
            components,
            edge: None,
            invert: false,
            space: None,
        }
    }

    fn evaluate_mask(mask: &Mask, w: u32, h: u32) -> (Vec<f32>, MaskReport) {
        let e = evaluate_full(mask, w, h);
        (e.plane, e.report)
    }

    fn evaluate_full(mask: &Mask, w: u32, h: u32) -> Evaluated {
        let plan = plan(mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap();
        let mut ctx = Ctx {
            luma: [0.2126, 0.7152, 0.0722],
            clamped: 0,
        };
        evaluate(&plan, &[], 3, &Window::full(w, h), 1, &mut ctx).unwrap()
    }

    /// A request that states no channels validates a grey source as colour,
    /// so the plan refuses a key that one channel cannot answer.
    #[test]
    fn a_hue_or_saturation_key_is_refused_on_one_channel() {
        let band = Some(crate::color::grade::KeyBand {
            centre: 0.5,
            width: 0.1,
            softness: 0.1,
        });
        for (hue, saturation) in [(band, None), (None, band)] {
            let mut c = component(rect_polygon(0.0, 0.0, 1.0, 1.0), MaskMode::Add);
            c.shape = MaskShape::Range(crate::color::grade::HslKey {
                hue,
                saturation,
                luma: None,
                blur_radius: 0,
                invert: false,
            });
            let mut mask = mask_of(vec![c]);
            mask.space = Some(GradeSpace::LinearWorking);
            assert!(matches!(
                plan(&mask, "mask", 4, 4, true, None, crate::limits::Cap::NONE),
                Err(PixlError::Unsupported { operation, .. })
                    if operation == "mask key on a single-channel image"
            ));
            assert!(plan(&mask, "mask", 4, 4, false, None, crate::limits::Cap::NONE).is_ok());
        }
    }

    #[test]
    fn intersecting_keeps_only_the_overlap_and_the_bounds_say_so() {
        let mask = Mask {
            components: vec![
                component(rect_polygon(0.0, 0.0, 0.6, 1.0), MaskMode::Add),
                component(rect_polygon(0.4, 0.2, 1.0, 0.8), MaskMode::Intersect),
            ],
            edge: None,
            invert: false,
            space: None,
        };
        let (_, report) = evaluate_mask(&mask, 100, 100);
        let b = report.bounds.expect("the overlap is not empty");
        assert_eq!((b.x, b.y, b.width, b.height), (40, 20, 20, 60));
    }

    #[test]
    fn an_inverted_mask_is_the_complement() {
        let inside = Mask {
            components: vec![component(rect_polygon(0.2, 0.2, 0.8, 0.8), MaskMode::Add)],
            edge: None,
            invert: false,
            space: None,
        };
        let mut outside = inside.clone();
        outside.invert = true;
        let (a, _) = evaluate_mask(&inside, 64, 64);
        let (b, _) = evaluate_mask(&outside, 64, 64);
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x + y - 1.0).abs() < 1e-6, "sample {i}: {x} + {y}");
        }
    }

    #[test]
    fn a_component_opacity_scales_what_it_contributes() {
        let mask = Mask {
            components: vec![MaskComponent {
                opacity: 0.25,
                ..component(rect_polygon(0.0, 0.0, 1.0, 1.0), MaskMode::Add)
            }],
            edge: None,
            invert: false,
            space: None,
        };
        let (plane, report) = evaluate_mask(&mask, 32, 32);
        assert!(plane.iter().all(|&v| (v - 0.25).abs() < 1e-6));
        assert!((report.weighted_coverage - 0.25).abs() < 1e-4);
        assert!(
            (report.coverage - 1.0).abs() < 1e-6,
            "it still touches the whole frame"
        );
    }

    #[test]
    fn the_work_rect_grows_the_measured_support_and_stops_at_the_frame() {
        let mask = Mask {
            components: vec![component(rect_polygon(0.4, 0.4, 0.6, 0.6), MaskMode::Add)],
            edge: None,
            invert: false,
            space: None,
        };
        let p = plan(
            &mask,
            "mask",
            100,
            100,
            false,
            None,
            crate::limits::Cap::NONE,
        )
        .unwrap();
        let e = evaluate_full(&mask, 100, 100);
        let support = e.support.expect("the square selects something");
        // 0.4 and 0.6 of 100 px are 40 and 60 — and `0.6f32 * 100.0` is
        // 60.000004, so the last column catches a four-millionth of a pixel.
        // Support is where the plane is non-zero *at all*, so it counts; that
        // exactness is the point, since it is what the crop relies on.
        assert_eq!(
            (support.x, support.y, support.width, support.height),
            (40, 40, 21, 20)
        );

        // Grown by what the operations inside need, and no further.
        let r = p.work_rect(e.support, 6, 100, 100).unwrap();
        assert_eq!((r.x, r.y, r.width, r.height), (34, 34, 33, 32));

        // A reach that would cover most of the frame is not worth the copy.
        assert!(p.work_rect(e.support, 1000, 100, 100).is_none());
    }

    #[test]
    fn a_feathered_masks_support_is_exactly_its_shape_plus_the_blurs_reach() {
        let shape = rect_polygon(0.4, 0.4, 0.6, 0.6);
        let hard = Mask {
            components: vec![component(shape.clone(), MaskMode::Add)],
            edge: None,
            invert: false,
            space: None,
        };
        let soft = Mask {
            components: vec![MaskComponent {
                feather: Feather {
                    radius: 0.04, // 4 px on a 100 px side
                    edge: FeatherEdge::Zero,
                },
                ..component(shape, MaskMode::Add)
            }],
            edge: None,
            invert: false,
            space: None,
        };
        let a = evaluate_full(&hard, 100, 100).support.unwrap();
        let b = evaluate_full(&soft, 100, 100).support.unwrap();
        // Three box passes of radius 4 reach exactly 12 px and not one more.
        // If the filter left its arithmetic noise behind, this would run to
        // the frame's edge and cropping to the support would be unsound.
        assert_eq!((a.x, a.y), (40, 40));
        assert_eq!((b.x, b.y), (28, 28));
        // The columns the shape fully covers are 40..=59; its 60th column
        // holds four millionths of a pixel (`0.6f32 * 100.0` is 60.000004),
        // which the blur divides by 9³ and the snap then takes to zero. So the
        // feathered plane ends 12 px past column 59, not past column 60.
        assert_eq!((b.x + b.width, b.y + b.height), (72, 72));
    }

    #[test]
    fn an_inverted_mask_selects_the_outside_so_there_is_nothing_to_crop_to() {
        let mask = Mask {
            components: vec![component(rect_polygon(0.4, 0.4, 0.6, 0.6), MaskMode::Add)],
            edge: None,
            invert: true,
            space: None,
        };
        let p = plan(
            &mask,
            "mask",
            100,
            100,
            false,
            None,
            crate::limits::Cap::NONE,
        )
        .unwrap();
        let e = evaluate_full(&mask, 100, 100);
        assert!(p.work_rect(e.support, 0, 100, 100).is_none());
    }

    /// A region evaluates the same mask over a window of the frame: the
    /// plane is that rectangle of the full one (bit for bit, away from the
    /// window's inner edges by the feather's reach), and the report speaks in
    /// frame pixels.
    #[test]
    fn a_window_of_the_frame_gets_that_rectangle_of_the_plane_and_frame_bounds() {
        let (fw, fh) = (160u32, 120u32);
        let mask = Mask {
            components: vec![
                MaskComponent {
                    feather: Feather {
                        radius: 0.025, // 3 px on the 120 px side
                        edge: FeatherEdge::Zero,
                    },
                    ..component(rect_polygon(0.3, 0.25, 0.7, 0.75), MaskMode::Add)
                },
                component(rect_polygon(0.45, 0.4, 0.55, 0.6), MaskMode::Subtract),
            ],
            edge: None,
            invert: false,
            space: None,
        };
        let p = plan(&mask, "mask", fw, fh, false, None, crate::limits::Cap::NONE).unwrap();
        let mut ctx = Ctx {
            luma: [0.2126, 0.7152, 0.0722],
            clamped: 0,
        };
        let full = evaluate(&p, &[], 3, &Window::full(fw, fh), 3, &mut ctx).unwrap();
        let win = Window {
            frame_width: fw,
            frame_height: fh,
            x: 20,
            y: 10,
            width: 110,
            height: 100,
        };
        let part = evaluate(&p, &[], 3, &win, 2, &mut ctx).unwrap();
        let reach = 9; // three passes of 3 px
        for y in reach..100 - reach {
            for x in reach..110 - reach {
                let a = part.plane[y * 110 + x];
                let b = full.plane[(10 + y) * fw as usize + 20 + x];
                assert_eq!(a.to_bits(), b.to_bits(), "({x}, {y}) of the window");
            }
        }
        // The shape lies well inside the window, so the bounds agree — in the
        // frame's pixels — and the support is the same box in the buffer's.
        assert_eq!(part.report.bounds, full.report.bounds);
        let (s, t) = (part.support.unwrap(), full.support.unwrap());
        assert_eq!(
            (s.x + 20, s.y + 10, s.width, s.height),
            (t.x, t.y, t.width, t.height)
        );
        assert_eq!(
            part.report.ran_over,
            MaskBounds {
                x: 20,
                y: 10,
                width: 110,
                height: 100
            }
        );
        // A window that is not of the planned frame is an error, not a panic.
        let wrong = Window::full(fw + 1, fh);
        assert!(evaluate(&p, &[], 3, &wrong, 1, &mut ctx).is_err());
    }

    fn shape_mask(shape: MaskShape) -> Mask {
        Mask {
            components: vec![MaskComponent {
                shape,
                mode: MaskMode::Add,
                opacity: 1.0,
                invert: false,
                feather: Feather::NONE,
                refine: None,
                smooth: 0.0,
                contrast: 0.0,
                shift: 0.0,
            }],
            edge: None,
            invert: false,
            space: None,
        }
    }

    fn pt(x: f32, y: f32) -> Point {
        Point { x, y }
    }

    fn plane_of(shape: MaskShape, w: u32, h: u32) -> Vec<f32> {
        evaluate_full(&shape_mask(shape), w, h).plane
    }

    /// [`MaskPlan::marks`] sizes a device's crop with no plane to read: it
    /// must hold every pixel the evaluated plane is above 0 at, whole and
    /// over a window, and be a part of the frame for a mask of shapes that
    /// bound themselves.
    #[test]
    fn what_a_mask_marks_holds_every_pixel_it_selects() {
        use crate::color::mask::{BrushStroke, BrushStrokes, Dab};
        let (w, h) = (200u32, 100u32);
        let radial = |feather| {
            MaskShape::RadialGradient(RadialGradient {
                centre: pt(0.3, 0.6),
                radii: Radii { x: 0.3, y: 0.1 },
                rotation: 30.0,
                feather,
                ramp: Ramp::Smoothstep,
            })
        };
        let linear = MaskShape::LinearGradient(LinearGradient {
            from: pt(0.1, 0.5),
            to: pt(0.35, 0.6),
            ramp: Ramp::Linear,
        });
        let band = MaskShape::BidirectionalGradient(BidirectionalGradient {
            from: pt(0.6, 0.4),
            centre: pt(0.7, 0.45),
            to: pt(0.8, 0.5),
            ramp: Ramp::Smoothstep,
        });
        let dab = |x, y| Dab {
            x,
            y,
            radius: 0.08,
            pressure: 1.0,
        };
        let brush = MaskShape::Strokes(BrushStrokes {
            strokes: vec![BrushStroke {
                dabs: vec![dab(-0.05, 0.1), dab(0.2, 0.3)],
                softness: 0.5,
                flow: 0.8,
            }],
        });
        let polygon = |x0, x1| MaskShape::Polygon(rect_polygon(x0, 0.2, x1, 0.5));
        let soft = MaskComponent {
            feather: Feather {
                radius: 0.03,
                edge: FeatherEdge::Extend,
            },
            smooth: 0.01,
            shift: 0.02,
            ..shape_mask(polygon(0.4, 0.5)).components.remove(0)
        };
        let two = |second: MaskShape, mode| {
            let mut mask = shape_mask(polygon(0.4, 0.5));
            let first = mask.components[0].clone();
            mask.components.push(MaskComponent {
                shape: second,
                mode,
                ..first
            });
            mask
        };
        let grown = Mask {
            edge: Some(MaskEdge {
                grow: 0.04,
                smooth: 0.0,
                feather: Feather {
                    radius: 0.02,
                    edge: FeatherEdge::Zero,
                },
                refine: None,
                contrast: 0.2,
                shift: 0.01,
            }),
            ..shape_mask(radial(0.0))
        };
        let mut turned = shape_mask(radial(0.4));
        turned.components[0].invert = true;
        let inverted = Mask {
            invert: true,
            ..shape_mask(radial(0.4))
        };
        // (name, mask, whether the mask bounds itself)
        let cases = [
            ("radial", shape_mask(radial(0.5)), true),
            ("hard radial", shape_mask(radial(0.0)), true),
            ("linear", shape_mask(linear), true),
            ("bidirectional", shape_mask(band.clone()), true),
            ("brush", shape_mask(brush.clone()), true),
            ("feathered", mask_of(vec![soft]), true),
            ("union", two(brush, MaskMode::Add), true),
            ("difference", two(band.clone(), MaskMode::Subtract), true),
            (
                "overlap",
                two(polygon(0.45, 0.9), MaskMode::Intersect),
                true,
            ),
            ("edge controls", grown, true),
            ("inverted component", turned, false),
            ("inverted mask", inverted, false),
        ];
        let within = |s: MaskBounds, m: MaskBounds| {
            m.x <= s.x
                && m.y <= s.y
                && s.x + s.width <= m.x + m.width
                && s.y + s.height <= m.y + m.height
        };
        let part = Window {
            frame_width: w,
            frame_height: h,
            x: 40,
            y: 20,
            width: 100,
            height: 60,
        };
        for (name, mask, bounded) in cases {
            let planned = plan(&mask, "mask", w, h, false, None, Cap::NONE).unwrap();
            for window in [Window::full(w, h), part] {
                let mut ctx = Ctx {
                    luma: [0.2126, 0.7152, 0.0722],
                    clamped: 0,
                };
                let made = evaluate(&planned, &[], 3, &window, 1, &mut ctx).unwrap();
                let marks = planned.marks(&window);
                if let Some(s) = made.support {
                    assert!(
                        marks.is_some_and(|m| within(s, m)),
                        "{name}: {marks:?} misses {s:?}"
                    );
                }
            }
            let marks = planned.marks(&Window::full(w, h)).unwrap();
            let area = marks.width * marks.height;
            assert_eq!(area < w * h, bounded, "{name}: {marks:?}");
        }
        // A raster is bounded by its own non-zero samples, one pixel let out.
        let mut plane = vec![0.0f32; (w * h) as usize];
        plane[(30 * w + 50) as usize] = 0.5;
        plane[(40 * w + 70) as usize] = 1.0;
        assert_eq!(
            ShapePlan::Raster(Arc::new(plane)).marks(w, h),
            Some(MaskBounds {
                x: 49,
                y: 29,
                width: 23,
                height: 13
            })
        );
    }

    #[test]
    fn a_linear_gradient_lands_on_pixel_centres_exactly() {
        // 100 px wide: from x = 25 to x = 75. Pixel 24's centre is 24.5,
        // before the from line, and pixel 75's is 75.5, past the to line.
        let p = plane_of(
            MaskShape::LinearGradient(LinearGradient {
                from: pt(0.25, 0.5),
                to: pt(0.75, 0.5),
                ramp: Ramp::Linear,
            }),
            100,
            10,
        );
        for y in 0..10 {
            let row = &p[y * 100..(y + 1) * 100];
            assert!(row[..25].iter().all(|&v| v == 1.0), "row {y}: before from");
            assert!(row[75..].iter().all(|&v| v == 0.0), "row {y}: past to");
            for (x, &v) in row.iter().enumerate().take(75).skip(25) {
                let want = (1.0 - (x as f64 + 0.5 - 25.0) / 50.0) as f32;
                assert_eq!(v, want, "({x}, {y})");
            }
        }
    }

    #[test]
    fn a_gradients_lines_are_perpendicular_on_screen_not_in_fractions() {
        // On a 200x100 frame, (0, 0) → (0.5, 1) is (0, 0) → (100, 100) in
        // pixels: 45°, so the coverage is constant along x + y = const.
        let p = plane_of(
            MaskShape::LinearGradient(LinearGradient {
                from: pt(0.0, 0.0),
                to: pt(0.5, 1.0),
                ramp: Ramp::Smoothstep,
            }),
            200,
            100,
        );
        for (a, b) in [
            ((10, 50), (50, 10)),
            ((0, 99), (99, 0)),
            ((70, 30), (40, 60)),
        ] {
            assert_eq!(p[a.1 * 200 + a.0], p[b.1 * 200 + b.0], "{a:?} and {b:?}");
        }
    }

    #[test]
    fn a_bidirectional_gradient_peaks_on_its_centre_line_with_sides_of_their_own() {
        // Rows: from y = 10 to y = 90 with the centre at 30, so the near side
        // is 20 px and the far side 60.
        let shape = |centre_x: f32| {
            MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: pt(0.5, 0.1),
                centre: pt(centre_x, 0.3),
                to: pt(0.5, 0.9),
                ramp: Ramp::Linear,
            })
        };
        let p = plane_of(shape(0.5), 4, 100);
        let at = |y: usize| p[y * 4];
        for y in 0..10 {
            assert_eq!(at(y), 0.0, "before from, row {y}");
        }
        for y in 90..100 {
            assert_eq!(at(y), 0.0, "past to, row {y}");
        }
        // Row 29's centre is half a pixel short of the line, row 30's half
        // past it: one step of each side's own ramp.
        let close = |y: usize, want: f64| {
            assert!(
                (at(y) as f64 - want).abs() < 1e-6,
                "row {y}: {} against {want}",
                at(y)
            )
        };
        close(29, 19.5 / 20.0);
        close(30, 1.0 - 0.5 / 60.0);
        close(19, 9.5 / 20.0);
        close(60, 1.0 - 30.5 / 60.0);
        // Only the centre's projection counts.
        assert_eq!(plane_of(shape(0.9), 4, 100), p);
    }

    #[test]
    fn a_bidirectional_centre_off_the_span_is_refused_at_plan_time_by_name() {
        let m = |cy: f32| {
            shape_mask(MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: pt(0.5, 0.1),
                centre: pt(0.5, cy),
                to: pt(0.5, 0.9),
                ramp: Ramp::Linear,
            }))
        };
        for cy in [0.1, 0.05, 0.9, 1.5] {
            match plan(
                &m(cy),
                "mask",
                50,
                50,
                false,
                None,
                crate::limits::Cap::NONE,
            ) {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(
                    field,
                    "mask.components[0].shape.BidirectionalGradient.centre"
                ),
                Err(other) => panic!("centre {cy}: expected a named refusal, got {other:?}"),
                Ok(_) => panic!("centre {cy}: a side with no width must be refused"),
            }
        }
    }

    #[test]
    fn a_radial_gradient_is_round_in_pixels_and_feathers_inward() {
        // A circle of 0.4 of the shorter side on a 200x100 frame: 40 px,
        // round on screen though the frame is not square.
        let shape = |radii: Radii, rotation: f32, feather: f32| {
            MaskShape::RadialGradient(RadialGradient {
                centre: pt(0.5, 0.5),
                radii,
                rotation,
                feather,
                ramp: Ramp::Linear,
            })
        };
        let circle = plane_of(shape(Radii { x: 0.4, y: 0.4 }, 0.0, 0.5), 200, 100);
        let at = |p: &[f32], x: usize, y: usize| p[y * 200 + x];
        // Pixel centres 10.5 px from the centre (100, 50) in four directions.
        let r = [
            at(&circle, 110, 50),
            at(&circle, 89, 50),
            at(&circle, 100, 60),
            at(&circle, 100, 39),
        ];
        assert!(r.iter().all(|&v| v == r[0]), "{r:?}");
        // Inward: 1 within 20 px (1 − feather), 0 from 40 px out.
        assert_eq!(at(&circle, 100 + 19, 50), 1.0);
        assert_eq!(at(&circle, 100 + 40, 50), 0.0);
        // Between, the linear ramp across the feather: centre (129.5, 50.5)
        // is (29.5, 0.5) from (100, 50), the radius 0.4f32 × 100 px.
        let d = (29.5f64.powi(2) + 0.25).sqrt() / (0.4f32 as f64 * 100.0);
        assert!((at(&circle, 129, 50) as f64 - (1.0 - d) / 0.5).abs() < 1e-6);

        // A hard edge at feather 0: covered exactly within the ellipse.
        let hard = plane_of(shape(Radii { x: 0.4, y: 0.4 }, 0.0, 0.0), 200, 100);
        assert_eq!(at(&hard, 100 + 39, 50), 1.0);
        assert_eq!(at(&hard, 100 + 40, 50), 0.0);
        assert!(hard.iter().all(|&v| v == 0.0 || v == 1.0));

        // Turned a quarter, a wide ellipse is a tall one (to the last ulp of
        // sin and cos at 90°).
        let wide = plane_of(shape(Radii { x: 0.6, y: 0.3 }, 90.0, 0.7), 200, 100);
        let tall = plane_of(shape(Radii { x: 0.3, y: 0.6 }, 0.0, 0.7), 200, 100);
        for (i, (a, b)) in wide.iter().zip(&tall).enumerate() {
            assert!((a - b).abs() < 1e-6, "pixel {i}: {a} against {b}");
        }
        // Clockwise: turned 30°, the long axis runs down to the right.
        let turned = plane_of(shape(Radii { x: 0.45, y: 0.1 }, 30.0, 0.5), 200, 100);
        assert!(at(&turned, 125, 64) > 0.5 && at(&turned, 125, 36) == 0.0);
    }

    #[test]
    fn a_gradient_over_a_window_is_the_full_plane_cut_at_any_thread_count() {
        let (fw, fh) = (300u32, 200u32);
        let shapes = [
            MaskShape::LinearGradient(LinearGradient {
                from: pt(-0.2, 0.1),
                to: pt(0.8, 1.3),
                ramp: Ramp::Smoothstep,
            }),
            MaskShape::RadialGradient(RadialGradient {
                centre: pt(0.4, 0.6),
                radii: Radii { x: 0.5, y: 0.25 },
                rotation: -20.0,
                feather: 0.8,
                ramp: Ramp::Smoothstep,
            }),
            MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: pt(0.0, 1.0),
                centre: pt(0.45, 0.4),
                to: pt(1.0, 0.0),
                ramp: Ramp::Linear,
            }),
        ];
        let mut ctx = Ctx {
            luma: [0.2126, 0.7152, 0.0722],
            clamped: 0,
        };
        for shape in shapes {
            let p = plan(
                &shape_mask(shape),
                "mask",
                fw,
                fh,
                false,
                None,
                crate::limits::Cap::NONE,
            )
            .unwrap();
            let full = evaluate(&p, &[], 3, &Window::full(fw, fh), 1, &mut ctx).unwrap();
            let seven = evaluate(&p, &[], 3, &Window::full(fw, fh), 7, &mut ctx).unwrap();
            assert!(
                full.plane
                    .iter()
                    .zip(&seven.plane)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let win = Window {
                frame_width: fw,
                frame_height: fh,
                x: 37,
                y: 81,
                width: 150,
                height: 90,
            };
            let part = evaluate(&p, &[], 3, &win, 3, &mut ctx).unwrap();
            for y in 0..90 {
                for x in 0..150 {
                    let a = part.plane[y * 150 + x];
                    let b = full.plane[(81 + y) * fw as usize + 37 + x];
                    assert_eq!(a.to_bits(), b.to_bits(), "({x}, {y}) of the window");
                }
            }
        }
    }

    #[test]
    fn a_raster_resampled_by_a_ringing_kernel_stays_a_coverage() {
        // A hard split, enlarged 4× by Lanczos3: the kernel overshoots the
        // edge on both sides, and the plane must not.
        let (rw, rh) = (16u32, 4u32);
        let plane: Vec<f32> = (0..rh)
            .flat_map(|_| (0..rw).map(|x| if x < rw / 2 { 1.0 } else { 0.0 }))
            .collect();
        let raw = crate::resize::resize_f32(
            plane.clone(),
            rw,
            rh,
            1,
            rw * 4,
            rh * 4,
            Resampler::Lanczos3,
            1,
        )
        .unwrap();
        assert!(
            raw.iter().any(|&v| !(0.0..=1.0).contains(&v)),
            "the kernel does overshoot"
        );
        let closed = to_frame(plane, rw, rh, rw * 4, rh * 4, Resampler::Lanczos3).unwrap();
        assert!(closed.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    fn wand_component(seed: [f32; 2], tolerance: f32, contiguous: bool) -> MaskComponent {
        MaskComponent {
            shape: MaskShape::Wand(crate::color::mask::WandKey {
                seed,
                tolerance,
                contiguous,
            }),
            mode: MaskMode::Add,
            opacity: 1.0,
            invert: false,
            feather: Feather::NONE,
            refine: None,
            smooth: 0.0,
            contrast: 0.0,
            shift: 0.0,
        }
    }

    fn wand_mask(seed: [f32; 2], tolerance: f32, contiguous: bool) -> Mask {
        Mask {
            components: vec![wand_component(seed, tolerance, contiguous)],
            edge: None,
            invert: false,
            space: Some(GradeSpace::LinearWorking),
        }
    }

    /// Four quadrants: TL and BR red, TR and BL blue. TL and BR meet only at
    /// the centre corner point, so no 4-connected path joins them.
    fn quadrant_frame(w: usize, h: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let red = (x < w / 2) == (y < h / 2);
                out.extend(if red {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 0.0, 1.0]
                });
            }
        }
        out
    }

    #[test]
    fn a_wand_selects_the_seed_colour_contiguous_or_everywhere() {
        let (w, h) = (32u32, 32u32);
        let buf = quadrant_frame(w as usize, h as usize);
        let at = |plane: &[f32], x: usize, y: usize| plane[y * w as usize + x];
        // (contiguous, tolerance) → [TL, TR, BL, BR] at the quadrant centres.
        // Red to blue is an RMS distance of √(2/3) ≈ 0.816.
        for (contiguous, tolerance, want) in [
            (true, 0.0, [1.0, 0.0, 0.0, 0.0]),
            (true, 0.5, [1.0, 0.0, 0.0, 0.0]),
            (false, 0.0, [1.0, 0.0, 0.0, 1.0]),
            (false, 0.5, [1.0, 0.0, 0.0, 1.0]),
            (true, 1.0, [1.0, 1.0, 1.0, 1.0]),
            (false, 0.9, [1.0, 1.0, 1.0, 1.0]),
        ] {
            let mask = wand_mask([0.25, 0.25], tolerance, contiguous);
            let e = evaluate_on(&mask, &buf, w, h, &Window::full(w, h), 3);
            let got = [
                at(&e.plane, 8, 8),
                at(&e.plane, 24, 8),
                at(&e.plane, 8, 24),
                at(&e.plane, 24, 24),
            ];
            assert_eq!(got, want, "contiguous={contiguous} tolerance={tolerance}");
            assert!(
                e.report.components[0].starts_with("wand: seed (0.2500, 0.2500) px (8, 8)"),
                "{:?}",
                e.report.components
            );
            assert_eq!(
                support_of(&mask, w, h),
                usize::MAX,
                "a wand measures the frame"
            );
        }
        // Tolerance 0, contiguous: exactly the TL quadrant, hard edge.
        let e = evaluate_on(
            &wand_mask([0.25, 0.25], 0.0, true),
            &buf,
            w,
            h,
            &Window::full(w, h),
            1,
        );
        let sum: f32 = e.plane.iter().sum();
        assert_eq!(sum, 256.0, "the 16x16 TL quadrant");
        assert!(e.plane.iter().all(|&v| v == 0.0 || v == 1.0));
    }

    #[test]
    fn a_wand_grows_from_the_seed_colour_not_from_its_neighbours() {
        // A grey ramp 0, 1/15, 2/15, …: each step is within 0.21 of its
        // neighbour, so neighbour-chaining would run to the end, but the
        // seed's tolerance stops at v ≤ 0.21 (x ≤ 3).
        let (w, h) = (16u32, 4u32);
        let mut buf = Vec::new();
        for _ in 0..h {
            for x in 0..w {
                buf.extend([x as f32 / 15.0; 3]);
            }
        }
        let e = evaluate_on(
            &wand_mask([0.0, 0.5], 0.21, true),
            &buf,
            w,
            h,
            &Window::full(w, h),
            2,
        );
        assert_eq!(e.plane[0], 1.0);
        assert_eq!(e.plane[3], 1.0);
        assert_eq!(e.plane[4], 0.0, "past the seed's tolerance the ramp stops");
        assert_eq!(e.plane[15], 0.0);
    }

    #[test]
    fn a_wand_cut_from_its_cached_plane_is_the_full_render_cut() {
        let (w, h) = (32u32, 32u32);
        let buf = quadrant_frame(w as usize, h as usize);
        let mask = wand_mask([0.25, 0.25], 0.0, false);
        let p = plan(&mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap();
        let mut ctx = Ctx {
            luma: [0.2126, 0.7152, 0.0722],
            clamped: 0,
        };
        let full = evaluate(&p, &buf, 3, &Window::full(w, h), 1, &mut ctx).unwrap();
        let win = Window {
            frame_width: w,
            frame_height: h,
            x: 20,
            y: 4,
            width: 12,
            height: 24,
        };
        // The window's own pixels, as a region render would hand over.
        let mut wbuf = Vec::new();
        for y in 0..win.height as usize {
            let start = ((win.y as usize + y) * w as usize + win.x as usize) * 3;
            wbuf.extend_from_slice(&buf[start..start + win.width as usize * 3]);
        }
        let part = evaluate(&p, &wbuf, 3, &win, 3, &mut ctx).unwrap();
        for y in 0..win.height as usize {
            for x in 0..win.width as usize {
                let a = part.plane[y * win.width as usize + x];
                let b = full.plane[(win.y as usize + y) * w as usize + win.x as usize + x];
                assert_eq!(a.to_bits(), b.to_bits(), "({x}, {y}) of the window");
            }
        }
        // Before any full render cached the plane, a window that does not
        // hold the seed pixel measures only itself: it selects nothing.
        let fresh = plan(&mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap();
        let part = evaluate(&fresh, &wbuf, 3, &win, 2, &mut ctx).unwrap();
        assert!(
            part.plane.iter().all(|&v| v == 0.0),
            "the seed is at (8, 8), outside this window"
        );
    }

    #[test]
    fn the_whole_masks_grow_expands_and_shrinks_the_selection() {
        let (w, h) = (100u32, 100u32);
        let edge = |grow: f32| {
            Some(MaskEdge {
                grow,
                smooth: 0.0,
                feather: Feather::NONE,
                refine: None,
                contrast: 0.0,
                shift: 0.0,
            })
        };
        let with_edge = |shape: Polygon, grow: f32| Mask {
            components: vec![component(shape, MaskMode::Add)],
            edge: edge(grow),
            invert: false,
            space: None,
        };
        let at = |e: &Evaluated, x: usize, y: usize| e.plane[y * w as usize + x];

        // Grow 0.1 of 100 px is a 10 px square dilation. Bounds exact in
        // f32 (0.25 and 0.75 of 100), so the box is columns/rows 25..75.
        let shape = rect_polygon(0.25, 0.25, 0.75, 0.75);
        let grown = evaluate_full(&with_edge(shape.clone(), 0.1), w, h);
        assert_eq!(
            at(&grown, 20, 50),
            1.0,
            "5 px outside the box is grown over"
        );
        assert_eq!(
            at(&grown, 15, 50),
            1.0,
            "10 px outside is the dilation's edge"
        );
        assert_eq!(at(&grown, 14, 50), 0.0, "11 px outside is not");
        assert_eq!(at(&grown, 50, 50), 1.0);
        assert!(
            grown
                .report
                .edge
                .as_deref()
                .unwrap()
                .contains("grow +0.1000 (10 px)"),
            "{:?}",
            grown.report.edge
        );
        let b = grown.support.unwrap();
        assert_eq!((b.x, b.y, b.width, b.height), (15, 15, 70, 70));

        // Shrink −0.1 erodes by the same square: 10 px off every side, and
        // off a full-frame selection's frame edges too (outside is 0).
        let shrunk = evaluate_full(&with_edge(shape, -0.1), w, h);
        assert_eq!(at(&shrunk, 50, 50), 1.0);
        assert_eq!(
            at(&shrunk, 34, 50),
            0.0,
            "9 px inside the box is eroded away"
        );
        assert_eq!(
            at(&shrunk, 35, 50),
            1.0,
            "its window is wholly inside the box"
        );
        let full = evaluate_full(&with_edge(rect_polygon(0.0, 0.0, 1.0, 1.0), -0.1), w, h);
        assert_eq!(
            at(&full, 50, 50),
            1.0,
            "the centre of a shrunk full selection"
        );
        assert_eq!(
            at(&full, 5, 50),
            0.0,
            "within 10 px of the frame edge drops"
        );
        assert_eq!(at(&full, 10, 50), 1.0);
        assert_eq!(at(&full, 50, 5), 0.0);

        // Grow 0 with an edge is the identity edge: the same plane as no
        // edge at all, sample for sample.
        let plain = evaluate_full(
            &Mask {
                edge: None,
                ..with_edge(rect_polygon(0.25, 0.25, 0.75, 0.75), 0.0)
            },
            w,
            h,
        );
        let zero = evaluate_full(&with_edge(rect_polygon(0.25, 0.25, 0.75, 0.75), 0.0), w, h);
        assert!(
            plain
                .plane
                .iter()
                .zip(&zero.plane)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "grow 0 touches no sample"
        );
        // And its reach is the grow's radius, added to the mask's.
        assert_eq!(
            support_of(&with_edge(rect_polygon(0.25, 0.25, 0.75, 0.75), 0.1), w, h),
            10
        );
    }

    /// A grey frame, interleaved RGB, bright left of `edge` and dark right of
    /// it, with a little texture on both sides.
    fn step_frame(w: usize, h: usize, edge: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let base = if x < edge { 0.85 } else { 0.15 };
                let tex = 0.02 * (((x * 7 + y * 13) % 11) as f32 / 10.0 - 0.5);
                out.extend([base + tex; 3]);
            }
        }
        out
    }

    fn refined(shape: Polygon, refine: Refine) -> Mask {
        Mask {
            components: vec![MaskComponent {
                refine: Some(refine),
                ..component(shape, MaskMode::Add)
            }],
            edge: None,
            invert: false,
            space: Some(GradeSpace::LinearWorking),
        }
    }

    fn evaluate_on(
        mask: &Mask,
        buf: &[f32],
        w: u32,
        h: u32,
        window: &Window,
        threads: usize,
    ) -> Evaluated {
        let plan = plan(mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap();
        let mut ctx = Ctx {
            luma: [0.2627, 0.6780, 0.0593],
            clamped: 0,
        };
        evaluate(&plan, buf, 3, window, threads, &mut ctx).unwrap()
    }

    #[test]
    fn refine_pulls_a_rough_edge_onto_the_pictures() {
        // The picture's edge is at x = 100; the rough shape overreaches to
        // 112. A radius three times that error (36 px on the 120 px side).
        let (w, h) = (240u32, 120u32);
        let buf = step_frame(w as usize, h as usize, 100);
        let rough = rect_polygon(0.0, 0.0, 112.0 / 240.0, 1.0);
        let mask = refined(
            rough.clone(),
            Refine::Guided(GuidedRefine {
                radius: 0.3,
                epsilon: 1e-3,
                guide: RefineGuide::Luma,
            }),
        );
        let e = evaluate_on(&mask, &buf, w, h, &Window::full(w, h), 3);
        let at = |x: usize| e.plane[60 * w as usize + x];
        // The bright side the shape covered stays selected, and the
        // coverage falls at the picture's edge, not the shape's: the half
        // point moves from 112 to 100.
        for x in 60..99 {
            assert!(at(x) > 0.95, "x {x}: {}", at(x));
        }
        let half = (0..w as usize).find(|&x| at(x) < 0.5).unwrap();
        assert_eq!(half, 100);
        // The strip it took in keeps only the share of the dark side the
        // box saw selected, about a third.
        let strip = (100..112).map(|x| at(x) as f64).sum::<f64>() / 12.0;
        assert!(strip < 0.45, "the strip kept {strip:.3}");
        assert!(
            e.report.components[0]
                .contains("refine: guided by the luminance over 36 px (subsampled 9×, coarse radius 4), ε 0.001"),
            "{:?}",
            e.report.components
        );

        // Without the refine the strip is fully selected.
        let plain = evaluate_full(
            &Mask {
                components: vec![component(rough, MaskMode::Add)],
                edge: None,
                invert: false,
                space: None,
            },
            w,
            h,
        );
        assert!((100..112).all(|x| plain.plane[60 * w as usize + x] == 1.0));
    }

    #[test]
    fn shift_moves_the_edge_by_its_pixels_round_and_continuously() {
        // Bounds exact in f32 and on whole pixels, so the shape is hard.
        let (w, h) = (200u32, 100u32);
        let shape = rect_polygon(0.25, 0.25, 0.75, 0.75);
        let shifted = |shift: f32| {
            evaluate_full(
                &mask_of(vec![MaskComponent {
                    shift,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
                w,
                h,
            )
        };
        let base = shifted(0.0);
        let b = base.support.unwrap();
        // 0.05 of the 100 px side is 5 px: the support moves by exactly that,
        // out and in.
        let grown = shifted(0.05);
        let shrunk = shifted(-0.05);
        let (g, s) = (grown.support.unwrap(), shrunk.support.unwrap());
        assert_eq!(
            (g.x, g.y, g.width, g.height),
            (b.x - 5, b.y - 5, b.width + 10, b.height + 10)
        );
        assert_eq!(
            (s.x, s.y, s.width, s.height),
            (b.x + 5, b.y + 5, b.width - 10, b.height - 10)
        );
        // Hard in, hard out: whole pixels change no sample's hardness.
        assert!(base.plane.iter().all(|&v| v == 0.0 || v == 1.0));
        assert!(grown.plane.iter().all(|&v| v == 0.0 || v == 1.0));
        // Round: (4, 4) from the corner pixel is 5.66 px away, past a 5 px
        // disc (a square would have taken it in); (3, 3) and (5, 0) are not.
        let at = |e: &Evaluated, x: u32, y: u32| e.plane[(y * w + x) as usize];
        assert_eq!(at(&grown, b.x - 4, b.y - 4), 0.0);
        assert_eq!(at(&grown, b.x - 3, b.y - 3), 1.0);
        assert_eq!(at(&grown, b.x - 5, b.y), 1.0);
        assert_eq!(at(&grown, b.x - 6, b.y), 0.0);
        // A fraction of a pixel moves the coverage by that fraction: 5.5 px
        // is the 6 px ring at one half.
        let half = shifted(0.055);
        let ring = at(&half, b.x - 6, b.y + 10);
        assert_eq!(ring, 0.5);
        assert!(grown.report.weighted_coverage < half.report.weighted_coverage);
        assert!(half.report.weighted_coverage < shifted(0.06).report.weighted_coverage);
        assert!(base.report.components[0].ends_with("feather 0.0000 (0 px, zero edge), add"));
        assert!(
            grown.report.components[0].contains("shift +0.0500 (+5.00 px)"),
            "{:?}",
            grown.report.components
        );
        assert!(
            shrunk.report.components[0].contains("shift -0.0500 (−5.00 px)"),
            "{:?}",
            shrunk.report.components
        );
    }

    /// Two colours of one luminance in `space`'s luma weights, split at
    /// `edge`: an edge only the colour guide sees.
    fn isoluminant_frame(w: usize, h: usize, edge: usize, luma: [f32; 3]) -> Vec<f32> {
        // A direction with no luminance: luma · d = 0.
        let d = [luma[1], -luma[0], 0.0];
        let k = 0.25 / (d[0] * d[0] + d[1] * d[1]).sqrt();
        let mut out = Vec::with_capacity(w * h * 3);
        for _ in 0..h {
            for x in 0..w {
                let s = if x < edge { k } else { -k };
                out.extend([0.5 + s * d[0], 0.5 + s * d[1], 0.5]);
            }
        }
        out
    }

    fn luma_of(mask: &Mask, w: u32, h: u32) -> [f32; 3] {
        let p = plan(mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap();
        p.space.as_ref().unwrap().luma
    }

    #[test]
    fn a_colour_guide_holds_an_edge_the_luminance_cannot_see() {
        let (w, h) = (240u32, 120u32);
        let rough = rect_polygon(0.0, 0.0, 112.0 / 240.0, 1.0);
        let refine = |guide| {
            refined(
                rough.clone(),
                Refine::Guided(GuidedRefine {
                    radius: 0.3,
                    epsilon: 1e-3,
                    guide,
                }),
            )
        };
        let luma = luma_of(&refine(RefineGuide::Luma), w, h);
        let buf = isoluminant_frame(w as usize, h as usize, 100, luma);
        let half = |guide| {
            let e = evaluate_on(&refine(guide), &buf, w, h, &Window::full(w, h), 3);
            (0..w as usize)
                .find(|&x| e.plane[60 * w as usize + x] < 0.5)
                .unwrap()
        };
        // By the luminance the picture is flat: the plane is only smoothed,
        // and its edge stays where the shape put it.
        assert!((110..=114).contains(&half(RefineGuide::Luma)));
        // By the colour it moves onto the picture's.
        assert_eq!(half(RefineGuide::Colour), 100);
    }

    fn snap(distance: f32) -> Refine {
        Refine::EdgeSnap(EdgeSnap { distance })
    }

    fn solver(iterations: u32) -> Refine {
        Refine::BilateralSolver(BilateralSolver {
            sigma_spatial: 0.05,
            sigma_luma: 0.1,
            sigma_chroma: 0.1,
            lambda: 128.0,
            iterations,
        })
    }

    fn matting(iterations: u32) -> Refine {
        Refine::Matting(Matting {
            band: 0.15,
            epsilon: 1e-7,
            iterations,
        })
    }

    #[test]
    fn edge_snap_moves_a_hard_edge_onto_the_strongest_colour_edge_within_its_distance() {
        let (w, h) = (240u32, 120u32);
        let buf = step_frame(w as usize, h as usize, 100);
        let rough = rect_polygon(0.0, 0.0, 112.0 / 240.0, 1.0);
        // 18 px reaches the picture's edge 12 px in: every row snaps to it.
        let e = evaluate_on(
            &refined(rough.clone(), snap(0.15)),
            &buf,
            w,
            h,
            &Window::full(w, h),
            3,
        );
        for y in 0..h as usize {
            for x in 0..w as usize {
                let want = if x < 100 { 1.0 } else { 0.0 };
                assert_eq!(e.plane[y * w as usize + x], want, "({x}, {y})");
            }
        }
        assert!(
            e.report.components[0]
                .contains("refine: snapped to the colour edges within 18 px (whole frame)"),
            "{:?}",
            e.report.components
        );
        // 6 px does not: the edge stays within 6 px of the shape's, hard.
        let near = evaluate_on(
            &refined(rough, snap(0.05)),
            &buf,
            w,
            h,
            &Window::full(w, h),
            3,
        );
        let row = &near.plane[60 * w as usize..61 * w as usize];
        assert!(row.iter().all(|&v| v == 0.0 || v == 1.0));
        let half = row.iter().position(|&v| v < 0.5).unwrap();
        assert!((106..=118).contains(&half), "{half}");
    }

    #[test]
    fn the_solver_follows_the_pictures_regions() {
        let (w, h) = (240u32, 120u32);
        let buf = step_frame(w as usize, h as usize, 100);
        let rough = rect_polygon(0.0, 0.0, 112.0 / 240.0, 1.0);
        let e = evaluate_on(
            &refined(rough, solver(50)),
            &buf,
            w,
            h,
            &Window::full(w, h),
            3,
        );
        let row = |x0: usize, x1: usize| {
            (x0..x1)
                .map(|x| e.plane[60 * w as usize + x] as f64)
                .sum::<f64>()
                / (x1 - x0) as f64
        };
        // The bright side stays selected, the far dark side stays out, and
        // the dark strip the shape took in is pulled toward its own side.
        assert!(row(0, 90) > 0.9, "{}", row(0, 90));
        assert!(row(140, 240) < 0.1, "{}", row(140, 240));
        assert!(row(100, 112) < 0.5, "{}", row(100, 112));
    }

    /// A soft edge: `α` falls linearly from 1 at `x = a` to 0 at `b`, and the
    /// picture is `α F + (1 − α) B`. Returns the picture and `α`.
    fn soft_frame(w: usize, h: usize, a: usize, b: usize) -> (Vec<f32>, Vec<f32>) {
        let (f, bg) = ([0.9f32, 0.7, 0.3], [0.1f32, 0.2, 0.5]);
        let alpha: Vec<f32> = (0..w)
            .map(|x| ((b as f32 - x as f32) / (b - a) as f32).clamp(0.0, 1.0))
            .collect();
        let mut out = Vec::with_capacity(w * h * 3);
        for _ in 0..h {
            for &al in &alpha {
                out.extend((0..3).map(|c| al * f[c] + (1.0 - al) * bg[c]));
            }
        }
        (out, alpha)
    }

    #[test]
    fn matting_recovers_a_soft_edges_alpha_across_the_band() {
        let (w, h) = (240u32, 120u32);
        let (buf, alpha) = soft_frame(w as usize, h as usize, 95, 105);
        let rough = rect_polygon(0.0, 0.0, 112.0 / 240.0, 1.0);
        let e = evaluate_on(
            &refined(rough, matting(400)),
            &buf,
            w,
            h,
            &Window::full(w, h),
            3,
        );
        for (x, &want) in alpha.iter().enumerate().take(135).skip(85) {
            let got = e.plane[60 * w as usize + x];
            assert!((got - want).abs() < 0.1, "x {x}: {got} against {want}");
        }
        assert!(
            e.report.components[0].contains(
                "refine: matted over a band of 18 px, ε 0.0000001, 400 rounds (whole frame)"
            ),
            "{:?}",
            e.report.components
        );
    }

    #[test]
    fn every_refine_is_the_same_on_any_thread_count_finite_and_in_range() {
        // Big enough that 8 threads cut the frame into several runs.
        let (w, h) = (400u32, 300u32);
        let buf: Vec<f32> = step_frame(w as usize, h as usize, 170)
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, p)| [p[0], p[1] * 0.7 + 0.03 * (i % 7) as f32, p[2] * 0.5])
            .collect();
        let shape = polygon(
            &[(25.0, 25.0), (220.0, 60.0), (150.0, 280.0), (12.0, 210.0)],
            400.0,
            300.0,
        );
        let guided = |guide| {
            Refine::Guided(GuidedRefine {
                radius: 0.05,
                epsilon: 1e-3,
                guide,
            })
        };
        for r in [
            guided(RefineGuide::Luma),
            guided(RefineGuide::Colour),
            snap(0.05),
            solver(20),
            matting(50),
        ] {
            let mut mask = refined(shape.clone(), r);
            mask.components[0].feather = Feather {
                radius: 0.02,
                edge: FeatherEdge::Zero,
            };
            let one = evaluate_on(&mask, &buf, w, h, &Window::full(w, h), 1);
            for threads in [2, 3, 8] {
                let many = evaluate_on(&mask, &buf, w, h, &Window::full(w, h), threads);
                assert!(
                    one.plane
                        .iter()
                        .zip(&many.plane)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{r:?} on {threads} threads"
                );
            }
            assert!(
                one.plane
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "{r:?}"
            );
        }
    }

    #[test]
    fn the_solves_run_every_round_they_are_given() {
        let (w, h) = (120u32, 80u32);
        let buf = step_frame(w as usize, h as usize, 50);
        let shape = rect_polygon(0.0, 0.0, 60.0 / 120.0, 1.0);
        for (few, many) in [(solver(1), solver(40)), (matting(1), matting(40))] {
            let a = evaluate_on(
                &refined(shape.clone(), few),
                &buf,
                w,
                h,
                &Window::full(w, h),
                2,
            );
            let b = evaluate_on(
                &refined(shape.clone(), many),
                &buf,
                w,
                h,
                &Window::full(w, h),
                2,
            );
            let again = evaluate_on(
                &refined(shape.clone(), many),
                &buf,
                w,
                h,
                &Window::full(w, h),
                2,
            );
            assert_ne!(a.plane, b.plane, "{many:?}: more rounds change the plane");
            assert_eq!(
                b.plane, again.plane,
                "{many:?}: the same rounds, the same plane"
            );
        }
    }

    fn polygon(points: &[(f32, f32)], w: f32, h: f32) -> Polygon {
        Polygon {
            contours: vec![Contour {
                points: points
                    .iter()
                    .map(|&(x, y)| Point { x: x / w, y: y / h })
                    .collect(),
            }],
            fill_rule: FillRule::NonZero,
        }
    }

    /// A staircase of 8 px steps along the diagonal of a 200 px square:
    /// the region below `y = 8⌊x/8⌋`, every vertex on a whole pixel.
    fn stairs() -> Polygon {
        let mut pts = vec![(0.0, 0.0)];
        for k in 0..25 {
            let (a, b) = (8.0 * k as f32, 8.0 * (k + 1) as f32);
            pts.push((b, a));
            pts.push((b, b));
        }
        pts.push((0.0, 200.0));
        polygon(&pts, 200.0, 200.0)
    }

    #[test]
    fn every_edge_control_at_its_identity_touches_no_sample() {
        let (w, h) = (200u32, 200u32);
        let buf = step_frame(w as usize, h as usize, 90);
        let base = Mask {
            components: vec![MaskComponent {
                feather: Feather {
                    radius: 0.03,
                    edge: FeatherEdge::Zero,
                },
                refine: Some(Refine::Guided(GuidedRefine {
                    radius: 0.05,
                    epsilon: 1e-3,
                    guide: RefineGuide::Luma,
                })),
                ..component(stairs(), MaskMode::Add)
            }],
            edge: None,
            invert: false,
            space: Some(GradeSpace::LinearWorking),
        };
        let with_identity = Mask {
            edge: Some(MaskEdge {
                grow: 0.0,
                smooth: 0.0,
                feather: Feather::NONE,
                refine: None,
                contrast: 0.0,
                shift: 0.0,
            }),
            ..base.clone()
        };
        let a = evaluate_on(&base, &buf, w, h, &Window::full(w, h), 3);
        let b = evaluate_on(&with_identity, &buf, w, h, &Window::full(w, h), 3);
        assert!(
            a.plane
                .iter()
                .zip(&b.plane)
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        assert_eq!(a.report.edge, None);
        assert_eq!(
            b.report.edge.as_deref(),
            Some("whole mask, feather 0.0000 (0 px, zero edge)")
        );
        // A smooth that rounds to no pixel is the identity too, not a plane
        // of one half.
        let tiny = mask_of(vec![MaskComponent {
            smooth: 0.001, // 0.2 px
            ..component(stairs(), MaskMode::Add)
        }]);
        let plain = evaluate_full(&mask_of(vec![component(stairs(), MaskMode::Add)]), w, h);
        assert_eq!(evaluate_full(&tiny, w, h).plane, plain.plane);
    }

    #[test]
    fn smooth_takes_the_stairs_out_and_keeps_the_edge_hard() {
        let (w, h) = (200u32, 200u32);
        // The staircase's mean edge is 4 px above the diagonal: the line
        // through (4, 0) and (200, 196).
        let ideal = evaluate_full(
            &mask_of(vec![component(
                polygon(
                    &[
                        (0.0, 0.0),
                        (4.0, 0.0),
                        (200.0, 196.0),
                        (200.0, 200.0),
                        (0.0, 200.0),
                    ],
                    200.0,
                    200.0,
                ),
                MaskMode::Add,
            )]),
            w,
            h,
        );
        let off = |e: &Evaluated| {
            e.plane
                .iter()
                .zip(&ideal.plane)
                .map(|(a, b)| (a - b).abs() as f64)
                .sum::<f64>()
        };
        let stair = evaluate_full(&mask_of(vec![component(stairs(), MaskMode::Add)]), w, h);
        let smoothed = evaluate_full(
            &mask_of(vec![MaskComponent {
                smooth: 0.03, // 6 px
                ..component(stairs(), MaskMode::Add)
            }]),
            w,
            h,
        );
        let (before, after) = (off(&stair), off(&smoothed));
        assert!(
            after < before / 3.0,
            "off the line by {before:.0} px, then {after:.0}"
        );
        // Hard: about a pixel and a half of ramp per row along a diagonal,
        // where a 6 px feather would leave about fifteen.
        let soft = smoothed
            .plane
            .iter()
            .filter(|&&v| v > 0.02 && v < 0.98)
            .count();
        assert!(soft <= 3 * h as usize, "{soft} soft samples");
        assert!(smoothed.report.components[0].contains("smooth 0.0300 (6 px)"));
    }

    #[test]
    fn contrast_narrows_a_feathered_edge_about_its_middle() {
        let (w, h) = (200u32, 100u32);
        let row = |contrast: f32| {
            let e = evaluate_full(
                &mask_of(vec![MaskComponent {
                    feather: Feather {
                        radius: 0.05, // 5 px, three passes
                        edge: FeatherEdge::Extend,
                    },
                    contrast,
                    ..component(rect_polygon(0.0, 0.0, 0.5, 1.0), MaskMode::Add)
                }]),
                w,
                h,
            );
            e.plane[50 * w as usize..51 * w as usize].to_vec()
        };
        let half = |r: &[f32]| r.iter().position(|&v| v < 0.5).unwrap();
        let (r0, r5, r1) = (row(0.0), row(0.5), row(1.0));
        // At one half the slope across the middle doubles, about the same
        // half point.
        let i = half(&r0) - 1;
        let (d0, d5) = (r0[i] - r0[i + 1], r5[i] - r5[i + 1]);
        assert!((d5 - 2.0 * d0).abs() < 1e-5, "{d0} then {d5}");
        assert_eq!(half(&r0), half(&r5));
        assert_eq!(half(&r0), half(&r1));
        assert!(r1.iter().all(|&v| v == 0.0 || v == 0.5 || v == 1.0));
    }

    #[test]
    fn the_whole_masks_edge_runs_after_the_algebra_and_before_its_invert() {
        // Bounds exact in f32 and on whole pixels: a 128 px rectangle with a
        // 32 px gap at 112..144.
        let (w, h) = (256u32, 128u32);
        let components = vec![
            component(rect_polygon(0.25, 0.25, 0.75, 0.75), MaskMode::Add),
            component(rect_polygon(0.4375, 0.0, 0.5625, 1.0), MaskMode::Subtract),
        ];
        // 0.04 of 128 px is 5.12 px.
        let edge = MaskEdge {
            grow: 0.0,
            smooth: 0.0,
            feather: Feather::NONE,
            refine: None,
            contrast: 0.0,
            shift: 0.04,
        };
        let shown = evaluate_full(
            &Mask {
                edge: Some(edge),
                ..mask_of(components.clone())
            },
            w,
            h,
        );
        let inverted = evaluate_full(
            &Mask {
                edge: Some(edge),
                invert: true,
                ..mask_of(components.clone())
            },
            w,
            h,
        );
        assert!(
            shown
                .plane
                .iter()
                .zip(&inverted.plane)
                .all(|(a, b)| *b == 1.0 - *a)
        );
        // Grown after the subtraction, the 32 px gap closes by 5 px and a
        // 0.12 ring on each side: 20 px of it are left at zero. Grown per
        // component, the subtracted stripe grows too, and the gap widens to
        // 42 px.
        let zeros = |e: &Evaluated| {
            e.plane[64 * w as usize..65 * w as usize][64..192]
                .iter()
                .filter(|&&v| v == 0.0)
                .count()
        };
        assert_eq!(zeros(&shown), 20);
        let per_component = evaluate_full(
            &mask_of(
                components
                    .iter()
                    .map(|c| MaskComponent {
                        shift: 0.04,
                        ..c.clone()
                    })
                    .collect(),
            ),
            w,
            h,
        );
        assert_eq!(zeros(&per_component), 42);
        assert_eq!(
            shown.report.edge.as_deref(),
            Some("whole mask, feather 0.0000 (0 px, zero edge), shift +0.0400 (+5.12 px)")
        );
    }

    /// Pass 125's 24 MP record: each edge control at its maximum on a
    /// 6000 × 4000 frame, 8 threads, one run each (the lean rule), less the
    /// plain shape's time. Run alone:
    /// `cargo test --release --lib -- --ignored edge_controls_at_24_mp --nocapture`.
    #[test]
    #[ignore]
    fn edge_controls_at_24_mp() {
        let (w, h) = (6000u32, 4000u32);
        // A jagged blob: 64 points on a wobbling circle.
        let pts: Vec<(f32, f32)> = (0..64u32)
            .map(|i| {
                let a = i as f32 / 64.0 * std::f32::consts::TAU;
                let r = 1500.0 + if i.is_multiple_of(2) { 0.0 } else { 120.0 };
                (3000.0 + r * a.cos(), 2000.0 + r * a.sin())
            })
            .collect();
        let shape = polygon(&pts, 6000.0, 4000.0);
        let buf = vec![0.5f32; (w * h * 3) as usize];
        let wide = Feather {
            radius: 0.05,
            edge: FeatherEdge::Zero,
        };
        let cases: Vec<(&str, Mask)> = vec![
            (
                "shape alone",
                mask_of(vec![component(shape.clone(), MaskMode::Add)]),
            ),
            (
                "smooth 0.05 (200 px)",
                mask_of(vec![MaskComponent {
                    smooth: 0.05,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
            ),
            (
                "feather 0.05 (200 px), for scale",
                mask_of(vec![MaskComponent {
                    feather: wide,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
            ),
            (
                "contrast 1 after feather 0.05",
                mask_of(vec![MaskComponent {
                    feather: wide,
                    contrast: 1.0,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
            ),
            (
                "shift +0.05 (200 px, one disc)",
                mask_of(vec![MaskComponent {
                    shift: 0.05,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
            ),
            (
                "shift -0.05 (200 px, one disc)",
                mask_of(vec![MaskComponent {
                    shift: -0.05,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
            ),
            (
                "shift +0.0499 (199.6 px, two discs)",
                mask_of(vec![MaskComponent {
                    shift: 0.0499,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
            ),
            (
                "shift +0.005 (20 px, a typical drag)",
                mask_of(vec![MaskComponent {
                    shift: 0.005,
                    ..component(shape.clone(), MaskMode::Add)
                }]),
            ),
            (
                "whole-mask edge, all at max (no refine)",
                Mask {
                    edge: Some(MaskEdge {
                        grow: 0.0,
                        smooth: 0.05,
                        feather: wide,
                        refine: None,
                        contrast: 1.0,
                        shift: 0.0499,
                    }),
                    ..mask_of(vec![component(shape.clone(), MaskMode::Add)])
                },
            ),
        ];
        let mut base = 0.0;
        for (name, mask) in cases {
            let t = std::time::Instant::now();
            let e = evaluate_on(&mask, &buf, w, h, &Window::full(w, h), 8);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            if base == 0.0 {
                base = ms;
            }
            println!(
                "{name:42} {ms:8.0} ms ({:+.0} ms over the shape), weighted {:.4}",
                ms - base,
                e.report.weighted_coverage
            );
        }
    }

    /// Pass 127's cost per refine method on a 24 MP frame and a 1.5 MP proxy:
    /// a jagged blob 60 px off a round subject on a textured ground.
    /// `cargo test --release --lib -- --ignored refine_methods_at_24_mp_and_a_proxy --nocapture`.
    #[test]
    #[ignore]
    fn refine_methods_at_24_mp_and_a_proxy() {
        for (w, h) in [(6000u32, 4000u32), (1500, 1000)] {
            let k = w as f32 / 6000.0;
            let pts: Vec<(f32, f32)> = (0..64u32)
                .map(|i| {
                    let a = i as f32 / 64.0 * std::f32::consts::TAU;
                    let r = (1500.0 + if i.is_multiple_of(2) { 0.0 } else { 120.0 }) * k;
                    (3000.0 * k + r * a.cos(), 2000.0 * k + r * a.sin())
                })
                .collect();
            let shape = polygon(&pts, w as f32, h as f32);
            let (cx, cy, r) = (3000.0 * k, 2000.0 * k, 1560.0 * k);
            let mut buf = Vec::with_capacity((w * h * 3) as usize);
            for y in 0..h {
                for x in 0..w {
                    let d = ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                    let tex = 0.03 * (((x * 7 + y * 13) % 11) as f32 / 10.0 - 0.5);
                    let px = if d < r {
                        [0.8, 0.5, 0.3]
                    } else {
                        [0.2, 0.4, 0.6]
                    };
                    buf.extend(px.map(|v| v + tex));
                }
            }
            let methods = [
                ("none", None),
                (
                    "Guided luma, radius 0.01",
                    Some(Refine::Guided(GuidedRefine {
                        radius: 0.01,
                        epsilon: 1e-3,
                        guide: RefineGuide::Luma,
                    })),
                ),
                (
                    "Guided colour, radius 0.01",
                    Some(Refine::Guided(GuidedRefine {
                        radius: 0.01,
                        epsilon: 1e-3,
                        guide: RefineGuide::Colour,
                    })),
                ),
                (
                    "EdgeSnap 0.005",
                    Some(Refine::EdgeSnap(EdgeSnap { distance: 0.005 })),
                ),
                (
                    "BilateralSolver 0.004, 25 rounds",
                    Some(Refine::BilateralSolver(BilateralSolver {
                        sigma_spatial: 0.004,
                        sigma_luma: 0.1,
                        sigma_chroma: 0.1,
                        lambda: 128.0,
                        iterations: 25,
                    })),
                ),
                (
                    "Matting band 0.005, 100 rounds",
                    Some(Refine::Matting(Matting {
                        band: 0.005,
                        epsilon: 1e-7,
                        iterations: 100,
                    })),
                ),
            ];
            let mut base = 0.0;
            for (name, refine) in methods {
                let mask = Mask {
                    components: vec![MaskComponent {
                        refine,
                        ..component(shape.clone(), MaskMode::Add)
                    }],
                    edge: None,
                    invert: false,
                    space: refine.map(|_| GradeSpace::LinearWorking),
                };
                let t = std::time::Instant::now();
                let e = evaluate_on(&mask, &buf, w, h, &Window::full(w, h), 8);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if base == 0.0 {
                    base = ms;
                }
                println!(
                    "{w}x{h} {name:34} {ms:8.0} ms ({:+.0} ms over the shape), weighted {:.4}",
                    ms - base,
                    e.report.weighted_coverage
                );
            }
        }
    }

    #[test]
    fn a_raster_whose_aspect_is_not_the_frames_is_refused_by_name() {
        // The roundings a real preview produces, both ways.
        check_aspect(1600, 1067, 6000, 4000, "c").unwrap();
        check_aspect(1600, 1066, 6000, 4000, "c").unwrap();
        check_aspect(160, 107, 6000, 4000, "c").unwrap();
        // The frame itself, exactly.
        check_aspect(6000, 4000, 6000, 4000, "c").unwrap();
        // 4:3 against 3:2 is a different picture.
        let err = check_aspect(1600, 1200, 6000, 4000, "c").unwrap_err();
        match err {
            PixlError::InvalidRequest { field, .. } => assert_eq!(field, "c.source"),
            other => panic!("expected a named refusal, got {other:?}"),
        }
        // And so is a small plane at the wrong aspect.
        check_aspect(160, 120, 6000, 4000, "c").unwrap_err();
    }

    #[test]
    fn a_feather_wider_than_half_the_frame_is_refused_by_name() {
        let mask = Mask {
            components: vec![MaskComponent {
                feather: Feather {
                    radius: 0.5,
                    edge: FeatherEdge::Zero,
                },
                ..component(rect_polygon(0.0, 0.0, 1.0, 1.0), MaskMode::Add)
            }],
            edge: None,
            invert: false,
            space: None,
        };
        // 0.5 × 100 is 50 px, which is exactly half — allowed.
        plan(
            &mask,
            "mask",
            100,
            100,
            false,
            None,
            crate::limits::Cap::NONE,
        )
        .unwrap();
        // But on an odd-sized frame the same fraction rounds past half.
        match plan(
            &mask,
            "mask",
            101,
            101,
            false,
            None,
            crate::limits::Cap::NONE,
        ) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "mask.components[0].feather.radius")
            }
            Err(other) => panic!("expected a named refusal, got {other:?}"),
            Ok(_) => panic!("a feather past half the frame must be refused"),
        }
    }

    fn plan_of(mask: &Mask, w: u32, h: u32) -> MaskPlan {
        plan(mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap()
    }

    /// E62: a refine's plane held from a whole-frame evaluation is cut to
    /// its non-zero box, and given back over any window it is the frame's
    /// plane there, sample for sample, with only the contrast and the shift
    /// run; the reach a held refine leaves is theirs alone, the same from the
    /// plan and from the request.
    #[test]
    fn a_held_refine_plane_is_the_frames_over_any_window() {
        let (w, h) = (240u32, 120u32);
        let buf = step_frame(w as usize, h as usize, 100);
        let rough = rect_polygon(40.0 / 240.0, 20.0 / 120.0, 112.0 / 240.0, 100.0 / 120.0);
        for r in [snap(0.1), solver(10), matting(20)] {
            let mut mask = refined(rough.clone(), r);
            mask.components[0].contrast = 0.4;
            mask.components[0].shift = 0.02;
            let plan = plan(&mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap();
            let mut ctx = Ctx {
                luma: [0.2627, 0.6780, 0.0593],
                clamped: 0,
            };
            let mut made = HeldRun {
                given: None,
                made: Vec::new(),
                hold_refines: true,
            };
            let full = evaluate_held(
                &plan,
                &buf,
                3,
                &Window::full(w, h),
                3,
                &mut ctx,
                Some(MaskHold {
                    field: "grade.layers[0].mask",
                    run: &mut made,
                }),
            )
            .unwrap();
            assert_eq!(made.made.len(), 1, "{r:?}");
            let path = "grade.layers[0].mask.components[0].refine";
            assert_eq!(made.made[0].path, path);
            let crate::held::Held::Refine { bounds, plane, .. } = &made.made[0].value else {
                panic!("a refine plane");
            };
            let b = bounds.expect("something selected");
            assert_eq!(plane.len(), (b.width * b.height) as usize);
            assert!(b.width < w && b.height <= h, "{r:?}: {b:?}");
            // Without the plane the reach saturates; with it, the shift's.
            let held = crate::held::HeldMeasurements::new(made.made);
            assert_eq!(
                plan.feather_support_held("grade.layers[0].mask", None),
                usize::MAX
            );
            let tail = plan.feather_support_held("grade.layers[0].mask", Some(&held));
            assert_eq!(tail, 3, "{r:?}: 0.02 × 120 = 2.4 px of shift");
            assert_eq!(
                support_of_held(&mask, w, h, "grade.layers[0].mask", Some(&held)),
                tail
            );
            for (x, y, ww, hh) in [(0, 0, w, h), (60, 30, 90, 50), (0, 10, 50, 110)] {
                let window = Window {
                    frame_width: w,
                    frame_height: h,
                    x,
                    y,
                    width: ww,
                    height: hh,
                };
                let mut given = HeldRun {
                    given: Some(&held),
                    made: Vec::new(),
                    hold_refines: true,
                };
                let part = evaluate_held(
                    &plan,
                    &buf,
                    3,
                    &window,
                    1,
                    &mut ctx,
                    Some(MaskHold {
                        field: "grade.layers[0].mask",
                        run: &mut given,
                    }),
                )
                .unwrap();
                assert!(given.made.is_empty(), "given, nothing is made");
                // Beyond the shift's reach of the window's inner edges.
                let m = tail as u32;
                for j in 0..hh {
                    for i in 0..ww {
                        let (fx, fy) = (x + i, y + j);
                        let inner = (x == 0 || i >= m)
                            && (y == 0 || j >= m)
                            && (x + ww == w || i + m < ww)
                            && (y + hh == h || j + m < hh);
                        if inner {
                            assert_eq!(
                                part.plane[(j * ww + i) as usize].to_bits(),
                                full.plane[(fy * w + fx) as usize].to_bits(),
                                "{r:?} at ({fx}, {fy}) in {window:?}"
                            );
                        }
                    }
                }
            }
            // A plane refined for another feather is refused by its path.
            let mut other = mask.clone();
            other.components[0].feather.radius = 0.02;
            let plan = plan_of(&other, w, h);
            let mut given = HeldRun {
                given: Some(&held),
                made: Vec::new(),
                hold_refines: false,
            };
            match evaluate_held(
                &plan,
                &buf,
                3,
                &Window::full(w, h),
                1,
                &mut ctx,
                Some(MaskHold {
                    field: "grade.layers[0].mask",
                    run: &mut given,
                }),
            ) {
                Err(PixlError::InvalidRequest { field, detail }) => {
                    assert_eq!(field, "held");
                    assert!(detail.starts_with(path) && detail.contains("another mask"));
                }
                Err(e) => panic!("{e:?}"),
                Ok(_) => panic!("a plane for another feather was taken"),
            }
        }
    }

    #[test]
    fn a_refined_mask_over_a_window_is_the_frames_beyond_its_reach() {
        let (fw, fh) = (300u32, 200u32);
        // Tinted, so the colour guide's three channels differ.
        let buf: Vec<f32> = step_frame(fw as usize, fh as usize, 140)
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .flat_map(|(i, p)| [p[0], p[1] * 0.8 + 0.02 * (i % 5) as f32, p[2] * 0.6])
            .collect();
        for guide in [RefineGuide::Luma, RefineGuide::Colour] {
            let mask = Mask {
                components: vec![MaskComponent {
                    feather: Feather {
                        radius: 0.02,
                        edge: FeatherEdge::Zero,
                    },
                    refine: Some(Refine::Guided(GuidedRefine {
                        radius: 0.1, // 20 px: s = 5, coarse radius 4
                        epsilon: 1e-3,
                        guide,
                    })),
                    shift: 0.01,
                    ..component(rect_polygon(0.2, 0.1, 0.55, 0.9), MaskMode::Add)
                }],
                edge: None,
                invert: false,
                space: Some(GradeSpace::LinearWorking),
            };
            let p = plan(&mask, "mask", fw, fh, false, None, crate::limits::Cap::NONE).unwrap();
            let reach = p.feather_support_held("mask", None);
            // Feather 4 px × 3, the filter's 5 × 11, the disc's 2.
            assert_eq!(reach, 12 + 55 + 2);
            let full = evaluate_on(&mask, &buf, fw, fh, &Window::full(fw, fh), 1);
            let (x0, y0, w, h) = (83usize, 17usize, 210usize, 175usize);
            let mut sub = Vec::with_capacity(w * h * 3);
            for y in y0..y0 + h {
                sub.extend_from_slice(
                    &buf[(y * fw as usize + x0) * 3..(y * fw as usize + x0 + w) * 3],
                );
            }
            let win = Window {
                frame_width: fw,
                frame_height: fh,
                x: x0 as u32,
                y: y0 as u32,
                width: w as u32,
                height: h as u32,
            };
            let part = evaluate_on(&mask, &sub, fw, fh, &win, 4);
            for y in reach..h - reach {
                for x in reach..w - reach {
                    assert_eq!(
                        part.plane[y * w + x].to_bits(),
                        full.plane[(y0 + y) * fw as usize + x0 + x].to_bits(),
                        "({x}, {y}) of the window"
                    );
                }
            }
        }
    }

    #[test]
    fn a_refine_that_reads_the_whole_frame_has_no_reach() {
        let (w, h) = (200u32, 100u32);
        for r in [snap(0.01), solver(5), matting(5)] {
            let mut mask = refined(rect_polygon(0.2, 0.2, 0.6, 0.8), r);
            assert_eq!(support_of(&mask, w, h), usize::MAX, "{r:?}");
            let p = plan(&mask, "mask", w, h, false, None, crate::limits::Cap::NONE).unwrap();
            assert_eq!(p.feather_support_held("mask", None), usize::MAX, "{r:?}");
            // A masked group's rectangle: the whole frame, never a crop.
            assert_eq!(
                p.work_rect(
                    Some(MaskBounds {
                        x: 40,
                        y: 20,
                        width: 80,
                        height: 60
                    }),
                    usize::MAX,
                    w,
                    h
                ),
                None
            );
            // On the whole mask too.
            mask.edge = Some(MaskEdge {
                grow: 0.0,
                smooth: 0.0,
                feather: Feather::NONE,
                refine: Some(r),
                contrast: 0.0,
                shift: 0.0,
            });
            mask.components[0].refine = None;
            assert_eq!(support_of(&mask, w, h), usize::MAX, "{r:?}");
        }
    }

    #[test]
    fn every_edge_control_over_a_window_is_the_frames_at_any_thread_count() {
        let (fw, fh) = (300u32, 200u32);
        let buf = step_frame(fw as usize, fh as usize, 140);
        let stair = || {
            let mut pts = vec![(40.0, 20.0)];
            for k in 0..20 {
                let (a, b) = (40.0 + 8.0 * k as f32, 20.0 + 8.0 * k as f32);
                pts.push((a + 8.0, b));
                pts.push((a + 8.0, b + 8.0));
            }
            pts.push((40.0, 180.0));
            polygon(&pts, 300.0, 200.0)
        };
        let feathered = |radius: f32| Feather {
            radius,
            edge: FeatherEdge::Zero,
        };
        let cases: Vec<(&str, Mask)> = vec![
            (
                "smooth",
                mask_of(vec![MaskComponent {
                    smooth: 0.05,
                    ..component(stair(), MaskMode::Add)
                }]),
            ),
            (
                "contrast",
                mask_of(vec![MaskComponent {
                    feather: feathered(0.03),
                    contrast: 0.6,
                    ..component(stair(), MaskMode::Add)
                }]),
            ),
            (
                "grow",
                mask_of(vec![MaskComponent {
                    feather: feathered(0.01),
                    shift: 0.0333,
                    ..component(stair(), MaskMode::Add)
                }]),
            ),
            (
                "shrink",
                mask_of(vec![MaskComponent {
                    feather: feathered(0.01),
                    shift: -0.0333,
                    invert: true,
                    opacity: 0.6,
                    ..component(stair(), MaskMode::Add)
                }]),
            ),
            (
                "the whole mask",
                Mask {
                    components: vec![
                        component(stair(), MaskMode::Add),
                        MaskComponent {
                            smooth: 0.01,
                            shift: 0.012,
                            ..component(rect_polygon(0.4, 0.3, 0.7, 0.5), MaskMode::Subtract)
                        },
                    ],
                    edge: Some(MaskEdge {
                        grow: 0.0,
                        smooth: 0.02,
                        feather: feathered(0.01),
                        refine: Some(Refine::Guided(GuidedRefine {
                            radius: 0.05,
                            epsilon: 1e-3,
                            guide: RefineGuide::Luma,
                        })),
                        contrast: 0.5,
                        shift: -0.0171,
                    }),
                    invert: false,
                    space: Some(GradeSpace::LinearWorking),
                },
            ),
        ];
        for (name, mask) in cases {
            let p = plan(&mask, "mask", fw, fh, false, None, crate::limits::Cap::NONE).unwrap();
            let reach = p.feather_support_held("mask", None);
            let full = evaluate_on(&mask, &buf, fw, fh, &Window::full(fw, fh), 1);
            let five = evaluate_on(&mask, &buf, fw, fh, &Window::full(fw, fh), 5);
            assert!(
                full.plane
                    .iter()
                    .zip(&five.plane)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name}: 1 thread against 5"
            );
            assert!(
                full.plane.iter().any(|&v| v > 0.0 && v < 1.0),
                "{name}: nothing soft"
            );
            let (x0, y0, w, h) = (61usize, 23usize, 220usize, 170usize);
            assert!(reach < 60, "{name}: reach {reach}");
            let mut sub = Vec::with_capacity(w * h * 3);
            for y in y0..y0 + h {
                sub.extend_from_slice(
                    &buf[(y * fw as usize + x0) * 3..(y * fw as usize + x0 + w) * 3],
                );
            }
            let win = Window {
                frame_width: fw,
                frame_height: fh,
                x: x0 as u32,
                y: y0 as u32,
                width: w as u32,
                height: h as u32,
            };
            let part = evaluate_on(&mask, &sub, fw, fh, &win, 3);
            for y in reach..h - reach {
                for x in reach..w - reach {
                    assert_eq!(
                        part.plane[y * w + x].to_bits(),
                        full.plane[(y0 + y) * fw as usize + x0 + x].to_bits(),
                        "{name}: ({x}, {y}) of the window, reach {reach}"
                    );
                }
            }
        }
    }
}
