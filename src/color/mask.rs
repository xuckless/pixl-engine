//! Masks — the request model, its validation and its report.
//!
//! A mask says *where* a grade applies. It is an ordered list of components,
//! each a shape and a way of combining with what the components before it
//! selected, resolved into one `f32` coverage plane the size of the frame.
//! Where the grade's operations state their maths on their own types, a mask
//! states its geometry and its algebra on these.
//!
//! Nothing here has a default. Which pixels a mask selects is the caller's
//! statement, and a mask that would have to be guessed at is refused by the
//! name of the field to fix. The executor lives in [`super::mask_run`]; the
//! polygon rasteriser in [`super::mask_raster`].
//!
//! Two properties are worth stating up front, because everything else follows
//! from them:
//!
//! 1. **Geometry is normalised.** A polygon's coordinates are fractions of the
//!    frame, and a feather radius is a fraction of the frame's shorter side.
//!    The same mask therefore selects the same region of the same photograph
//!    at preview resolution and at export resolution, and a saved look means
//!    the same thing on a file of another size.
//! 2. **A mask is evaluated on the pixels its layer was given**, before that
//!    layer's own operations run — see [`super::grade::GradeLayer`]. A key
//!    that selects blue must select what the caller saw when they made it, not
//!    what the layer has since turned blue into.

use crate::color::grade::{GradeSpace, HslKey, within};
use crate::error::PixlError;
use crate::request::Resampler;

/// Where a grade applies, as an ordered list of components.
///
/// The plane starts at zero — nothing selected — and each component combines
/// into it by its own [`MaskMode`]. A first component that is not
/// [`MaskMode::Add`] would subtract from or intersect with nothing and select
/// nothing at all, so it is refused rather than silently producing an empty
/// mask.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Mask {
    /// At least one, at most [`Mask::MAX_COMPONENTS`]. Combined in order.
    pub components: Vec<MaskComponent>,
    /// The edge controls once more, on the whole mask after every component
    /// has combined and before [`Mask::invert`]: as Photoshop's Select and
    /// Mask applies them to the whole selection. `None` leaves the combined
    /// plane as it is.
    pub edge: Option<MaskEdge>,
    /// `m = 1 − m`, applied once after every component has combined (and the
    /// [`Mask::edge`]). Inverting the whole mask is not the same as inverting
    /// each component.
    pub invert: bool,
    /// Where a pixel-reading component ([`MaskShape::Range`],
    /// [`MaskShape::Wand`], [`MaskShape::Edges`]) reads the pixels.
    ///
    /// Required exactly when the mask has one, refused by name when it does
    /// not — the pattern `ConvertRequest::hdr` uses. A geometric mask does not
    /// look at a pixel and has no space to look at it in; a key does, and
    /// "blue" means different numbers in scene-linear PixlRGB and in sRGB.
    /// Naming it here is what makes one `Mask` value mean one thing wherever
    /// it is used.
    pub space: Option<GradeSpace>,
}

impl Mask {
    /// Past this a mask is a program, not a selection, and every component
    /// costs a full-frame plane to evaluate.
    pub const MAX_COMPONENTS: usize = 32;

    /// Every refine here that reads the whole frame (Pass 127), and every
    /// wand (whose seed colour and flood are the frame's), by field under
    /// `field`: `"<field>.components[1].refine: EdgeSnap: the flood over the
    /// band"`. A region of such a mask is never guaranteed the full render
    /// cut (`Reach::measured` names these); a wand whose full plane an
    /// earlier full render cached is cut exactly (see [`WandKey`]).
    pub(crate) fn whole_frame_refines(&self, field: &str) -> Vec<String> {
        let components = self.components.iter().enumerate().filter_map(|(i, c)| {
            if matches!(c.shape, MaskShape::Wand(_)) {
                return Some(format!(
                    "{field}.components[{i}].shape.Wand: the seed colour and flood over the frame"
                ));
            }
            let what = c.refine.as_ref()?.measures()?;
            Some(format!("{field}.components[{i}].refine: {what}"))
        });
        let edge = self.edge.as_ref().and_then(|e| {
            let what = e.refine.as_ref()?.measures()?;
            Some(format!("{field}.edge.refine: {what}"))
        });
        components.chain(edge).collect()
    }

    /// Whether any component reads the pixels, and so needs [`Mask::space`]:
    /// a key, an edge measure, or a refine (every method reads the picture).
    pub(crate) fn keys_pixels(&self) -> bool {
        self.components.iter().any(MaskComponent::reads_pixels)
            || self.edge.as_ref().is_some_and(|e| e.refine.is_some())
    }

    /// Every check that needs neither the pixels nor the frame's geometry.
    /// The geometry-dependent ones (a feather wider than the frame, a raster
    /// whose aspect does not match) belong to [`super::mask_run::plan`], which
    /// knows the size.
    pub fn validate(&self, field: &str, grey: bool) -> Result<(), PixlError> {
        if self.components.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.components"),
                "a mask with no components selects nothing — set the mask to None to apply the grade to the whole frame",
            ));
        }
        if self.components.len() > Self::MAX_COMPONENTS {
            return Err(PixlError::invalid(
                &format!("{field}.components"),
                format!(
                    "at most {} components, got {}",
                    Self::MAX_COMPONENTS,
                    self.components.len()
                ),
            ));
        }
        if self.components[0].mode != MaskMode::Add {
            return Err(PixlError::invalid(
                &format!("{field}.components[0].mode"),
                format!(
                    "the first component combines with an empty mask, so {} leaves it empty and the whole mask selects nothing — make it Add",
                    self.components[0].mode.name()
                ),
            ));
        }
        for (i, c) in self.components.iter().enumerate() {
            c.validate(&format!("{field}.components[{i}]"), grey)?;
        }
        if let Some(e) = &self.edge {
            e.validate(&format!("{field}.edge"))?;
        }

        match (&self.space, self.keys_pixels()) {
            (None, true) => {
                let which = match self.components.iter().position(MaskComponent::reads_pixels) {
                    Some(i) => format!("components[{i}]"),
                    None => "edge.refine".to_string(),
                };
                Err(PixlError::invalid(
                    &format!("{field}.space"),
                    format!(
                        "{which} keys the pixels, and hue, saturation and luma mean different numbers in different spaces — state the one to key in"
                    ),
                ))
            }
            (Some(_), false) => Err(PixlError::invalid(
                &format!("{field}.space"),
                "no component here reads the pixels, so there is nothing for a colour space to apply to — set it to None",
            )),
            _ => Ok(()),
        }
    }
}

/// One shape, and how it combines with the components before it.
///
/// The component's own plane is built in this order, stated once, Photoshop's
/// Select and Mask's: **shape → smooth → feather → refine → contrast → shift
/// → invert → opacity → mode**. Smoothing before the feather takes the jaggies
/// out of the hard contour, which the feather then softens; refining after the
/// feather snaps the softened edge, not the hard one, to the picture's;
/// contrast and shift then set how crisp the edge is and where it sits.
/// Inverting after all of them is what makes a feathered `Subtract` an eraser
/// with a soft edge rather than a hard hole with a soft surround.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskComponent {
    /// The region selected, before the component's other controls.
    pub shape: MaskShape,
    /// How this component combines with those before it.
    pub mode: MaskMode,
    /// `0.0..=1.0`, multiplying this component's plane before it combines.
    /// `1.0` is the identity; `0.0` makes the component a no-op and is allowed,
    /// because a slider at zero is an ordinary state to be in.
    pub opacity: f32,
    /// `c = 1 − c`, after the feather and the refine, before the opacity.
    pub invert: bool,
    /// Softens the shape's edge; radius as a fraction of the frame's shorter side.
    pub feather: Feather,
    /// Snap the component's edge to the picture's, after the feather, by one
    /// of [`Refine`]'s methods. It reads the picture, so a refined component
    /// needs [`Mask::space`]. `None` leaves the plane as the shape and
    /// feather made it.
    pub refine: Option<Refine>,
    /// **Smooth** (Photoshop's Select and Mask → Smooth): take the jaggies and the
    /// noise out of a contour without softening it. With `c` the plane and `s =
    /// round(smooth × shorter side)` in pixels:
    ///
    /// ```text
    /// g  = three box passes of radius s over c          (σ² = s(s + 1), the feather's filter)
    /// c' = clamp(1/2 + (g − 1/2) · k, 0, 1),   k = σ √(2π)
    /// ```
    ///
    /// The contour that stays is the blurred plane's half level: a stair, a
    /// lasso's wobble and a model plane's speckle go, a corner rounds by about
    /// `s`, and a speck narrower than about `s` drops out. `k` is the blur's
    /// slope across a straight step put back, so a hard edge comes out about a
    /// pixel wide again, not `s`. It re-hardens a soft one too, which is why it
    /// runs before the feather. Its reach is `3s`; `smooth = 0` touches no
    /// sample. A raster or a key goes through the same steps.
    ///
    /// `0.0..=0.05` of the frame's shorter side, after the shape and before
    /// the feather.
    pub smooth: f32,
    /// **Contrast** (Photoshop's Select and Mask → Contrast): harden a soft edge
    /// around its middle. Per sample, with `t = contrast`:
    ///
    /// ```text
    /// c' = clamp(1/2 + (c − 1/2) / (1 − t), 0, 1)     t < 1
    /// c' = 1 where c > 1/2, 1/2 at 1/2, 0 below       t = 1
    /// ```
    ///
    /// A ramp `w` wide becomes `(1 − t)·w` wide about the same half level; at `1`
    /// the edge is a hard step. It reads no neighbour (reach 0), and `0` touches
    /// no sample.
    ///
    /// `0.0..=1.0`, after the refine.
    pub contrast: f32,
    /// **Shift Edge** (Photoshop's Select and Mask → Shift Edge): move the edge
    /// out (`shift > 0`, the selection grows) or in, by `d = |shift| × shorter
    /// side` pixels (to 1/256 of a pixel), round and continuously. With `D_ρ` the flat disc of radius
    /// `ρ` (the pixel offsets `(i, j)` with `i² + j² ≤ ρ²`), `n = ⌊d⌋` and `f =
    /// d − n`:
    ///
    /// ```text
    /// grow:   A = max of c over D_n,  B = max of c over D_{n+1}
    /// shrink: A = min of c over D_n,  B = min of c over D_{n+1}
    /// c' = A + f · (B − A)
    /// ```
    ///
    /// A disc, not a square, so a corner stays round and a diagonal edge moves as
    /// far as a straight one; the blend of the two discs moves the edge by a
    /// fraction of a pixel and a soft profile rigidly. Each disc is its rows'
    /// runs, one exact running max (or min) per run width, so the result is the
    /// same at any thread count and in any window holding its reach `n + 1`
    /// (`n` when `f = 0`). `shift = 0` touches no sample. Pass 125 folded
    /// `Refine::contract` into it: `contract = c` is `shift = −c`, with round
    /// corners where the square made square ones.
    ///
    /// `-0.05..=0.05` of the frame's shorter side, after the contrast.
    pub shift: f32,
}

impl MaskComponent {
    fn validate(&self, field: &str, grey: bool) -> Result<(), PixlError> {
        within(&format!("{field}.opacity"), self.opacity, 0.0, 1.0)?;
        within(&format!("{field}.smooth"), self.smooth, 0.0, 0.05)?;
        self.feather.validate(&format!("{field}.feather"))?;
        if let Some(r) = &self.refine {
            r.validate(&format!("{field}.refine"))?;
        }
        within(&format!("{field}.contrast"), self.contrast, 0.0, 1.0)?;
        within(&format!("{field}.shift"), self.shift, -0.05, 0.05)?;
        self.shape.validate(&format!("{field}.shape"), grey)
    }

    /// Whether building this component's plane reads the picture.
    pub(crate) fn reads_pixels(&self) -> bool {
        matches!(
            self.shape,
            MaskShape::Range(_) | MaskShape::Wand(_) | MaskShape::Edges(_)
        ) || self.refine.is_some()
    }
}

/// Snapping a component's plane to the picture's edges (Pass 127: four
/// methods, one field). Each reads the picture in [`Mask::space`], runs after
/// the feather and before the contrast, and leaves a plane in `0..=1`. `c` is
/// the plane after the feather; "the shorter side" is the frame's.
///
/// | Method | Output | Reach | Cost at 24 MP |
/// |---|---|---|---|
/// | [`Refine::Guided`] | soft | local (`detail::fast_guided_reach`) | about a guided filter |
/// | [`Refine::EdgeSnap`] | hard | `usize::MAX` | a flood over the band |
/// | [`Refine::BilateralSolver`] | soft | `usize::MAX` | a grid solve over the frame |
/// | [`Refine::Matting`] | soft | `usize::MAX` | a solve over the band |
///
/// **The last three read the whole frame:** what one pixel comes to can
/// depend on any other, so a region of a mask using one is never the full
/// render cut (`Reach::measured` names it, and `RegionReport::short_by`
/// saturates), and a masked group's mask is evaluated over the whole frame
/// before the group is cropped. A host drags with [`Refine::Guided`] or none,
/// and applies the others on release, from a proxy-size plane — or, at 1:1,
/// lowers the refine to a `PlaneRefine` node, renders the whole frame and
/// pins that node's plane (`RenderCache::pin`): the refine is then not run
/// and a region is the full render cut again.
///
/// A refine can select nothing (E60): EdgeSnap where the shape's core is
/// narrower than `2d`, Matting where no known pixel lies inside. In a
/// retouch step that makes the step an identity with `pixels: 0`
/// (geometry.md, Retouch).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Refine {
    /// A guided filter of the plane by the picture (He et al.); the one
    /// local method, safe to drag with.
    Guided(GuidedRefine),
    /// A watershed in the band around the plane's 0.5 contour; a hard edge
    /// on the strongest colour edge there.
    EdgeSnap(EdgeSnap),
    /// Barron & Poole's fast bilateral solver; a soft plane that follows
    /// the picture's colour regions.
    BilateralSolver(BilateralSolver),
    /// Levin's closed-form matting in the band around the 0.5 contour; a
    /// soft alpha for hair and fur.
    Matting(Matting),
}

impl Refine {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            Refine::Guided(g) => g.validate(&format!("{field}.Guided")),
            Refine::EdgeSnap(s) => s.validate(&format!("{field}.EdgeSnap")),
            Refine::BilateralSolver(s) => s.validate(&format!("{field}.BilateralSolver")),
            Refine::Matting(m) => m.validate(&format!("{field}.Matting")),
        }
    }

    /// What a whole-frame method reads, for `Reach::measured`; `None` for
    /// the guided filter, which is local.
    pub(crate) fn measures(&self) -> Option<&'static str> {
        match self {
            Refine::Guided(_) => None,
            Refine::EdgeSnap(_) => Some("EdgeSnap: the flood over the band"),
            Refine::BilateralSolver(_) => Some("BilateralSolver: the solve over the frame"),
            Refine::Matting(_) => Some("Matting: the solve over the band"),
        }
    }
}

/// What a guided refine is guided by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RefineGuide {
    /// The luminance (the key space's luma weights; the sample itself on
    /// one channel): Pass 115's refine.
    Luma,
    /// The three channels, with their 3×3 covariance: an edge between two
    /// colours of one luminance (a red flower on green leaves) holds too.
    Colour,
}

/// A guided filter of the plane by the picture. With `r = max(1, round(radius
/// × shorter side))` in pixels:
///
/// ```text
/// Luma:   g = fast guided filter of c by L, box radius r, ε     (detail::fast_guided)
/// Colour: a = (Σ_I + ε U)⁻¹ cov(I, c), b = mean(c) − a·mean(I),
///         g = mean(a)·I + mean(b), on the same subsampled cells  (detail::fast_guided_colour)
/// c' = clamp(g, 0, 1)
/// ```
///
/// Where the picture has an edge inside the box, `c'` follows it: a rough
/// brush or a coarse model plane takes the picture's outline, and a colour
/// range keyed on noise becomes a smooth selection. Where it is flat, `c'` is
/// `c` box-smoothed. What it is not is a segmentation: across the picture's
/// edge the plane keeps, through each box, the share of that side the shape
/// had taken in. A 12 px overreach under a 36 px radius drops to about a
/// third past the edge, and fades on past the shape's own edge. So pick
/// `radius` about three times the shape's error, and trim what is left with
/// [`MaskComponent::shift`] (Pass 125 folded the old `contract` into it, with
/// round corners for square ones). The fast filter subsamples by `s = max(1,
/// ⌊r/4⌋)` on cells anchored to the frame, so a region whose margin covers
/// the refine's reach (`detail::fast_guided_reach(r)`) is exact.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GuidedRefine {
    /// `0.0005..=0.05` of the frame's shorter side: how far an edge can pull
    /// the selection.
    pub radius: f32,
    /// `0.000001..=1.0`, in the guide's units squared: how strong an edge
    /// must be to hold the selection. Below it the plane is smoothed; a step
    /// of `Δ` across the box holds where `Δ²/4` is well above `ε` (`1e-3`
    /// holds steps from about 0.1 up).
    pub epsilon: f32,
    /// What the guided filter reads of the picture.
    pub guide: RefineGuide,
}

impl GuidedRefine {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.radius"), self.radius, 0.0005, 0.05)?;
        within(&format!("{field}.epsilon"), self.epsilon, 0.000_001, 1.0)
    }

    /// The guided filter's box radius in pixels on a frame whose shorter side
    /// is `shorter`.
    pub(crate) fn radius_px(&self, shorter: u32) -> usize {
        ((self.radius as f64 * shorter as f64).round() as usize).max(1)
    }
}

/// A marker-controlled watershed in the band around the plane's 0.5 contour.
/// With `d = max(1, round(distance × shorter side))` pixels, `B = c ≥ 0.5`:
///
/// ```text
/// inside seeds   = B shrunk by the disc of radius d   (every pixel within d selected)
/// outside seeds  = B grown by it, complemented        (no pixel within d selected)
/// band           = the rest: within d of the contour
/// G              = √(Σ over the channels of Scharr_x² + Scharr_y²), on the picture
/// c'             = 1 on inside seeds, 0 on outside seeds; each band pixel takes the
///                  seed that floods it first in Meyer's flood by G (4-neighbours,
///                  lowest G first, first come first served on a tie); 1 or 0
/// ```
///
/// The edge lands on the strongest colour edge within `d` of where the plane
/// put it, and is hard: soften it with [`Mask::edge`]'s feather. A part of
/// the selection (or a gap in it) narrower than `2d` has no seed and is
/// flooded by its surroundings: it goes. A band pixel no seed reaches keeps
/// `B`. The flood runs on one thread in a fixed order, so every thread count
/// gives the same plane.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EdgeSnap {
    /// `0.0005..=0.05` of the frame's shorter side: how far from the plane's
    /// edge the picture's may be.
    pub distance: f32,
}

impl EdgeSnap {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.distance"), self.distance, 0.0005, 0.05)
    }

    pub(crate) fn distance_px(&self, shorter: u32) -> usize {
        ((self.distance as f64 * shorter as f64).round() as usize).max(1)
    }
}

/// Barron & Poole's fast bilateral solver (2016) of the plane, on a hashed
/// bilateral grid. Each pixel goes to its nearest vertex at `(x / σ_s, y /
/// σ_s, l / σ_l, u / σ_c, v / σ_c)` rounded, with `σ_s = max(1,
/// round(sigma_spatial × shorter side))` pixels, `l` the luminance and `u = B
/// − l`, `v = R − l` (one channel: `u = v = 0`):
///
/// ```text
/// t = c, confidence k = |2c − 1|        (a sure pixel holds, an unsure one is filled)
/// m = splat(1), n: bistochastised so n ∘ blur(n) = m (10 rounds)
/// A = λ (diag(m) − diag(n) blur diag(n)) + diag(splat(k)),  b = splat(k t)
/// y = A⁻¹ b by `iterations` rounds of Jacobi-preconditioned conjugate gradients,
///     from splat(k t) / splat(k) (splat(t) / m where splat(k) is 0)
/// c' = clamp(y at the pixel's vertex, 0, 1)
/// ```
///
/// `blur` is `[1 2 1]` along each of the five axes, over the vertices that
/// exist. Every sum is in `f64` in a fixed order, so every thread count gives
/// the same plane. The output is constant over a vertex's pixels, so a flat
/// stretch can show steps `σ_s` apart where the colour gives no edge: a
/// feather on [`Mask::edge`] hides them.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BilateralSolver {
    /// `0.001..=0.05` of the frame's shorter side: the grid's spacing in
    /// space.
    pub sigma_spatial: f32,
    /// `0.005..=1.0`, in the guide's units: the grid's spacing in luminance.
    pub sigma_luma: f32,
    /// `0.005..=1.0`, in the guide's units: the grid's spacing in each
    /// colour difference.
    pub sigma_chroma: f32,
    /// `0.001..=1000.0`: how smooth against how faithful (Barron's `λ`).
    pub lambda: f32,
    /// `1..=500` rounds of the solve, all of them run.
    pub iterations: u32,
}

impl BilateralSolver {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(
            &format!("{field}.sigma_spatial"),
            self.sigma_spatial,
            0.001,
            0.05,
        )?;
        within(&format!("{field}.sigma_luma"), self.sigma_luma, 0.005, 1.0)?;
        within(
            &format!("{field}.sigma_chroma"),
            self.sigma_chroma,
            0.005,
            1.0,
        )?;
        within(&format!("{field}.lambda"), self.lambda, 0.001, 1000.0)?;
        rounds(&format!("{field}.iterations"), self.iterations, 500)
    }

    pub(crate) fn sigma_spatial_px(&self, shorter: u32) -> f64 {
        ((self.sigma_spatial as f64 * shorter as f64).round()).max(1.0)
    }
}

/// Levin, Lischinski & Weiss's closed-form matting (2008) in the band around
/// the plane's 0.5 contour. With `d = max(1, round(band × shorter side))`
/// pixels:
///
/// ```text
/// known   = every pixel farther than d from the contour (as EdgeSnap's seeds), keeping c
/// L       = the matting Laplacian over every 3×3 window wholly in the buffer:
///           L x = 9 x − Σ over the windows k holding the pixel of (a_k · I + b_k),
///           a_k = (Σ_k + ε/9 U)⁻¹ cov_k(I, x), b_k = mean_k(x) − a_k · μ_k
/// c'      = c on known pixels; on the band, the solve of L c' = 0 with the known
///           pixels held, by `iterations` rounds of conjugate gradients from c
/// c'      = clamp(c', 0, 1)
/// ```
///
/// The alpha follows the picture's colour lines across the band: hair against
/// sky comes out soft where it is. The band costs a solve over its own
/// pixels, the rest of the frame nothing. Every sum is in `f64` in a fixed
/// order, so every thread count gives the same plane.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Matting {
    /// `0.0005..=0.05` of the frame's shorter side: how far either side of
    /// the plane's edge is solved for.
    pub band: f32,
    /// `0.0000001..=0.1`, in the guide's units squared: Levin's `ε`, how
    /// strongly a window's alpha is held to a flat one where its colour is
    /// (`1e-7` is the paper's).
    pub epsilon: f32,
    /// `1..=1000` rounds of the solve, all of them run.
    pub iterations: u32,
}

impl Matting {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.band"), self.band, 0.0005, 0.05)?;
        within(&format!("{field}.epsilon"), self.epsilon, 0.000_000_1, 0.1)?;
        rounds(&format!("{field}.iterations"), self.iterations, 1000)
    }

    pub(crate) fn band_px(&self, shorter: u32) -> usize {
        ((self.band as f64 * shorter as f64).round() as usize).max(1)
    }
}

/// A fixed number of rounds: `1..=max`.
fn rounds(field: &str, v: u32, max: u32) -> Result<(), PixlError> {
    if !(1..=max).contains(&v) {
        return Err(PixlError::invalid(
            field,
            format!("must be 1–{max}, got {v}"),
        ));
    }
    Ok(())
}

/// The edge controls once more, on the whole mask after the algebra
/// ([`Mask::edge`]), in this order: **grow → smooth → feather → refine →
/// contrast → shift** (the components' order, with the grow first). Each
/// field other than the grow means what it means on [`MaskComponent`], at
/// the same identity; a refine here reads the picture and so needs
/// [`Mask::space`] too.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskEdge {
    /// **Grow / shrink the selection** (Photoshop's Select and Mask →
    /// Expand / Contract, stated as one signed field): dilate the combined
    /// plane by a square of half-side `r = round(|grow| × shorter side)`
    /// pixels when `grow > 0`, erode it by the same square when
    /// `grow < 0` — the exact result of `r` repeated 3×3 max (or min)
    /// passes, computed as one horizontal and one vertical sliding-window
    /// pass, so the cost is one pass over the frame at any `r`. Square
    /// metric: a corner stays square and a diagonal moves `r√2` along its
    /// diagonal. Outside the frame counts as unselected, so shrinking a
    /// full-frame selection opens a border of `r` pixels; outside a region
    /// window (where the picture goes on) the taps are left out, as the
    /// feather's inner sides are. Its reach is `r`; `grow = 0` touches no
    /// sample.
    ///
    /// `-0.5..=0.5` of the frame's shorter side, before the smooth.
    pub grow: f32,
    /// [`MaskComponent::smooth`], `0.0..=0.05` of the shorter side.
    pub smooth: f32,
    /// Softens the whole mask's edge, after the smooth.
    pub feather: Feather,
    /// Snaps the whole mask's edge to the picture's; `None` leaves it.
    pub refine: Option<Refine>,
    /// [`MaskComponent::contrast`], `0.0..=1.0`.
    pub contrast: f32,
    /// [`MaskComponent::shift`], `-0.05..=0.05` of the shorter side, positive
    /// outward.
    pub shift: f32,
}

impl MaskEdge {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.grow"), self.grow, -0.5, 0.5)?;
        within(&format!("{field}.smooth"), self.smooth, 0.0, 0.05)?;
        self.feather.validate(&format!("{field}.feather"))?;
        if let Some(r) = &self.refine {
            r.validate(&format!("{field}.refine"))?;
        }
        within(&format!("{field}.contrast"), self.contrast, 0.0, 1.0)?;
        within(&format!("{field}.shift"), self.shift, -0.05, 0.05)
    }
}

/// How a component combines into the mask built so far.
///
/// The algebraic forms, not `max`/`min`. All three agree with set union,
/// difference and intersection on a hard `{0, 1}` mask, and they behave the
/// way a painter expects in between: `min(m, 1 − c)` would leave a
/// half-selected pixel untouched by a half-strength eraser, which is not what
/// a brush at 50% means.
///
/// ```text
/// Add        m ← m + c − m·c
/// Subtract   m ← m · (1 − c)
/// Intersect  m ← m · c
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MaskMode {
    /// The union: selected where either the mask so far or this component is.
    Add,
    /// Removes this component from what is selected. The "hide" tool — a
    /// component at full strength hides completely, at half strength halves
    /// what was there.
    Subtract,
    /// Keeps only what both select.
    Intersect,
}

impl MaskMode {
    pub(crate) fn name(self) -> &'static str {
        match self {
            MaskMode::Add => "Add",
            MaskMode::Subtract => "Subtract",
            MaskMode::Intersect => "Intersect",
        }
    }

    /// The algebra above, per sample.
    #[inline]
    pub(crate) fn combine(self, m: f32, c: f32) -> f32 {
        match self {
            MaskMode::Add => m + c - m * c,
            MaskMode::Subtract => m * (1.0 - c),
            MaskMode::Intersect => m * c,
        }
    }
}

/// What a component selects.
///
/// The gradients and the depth range read no pixels of the picture: a
/// gradient is a function of where a pixel is, evaluated at its centre in
/// frame coordinates, and a depth range keys a plane the caller hands over.
/// So they need no [`Mask::space`], and a region gets exactly the values the
/// full frame gets, on any number of threads.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MaskShape {
    /// A filled path: a lasso, a pen tool, or any outline the caller traced.
    Polygon(Polygon),
    /// The same hue / saturation / luma key a [`super::grade::GradeOp::Qualifier`]
    /// uses, so a colour range can be combined with a shape.
    ///
    /// Its own `blur_radius` and `invert` must be `0` and `false` here: the
    /// component states both itself, and states softness as a fraction of the
    /// frame rather than in pixels, so that the mask survives a change of
    /// resolution. Both are refused by name rather than quietly ignored.
    Range(HslKey),
    /// Photoshop's magic wand: seed colour, tolerance, and either the
    /// connected region of that colour or every pixel of it. See
    /// [`WandKey`] for the metric and the region rule.
    Wand(WandKey),
    /// A greyscale plane painted somewhere else — a brush, or a selection a
    /// model produced.
    Raster(RasterMask),
    /// Where the picture has edges: the luminance's gradient at a scale, as
    /// [`EdgeKey`] states it. It reads the pixels, in [`Mask::space`], and —
    /// being a neighbourhood measure — a region renders it exactly once its
    /// margin reaches `⌈3σ⌉ + 1` pixels.
    Edges(EdgeKey),
    /// Full coverage on one side of a line, none past another, a ramp
    /// between: Lightroom's linear gradient.
    LinearGradient(LinearGradient),
    /// Full coverage inside an ellipse, falling to none at its edge.
    RadialGradient(RadialGradient),
    /// Full coverage on a centre line, falling to none at a line on either
    /// side: Camera Raw 18.4's bidirectional linear gradient.
    BidirectionalGradient(BidirectionalGradient),
    /// Where a depth map holds a range of depths.
    DepthRange(DepthRange),
    /// Brush strokes as vectors (E36, 0.21.0): dabs in frame fractions,
    /// rasterised at the frame's own size, so a brush is as sharp on a 45 MP
    /// export as on the proxy it was painted on. See [`BrushStrokes`].
    Strokes(BrushStrokes),
}

/// Brush strokes, painted in order (E36). Lightroom's model: **flow is per
/// stroke** and a stroke does not build up over itself, **strokes combine
/// by screen**, and **pressure scales a dab's flow**.
///
/// With `S` the frame's shorter side, a dab's centre `P_k = (x·width,
/// y·height)` in frame pixels, its radius `r_k = radius·S` and its pressure
/// `p_k`, a stroke is the run of segments between consecutive dabs (a
/// one-dab stroke is that dab). For a pixel centre `P` and the segment
/// `k → k+1`:
///
/// ```text
/// t = clamp((P − P_k)·(P_k+1 − P_k) / |P_k+1 − P_k|², 0, 1)    (0 on a zero-length segment)
/// Q = P_k + t (P_k+1 − P_k),  r = r_k + t (r_k+1 − r_k),  p = p_k + t (p_k+1 − p_k)
/// ρ = |P − Q| / r
/// f(ρ) = 1                                     ρ ≤ 1 − softness
///        smoothstep((1 − ρ) / softness)        between
///        0                                     ρ ≥ 1
///        (softness 0: 1 for ρ ≤ 1, else 0, sampled at the pixel centre)
/// c_stroke(P) = flow · max over segments of p · f(ρ)
/// m ← m + c_stroke · (1 − m)                   stroke by stroke, m from 0
/// ```
///
/// The last line is [`MaskMode::Add`]'s screen; an eraser is a component in
/// [`MaskMode::Subtract`]. Every value is a function of the pixel's position
/// alone, evaluated in `f64`: a region gets the frame's values (reach 0),
/// any thread count the same, and the shape needs no [`Mask::space`].
/// Segments are binned into 64 px tiles of the frame, so a pixel looks only
/// at the segments that can reach it; the result is the same.
///
/// At most [`BrushStrokes::MAX_DABS`] dabs in all, and refused (at plan
/// time, by `strokes`) when the segments' boxes add up to more than
/// [`BrushStrokes::MAX_COVER`] frames — a set of strokes that dense is a
/// picture, and belongs in a [`MaskShape::Raster`] plane.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BrushStrokes {
    /// At least one, in the order they were painted.
    pub strokes: Vec<BrushStroke>,
}

/// One stroke: the dabs a brush laid down from press to release.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BrushStroke {
    /// At least one, in the order they were laid down.
    pub dabs: Vec<Dab>,
    /// `0.0..=1.0`: how far in from a dab's edge its falloff starts, as a
    /// fraction of its radius (Lightroom's Feather). `0` is a hard edge.
    pub softness: f32,
    /// `0.0..=1.0`: the stroke's strength (Lightroom's Flow). A stroke at
    /// flow 0.5 selects at most half; a second stroke over it screens.
    pub flow: f32,
}

/// One dab of a stroke.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Dab {
    /// The centre, fractions of the frame, `-1.0..=2.0` each (as a
    /// gradient's points): a stroke may run off the picture.
    pub x: f32,
    /// The centre's vertical position, a fraction of the frame's height,
    /// `-1.0..=2.0`.
    pub y: f32,
    /// `(0, 1]` of the frame's shorter side.
    pub radius: f32,
    /// `0.0..=1.0`: the pen's pressure, a scale on the stroke's flow at this
    /// dab (`1.0` for a mouse).
    pub pressure: f32,
}

impl BrushStrokes {
    /// The most dabs across every stroke of one component.
    pub const MAX_DABS: usize = 100_000;
    /// The most frames the segments' boxes may add up to.
    pub const MAX_COVER: f64 = 256.0;

    fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.strokes.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.strokes"),
                "a brush component needs at least one stroke — leave the component out instead",
            ));
        }
        let total: usize = self.strokes.iter().map(|s| s.dabs.len()).sum();
        if total > Self::MAX_DABS {
            return Err(PixlError::invalid(
                &format!("{field}.strokes"),
                format!(
                    "at most {} dabs across every stroke, got {total} — a brush this dense belongs in a raster mask",
                    Self::MAX_DABS
                ),
            ));
        }
        for (i, s) in self.strokes.iter().enumerate() {
            let field = format!("{field}.strokes[{i}]");
            if s.dabs.is_empty() {
                return Err(PixlError::invalid(
                    &format!("{field}.dabs"),
                    "a stroke needs at least one dab",
                ));
            }
            within(&format!("{field}.softness"), s.softness, 0.0, 1.0)?;
            within(&format!("{field}.flow"), s.flow, 0.0, 1.0)?;
            for (j, d) in s.dabs.iter().enumerate() {
                let at = format!("{field}.dabs[{j}]");
                gradient_point(&at, Point { x: d.x, y: d.y })?;
                within(&format!("{at}.radius"), d.radius, 0.0, 1.0)?;
                if d.radius == 0.0 {
                    return Err(PixlError::invalid(
                        &format!("{at}.radius"),
                        "must be greater than 0 — a dab with no size paints nothing",
                    ));
                }
                within(&format!("{at}.pressure"), d.pressure, 0.0, 1.0)?;
            }
        }
        Ok(())
    }
}

/// How a gradient's coverage falls across its transition, as a function of
/// `u`, the position across it: `u = 1` where full coverage ends, `u = 0`
/// where none begins. Each gradient states its own `u`; the coverage is
/// `ramp(clamp(u, 0, 1))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Ramp {
    /// `ramp(u) = u`. Its slope jumps where the transition starts and ends,
    /// which can show as a faint line in a smooth sky.
    Linear,
    /// `ramp(u) = u²(3 − 2u)`, flat where it meets 0 and 1, so no line shows
    /// at either end.
    Smoothstep,
}

impl Ramp {
    /// The ramp at `u`, clamped into `0..=1` first.
    #[inline]
    pub(crate) fn at(self, u: f64) -> f32 {
        let u = u.clamp(0.0, 1.0);
        (match self {
            Ramp::Linear => u,
            Ramp::Smoothstep => u * u * (3.0 - 2.0 * u),
        }) as f32
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Ramp::Linear => "linear",
            Ramp::Smoothstep => "smoothstep",
        }
    }
}

/// How far outside the frame a gradient may be placed, in fractions of it:
/// one frame beyond each edge. A sky gradient that starts above the picture
/// is ordinary; a point further out than this is almost certainly a unit
/// mistake, and `f32` positions lose their meaning far out.
const GRADIENT_REACH: (f32, f32) = (-1.0, 2.0);

/// A linear gradient, on screen.
///
/// With `P` a pixel's centre in frame pixels (`(i + 0.5, j + 0.5)`), and `F`
/// and `T` the points `from` and `to` in frame pixels (`x × width`,
/// `y × height`):
///
/// ```text
/// t = (P − F) · (T − F) / |T − F|²      0 on the from line, 1 on the to line
/// u = 1 − t
/// ```
///
/// So coverage is 1 on `from`'s side of the line through `from`, 0 past the
/// line through `to`, and the [`Ramp`] between. Both lines are perpendicular
/// to `from → to` **in pixels**: a gradient drawn at 45° on a 3:2 preview
/// is at 45° on the export, which it would not be if the perpendicular were
/// taken in normalised units. Evaluated in `f64`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LinearGradient {
    /// Where full coverage ends: fractions of the frame, `-1.0..=2.0` each,
    /// so a gradient may start or end outside the picture.
    pub from: Point,
    /// Where coverage reaches 0. Not `from` itself.
    pub to: Point,
    /// How coverage falls between the two lines.
    pub ramp: Ramp,
}

impl LinearGradient {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        gradient_point(&format!("{field}.from"), self.from)?;
        gradient_point(&format!("{field}.to"), self.to)?;
        if self.from == self.to {
            return Err(PixlError::invalid(
                &format!("{field}.to"),
                "is the same point as from, so the gradient has no direction — move it to where coverage should reach 0",
            ));
        }
        Ok(())
    }
}

/// A gradient mirrored about a centre line, with each side its own width.
///
/// With `P`, `F` and `T` as on [`LinearGradient`] and `C` the point `centre`
/// in frame pixels:
///
/// ```text
/// s = (P − F) · (T − F) / |T − F|²      0 on the from line, 1 on the to line
/// k = s at C                            strictly between 0 and 1
/// u = s / k                for s ≤ k
///     (1 − s) / (1 − k)    for s > k
/// ```
///
/// So coverage is 1 on the line through `centre`, falling to 0 at the line
/// through `from` on one side and through `to` on the other; all three are
/// perpendicular to `from → to` in pixels. A `centre` halfway between gives
/// the two sides the same width. `centre` need not lie on the line from
/// `from` to `to`: only its projection onto it counts, and that projection
/// is taken in pixels, so it is checked against the frame at plan time.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BidirectionalGradient {
    /// Where coverage reaches 0 on one side: fractions of the frame,
    /// `-1.0..=2.0` each.
    pub from: Point,
    /// Where coverage is full.
    pub centre: Point,
    /// Where coverage reaches 0 on the other side. Not `from` itself.
    pub to: Point,
    /// How coverage falls from the centre line to each side.
    pub ramp: Ramp,
}

impl BidirectionalGradient {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        gradient_point(&format!("{field}.from"), self.from)?;
        gradient_point(&format!("{field}.centre"), self.centre)?;
        gradient_point(&format!("{field}.to"), self.to)?;
        if self.from == self.to {
            return Err(PixlError::invalid(
                &format!("{field}.to"),
                "is the same point as from, so the gradient has no direction — the centre line lies between the two",
            ));
        }
        Ok(())
    }
}

/// An elliptical gradient, round on screen.
///
/// With `P` a pixel's centre and `C` the point `centre` in frame pixels,
/// `S` the frame's shorter side, `a = radii.x × S`, `b = radii.y × S` and
/// `θ = rotation` (clockwise on screen):
///
/// ```text
/// x' =  (P − C).x cos θ + (P − C).y sin θ      the ellipse's own axes
/// y' = −(P − C).x sin θ + (P − C).y cos θ
/// d  = √((x' / a)² + (y' / b)²)                1 on the drawn ellipse
/// u  = (1 − d) / feather
/// ```
///
/// So coverage is 1 inside the ellipse scaled by `1 − feather`, 0 outside
/// the drawn ellipse, and the [`Ramp`] between — the drawn ellipse is where
/// the effect ends, as in Lightroom. `feather` `0` is a hard edge at the
/// ellipse (`d ≤ 1` covered), sampled at pixel centres; `1` fades from the
/// centre. Radii in fractions of the shorter side make `radii.x == radii.y`
/// a circle on any frame, the convention a retouch `Ellipse` uses.
/// Evaluated in `f64`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RadialGradient {
    /// Fractions of the frame, `-1.0..=2.0` each.
    pub centre: Point,
    /// The half-axes before rotation, fractions of the frame's shorter
    /// side, each in `(0, 4]`.
    pub radii: Radii,
    /// Degrees, clockwise on screen, `-360..=360`.
    pub rotation: f32,
    /// `0.0..=1.0`: how far in from the drawn ellipse the transition starts,
    /// as a fraction of the radii.
    pub feather: f32,
    /// How coverage falls across the feathered band.
    pub ramp: Ramp,
}

/// An ellipse's two half-axes, before it is turned.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Radii {
    /// The horizontal half-axis, a fraction of the frame's shorter side, in `(0, 4]`.
    pub x: f32,
    /// The vertical half-axis, in the same unit and range as `x`.
    pub y: f32,
}

impl RadialGradient {
    /// The largest radius, in shorter sides: from a centre up to a frame
    /// outside the picture, that still reaches past its far corner on any
    /// frame up to 3:1.
    pub const MAX_RADIUS: f32 = 4.0;

    fn validate(&self, field: &str) -> Result<(), PixlError> {
        gradient_point(&format!("{field}.centre"), self.centre)?;
        for (axis, r) in [("x", self.radii.x), ("y", self.radii.y)] {
            let at = format!("{field}.radii.{axis}");
            within(&at, r, 0.0, Self::MAX_RADIUS)?;
            if r == 0.0 {
                return Err(PixlError::invalid(
                    &at,
                    "must be greater than 0 — an ellipse with no width covers nothing",
                ));
            }
        }
        within(&format!("{field}.rotation"), self.rotation, -360.0, 360.0)?;
        within(&format!("{field}.feather"), self.feather, 0.0, 1.0)
    }
}

fn gradient_point(field: &str, p: Point) -> Result<(), PixlError> {
    let (lo, hi) = GRADIENT_REACH;
    for (axis, v) in [("x", p.x), ("y", p.y)] {
        if !(v.is_finite() && (lo..=hi).contains(&v)) {
            return Err(PixlError::invalid(
                &format!("{field}.{axis}"),
                format!(
                    "a gradient's points are fractions of the frame and may lie up to one frame outside it, {lo}–{hi}, got {v}"
                ),
            ));
        }
    }
    Ok(())
}

/// A range of depths, read off a depth map.
///
/// With `v` the map's sample (`0..=1`: an 8- or 16-bit raster's code over
/// its maximum), `lo`/`hi` the smaller and larger of `near` and `far`:
///
/// ```text
/// coverage = 1                              lo ≤ v ≤ hi
///            smoothstep(1 − d / softness)   d = distance outside lo..=hi, d < softness
///            0                              otherwise
/// ```
///
/// the band a [`super::grade::KeyBand`] keys, written with its edges rather
/// than its centre so that a sample exactly on `near` or `far` is covered
/// exactly. **Keyed on the map's own pixels, then resampled** to the frame
/// with `resampler` and clamped into `0..=1`: a smoothing kernel then
/// softens the band's edges and never invents a depth. Resampling the map
/// first would carry every edge between a near subject and a far
/// background through all the depths between them, and a range in the
/// middle would trace a thin outline around the subject.
///
/// The map describes the frame the mask is evaluated on — the oriented,
/// lens-corrected frame, as a [`RasterMask`] does — and must have its
/// aspect. Nothing about the picture is read, so a depth range needs no
/// [`Mask::space`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DepthRange {
    /// The depth map the range is read from.
    pub depth: DepthSource,
    /// What the map holds, which says which way `near` and `far` run.
    pub quantity: DepthQuantity,
    /// `0.0..=1.0`, in the map's own units: the nearest depth covered. For
    /// [`DepthQuantity::Depth`] `near ≤ far`; for
    /// [`DepthQuantity::Disparity`] `near ≥ far`.
    pub near: f32,
    /// `0.0..=1.0`: the farthest depth covered.
    pub far: f32,
    /// `0.0..=1.0`, in the map's units: how far past `near` and `far` the
    /// coverage falls to 0. `0` is a hard band.
    pub softness: f32,
    /// How the keyed coverage reaches the frame's geometry. Stated, never
    /// chosen; `Resampler::Ai` is refused.
    pub resampler: Resampler,
}

/// Where a depth range's map comes from.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DepthSource {
    /// A greyscale raster (PNG, TIFF or JPEG XL) the caller made — a depth model's answer from
    /// `segment`, say — read, aspect-checked and decoded at plan time as a
    /// [`RasterMask`] is.
    Raster(RasterRef),
}

/// What a depth map's samples measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DepthQuantity {
    /// Larger is farther.
    Depth,
    /// Larger is nearer: inverse depth, what a stereo pair measures and what
    /// relative monocular models (Depth Anything) answer.
    Disparity,
}

impl DepthQuantity {
    pub(crate) fn name(self) -> &'static str {
        match self {
            DepthQuantity::Depth => "depth",
            DepthQuantity::Disparity => "disparity",
        }
    }
}

impl DepthRange {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.near"), self.near, 0.0, 1.0)?;
        within(&format!("{field}.far"), self.far, 0.0, 1.0)?;
        within(&format!("{field}.softness"), self.softness, 0.0, 1.0)?;
        match self.quantity {
            DepthQuantity::Depth if self.near > self.far => {
                return Err(PixlError::invalid(
                    &format!("{field}.near"),
                    format!(
                        "a depth map is larger farther away, so near must not exceed far ({} > {}) — or the map holds disparity: say so in quantity",
                        self.near, self.far
                    ),
                ));
            }
            DepthQuantity::Disparity if self.near < self.far => {
                return Err(PixlError::invalid(
                    &format!("{field}.near"),
                    format!(
                        "a disparity map is larger nearer, so near must not be below far ({} < {}) — or the map holds depth: say so in quantity",
                        self.near, self.far
                    ),
                ));
            }
            _ => {}
        }
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                &format!("{field}.resampler"),
                "an upscaling model resamples pictures, not coverage planes — name a kernel",
            ));
        }
        Ok(())
    }

    /// The band's edges, smaller first.
    pub(crate) fn band(&self) -> (f32, f32) {
        (self.near.min(self.far), self.near.max(self.far))
    }

    /// The coverage of one map sample, as stated on the type.
    #[inline]
    pub(crate) fn coverage(lo: f32, hi: f32, softness: f32, v: f32) -> f32 {
        let d = if v < lo {
            lo - v
        } else if v > hi {
            v - hi
        } else {
            return 1.0;
        };
        if d >= softness {
            return 0.0;
        }
        let t = 1.0 - d / softness;
        t * t * (3.0 - 2.0 * t)
    }
}

/// Photoshop's magic wand: the seed pixel's colour, a tolerance, and
/// whether only the connected region of that colour is selected.
///
/// The picture is read in [`Mask::space`] first — the runner moves the
/// layer's input into the mask's space exactly as a [`MaskShape::Range`]
/// does, so the seed colour and every candidate pixel are numbers in the
/// same space. The distance between two pixels is the root mean square of
/// the per-channel differences over the image's channels:
///
/// ```text
/// d = √( (Σ_c (p_c − s_c)²) / channels )       selected where d ≤ tolerance
/// ```
///
/// In a display-encoded space the channels lie in `0..=1`, so `d` lies in
/// `0..=1` and a tolerance of `1` admits every pixel; in
/// [`GradeSpace::LinearWorking`] the values are linear and can pass `1`, so
/// `d` can too, and `1` admits everything within an RMS distance of one
/// working-space unit. On one channel `d` is the absolute difference.
/// `tolerance 0` selects exact-colour pixels only.
///
/// **Contiguous** is a 4-connected flood fill from the seed through pixels
/// within tolerance **of the seed colour** (Photoshop grows from the seed
/// colour, not by chaining neighbour to neighbour, so a gradual ramp
/// stops where it leaves the tolerance of the seed, however smooth it is).
/// **Non-contiguous** selects every pixel in the frame within tolerance of
/// the seed colour. The wand's own edge is hard (`1`/`0`); the component's
/// smooth, feather, refine, contrast, shift, invert and opacity then apply
/// as they do to every component.
///
/// The flood is over the whole frame, so a wand **measures what it is
/// shown**: its reach is `usize::MAX` and `Reach::measured` names it at
/// `….shape.Wand`, because what one pixel comes to can depend on a path
/// through pixels a region never decoded. The full-frame plane is computed
/// on the first full-frame evaluation and cached in the component's plan;
/// from then on any window is cut from that plane exactly (item 19), at any
/// thread count. Before any full render, a window is flooded within
/// itself, from the seed pixel if the window holds it, and selects nothing
/// if it does not.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WandKey {
    /// The clicked pixel, `[x, y]` fractions of the frame, each `0..=1`.
    /// The pixel is `(⌊x × width⌋, ⌊y × height⌋)`, clamped to the frame's
    /// last pixel, so `1.0` is the bottom-right pixel. Its colour is the
    /// seed colour.
    pub seed: [f32; 2],
    /// `0..=1`, the RMS distance from the seed colour stated above.
    pub tolerance: f32,
    /// `true`: the 4-connected region of the seed colour. `false`: every
    /// pixel of the seed colour, connected or not.
    pub contiguous: bool,
}

impl WandKey {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        for (i, v) in self.seed.iter().enumerate() {
            within(&format!("{field}.seed[{i}]"), *v, 0.0, 1.0)?;
        }
        within(&format!("{field}.tolerance"), self.tolerance, 0.0, 1.0)
    }

    /// The seed pixel in frame coordinates on a `width × height` frame.
    pub(crate) fn seed_pixel(&self, width: u32, height: u32) -> (usize, usize) {
        let x =
            ((self.seed[0] as f64 * width as f64) as usize).min(width.saturating_sub(1) as usize);
        let y =
            ((self.seed[1] as f64 * height as f64) as usize).min(height.saturating_sub(1) as usize);
        (x, y)
    }
}

/// An edge key: where the luminance changes, at a scale.
///
/// With `L` the luminance in the key's space (its luma weights; the sample
/// itself on one channel) and `σ = sigma × shorter side` in pixels:
///
/// ```text
/// e        = √(2π) · σ · |∇ (G_σ ∗ L)|      Gaussian blur, central differences
/// coverage = smoothstep(low, high, e)
/// ```
///
/// `√(2π) σ` makes `e` the height of the step an edge is: a clean step of
/// `Δ` in `L` reaches `e ≈ Δ` on its centre line, at any resolution (the
/// central difference reads it at about `0.93 Δ` for `σ` = 2 px and `0.98 Δ`
/// at 4 px, less below a pixel). So
/// `low`/`high` are luminance steps — `0.03`/`0.10` passes a faint edge in
/// and a firm one fully — and `sigma` is how wide an edge must be to count
/// (fine texture drops out above its scale). Mirrored at the frame's edges.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EdgeKey {
    /// `0.0001..=0.05`, a fraction of the frame's shorter side.
    pub sigma: f32,
    /// `0.0 ≤ low ≤ high ≤ 10.0`, luminance steps. `low == high` is a hard
    /// threshold.
    pub low: f32,
    /// The step at and above which coverage is full, `low..=10.0`, in luma.
    pub high: f32,
}

impl EdgeKey {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if !(self.sigma.is_finite() && (0.0001..=0.05).contains(&self.sigma)) {
            return Err(PixlError::invalid(
                &format!("{field}.sigma"),
                format!(
                    "must be 0.0001–0.05 (a fraction of the shorter side), got {}",
                    self.sigma
                ),
            ));
        }
        for (name, v) in [("low", self.low), ("high", self.high)] {
            if !(v.is_finite() && (0.0..=10.0).contains(&v)) {
                return Err(PixlError::invalid(
                    &format!("{field}.{name}"),
                    format!("must be 0–10, a luminance step, got {v}"),
                ));
            }
        }
        if self.low > self.high {
            return Err(PixlError::invalid(
                &format!("{field}.low"),
                format!("must not exceed high ({} > {})", self.low, self.high),
            ));
        }
        Ok(())
    }

    /// `σ` in pixels on a frame whose shorter side is `shorter`.
    pub(crate) fn sigma_px(&self, shorter: u32) -> f32 {
        (self.sigma as f64 * shorter as f64) as f32
    }
}

impl MaskShape {
    pub(crate) fn validate(&self, field: &str, grey: bool) -> Result<(), PixlError> {
        match self {
            MaskShape::Polygon(p) => p.validate(&format!("{field}.Polygon")),
            MaskShape::Range(key) => {
                let field = format!("{field}.Range");
                if key.blur_radius != 0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.blur_radius"),
                        "a mask component states its softness as feather, a fraction of the frame's shorter side, so that the same mask applies at any resolution — set blur_radius to 0 and use the component's feather",
                    ));
                }
                if key.invert {
                    return Err(PixlError::invalid(
                        &format!("{field}.invert"),
                        "a mask component states inversion as its own invert, which applies after the feather — set the key's to false",
                    ));
                }
                key.validate(&field)?;
                if grey && (key.hue.is_some() || key.saturation.is_some()) {
                    return Err(PixlError::unsupported(
                        "mask key on a single-channel image",
                        format!(
                            "{field}: hue and saturation have no meaning on one channel — key on luma alone, or set pixel.channels to 3"
                        ),
                    ));
                }
                Ok(())
            }
            MaskShape::Wand(w) => w.validate(&format!("{field}.Wand")),
            MaskShape::Raster(r) => r.validate(&format!("{field}.Raster")),
            MaskShape::Edges(e) => e.validate(&format!("{field}.Edges")),
            MaskShape::LinearGradient(g) => g.validate(&format!("{field}.LinearGradient")),
            MaskShape::RadialGradient(g) => g.validate(&format!("{field}.RadialGradient")),
            MaskShape::BidirectionalGradient(g) => {
                g.validate(&format!("{field}.BidirectionalGradient"))
            }
            MaskShape::DepthRange(d) => d.validate(&format!("{field}.DepthRange")),
            MaskShape::Strokes(s) => s.validate(&format!("{field}.Strokes")),
        }
    }
}

/// How far a component's edge is carried outward, and what happens where it
/// meets the frame.
///
/// Three box passes of the pixel radius, which is within a few percent of a
/// Gaussian of σ ≈ r and needs no kernel — the same filter an
/// [`super::grade::GradeOp::Qualifier`] blurs its key with.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Feather {
    /// `0.0..=0.5`, as a **fraction of the frame's shorter side** — so the
    /// same mask feathers the same amount on a preview and on the export. The
    /// pixel radius is `round(radius × min(width, height))`, and the report
    /// prints what that came to. `0.0` is a hard edge.
    ///
    /// The `0.5` ceiling is the widest blur the frame can carry: a radius past
    /// half the shorter side has taps outside the picture on both sides at
    /// once, with nothing to say about them.
    pub radius: f32,
    /// What the blur takes from beyond the frame's edge.
    pub edge: FeatherEdge,
}

impl Feather {
    /// A hard edge. A named constant rather than a `Default`: the caller still
    /// writes it.
    pub const NONE: Feather = Feather {
        radius: 0.0,
        edge: FeatherEdge::Zero,
    };

    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.radius"), self.radius, 0.0, 0.5)
    }

    /// The blur radius in pixels for a frame of this size.
    pub(crate) fn pixels(&self, width: u32, height: u32) -> usize {
        (self.radius * width.min(height) as f32).round() as usize
    }
}

/// What a feather does where the component reaches the edge of the frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FeatherEdge {
    /// Nothing is selected outside the picture, so a component that runs off
    /// the edge fades out within `radius` of it. What a shape drawn inside the
    /// frame wants, and what a qualifier's key has always done.
    Zero,
    /// The average is taken over the taps that fell inside the frame, so a
    /// component that fills the frame stays solid at the border. What "hide
    /// the left half" wants: the left edge should not fade back in.
    Extend,
}

/// A filled path, as one or more closed contours.
///
/// The contours share one edge list, so the fill rule decides what is a hole
/// across all of them rather than each being filled on its own.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Polygon {
    /// The closed paths, 1 to 64, sharing one fill rule.
    pub contours: Vec<Contour>,
    /// Which side of the paths is inside.
    pub fill_rule: FillRule,
}

impl Polygon {
    /// The most contours one polygon may hold.
    pub const MAX_CONTOURS: usize = 64;
    /// The most points one contour may hold.
    pub const MAX_POINTS_PER_CONTOUR: usize = 4096;
    /// The most points a polygon may hold across its contours.
    pub const MAX_POINTS: usize = 16_384;

    fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.contours.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.contours"),
                "a polygon needs at least one contour",
            ));
        }
        if self.contours.len() > Self::MAX_CONTOURS {
            return Err(PixlError::invalid(
                &format!("{field}.contours"),
                format!(
                    "at most {} contours, got {}",
                    Self::MAX_CONTOURS,
                    self.contours.len()
                ),
            ));
        }
        let total: usize = self.contours.iter().map(|c| c.points.len()).sum();
        if total > Self::MAX_POINTS {
            return Err(PixlError::invalid(
                &format!("{field}.contours"),
                format!(
                    "at most {} points across every contour, got {total} — a traced selection this dense belongs in a raster mask",
                    Self::MAX_POINTS
                ),
            ));
        }
        for (i, c) in self.contours.iter().enumerate() {
            c.validate(&format!("{field}.contours[{i}]"))?;
        }
        Ok(())
    }
}

/// One closed contour. The last point joins the first; there is no need to
/// repeat it, and repeating it is harmless (the closing edge is degenerate).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Contour {
    /// 3 to 4096 corners, in order, each within the frame (`0.0..=1.0`),
    /// not all on one line.
    pub points: Vec<Point>,
}

impl Contour {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.points.len() < 3 {
            return Err(PixlError::invalid(
                &format!("{field}.points"),
                format!(
                    "a contour needs at least 3 points to enclose an area, got {}",
                    self.points.len()
                ),
            ));
        }
        if self.points.len() > Polygon::MAX_POINTS_PER_CONTOUR {
            return Err(PixlError::invalid(
                &format!("{field}.points"),
                format!(
                    "at most {} points in one contour, got {}",
                    Polygon::MAX_POINTS_PER_CONTOUR,
                    self.points.len()
                ),
            ));
        }
        for (i, p) in self.points.iter().enumerate() {
            let at = format!("{field}.points[{i}]");
            within(&format!("{at}.x"), p.x, 0.0, 1.0).map_err(|_| outside_unit(&at, "x", p.x))?;
            within(&format!("{at}.y"), p.y, 0.0, 1.0).map_err(|_| outside_unit(&at, "y", p.y))?;
        }
        if self.signed_area().abs() <= f32::EPSILON {
            return Err(PixlError::invalid(
                field,
                "encloses no area: every point is on one straight line — remove the contour, or move a point off it",
            ));
        }
        Ok(())
    }

    /// Twice the shoelace area, in normalised units. Sign is the winding
    /// direction; zero means the points are collinear.
    fn signed_area(&self) -> f32 {
        let n = self.points.len();
        let mut sum = 0f32;
        for i in 0..n {
            let a = &self.points[i];
            let b = &self.points[(i + 1) % n];
            sum += a.x * b.y - b.x * a.y;
        }
        sum
    }
}

fn outside_unit(field: &str, axis: &str, v: f32) -> PixlError {
    if !v.is_finite() {
        return PixlError::invalid(
            &format!("{field}.{axis}"),
            format!("must be a finite number, got {v}"),
        );
    }
    PixlError::invalid(
        &format!("{field}.{axis}"),
        format!(
            "polygon coordinates are fractions of the frame and must be 0.0–1.0, got {v} — clip the shape to the picture before sending it, so that the same mask means the same region at any resolution"
        ),
    )
}

/// A point in the frame, as a fraction of it.
///
/// `(0, 0)` is the top-left corner of the first pixel and `(1, 1)` the
/// bottom-right corner of the last, so the centre of pixel `(i, j)` is
/// `((i + 0.5) / width, (j + 0.5) / height)`. The two axes are normalised
/// independently — the unit square is the whole frame, not a square region of
/// it — so a shape drawn on a 3:2 preview lands on the same subject of the
/// 3:2 original.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Point {
    /// Horizontal position as a fraction of the frame's width; 0 is the left edge.
    pub x: f32,
    /// Vertical position as a fraction of the frame's height; 0 is the top edge.
    pub y: f32,
}

/// Which side of a path is inside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FillRule {
    /// Inside where the signed crossing count of a ray is non-zero. An inner
    /// contour wound the other way is a hole; wound the same way it is not.
    NonZero,
    /// Inside where the crossing count is odd. Every inner contour is a hole,
    /// whichever way it is wound.
    EvenOdd,
}

/// A greyscale plane painted at its own resolution.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RasterMask {
    /// The greyscale plane; white selects.
    pub source: RasterRef,
    /// How the plane reaches the frame's geometry. Stated, never chosen:
    /// `Nearest` keeps a hard selection hard, the kernels smooth it.
    /// `Resampler::Ai` is refused — a super-resolution model has nothing to
    /// say about a coverage plane.
    pub resampler: Resampler,
}

impl RasterMask {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                &format!("{field}.resampler"),
                "an upscaling model resamples pictures, not coverage planes — name a kernel",
            ));
        }
        Ok(())
    }
}

/// Where a raster's pixels come from — a raster mask's plane, a depth map,
/// an overlay's picture or a flat-field's gain plane. Read and decoded at
/// plan time, before a single pixel of the image moves, exactly as a `.cube`
/// file is.
///
/// The variant names the format; the bytes are never sniffed into another,
/// and bytes that are not the named format are refused by the variant's
/// field (`….source.Tiff`). Every format reads the same: 8- or 16-bit
/// integer samples exactly as stored, so the same pixels as a PNG, a TIFF or
/// a lossless JPEG XL make the same render. A float sample, a TIFF of more
/// than one page or a RAW container's TIFF, and a file the decoder cannot
/// read are refused by the variant's field. Single-channel for
/// a mask or a depth map; the channel layouts an overlay or a flat-field
/// takes are theirs.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RasterRef {
    /// An 8- or 16-bit PNG on disk. An unreadable path is an `Io` error
    /// before any pixel is decoded into the working space.
    Png(String),
    /// The same PNG's bytes in memory, for a host that writes no file.
    ///
    /// Over the Node binding a request crosses as JSON, where this becomes an
    /// array of numbers — a 24 MP plane is then a hundred megabytes of text
    /// parsed element by element. Node hosts should write the file and use
    /// [`RasterRef::Png`] (or `Tiff`, `Jxl`). A Rust host can use either.
    PngBytes(Vec<u8>),
    /// An 8- or 16-bit integer TIFF on disk, one page, any compression the
    /// TIFF reader takes (uncompressed is the cheap one to read and write:
    /// no inflate). Grey, grey+alpha, RGB or RGBA, as a PNG.
    Tiff(String),
    /// The same TIFF's bytes in memory (as [`RasterRef::PngBytes`]).
    TiffBytes(Vec<u8>),
    /// An 8- or 16-bit integer JPEG XL on disk, one frame. Lossless
    /// (`Encode::JxlLossless`) holds the integers exactly, so a lossless JXL
    /// plane is the same plane as the PNG it was made from; a lossy one is
    /// read as it decodes.
    Jxl(String),
    /// The same JPEG XL's bytes in memory (as [`RasterRef::PngBytes`]).
    JxlBytes(Vec<u8>),
}

impl RasterRef {
    /// The variant's name, as it appears in a field path.
    pub(crate) fn variant_name(&self) -> &'static str {
        match self {
            RasterRef::Png(_) => "Png",
            RasterRef::PngBytes(_) => "PngBytes",
            RasterRef::Tiff(_) => "Tiff",
            RasterRef::TiffBytes(_) => "TiffBytes",
            RasterRef::Jxl(_) => "Jxl",
            RasterRef::JxlBytes(_) => "JxlBytes",
        }
    }

    /// The format, as a refusal's prose names it.
    pub(crate) fn format_name(&self) -> &'static str {
        match self {
            RasterRef::Png(_) | RasterRef::PngBytes(_) => "PNG",
            RasterRef::Tiff(_) | RasterRef::TiffBytes(_) => "TIFF",
            RasterRef::Jxl(_) | RasterRef::JxlBytes(_) => "JPEG XL",
        }
    }
}

// ── Report ───────────────────────────────────────────────────────────────────

/// A rectangle of the frame, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskBounds {
    /// Left edge, in frame pixels.
    pub x: u32,
    /// Top edge, in frame pixels.
    pub y: u32,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// What a mask turned out to select. Read it; a mask that found nothing is not
/// an error, and this is how a caller tells that from one that worked.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskReport {
    /// One line per component, in order, with the numbers it used — including
    /// the feather's radius in pixels, which depends on the frame.
    pub components: Vec<String>,
    /// The line for [`Mask::edge`], the edge controls on the whole mask, or
    /// `None` when it has none.
    pub edge: Option<String>,
    /// The fraction of the frame the mask selects at all (`> 0.001`). For a
    /// region render, the fraction of the context rectangle that was
    /// evaluated.
    pub coverage: f32,
    /// The mask's mean: the fraction of a full-strength selection this comes
    /// to. A softly feathered mask and a hard one can cover the same area and
    /// differ here, which is usually the number a caller actually wants.
    pub weighted_coverage: f32,
    /// The box around everything selected, or `None` when nothing was — in
    /// the frame's pixels, and for a region render only what the context
    /// rectangle holds of it.
    pub bounds: Option<MaskBounds>,
    /// The rectangle the masked work ran over, in the frame's pixels: `bounds`
    /// grown to give every spatial operation its full context, or the whole
    /// frame (a region's whole context rectangle) when the work was not worth
    /// cropping. A masked group's ops, and since 0.21.0 (E37) a masked
    /// layer's stages and composite, run over it; the output is the same
    /// bytes either way.
    pub ran_over: MaskBounds,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::KeyBand;

    fn square() -> Polygon {
        Polygon {
            contours: vec![Contour {
                points: vec![
                    Point { x: 0.1, y: 0.1 },
                    Point { x: 0.9, y: 0.1 },
                    Point { x: 0.9, y: 0.9 },
                    Point { x: 0.1, y: 0.9 },
                ],
            }],
            fill_rule: FillRule::NonZero,
        }
    }

    fn component(shape: MaskShape, mode: MaskMode) -> MaskComponent {
        MaskComponent {
            shape,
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

    fn mask(components: Vec<MaskComponent>) -> Mask {
        Mask {
            components,
            edge: None,
            invert: false,
            space: None,
        }
    }

    fn luma_key() -> HslKey {
        HslKey {
            hue: None,
            saturation: None,
            luma: Some(KeyBand {
                centre: 0.5,
                width: 0.2,
                softness: 0.1,
            }),
            blur_radius: 0,
            invert: false,
        }
    }

    fn field_of(err: PixlError) -> String {
        match err {
            PixlError::InvalidRequest { field, .. } => field,
            PixlError::Unsupported { operation, .. } => operation,
            other => panic!("expected a named refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_mask_with_no_components_is_refused_by_name() {
        let err = mask(vec![]).validate("mask", false).unwrap_err();
        assert_eq!(field_of(err), "mask.components");
    }

    #[test]
    fn a_first_component_that_subtracts_is_refused_by_name() {
        let err = mask(vec![component(
            MaskShape::Polygon(square()),
            MaskMode::Subtract,
        )])
        .validate("mask", false)
        .unwrap_err();
        assert_eq!(field_of(err), "mask.components[0].mode");
    }

    #[test]
    fn a_range_component_without_a_space_is_refused_and_so_is_a_space_without_one() {
        let keyed = mask(vec![
            component(MaskShape::Polygon(square()), MaskMode::Add),
            component(MaskShape::Range(luma_key()), MaskMode::Intersect),
        ]);
        assert_eq!(
            field_of(keyed.validate("mask", false).unwrap_err()),
            "mask.space"
        );

        let mut with_space = keyed.clone();
        with_space.space = Some(GradeSpace::LinearWorking);
        with_space.validate("mask", false).unwrap();

        let mut pointless = mask(vec![component(MaskShape::Polygon(square()), MaskMode::Add)]);
        pointless.space = Some(GradeSpace::LinearWorking);
        assert_eq!(
            field_of(pointless.validate("mask", false).unwrap_err()),
            "mask.space"
        );
    }

    fn wand(seed: [f32; 2], tolerance: f32, contiguous: bool) -> WandKey {
        WandKey {
            seed,
            tolerance,
            contiguous,
        }
    }

    #[test]
    fn a_wand_needs_a_space_and_its_numbers_are_refused_by_name() {
        let mut m = mask(vec![component(
            MaskShape::Wand(wand([0.25, 0.5], 0.1, true)),
            MaskMode::Add,
        )]);
        assert!(m.keys_pixels(), "a wand reads the pixels");
        assert_eq!(
            field_of(m.validate("mask", false).unwrap_err()),
            "mask.space"
        );
        m.space = Some(GradeSpace::LinearWorking);
        m.validate("mask", false).unwrap();
        m.validate("mask", true).unwrap();

        let at = "mask.components[0].shape.Wand";
        for (bad, field) in [
            (wand([1.1, 0.5], 0.1, true), format!("{at}.seed[0]")),
            (wand([0.5, -0.1], 0.1, true), format!("{at}.seed[1]")),
            (wand([0.5, f32::NAN], 0.1, true), format!("{at}.seed[1]")),
            (wand([0.5, 0.5], 1.1, true), format!("{at}.tolerance")),
            (wand([0.5, 0.5], -0.1, false), format!("{at}.tolerance")),
            (
                wand([0.5, 0.5], f32::INFINITY, true),
                format!("{at}.tolerance"),
            ),
        ] {
            let mut m = mask(vec![component(MaskShape::Wand(bad), MaskMode::Add)]);
            m.space = Some(GradeSpace::LinearWorking);
            assert_eq!(field_of(m.validate("mask", false).unwrap_err()), field);
        }
        // The ends of each range are allowed, seed corners included.
        for ok in [wand([0.0, 0.0], 0.0, true), wand([1.0, 1.0], 1.0, false)] {
            let mut m = mask(vec![component(MaskShape::Wand(ok), MaskMode::Add)]);
            m.space = Some(GradeSpace::LinearWorking);
            m.validate("mask", false).unwrap();
            m.validate("mask", true).unwrap();
        }
        // And a wand is a whole-frame measure for region reach.
        let mut m = mask(vec![component(
            MaskShape::Wand(wand([0.5, 0.5], 0.1, true)),
            MaskMode::Add,
        )]);
        m.space = Some(GradeSpace::LinearWorking);
        assert_eq!(
            m.whole_frame_refines("mask"),
            ["mask.components[0].shape.Wand: the seed colour and flood over the frame"]
        );
    }

    #[test]
    fn a_grow_outside_its_range_is_refused_by_name() {
        let ok = mask(vec![component(MaskShape::Polygon(square()), MaskMode::Add)]);
        for grow in [0.51, -0.51, f32::NAN, f32::INFINITY] {
            let mut m = ok.clone();
            m.edge = Some(MaskEdge {
                grow,
                ..MaskEdge {
                    grow: 0.0,
                    smooth: 0.0,
                    feather: Feather::NONE,
                    refine: None,
                    contrast: 0.0,
                    shift: 0.0,
                }
            });
            assert_eq!(
                field_of(m.validate("mask", false).unwrap_err()),
                "mask.edge.grow",
                "grow {grow}"
            );
        }
        for grow in [0.5, -0.5, 0.0] {
            let mut m = ok.clone();
            m.edge = Some(MaskEdge {
                grow,
                smooth: 0.0,
                feather: Feather::NONE,
                refine: None,
                contrast: 0.0,
                shift: 0.0,
            });
            m.validate("mask", false).unwrap();
        }
    }

    #[test]
    fn a_key_that_states_its_own_blur_or_inversion_is_refused_by_name() {
        let mut key = luma_key();
        key.blur_radius = 4;
        let mut m = mask(vec![component(MaskShape::Range(key), MaskMode::Add)]);
        m.space = Some(GradeSpace::LinearWorking);
        assert_eq!(
            field_of(m.validate("mask", false).unwrap_err()),
            "mask.components[0].shape.Range.blur_radius"
        );

        let mut key = luma_key();
        key.invert = true;
        let mut m = mask(vec![component(MaskShape::Range(key), MaskMode::Add)]);
        m.space = Some(GradeSpace::LinearWorking);
        assert_eq!(
            field_of(m.validate("mask", false).unwrap_err()),
            "mask.components[0].shape.Range.invert"
        );
    }

    #[test]
    fn a_polygon_outside_the_frame_is_refused_by_name() {
        let mut p = square();
        p.contours[0].points[2].x = 1.4;
        let err = mask(vec![component(MaskShape::Polygon(p), MaskMode::Add)])
            .validate("mask", false)
            .unwrap_err();
        assert_eq!(
            field_of(err),
            "mask.components[0].shape.Polygon.contours[0].points[2].x"
        );
    }

    #[test]
    fn a_contour_that_encloses_nothing_is_refused_by_name() {
        let collinear = Polygon {
            contours: vec![Contour {
                points: vec![
                    Point { x: 0.1, y: 0.1 },
                    Point { x: 0.4, y: 0.4 },
                    Point { x: 0.7, y: 0.7 },
                ],
            }],
            fill_rule: FillRule::NonZero,
        };
        let err = mask(vec![component(
            MaskShape::Polygon(collinear),
            MaskMode::Add,
        )])
        .validate("mask", false)
        .unwrap_err();
        assert_eq!(
            field_of(err),
            "mask.components[0].shape.Polygon.contours[0]"
        );
    }

    #[test]
    fn a_contour_with_fewer_than_three_points_is_refused_by_name() {
        let line = Polygon {
            contours: vec![Contour {
                points: vec![Point { x: 0.1, y: 0.1 }, Point { x: 0.9, y: 0.9 }],
            }],
            fill_rule: FillRule::EvenOdd,
        };
        let err = mask(vec![component(MaskShape::Polygon(line), MaskMode::Add)])
            .validate("mask", false)
            .unwrap_err();
        assert_eq!(
            field_of(err),
            "mask.components[0].shape.Polygon.contours[0].points"
        );
    }

    #[test]
    fn an_ai_resampler_on_a_raster_mask_is_refused_by_name() {
        let err = mask(vec![component(
            MaskShape::Raster(RasterMask {
                source: RasterRef::Png("brush.png".into()),
                resampler: Resampler::Ai,
            }),
            MaskMode::Add,
        )])
        .validate("mask", false)
        .unwrap_err();
        assert_eq!(field_of(err), "mask.components[0].shape.Raster.resampler");
    }

    #[test]
    fn the_combination_algebra_is_the_one_on_the_type() {
        // Exact on a hard mask: union, difference, intersection.
        for (m, c) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
            assert_eq!(MaskMode::Add.combine(m, c), (m + c).min(1.0));
            assert_eq!(MaskMode::Subtract.combine(m, c), m * (1.0 - c));
            assert_eq!(MaskMode::Intersect.combine(m, c), m * c);
        }
        // And a half-strength eraser halves a full selection, where a
        // `min(m, 1 - c)` would have left it alone.
        assert_eq!(MaskMode::Subtract.combine(1.0, 0.5), 0.5);
        assert_eq!(MaskMode::Add.combine(0.5, 0.5), 0.75);
    }

    fn linear(from: (f32, f32), to: (f32, f32)) -> LinearGradient {
        LinearGradient {
            from: Point {
                x: from.0,
                y: from.1,
            },
            to: Point { x: to.0, y: to.1 },
            ramp: Ramp::Smoothstep,
        }
    }

    fn radial() -> RadialGradient {
        RadialGradient {
            centre: Point { x: 0.5, y: 0.5 },
            radii: Radii { x: 0.3, y: 0.2 },
            rotation: 30.0,
            feather: 0.5,
            ramp: Ramp::Linear,
        }
    }

    fn depth(quantity: DepthQuantity, near: f32, far: f32) -> DepthRange {
        DepthRange {
            depth: DepthSource::Raster(RasterRef::Png("depth.png".into())),
            quantity,
            near,
            far,
            softness: 0.05,
            resampler: Resampler::Bilinear,
        }
    }

    fn refused(shape: MaskShape) -> String {
        field_of(
            mask(vec![component(shape, MaskMode::Add)])
                .validate("mask", false)
                .unwrap_err(),
        )
    }

    #[test]
    fn gradients_and_a_depth_range_validate_without_a_space_and_refuse_one() {
        let shapes = [
            MaskShape::LinearGradient(linear((0.0, -0.2), (0.0, 0.6))),
            MaskShape::RadialGradient(radial()),
            MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: Point { x: 0.5, y: -1.0 },
                centre: Point { x: 0.5, y: 0.5 },
                to: Point { x: 0.5, y: 2.0 },
                ramp: Ramp::Smoothstep,
            }),
            MaskShape::DepthRange(depth(DepthQuantity::Depth, 0.2, 0.4)),
            MaskShape::DepthRange(depth(DepthQuantity::Disparity, 0.8, 0.6)),
        ];
        for shape in shapes {
            let mut m = mask(vec![component(shape, MaskMode::Add)]);
            m.validate("mask", false).unwrap();
            m.validate("mask", true).unwrap();
            assert!(!m.keys_pixels(), "nothing here reads the picture");
            m.space = Some(GradeSpace::LinearWorking);
            assert_eq!(
                field_of(m.validate("mask", false).unwrap_err()),
                "mask.space"
            );
        }
    }

    #[test]
    fn a_gradients_numbers_are_refused_by_name() {
        let at = "mask.components[0].shape";
        assert_eq!(
            refused(MaskShape::LinearGradient(linear((0.3, 0.3), (0.3, 0.3)))),
            format!("{at}.LinearGradient.to")
        );
        assert_eq!(
            refused(MaskShape::LinearGradient(linear((2.5, 0.3), (0.3, 0.9)))),
            format!("{at}.LinearGradient.from.x")
        );
        assert_eq!(
            refused(MaskShape::LinearGradient(linear(
                (0.1, 0.3),
                (0.3, f32::NAN)
            ))),
            format!("{at}.LinearGradient.to.y")
        );
        // One frame outside each edge is allowed, and no further.
        mask(vec![component(
            MaskShape::LinearGradient(linear((-1.0, -1.0), (2.0, 2.0))),
            MaskMode::Add,
        )])
        .validate("mask", false)
        .unwrap();
        assert_eq!(
            refused(MaskShape::LinearGradient(linear((-1.01, 0.0), (0.5, 0.5)))),
            format!("{at}.LinearGradient.from.x")
        );

        let with = |f: &dyn Fn(&mut RadialGradient)| {
            let mut g = radial();
            f(&mut g);
            refused(MaskShape::RadialGradient(g))
        };
        assert_eq!(
            with(&|g| g.radii.x = 0.0),
            format!("{at}.RadialGradient.radii.x")
        );
        assert_eq!(
            with(&|g| g.radii.y = 4.5),
            format!("{at}.RadialGradient.radii.y")
        );
        assert_eq!(
            with(&|g| g.rotation = 400.0),
            format!("{at}.RadialGradient.rotation")
        );
        assert_eq!(
            with(&|g| g.feather = 1.5),
            format!("{at}.RadialGradient.feather")
        );
        assert_eq!(
            with(&|g| g.centre.y = f32::INFINITY),
            format!("{at}.RadialGradient.centre.y")
        );

        let bi = |from: (f32, f32), centre: (f32, f32), to: (f32, f32)| {
            refused(MaskShape::BidirectionalGradient(BidirectionalGradient {
                from: Point {
                    x: from.0,
                    y: from.1,
                },
                centre: Point {
                    x: centre.0,
                    y: centre.1,
                },
                to: Point { x: to.0, y: to.1 },
                ramp: Ramp::Linear,
            }))
        };
        assert_eq!(
            bi((0.2, 0.2), (0.5, 0.5), (0.2, 0.2)),
            format!("{at}.BidirectionalGradient.to")
        );
        assert_eq!(
            bi((0.2, 0.2), (0.5, 3.0), (0.9, 0.9)),
            format!("{at}.BidirectionalGradient.centre.y")
        );
    }

    #[test]
    fn a_depth_ranges_numbers_and_direction_are_refused_by_name() {
        let at = "mask.components[0].shape.DepthRange";
        // Depth runs near → far upwards, disparity downwards.
        assert_eq!(
            refused(MaskShape::DepthRange(depth(DepthQuantity::Depth, 0.6, 0.4))),
            format!("{at}.near")
        );
        assert_eq!(
            refused(MaskShape::DepthRange(depth(
                DepthQuantity::Disparity,
                0.4,
                0.6
            ))),
            format!("{at}.near")
        );
        assert_eq!(
            refused(MaskShape::DepthRange(depth(DepthQuantity::Depth, 0.2, 1.2))),
            format!("{at}.far")
        );
        assert_eq!(
            refused(MaskShape::DepthRange(depth(
                DepthQuantity::Depth,
                f32::NAN,
                0.2
            ))),
            format!("{at}.near")
        );
        let mut d = depth(DepthQuantity::Depth, 0.2, 0.4);
        d.softness = -0.1;
        assert_eq!(
            refused(MaskShape::DepthRange(d.clone())),
            format!("{at}.softness")
        );
        d.softness = 0.0;
        d.resampler = Resampler::Ai;
        assert_eq!(refused(MaskShape::DepthRange(d)), format!("{at}.resampler"));
    }

    #[test]
    fn a_refine_needs_a_space_and_its_numbers_are_refused_by_name() {
        let refine = Refine::Guided(GuidedRefine {
            radius: 0.01,
            epsilon: 1e-3,
            guide: RefineGuide::Luma,
        });
        let mut m = mask(vec![MaskComponent {
            refine: Some(refine),
            ..component(MaskShape::Polygon(square()), MaskMode::Add)
        }]);
        assert!(m.keys_pixels(), "a refine reads the picture");
        assert_eq!(
            field_of(m.validate("mask", false).unwrap_err()),
            "mask.space"
        );
        m.space = Some(GradeSpace::LinearWorking);
        m.validate("mask", false).unwrap();
        let g = GuidedRefine {
            radius: 0.01,
            epsilon: 1e-3,
            guide: RefineGuide::Colour,
        };
        let snap = EdgeSnap { distance: 0.01 };
        let solver = BilateralSolver {
            sigma_spatial: 0.004,
            sigma_luma: 0.1,
            sigma_chroma: 0.1,
            lambda: 128.0,
            iterations: 25,
        };
        let matting = Matting {
            band: 0.005,
            epsilon: 1e-7,
            iterations: 100,
        };
        for r in [
            Refine::Guided(g),
            Refine::EdgeSnap(snap),
            Refine::BilateralSolver(solver),
            Refine::Matting(matting),
        ] {
            m.components[0].refine = Some(r);
            m.validate("mask", false).unwrap();
        }
        for (f, field) in [
            (
                Refine::Guided(GuidedRefine { radius: 0.0, ..g }),
                "Guided.radius",
            ),
            (
                Refine::Guided(GuidedRefine { epsilon: 2.0, ..g }),
                "Guided.epsilon",
            ),
            (
                Refine::EdgeSnap(EdgeSnap { distance: 0.06 }),
                "EdgeSnap.distance",
            ),
            (
                Refine::EdgeSnap(EdgeSnap { distance: f32::NAN }),
                "EdgeSnap.distance",
            ),
            (
                Refine::BilateralSolver(BilateralSolver {
                    sigma_spatial: 0.0,
                    ..solver
                }),
                "BilateralSolver.sigma_spatial",
            ),
            (
                Refine::BilateralSolver(BilateralSolver {
                    sigma_luma: 2.0,
                    ..solver
                }),
                "BilateralSolver.sigma_luma",
            ),
            (
                Refine::BilateralSolver(BilateralSolver {
                    sigma_chroma: 0.0,
                    ..solver
                }),
                "BilateralSolver.sigma_chroma",
            ),
            (
                Refine::BilateralSolver(BilateralSolver {
                    lambda: f32::INFINITY,
                    ..solver
                }),
                "BilateralSolver.lambda",
            ),
            (
                Refine::BilateralSolver(BilateralSolver {
                    iterations: 0,
                    ..solver
                }),
                "BilateralSolver.iterations",
            ),
            (
                Refine::BilateralSolver(BilateralSolver {
                    iterations: 501,
                    ..solver
                }),
                "BilateralSolver.iterations",
            ),
            (
                Refine::Matting(Matting {
                    band: 0.1,
                    ..matting
                }),
                "Matting.band",
            ),
            (
                Refine::Matting(Matting {
                    epsilon: 1.0,
                    ..matting
                }),
                "Matting.epsilon",
            ),
            (
                Refine::Matting(Matting {
                    iterations: 0,
                    ..matting
                }),
                "Matting.iterations",
            ),
            (
                Refine::Matting(Matting {
                    iterations: 1001,
                    ..matting
                }),
                "Matting.iterations",
            ),
        ] {
            m.components[0].refine = Some(f);
            assert_eq!(
                field_of(m.validate("mask", false).unwrap_err()),
                format!("mask.components[0].refine.{field}")
            );
        }
    }

    #[test]
    fn the_refines_that_read_the_whole_frame_are_named_by_field() {
        let refined = |r: Option<Refine>| MaskComponent {
            refine: r,
            ..component(MaskShape::Polygon(square()), MaskMode::Add)
        };
        let guided = Refine::Guided(GuidedRefine {
            radius: 0.01,
            epsilon: 1e-3,
            guide: RefineGuide::Luma,
        });
        let mut m = mask(vec![
            refined(Some(guided)),
            refined(None),
            refined(Some(Refine::EdgeSnap(EdgeSnap { distance: 0.01 }))),
        ]);
        m.edge = Some(MaskEdge {
            grow: 0.0,
            smooth: 0.0,
            feather: Feather::NONE,
            refine: Some(Refine::Matting(Matting {
                band: 0.005,
                epsilon: 1e-7,
                iterations: 10,
            })),
            contrast: 0.0,
            shift: 0.0,
        });
        assert_eq!(
            m.whole_frame_refines("grade.layers[0].mask"),
            [
                "grade.layers[0].mask.components[2].refine: EdgeSnap: the flood over the band",
                "grade.layers[0].mask.edge.refine: Matting: the solve over the band",
            ]
        );
        // The guided filter is local: nothing to name.
        m.components.truncate(1);
        m.edge = None;
        assert!(m.whole_frame_refines("mask").is_empty());
    }

    #[test]
    fn the_edge_controls_are_refused_by_name_on_a_component_and_the_whole_mask() {
        let ok = mask(vec![component(MaskShape::Polygon(square()), MaskMode::Add)]);
        ok.validate("mask", false).unwrap();
        let edge = MaskEdge {
            grow: 0.0,
            smooth: 0.0,
            feather: Feather::NONE,
            refine: None,
            contrast: 0.0,
            shift: 0.0,
        };
        for (smooth, contrast, shift, field) in [
            (0.06, 0.0, 0.0, "smooth"),
            (-0.01, 0.0, 0.0, "smooth"),
            (f32::NAN, 0.0, 0.0, "smooth"),
            (0.0, 1.5, 0.0, "contrast"),
            (0.0, -0.1, 0.0, "contrast"),
            (0.0, 0.0, 0.06, "shift"),
            (0.0, 0.0, -0.06, "shift"),
            (0.0, 0.0, f32::INFINITY, "shift"),
        ] {
            let mut m = ok.clone();
            m.components[0].smooth = smooth;
            m.components[0].contrast = contrast;
            m.components[0].shift = shift;
            assert_eq!(
                field_of(m.validate("mask", false).unwrap_err()),
                format!("mask.components[0].{field}")
            );
            let mut m = ok.clone();
            m.edge = Some(MaskEdge {
                grow: 0.0,
                smooth,
                contrast,
                shift,
                ..edge
            });
            assert_eq!(
                field_of(m.validate("mask", false).unwrap_err()),
                format!("mask.edge.{field}")
            );
        }
        // The ends of each range are allowed.
        let mut m = ok.clone();
        m.components[0].smooth = 0.05;
        m.components[0].contrast = 1.0;
        m.components[0].shift = -0.05;
        m.edge = Some(MaskEdge {
            grow: 0.0,
            smooth: 0.05,
            contrast: 1.0,
            shift: 0.05,
            ..edge
        });
        m.validate("mask", false).unwrap();
        // A refine on the whole mask reads the luminance too.
        let mut m = ok.clone();
        m.edge = Some(MaskEdge {
            grow: 0.0,
            refine: Some(Refine::Guided(GuidedRefine {
                radius: 0.01,
                epsilon: 1e-3,
                guide: RefineGuide::Luma,
            })),
            ..edge
        });
        assert!(m.keys_pixels());
        let err = m.validate("mask", false).unwrap_err();
        assert!(
            format!("{err}").contains("edge.refine keys the pixels"),
            "{err}"
        );
        assert_eq!(field_of(err), "mask.space");
        m.space = Some(GradeSpace::LinearWorking);
        m.validate("mask", false).unwrap();
    }

    #[test]
    fn the_ramps_are_the_ones_on_the_type() {
        for (u, linear, smooth) in [
            (-0.5, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.25, 0.25, 0.15625),
            (0.5, 0.5, 0.5),
            (1.0, 1.0, 1.0),
            (3.0, 1.0, 1.0),
        ] {
            assert_eq!(Ramp::Linear.at(u), linear, "linear at {u}");
            assert_eq!(Ramp::Smoothstep.at(u), smooth, "smoothstep at {u}");
        }
    }

    #[test]
    fn a_depth_band_covers_its_edges_exactly_and_ramps_outside_them() {
        let (lo, hi) = depth(DepthQuantity::Disparity, 0.75, 0.25).band();
        assert_eq!((lo, hi), (0.25, 0.75));
        let c = |v| DepthRange::coverage(lo, hi, 0.125, v);
        assert_eq!(c(0.25), 1.0);
        assert_eq!(c(0.75), 1.0);
        assert_eq!(c(0.5), 1.0);
        // Halfway across the softness is the smoothstep's middle.
        assert_eq!(c(0.1875), 0.5);
        assert_eq!(c(0.8125), 0.5);
        assert_eq!(c(0.125), 0.0);
        assert_eq!(c(0.0), 0.0);
        assert_eq!(c(0.875), 0.0);
        // No softness: a hard band, edges included.
        assert_eq!(DepthRange::coverage(lo, hi, 0.0, 0.25), 1.0);
        assert_eq!(DepthRange::coverage(lo, hi, 0.0, 0.2499), 0.0);
    }

    #[test]
    fn a_feather_radius_is_a_fraction_of_the_shorter_side() {
        let f = Feather {
            radius: 0.05,
            edge: FeatherEdge::Zero,
        };
        assert_eq!(f.pixels(800, 600), 30);
        assert_eq!(f.pixels(600, 800), 30);
        // The same mask on twice the frame feathers twice as many pixels, so
        // the picture looks the same.
        assert_eq!(f.pixels(1600, 1200), 60);
        assert_eq!(Feather::NONE.pixels(800, 600), 0);
    }
}
