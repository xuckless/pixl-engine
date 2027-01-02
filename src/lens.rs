//! Lens corrections: the client states them, the engine applies them.
//!
//! PIXL decides nothing about the lens. It does not read a lens tag, look up
//! a database, interpolate between profile entries or switch a correction on
//! because it recognised a lens. The caller sends each correction as a named
//! model with its coefficients already evaluated for this shot (focal
//! length, aperture, focus distance and crop factor are the caller's
//! arithmetic), and PIXL applies exactly that and reports what it did.
//!
//! # Where it runs
//!
//! Straight after orientation (and the enhance chain), before a region, the
//! grade and framing: optics before looks. The correction is its own
//! resample, in linear light with alpha premultiplied, and everything after
//! it sees the **lens-corrected frame**: masks, the grade's positional
//! operations, framing's straighten and crop, a region — and the normalised
//! coordinates all of them use are fractions of that frame. Straighten and
//! crop still resample after the grade; a lens correction with a straighten
//! is two resamples.
//!
//! # The geometry, exactly
//!
//! The **canvas** is the oriented frame the correction reads, `W × H`, in
//! the coordinates [`crate::framing::Framing`] uses (pixel `k`'s centre at
//! `k + ½`). Each model states its own [`LensGeometry`]: a centre `C =
//! (centre.x × W, centre.y × H)` and a unit, so a point `q` of the canvas is
//! `(u, v) = ((qx − Cx) / Rx, (qy − Cy) / Ry)` in the model's normalised
//! coordinates and `r = √(u² + v²)`.
//!
//! The corrected frame's pixel at canvas point `q` shows the picture point
//!
//! ```text
//! p_green = q + distortion.amount × (D(q) − q)
//! p_red   = p_green + lateral_ca.amount × (T_red(p_green) − p_green)
//! p_blue  = p_green + lateral_ca.amount × (T_blue(p_green) − p_green)
//! ```
//!
//! where `D` and `T` are the models below, each evaluated in its own
//! normalised coordinates and mapped back to canvas pixels. Every model maps
//! the *corrected* position to the *distorted* one — Lensfun's `r_d = f(r_u)`
//! and the DNG warp opcodes are stated that way — which is exactly the
//! inverse map a resample needs: no model is ever inverted. Each channel is
//! sampled there with `resampler` (see `crate::warp` for the kernels, the
//! per-channel alpha and the widening where the map shrinks the picture).
//!
//! Vignetting is a gain on linear light, a pure function of position: `at:
//! Source` applies it to the picture before the warp, at the source pixel's
//! own position (the falloff a lens puts on the sensor), `at: Corrected`
//! to the corrected frame after it.
//!
//! **Identity coefficients resample nothing.** A distortion and a lateral CA
//! that are both the identity (or at amount 0) do not warp; a vignetting at
//! its identity is not applied; a correction with nothing left to do leaves
//! the conversion byte for byte what it is without `lens`.

use crate::cancel::Cancel;
use crate::color::mask::{MaskBounds, Point};
use crate::error::PixlError;
use crate::framing::Outside;
use crate::limits::{Cap, Limits};
use crate::par;
use crate::request::Resampler;
use crate::warp::{self, Sample, WarpSource};

/// The corrections to apply, each independent, each `None` when not applied.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LensCorrection {
    /// The geometric distortion to correct.
    pub distortion: Option<Distortion>,
    /// The red and blue shift to correct.
    pub lateral_ca: Option<LateralCa>,
    /// The radial light falloff to correct.
    pub vignetting: Option<Vignetting>,
    /// What happens to pixels whose picture point lies outside the picture.
    /// Required exactly when `distortion` or `lateral_ca` is stated (the
    /// corrections that move pixels); refused otherwise.
    pub outside: Option<Outside>,
    /// The kernel the warp samples with — `Nearest`, `Bilinear`,
    /// `CatmullRom` or `Lanczos3`. Required exactly when `distortion` or
    /// `lateral_ca` is stated; refused otherwise.
    pub resampler: Option<Resampler>,
    /// A gain plane the host made from a flat shot, applied on linear light
    /// at the source, before the warp. See [`FlatField`].
    pub flat_field: Option<FlatField>,
}

/// Flat-field correction: a gain plane the caller made (from a flat shot, or
/// a camera's own gain grid), applied to the picture as the sensor recorded
/// it. The engine measures nothing.
///
/// With `p` the plane's sample at a source pixel (`code / max_code ×
/// full_scale`, the plane resampled to the canvas with `resampler` and its
/// codes held to `0..=max`), `g = 1 + amount × (p − 1)` and
///
/// ```text
/// Divide     v' = v / g     the plane is the falloff (a flat shot, its brightest point 1)
/// Multiply   v' = v × g     the plane is the gain to apply
/// ```
///
/// on linear light, before the warp, each source pixel at its own position
/// — and before a source-side vignetting gain. A grey plane gains every
/// channel alike; an RGB plane gains each channel in the planes `planes`
/// names (the source's own linear primaries, or a RAW's camera planes), so
/// it needs a source whose primaries are known. A `g` at or below 0 anywhere is refused.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FlatField {
    /// An 8- or 16-bit PNG, TIFF or JPEG XL, grey or RGB, at the canvas's
    /// aspect (the oriented frame, before the lens correction).
    pub plane: crate::color::mask::RasterRef,
    /// How the plane reaches the canvas's size. `Resampler::Ai` is refused.
    pub resampler: Resampler,
    /// Whether the plane is divided out or multiplied in.
    pub apply: VignettingApply,
    /// What the plane's largest code stands for, `(0, 64]`: 1 for a falloff,
    /// a gain grid's largest gain for `Multiply`.
    pub full_scale: f32,
    /// `0.0..=2.0`; 1 is the plane as stated.
    pub amount: f32,
    /// Whose channels an RGB plane gains; see [`ChannelPlanes`]. A grey
    /// plane gains every channel alike, which is the same in any planes,
    /// so its pixels do not depend on it; `Camera` is still refused on a
    /// source with no camera planes.
    pub planes: ChannelPlanes,
}

/// Where a model is centred and what its `r = 1` is. Both are the caller's
/// statement: the sources normalise differently, and PIXL does not know
/// which one a set of coefficients came from.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LensGeometry {
    /// The optical centre, as fractions of the canvas (`0..=1` each; the
    /// canvas centre is `(0.5, 0.5)`, stated like any other point).
    pub centre: Point,
    /// The length that stands for `r = 1`.
    pub unit: RadiusUnit,
}

/// The length `r = 1` stands for. Every unit is a fraction of the canvas, so
/// the same correction means the same thing on a preview and on the export.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum RadiusUnit {
    /// Half the canvas's shorter side.
    HalfShorterSide,
    /// Half the canvas's diagonal.
    HalfDiagonal,
    /// The distance from the centre to the canvas corner farthest from it
    /// (the DNG opcodes' normalisation).
    FarthestCorner,
    /// A length per axis, each a fraction of the canvas's longer side — an
    /// Adobe camera model's focal lengths, `FocalLengthX`/`FocalLengthY`
    /// (which LCPs state in units of the longer side). `u = (qx − Cx) / (x ×
    /// longer side)` and likewise `v` with `y`.
    Focal {
        /// Horizontal focal length as a fraction of the canvas's longer side.
        x: f32,
        /// Vertical focal length as a fraction of the canvas's longer side.
        y: f32,
    },
}

/// Geometric distortion: a model, where it sits, and how much of it to
/// correct.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Distortion {
    /// The polynomial or projection that maps corrected to distorted.
    pub model: DistortionModel,
    /// The centre and radius unit the model's coefficients are stated in.
    pub geometry: LensGeometry,
    /// `0.0..=2.0`, the displacement scaled: 1 is the model as stated, 0 no
    /// correction (Lightroom's distortion slider, 0–200).
    pub amount: f32,
    /// `0.1..=10.0`, the corrected frame's magnification about the model's
    /// centre `C`: the frame pixel at `q` is corrected as if it were at `q' =
    /// C + (q − C) / scale`. 1 keeps the picture's scale at the centre;
    /// below 1 shows more of the field (a defished fisheye's periphery, a
    /// strong barrel's corners) and leaves the frame's corners with no
    /// picture behind them for `outside` to deal with; above 1 shows less.
    /// It applies whatever `amount` is, so at amount 0 it is a zoom alone.
    pub scale: f32,
}

/// Distortion models. Each maps a corrected position to the distorted one
/// the picture holds, in the model's normalised coordinates.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DistortionModel {
    /// Lensfun `poly3`: `r_d = r (1 − k1 + k1 r²)`. Identity at `k1 = 0`.
    Poly3 {
        /// The `k1` coefficient of the formula above, dimensionless.
        k1: f32,
    },
    /// Lensfun `poly5`: `r_d = r (1 + k1 r² + k2 r⁴)`. Identity at 0, 0.
    Poly5 {
        /// The `k1` coefficient of the formula above, dimensionless.
        k1: f32,
        /// The `k2` coefficient of the formula above, dimensionless.
        k2: f32,
    },
    /// Lensfun `ptlens`: `r_d = r (a r³ + b r² + c r + 1 − a − b − c)`.
    /// Identity at 0, 0, 0.
    PtLens {
        /// The `a` coefficient of the formula above, dimensionless.
        a: f32,
        /// The `b` coefficient of the formula above, dimensionless.
        b: f32,
        /// The `c` coefficient of the formula above, dimensionless.
        c: f32,
    },
    /// DNG `WarpRectilinear` (one plane for all channels), radial and
    /// tangential — see [`WarpRectilinear`].
    Rectilinear(WarpRectilinear),
    /// DNG `WarpRectilinear` with a plane per channel: each channel's own
    /// warp, absolute (not relative to green), which states lateral CA along
    /// with the distortion — `lateral_ca` must then be `None`. Refused on a
    /// single-channel image. The planes are a developed RAW's camera planes
    /// (DNG's: the opcode acts on the camera's colour planes), and the
    /// source's own linear primaries for any other picture.
    RectilinearPlanes {
        /// The red channel's own warp.
        red: WarpRectilinear,
        /// The green channel's own warp.
        green: WarpRectilinear,
        /// The blue channel's own warp.
        blue: WarpRectilinear,
    },
    /// A fisheye, made rectilinear — see [`Fisheye`].
    Fisheye(Fisheye),
    /// DNG `WarpFisheye` (one plane for all channels): a fisheye made
    /// rectilinear by the opcode's own polynomial in the angle — see
    /// [`WarpFisheye`].
    WarpFisheye(WarpFisheye),
    /// DNG `WarpFisheye` with a plane per channel: each channel's own
    /// warp, absolute (not relative to green), as `RectilinearPlanes` — so
    /// `lateral_ca` must then be `None`. Refused on a single-channel image.
    /// Placed in the planes `RectilinearPlanes` is.
    WarpFisheyePlanes {
        /// The red channel's own warp.
        red: WarpFisheye,
        /// The green channel's own warp.
        green: WarpFisheye,
        /// The blue channel's own warp.
        blue: WarpFisheye,
    },
}

/// A fisheye lens: the picture was made by the projection `g`, and the
/// corrected frame is rectilinear. With `r` a corrected point's normalised
/// radius (the geometry's unit) and `f = focal`:
///
/// ```text
/// θ   = atan(r / f)            the ray's angle from the axis
/// r_f = f g(θ)                 where the ideal fisheye put it
/// r_d = r_f s(r_f)             where this lens put it: `polynomial`, or s = 1
/// ```
///
/// `θ` stays below 90°, so a rectilinear frame never asks for a ray the
/// fisheye could not have taken; a projection that folds before it (Thoby
/// with `k2 θ` past 90°) is refused by the fold check, as any model is.
/// Near the centre every projection is `r_d ≈ r` (Thoby: `k1 k2 r`), so
/// `scale` below 1 is what brings the periphery into the frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Fisheye {
    /// The projection the lens was made with.
    pub projection: FisheyeProjection,
    /// `f`, in the geometry's unit, `> 0`: with `RadiusUnit::Focal` it is 1;
    /// with Lensfun's normalisation, Lensfun's own normalised focal length.
    pub focal: f32,
    /// The lens's departure from its ideal projection, as Lensfun states it
    /// on the fisheye radius. `None` is the ideal projection.
    pub polynomial: Option<FisheyePolynomial>,
}

/// The projection `g(θ)` a fisheye was made with.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FisheyeProjection {
    /// `θ`.
    Equidistant,
    /// `2 sin(θ/2)`.
    Equisolid,
    /// `sin θ`.
    Orthographic,
    /// `2 tan(θ/2)`.
    Stereographic,
    /// Thoby's `k1 sin(k2 θ)` (Lensfun's `fisheye_thoby`: 1.47, 0.713).
    Thoby {
        /// The scale on the sine, dimensionless.
        k1: f32,
        /// The scale on the angle `θ`, dimensionless.
        k2: f32,
    },
}

/// Lensfun's radial polynomials, on a fisheye's own radius.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FisheyePolynomial {
    /// `r_d = r (1 − k1 + k1 r²)`.
    Poly3 {
        /// The `k1` coefficient of the formula above, dimensionless.
        k1: f32,
    },
    /// `r_d = r (1 + k1 r² + k2 r⁴)`.
    Poly5 {
        /// The `k1` coefficient of the formula above, dimensionless.
        k1: f32,
        /// The `k2` coefficient of the formula above, dimensionless.
        k2: f32,
    },
    /// `r_d = r (a r³ + b r² + c r + 1 − a − b − c)`.
    PtLens {
        /// The `a` coefficient of the formula above, dimensionless.
        a: f32,
        /// The `b` coefficient of the formula above, dimensionless.
        b: f32,
        /// The `c` coefficient of the formula above, dimensionless.
        c: f32,
    },
}

/// DNG 1.7 `WarpRectilinear`, one plane: with `r² = u² + v²`,
///
/// ```text
/// f  = k0 + k1 r² + k2 r⁴ + k3 r⁶
/// u' = f u + p1 (2 u v) + p2 (r² + 2 u²)
/// v' = f v + p2 (2 u v) + p1 (r² + 2 v²)
/// ```
///
/// Identity at `k0 = 1` and every other coefficient 0 (`p1` is the
/// opcode's `kt0`, `p2` its `kt1`). The DNG opcode states its centre in the
/// image area it was written for and normalises by the distance to its
/// farthest pixel; `crate::dng_lens_correction` carries both into the
/// developed, oriented frame (the centre moved, `p1`/`p2` turned with it,
/// `RadiusUnit::Focal` at that distance).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WarpRectilinear {
    /// Radial scale at the centre; 1 in the identity.
    pub k0: f32,
    /// The `r²` radial coefficient.
    pub k1: f32,
    /// The `r⁴` radial coefficient.
    pub k2: f32,
    /// The `r⁶` radial coefficient.
    pub k3: f32,
    /// First tangential coefficient (the opcode's `kt0`).
    pub p1: f32,
    /// Second tangential coefficient (the opcode's `kt1`).
    pub p2: f32,
}

/// DNG 1.7 `WarpFisheye`, one plane: the opcode's own model of a fisheye
/// made rectilinear. With `r` a corrected point's normalised radius,
///
/// ```text
/// θ   = atan(r)
/// r_d = kr0 θ + kr1 θ³ + kr2 θ⁵ + kr3 θ⁷
/// ```
///
/// and the point moved along its radius to `r_d`. The angle is `atan(r)`
/// itself, so `r = 1` is a ray 45° off the axis: the DNG's normalisation
/// (the distance to the farthest pixel) is the rectilinear frame's focal
/// length. Near the centre `r_d ≈ kr0 r`. No coefficients are the identity
/// (`kr0 = 1` alone is an ideal equidistant fisheye); the warp folds over
/// where `r_d` stops increasing, which the plan refuses, as the spec's
/// "`w(r)` must be increasing" asks.
///
/// With `kr3 = 0` it is [`Fisheye`]'s `Equidistant` at `focal = kr0`,
/// `Poly5 { k1: kr1 / kr0³, k2: kr2 / kr0⁵ }` and `Distortion::scale =
/// 1 / kr0`; the θ⁷ term has no counterpart there. The opcode states its
/// centre in the image area it was written for; `crate::dng_lens_correction`
/// carries it into the developed frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WarpFisheye {
    /// The coefficient of `θ`.
    pub kr0: f32,
    /// The coefficient of `θ³`.
    pub kr1: f32,
    /// The coefficient of `θ⁵`.
    pub kr2: f32,
    /// The coefficient of `θ⁷`.
    pub kr3: f32,
}

impl WarpRectilinear {
    /// The warp that moves nothing.
    pub const IDENTITY: WarpRectilinear = WarpRectilinear {
        k0: 1.0,
        k1: 0.0,
        k2: 0.0,
        k3: 0.0,
        p1: 0.0,
        p2: 0.0,
    };
}

/// Lateral (transverse) chromatic aberration: red and blue read from where
/// green reads, moved by a model — `T(p_green)` in the geometry's normalised
/// coordinates. Refused on a single-channel image, which has nothing to
/// align.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LateralCa {
    /// How red and blue sit relative to green.
    pub model: LateralCaModel,
    /// The centre and radius unit the model's coefficients are stated in.
    pub geometry: LensGeometry,
    /// `0.0..=2.0`, the shift scaled; 1 is the model as stated.
    pub amount: f32,
    /// Whose red and blue are moved; see [`ChannelPlanes`].
    pub planes: ChannelPlanes,
}

/// Whose red, green and blue a per-channel correction works on: lateral
/// CA's channels placed apart, an RGB flat-field's gain per channel. The
/// caller's statement, because the same coefficients move different light
/// in each, and PIXL does not know which a set was made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ChannelPlanes {
    /// The frame's own linear primaries: a decoded file's (an sRGB JPEG's
    /// red, not the working space's), a developed RAW's rendered ones
    /// (Develop's sRGB, Scene's working primaries). What
    /// `suggest_lateral_ca` measures in under `Frame`: on six camera RAWs
    /// (Pass 61) that fit, applied here, left less CA than the camera-plane
    /// fit applied in the camera's planes, measured either way.
    Frame,
    /// A developed RAW's camera planes: its white-balanced sensor channels,
    /// which the develop's camera → frame matrix (`Meta::camera_planes`)
    /// takes to the frame — where Lensfun's TCA is calibrated, on raw
    /// colour. Refused by `….planes` on a source with none: any picture
    /// that is not a RAW developed by `Develop` or `Scene`, an embedded
    /// preview, a monochrome sensor.
    Camera,
}

/// How red and blue are placed relative to green.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum LateralCaModel {
    /// A radial scale per channel, `(u, v) → k (u, v)` — the manual CA
    /// slider, Lensfun's `linear` TCA. Identity at 1, 1.
    Scale {
        /// Red's radius over green's; 1 is no shift.
        red: f32,
        /// Blue's radius over green's; 1 is no shift.
        blue: f32,
    },
    /// Lensfun's `poly3` TCA per channel: `r' = r (v + c r + b r²)`.
    /// Identity at `v = 1`, `c = b = 0`.
    Poly3 {
        /// Red's coefficients.
        red: TcaPoly3,
        /// Blue's coefficients.
        blue: TcaPoly3,
    },
    /// A [`WarpRectilinear`] per channel, applied to green's position.
    Rectilinear {
        /// The red channel's own warp.
        red: WarpRectilinear,
        /// The blue channel's own warp.
        blue: WarpRectilinear,
    },
}

/// One channel's Lensfun `poly3` TCA coefficients.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TcaPoly3 {
    /// The constant term of the radius ratio; 1 in the identity.
    pub v: f32,
    /// The linear term, on `r`.
    pub c: f32,
    /// The quadratic term, on `r²`.
    pub b: f32,
}

/// Radial light falloff, corrected by a gain on linear light: an even
/// polynomial `g(r) = 1 + k[0] r² + k[1] r⁴ + … ` (one to five
/// coefficients), scaled by `amount` as `g_a = 1 + amount (g − 1)`, and
/// applied as `apply` names — the sources disagree on the direction.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Vignetting {
    /// `k[i]` multiplies `r^(2i + 2)`: 1–5 coefficients.
    pub k: Vec<f32>,
    /// Whether the polynomial is divided out or multiplied in.
    pub apply: VignettingApply,
    /// Whether the gain is evaluated before or after the warp.
    pub at: VignettingAt,
    /// The centre and radius unit `r` is measured in.
    pub geometry: LensGeometry,
    /// `0.0..=2.0`; 1 is the model as stated.
    pub amount: f32,
}

/// Which way the polynomial goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum VignettingApply {
    /// The polynomial describes the falloff; the correction divides by it
    /// (Lensfun's `pa` model, an Adobe LCP's vignette model).
    Divide,
    /// The polynomial is the gain to apply (DNG `FixVignetteRadial`).
    Multiply,
}

/// Where in the pipeline the gain is evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum VignettingAt {
    /// On the picture as it came off the sensor, before the warp: each
    /// source pixel at its own position.
    Source,
    /// On the corrected frame, after the warp (a DNG `FixVignetteRadial`
    /// listed after its `WarpRectilinear`).
    Corrected,
}

/// What the lens correction did, planned for the whole canvas — a region
/// render reports the frame it is a part of.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LensReport {
    /// The oriented frame the correction read.
    pub canvas_width: u32,
    /// The height of the oriented frame the correction read, in pixels.
    pub canvas_height: u32,
    /// The corrected frame, in canvas pixels: the whole canvas, or the
    /// rectangle `Outside::Crop` kept. What `frame_width`/`frame_height`
    /// and every normalised coordinate after the lens refer to.
    pub frame: MaskBounds,
    /// What the request said to do with outside pixels.
    pub outside: Option<Outside>,
    /// Pixels of the frame whose picture point lies outside the picture (0
    /// under `Crop` and `Refuse`; made transparent under `Transparent`).
    pub outside_pixels: u64,
    /// The largest distance, in canvas pixels, between a frame pixel and the
    /// point it shows, per colour channel; empty when nothing was warped.
    pub max_displacement_px: Vec<f32>,
    /// The smallest and largest gain the vignetting correction applied over
    /// the frame (after `apply`), when there is one.
    pub gain_min: Option<f32>,
    /// The largest vignetting gain applied over the frame, as a linear factor.
    pub gain_max: Option<f32>,
    /// The largest local minification of the warp, which widens its kernel
    /// (1 where the picture is only moved or enlarged).
    pub max_minification: f32,
    /// One line per correction, with the numbers it used.
    pub lines: Vec<String>,
}

// ── Validation ────────────────────────────────────────────────────────────────

fn finite(field: impl std::fmt::Display, v: f32) -> Result<(), PixlError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(PixlError::invalid(
            &field.to_string(),
            format!("must be finite, got {v}"),
        ))
    }
}

fn amount(field: &str, v: f32) -> Result<(), PixlError> {
    if v.is_finite() && (0.0..=2.0).contains(&v) {
        Ok(())
    } else {
        Err(PixlError::invalid(field, format!("must be 0–2, got {v}")))
    }
}

impl LensGeometry {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        for (name, v) in [("x", self.centre.x), ("y", self.centre.y)] {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PixlError::invalid(
                    &format!("{field}.centre.{name}"),
                    format!("must be 0–1 (a fraction of the frame), got {v}"),
                ));
            }
        }
        if let RadiusUnit::Focal { x, y } = self.unit {
            for (name, v) in [("x", x), ("y", y)] {
                if !(v.is_finite() && v > 0.0) {
                    return Err(PixlError::invalid(
                        &format!("{field}.unit.{name}"),
                        format!("must be a positive fraction of the longer side, got {v}"),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl WarpRectilinear {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        for (name, v) in [
            ("k0", self.k0),
            ("k1", self.k1),
            ("k2", self.k2),
            ("k3", self.k3),
            ("p1", self.p1),
            ("p2", self.p2),
        ] {
            finite(format_args!("{field}.{name}"), v)?;
        }
        Ok(())
    }
}

impl WarpFisheye {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        for (name, v) in [
            ("kr0", self.kr0),
            ("kr1", self.kr1),
            ("kr2", self.kr2),
            ("kr3", self.kr3),
        ] {
            finite(format_args!("{field}.{name}"), v)?;
        }
        Ok(())
    }
}

impl LensCorrection {
    /// Everything that can be checked without the frame. `grey` is `Some`
    /// when the colour channel count is already known to be one.
    pub(crate) fn validate(&self, field: &str, grey: bool) -> Result<(), PixlError> {
        if self.distortion.is_none()
            && self.lateral_ca.is_none()
            && self.vignetting.is_none()
            && self.flat_field.is_none()
        {
            return Err(PixlError::invalid(
                field,
                "states no correction — set it to None",
            ));
        }
        let moves = self.distortion.is_some() || self.lateral_ca.is_some();
        match (moves, self.outside, self.resampler) {
            (true, None, _) => {
                return Err(PixlError::invalid(
                    &format!("{field}.outside"),
                    "a distortion or lateral CA correction moves pixels, and some may be left with no picture behind them — name Outside::Crop, Transparent or Refuse",
                ));
            }
            (true, _, None) => {
                return Err(PixlError::invalid(
                    &format!("{field}.resampler"),
                    "a distortion or lateral CA correction resamples — name Nearest, Bilinear, CatmullRom or Lanczos3",
                ));
            }
            (false, Some(_), _) => {
                return Err(PixlError::invalid(
                    &format!("{field}.outside"),
                    "only a distortion or lateral CA correction moves pixels, and neither is stated — set it to None",
                ));
            }
            (false, _, Some(_)) => {
                return Err(PixlError::invalid(
                    &format!("{field}.resampler"),
                    "only a distortion or lateral CA correction resamples, and neither is stated — set it to None",
                ));
            }
            _ => {}
        }
        if self.resampler == Some(Resampler::Ai) {
            return Err(PixlError::invalid(
                &format!("{field}.resampler"),
                "a lens correction resamples with a kernel — name Nearest, Bilinear, CatmullRom or Lanczos3",
            ));
        }
        if let Some(d) = &self.distortion {
            let f = format!("{field}.distortion");
            d.geometry.validate(&format!("{f}.geometry"))?;
            amount(&format!("{f}.amount"), d.amount)?;
            if !(d.scale.is_finite() && (0.1..=10.0).contains(&d.scale)) {
                return Err(PixlError::invalid(
                    &format!("{f}.scale"),
                    format!(
                        "must be 0.1–10 (1 keeps the centre's scale), got {}",
                        d.scale
                    ),
                ));
            }
            let m = format!("{f}.model");
            match &d.model {
                DistortionModel::Poly3 { k1 } => finite(format_args!("{m}.k1"), *k1)?,
                DistortionModel::Poly5 { k1, k2 } => {
                    finite(format_args!("{m}.k1"), *k1)?;
                    finite(format_args!("{m}.k2"), *k2)?;
                }
                DistortionModel::PtLens { a, b, c } => {
                    finite(format_args!("{m}.a"), *a)?;
                    finite(format_args!("{m}.b"), *b)?;
                    finite(format_args!("{m}.c"), *c)?;
                }
                DistortionModel::Rectilinear(w) => w.validate(&m)?,
                DistortionModel::RectilinearPlanes { red, green, blue } => {
                    red.validate(&format!("{m}.red"))?;
                    green.validate(&format!("{m}.green"))?;
                    blue.validate(&format!("{m}.blue"))?;
                    if self.lateral_ca.is_some() {
                        return Err(PixlError::invalid(
                            &format!("{field}.lateral_ca"),
                            "a warp with a plane per channel already places red and blue — set lateral_ca to None",
                        ));
                    }
                    if grey {
                        return Err(PixlError::invalid(
                            &m,
                            "a warp with a plane per channel needs red, green and blue, and the image has one channel — state one plane as Rectilinear",
                        ));
                    }
                }
                DistortionModel::WarpFisheye(w) => w.validate(&format!("{m}.WarpFisheye"))?,
                DistortionModel::WarpFisheyePlanes { red, green, blue } => {
                    let m = format!("{m}.WarpFisheyePlanes");
                    red.validate(&format!("{m}.red"))?;
                    green.validate(&format!("{m}.green"))?;
                    blue.validate(&format!("{m}.blue"))?;
                    if self.lateral_ca.is_some() {
                        return Err(PixlError::invalid(
                            &format!("{field}.lateral_ca"),
                            "a warp with a plane per channel already places red and blue — set lateral_ca to None",
                        ));
                    }
                    if grey {
                        return Err(PixlError::invalid(
                            &m,
                            "a warp with a plane per channel needs red, green and blue, and the image has one channel — state one plane as WarpFisheye",
                        ));
                    }
                }
                DistortionModel::Fisheye(fe) => {
                    let m = format!("{m}.Fisheye");
                    if !(fe.focal.is_finite() && fe.focal > 0.0) {
                        return Err(PixlError::invalid(
                            &format!("{m}.focal"),
                            format!(
                                "must be a positive length in the geometry's unit, got {}",
                                fe.focal
                            ),
                        ));
                    }
                    if let FisheyeProjection::Thoby { k1, k2 } = fe.projection {
                        for (name, v) in [("k1", k1), ("k2", k2)] {
                            if !(v.is_finite() && v > 0.0) {
                                return Err(PixlError::invalid(
                                    &format!("{m}.projection.Thoby.{name}"),
                                    format!("must be positive, got {v}"),
                                ));
                            }
                        }
                    }
                    let pm = format!("{m}.polynomial");
                    match fe.polynomial {
                        None => {}
                        Some(FisheyePolynomial::Poly3 { k1 }) => {
                            finite(format_args!("{pm}.k1"), k1)?
                        }
                        Some(FisheyePolynomial::Poly5 { k1, k2 }) => {
                            finite(format_args!("{pm}.k1"), k1)?;
                            finite(format_args!("{pm}.k2"), k2)?;
                        }
                        Some(FisheyePolynomial::PtLens { a, b, c }) => {
                            finite(format_args!("{pm}.a"), a)?;
                            finite(format_args!("{pm}.b"), b)?;
                            finite(format_args!("{pm}.c"), c)?;
                        }
                    }
                }
            }
        }
        if let Some(ca) = &self.lateral_ca {
            let f = format!("{field}.lateral_ca");
            if grey {
                return Err(PixlError::invalid(
                    &f,
                    "a single-channel image has no red and blue to align — set lateral_ca to None",
                ));
            }
            ca.geometry.validate(&format!("{f}.geometry"))?;
            amount(&format!("{f}.amount"), ca.amount)?;
            let m = format!("{f}.model");
            match &ca.model {
                LateralCaModel::Scale { red, blue } => {
                    for (name, v) in [("red", *red), ("blue", *blue)] {
                        if !(v.is_finite() && v > 0.0) {
                            return Err(PixlError::invalid(
                                &format!("{m}.{name}"),
                                format!("must be a positive scale, got {v}"),
                            ));
                        }
                    }
                }
                LateralCaModel::Poly3 { red, blue } => {
                    for (name, p) in [("red", red), ("blue", blue)] {
                        finite(format_args!("{m}.{name}.v"), p.v)?;
                        finite(format_args!("{m}.{name}.c"), p.c)?;
                        finite(format_args!("{m}.{name}.b"), p.b)?;
                    }
                }
                LateralCaModel::Rectilinear { red, blue } => {
                    red.validate(&format!("{m}.red"))?;
                    blue.validate(&format!("{m}.blue"))?;
                }
            }
        }
        if let Some(v) = &self.vignetting {
            let f = format!("{field}.vignetting");
            v.geometry.validate(&format!("{f}.geometry"))?;
            amount(&format!("{f}.amount"), v.amount)?;
            if v.k.is_empty() || v.k.len() > 5 {
                return Err(PixlError::invalid(
                    &format!("{f}.k"),
                    format!("takes 1–5 coefficients (r² up to r¹⁰), got {}", v.k.len()),
                ));
            }
            for (i, &k) in v.k.iter().enumerate() {
                finite(format_args!("{f}.k[{i}]"), k)?;
            }
        }
        if let Some(ff) = &self.flat_field {
            let f = format!("{field}.flat_field");
            amount(&format!("{f}.amount"), ff.amount)?;
            if !(ff.full_scale.is_finite() && ff.full_scale > 0.0 && ff.full_scale <= 64.0) {
                return Err(PixlError::invalid(
                    &format!("{f}.full_scale"),
                    format!(
                        "must be above 0 and at most 64 (what the PNG's largest code stands for), got {}",
                        ff.full_scale
                    ),
                ));
            }
            if ff.resampler == Resampler::Ai {
                return Err(PixlError::invalid(
                    &format!("{f}.resampler"),
                    "an upscaling model resamples pictures, not gain planes — name a kernel",
                ));
            }
        }
        Ok(())
    }
}

// ── The maths ────────────────────────────────────────────────────────────────

/// A model's normalisation on a canvas, in canvas pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Norm {
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
}

impl Norm {
    fn of(g: &LensGeometry, (w, h): (u32, u32)) -> Norm {
        let (w, h) = (w as f64, h as f64);
        let (cx, cy) = (g.centre.x as f64 * w, g.centre.y as f64 * h);
        let (rx, ry) = match g.unit {
            RadiusUnit::HalfShorterSide => (w.min(h) / 2.0, w.min(h) / 2.0),
            RadiusUnit::HalfDiagonal => (w.hypot(h) / 2.0, w.hypot(h) / 2.0),
            RadiusUnit::FarthestCorner => {
                let r = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
                    .iter()
                    .map(|(x, y)| (x - cx).hypot(y - cy))
                    .fold(0f64, f64::max);
                (r, r)
            }
            RadiusUnit::Focal { x, y } => (x as f64 * w.max(h), y as f64 * w.max(h)),
        };
        Norm { cx, cy, rx, ry }
    }

    #[inline]
    fn unit_of(&self, (x, y): (f64, f64)) -> (f64, f64) {
        ((x - self.cx) / self.rx, (y - self.cy) / self.ry)
    }

    #[inline]
    fn canvas_of(&self, (u, v): (f64, f64)) -> (f64, f64) {
        (self.cx + u * self.rx, self.cy + v * self.ry)
    }

    /// The largest normalised radius any canvas point has.
    fn max_radius(&self, (w, h): (u32, u32)) -> f64 {
        let (w, h) = (w as f64, h as f64);
        [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)]
            .iter()
            .map(|&p| {
                let (u, v) = self.unit_of(p);
                u.hypot(v)
            })
            .fold(0f64, f64::max)
    }

    fn describe(&self) -> String {
        if self.rx == self.ry {
            format!(
                "centre ({:.1}, {:.1}) px, r = 1 at {:.1} px",
                self.cx, self.cy, self.rx
            )
        } else {
            format!(
                "centre ({:.1}, {:.1}) px, r = 1 at {:.1} × {:.1} px",
                self.cx, self.cy, self.rx, self.ry
            )
        }
    }
}

/// A fisheye projection `g(θ)`, planned.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Proj {
    Equidistant,
    Equisolid,
    Orthographic,
    Stereographic,
    Thoby { k1: f64, k2: f64 },
}

impl Proj {
    /// `g(θ)` and `g'(θ)`.
    #[inline]
    fn eval(self, t: f64) -> (f64, f64) {
        match self {
            Proj::Equidistant => (t, 1.0),
            Proj::Equisolid => (2.0 * (t / 2.0).sin(), (t / 2.0).cos()),
            Proj::Orthographic => (t.sin(), t.cos()),
            Proj::Stereographic => {
                let c = (t / 2.0).cos();
                (2.0 * (t / 2.0).tan(), 1.0 / (c * c))
            }
            Proj::Thoby { k1, k2 } => (k1 * (k2 * t).sin(), k1 * k2 * (k2 * t).cos()),
        }
    }
}

/// Lensfun's polynomial on a fisheye's own radius, planned: `s(x)` and the
/// slope of `x s(x)`. `None` is the ideal projection.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Poly {
    None,
    Poly3 { k1: f64 },
    Poly5 { k1: f64, k2: f64 },
    PtLens { a: f64, b: f64, c: f64 },
}

impl Poly {
    fn of(p: Option<FisheyePolynomial>) -> Poly {
        match p {
            None => Poly::None,
            Some(FisheyePolynomial::Poly3 { k1 }) => Poly::Poly3 { k1: k1 as f64 },
            Some(FisheyePolynomial::Poly5 { k1, k2 }) => Poly::Poly5 {
                k1: k1 as f64,
                k2: k2 as f64,
            },
            Some(FisheyePolynomial::PtLens { a, b, c }) => Poly::PtLens {
                a: a as f64,
                b: b as f64,
                c: c as f64,
            },
        }
    }

    #[inline]
    fn scale(self, x: f64) -> f64 {
        match self {
            Poly::None => 1.0,
            Poly::Poly3 { k1 } => Radial::Poly3 { k1 }.scale(x),
            Poly::Poly5 { k1, k2 } => Radial::Poly5 { k1, k2 }.scale(x),
            Poly::PtLens { a, b, c } => Radial::PtLens { a, b, c }.scale(x),
        }
    }

    #[inline]
    fn slope(self, x: f64) -> f64 {
        match self {
            Poly::None => 1.0,
            Poly::Poly3 { k1 } => Radial::Poly3 { k1 }.slope(x),
            Poly::Poly5 { k1, k2 } => Radial::Poly5 { k1, k2 }.slope(x),
            Poly::PtLens { a, b, c } => Radial::PtLens { a, b, c }.slope(x),
        }
    }
}

/// A radial scale `s(r)` with `r' = r s(r)`, and its derivative of `r s(r)`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Radial {
    Poly3 {
        k1: f64,
    },
    Poly5 {
        k1: f64,
        k2: f64,
    },
    PtLens {
        a: f64,
        b: f64,
        c: f64,
    },
    Tca {
        v: f64,
        c: f64,
        b: f64,
    },
    Scale {
        k: f64,
    },
    /// `r_d = P(f g(atan(r / f)))`, `P(x) = x s(x)` (see [`Fisheye`]).
    Fisheye {
        proj: Proj,
        f: f64,
        poly: Poly,
    },
    /// `r_d = W(atan r)`, `W(θ) = kr0 θ + kr1 θ³ + kr2 θ⁵ + kr3 θ⁷` (see
    /// [`WarpFisheye`]).
    DngFisheye {
        k: [f64; 4],
    },
}

impl Radial {
    #[inline]
    fn scale(&self, r: f64) -> f64 {
        match *self {
            Radial::Poly3 { k1 } => 1.0 - k1 + k1 * r * r,
            Radial::Poly5 { k1, k2 } => {
                let r2 = r * r;
                1.0 + k1 * r2 + k2 * r2 * r2
            }
            Radial::PtLens { a, b, c } => a * r * r * r + b * r * r + c * r + 1.0 - a - b - c,
            Radial::Tca { v, c, b } => v + c * r + b * r * r,
            Radial::Scale { k } => k,
            Radial::Fisheye { proj, f, poly } => {
                if r == 0.0 {
                    // The limit: every projection is g'(0) θ near the axis.
                    return proj.eval(0.0).1 * poly.scale(0.0);
                }
                let rf = f * proj.eval((r / f).atan()).0;
                rf * poly.scale(rf) / r
            }
            Radial::DngFisheye { k } => {
                if r == 0.0 {
                    // The limit: W(θ) ≈ kr0 θ ≈ kr0 r near the axis.
                    return k[0];
                }
                let t = r.atan();
                let t2 = t * t;
                t * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))) / r
            }
        }
    }

    /// `d(r s(r)) / dr`.
    fn slope(&self, r: f64) -> f64 {
        match *self {
            Radial::Poly3 { k1 } => 1.0 - k1 + 3.0 * k1 * r * r,
            Radial::Poly5 { k1, k2 } => {
                let r2 = r * r;
                1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2 * r2
            }
            Radial::PtLens { a, b, c } => {
                4.0 * a * r * r * r + 3.0 * b * r * r + 2.0 * c * r + 1.0 - a - b - c
            }
            Radial::Tca { v, c, b } => v + 2.0 * c * r + 3.0 * b * r * r,
            Radial::Scale { k } => k,
            Radial::Fisheye { proj, f, poly } => {
                // P'(r_f) × f g'(θ) × dθ/dr, dθ/dr = f / (f² + r²).
                let (g, dg) = proj.eval((r / f).atan());
                poly.slope(f * g) * dg * f * f / (f * f + r * r)
            }
            Radial::DngFisheye { k } => {
                // W'(θ) × dθ/dr, dθ/dr = 1 / (1 + r²).
                let t2 = r.atan().powi(2);
                (k[0] + t2 * (3.0 * k[1] + t2 * (5.0 * k[2] + t2 * 7.0 * k[3]))) / (1.0 + r * r)
            }
        }
    }

    fn is_identity(&self) -> bool {
        match *self {
            Radial::Poly3 { k1 } => k1 == 0.0,
            Radial::Poly5 { k1, k2 } => k1 == 0.0 && k2 == 0.0,
            Radial::PtLens { a, b, c } => a == 0.0 && b == 0.0 && c == 0.0,
            Radial::Tca { v, c, b } => v == 1.0 && c == 0.0 && b == 0.0,
            Radial::Scale { k } => k == 1.0,
            // A change of projection always moves something.
            Radial::Fisheye { .. } | Radial::DngFisheye { .. } => false,
        }
    }
}

/// One plane's map in normalised coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
enum UnitMap {
    Radial(Radial),
    Rectilinear([f64; 6]),
}

impl UnitMap {
    fn rectilinear(w: &WarpRectilinear) -> UnitMap {
        UnitMap::Rectilinear([
            w.k0 as f64,
            w.k1 as f64,
            w.k2 as f64,
            w.k3 as f64,
            w.p1 as f64,
            w.p2 as f64,
        ])
    }

    fn dng_fisheye(w: &WarpFisheye) -> UnitMap {
        UnitMap::Radial(Radial::DngFisheye {
            k: [w.kr0, w.kr1, w.kr2, w.kr3].map(f64::from),
        })
    }

    #[inline]
    fn apply(&self, (u, v): (f64, f64)) -> (f64, f64) {
        match *self {
            UnitMap::Radial(m) => {
                let s = m.scale(u.hypot(v));
                (u * s, v * s)
            }
            UnitMap::Rectilinear([k0, k1, k2, k3, p1, p2]) => {
                let r2 = u * u + v * v;
                let f = k0 + r2 * (k1 + r2 * (k2 + r2 * k3));
                (
                    f * u + p1 * (2.0 * u * v) + p2 * (r2 + 2.0 * u * u),
                    f * v + p2 * (2.0 * u * v) + p1 * (r2 + 2.0 * v * v),
                )
            }
        }
    }

    fn is_identity(&self) -> bool {
        match self {
            UnitMap::Radial(m) => m.is_identity(),
            UnitMap::Rectilinear(k) => *k == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    }
}

/// A plane's map on the canvas, zoomed about the model's centre and scaled
/// by its amount: `q' = C + (q − C) / zoom`, then `q' + amount × (map(q') −
/// q')`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct PlaneMap {
    map: UnitMap,
    norm: Norm,
    amount: f64,
    /// `Distortion::scale`; 1 for lateral CA.
    zoom: f64,
}

impl PlaneMap {
    #[inline]
    fn apply(&self, q: (f64, f64)) -> (f64, f64) {
        // At 1 the point is `q` itself, not `C + (q − C)`, which can differ
        // in the last bit: an unzoomed map is what it always was.
        let q = if self.zoom == 1.0 {
            q
        } else {
            (
                self.norm.cx + (q.0 - self.norm.cx) / self.zoom,
                self.norm.cy + (q.1 - self.norm.cy) / self.zoom,
            )
        };
        let d = self.norm.canvas_of(self.map.apply(self.norm.unit_of(q)));
        (
            q.0 + self.amount * (d.0 - q.0),
            q.1 + self.amount * (d.1 - q.1),
        )
    }

    fn moves(&self) -> bool {
        self.zoom != 1.0 || (self.amount != 0.0 && !self.map.is_identity())
    }
}

/// How the warp places each channel.
#[derive(Debug, Clone, PartialEq)]
enum Geometry {
    /// A distortion for all channels (or none), then red and blue relative
    /// to green (or not).
    Relative {
        distortion: Option<PlaneMap>,
        red: Option<PlaneMap>,
        blue: Option<PlaneMap>,
    },
    /// One absolute map per channel.
    Planes([PlaneMap; 3]),
}

impl Geometry {
    /// The picture point each channel of the frame pixel at canvas point `q`
    /// shows. `ch` is 1 or 3; a grey image reads green's.
    #[inline]
    fn positions(&self, q: (f64, f64), ch: usize) -> [(f64, f64); 3] {
        match self {
            Geometry::Relative {
                distortion,
                red,
                blue,
            } => {
                let g = distortion.as_ref().map_or(q, |d| d.apply(q));
                if ch == 1 {
                    return [g; 3];
                }
                [
                    red.as_ref().map_or(g, |m| m.apply(g)),
                    g,
                    blue.as_ref().map_or(g, |m| m.apply(g)),
                ]
            }
            Geometry::Planes(p) => [p[0].apply(q), p[1].apply(q), p[2].apply(q)],
        }
    }

    /// Green's point alone: `positions(q, 3)[1]`, the same arithmetic,
    /// without red's and blue's.
    #[inline]
    fn green(&self, q: (f64, f64)) -> (f64, f64) {
        match self {
            Geometry::Relative { distortion, .. } => distortion.as_ref().map_or(q, |d| d.apply(q)),
            Geometry::Planes(p) => p[1].apply(q),
        }
    }

    /// What a run of the warp asks for its pixels: see [`Sampler`].
    fn sampler(&self, ch: usize, out: MaskBounds) -> Sampler<'_> {
        Sampler {
            geometry: self,
            ch,
            out,
            across: None,
            down: vec![(0, [(0.0, 0.0); 3]); out.width as usize],
        }
    }

    /// `[∂px/∂qx, ∂px/∂qy, ∂py/∂qx, ∂py/∂qy]` of channel `c`'s map.
    fn jacobian(&self, (x, y): (f64, f64), c: usize) -> [f64; 4] {
        const H: f64 = 0.5;
        let at = |q| self.positions(q, 3)[c];
        let (xp, xm) = (at((x + H, y)), at((x - H, y)));
        let (yp, ym) = (at((x, y + H)), at((x, y - H)));
        [
            (xp.0 - xm.0) / (2.0 * H),
            (yp.0 - ym.0) / (2.0 * H),
            (xp.1 - xm.1) / (2.0 * H),
            (yp.1 - ym.1) / (2.0 * H),
        ]
    }
}

/// One run's samples of a lens warp: each output pixel's points and its
/// per-channel minification, [`Geometry::positions`] and each channel's
/// [`Geometry::jacobian`] exactly, with the work neighbouring pixels share
/// done once.
///
/// The minification is a central difference of each channel's map half a
/// pixel either side of the pixel's centre, along each axis. The point
/// half a pixel right of pixel `i` *is* the point half a pixel left of
/// pixel `i + 1` — the same `f64` coordinates, `i + 1` exactly — and
/// likewise down a column, so the maps are evaluated there once and kept:
/// the centre and two new boundary points a pixel instead of five points
/// per channel. Where the cache has nothing for a pixel (a run's first
/// pixel, its first row) the point is evaluated as before, so every
/// answer is the one the pixel would get alone.
struct Sampler<'a> {
    geometry: &'a Geometry,
    ch: usize,
    out: MaskBounds,
    /// Every channel's point on the boundary right of the last pixel:
    /// `(row, boundary column, points)`.
    #[allow(clippy::type_complexity)]
    across: Option<(u32, u32, [(f64, f64); 3])>,
    /// Per column, every channel's point on a row boundary: `(boundary
    /// row + 1, points)`, 0 for none yet.
    down: Vec<(u32, [(f64, f64); 3])>,
}

impl Sampler<'_> {
    #[inline]
    fn sample(&mut self, i: u32, j: u32) -> Sample {
        const H: f64 = 0.5;
        let g = self.geometry;
        let (x, y) = ((self.out.x + i) as f64 + 0.5, (self.out.y + j) as f64 + 0.5);
        let at = g.positions((x, y), self.ch);
        let xm = match self.across {
            Some((row, column, p)) if row == j && column == i => p,
            _ => g.positions((x - H, y), 3),
        };
        let xp = g.positions((x + H, y), 3);
        self.across = Some((j, i + 1, xp));
        let slot = &mut self.down[i as usize];
        let ym = if slot.0 == j + 1 {
            slot.1
        } else {
            g.positions((x, y - H), 3)
        };
        let yp = g.positions((x, y + H), 3);
        *slot = (j + 2, yp);
        // Each channel's own Jacobian from the same neighbour points:
        // red and blue squeeze by their planes, not by green's. Grey
        // reads the green entry (index 1), as its map is green's.
        let scale_of = |c: usize| {
            let jac = [
                (xp[c].0 - xm[c].0) / (2.0 * H),
                (yp[c].0 - ym[c].0) / (2.0 * H),
                (xp[c].1 - xm[c].1) / (2.0 * H),
                (yp[c].1 - ym[c].1) / (2.0 * H),
            ];
            (jac[0].hypot(jac[1]), jac[2].hypot(jac[3]))
        };
        let scale = if self.ch == 1 {
            let s = scale_of(1);
            [s; 3]
        } else {
            [scale_of(0), scale_of(1), scale_of(2)]
        };
        Sample { at, scale }
    }
}

/// How far a point lies outside a `w × h` picture, in pixels (negative
/// inside).
#[inline]
fn outside_by((x, y): (f64, f64), (w, h): (u32, u32)) -> f64 {
    (-x).max(x - w as f64).max(-y).max(y - h as f64)
}

/// Vignetting, planned.
#[derive(Debug, Clone, PartialEq)]
struct VignettingPlan {
    k: Vec<f64>,
    divide: bool,
    at_source: bool,
    norm: Norm,
    amount: f64,
}

impl VignettingPlan {
    /// The factor a sample at canvas point `q` is multiplied by.
    #[inline]
    fn factor(&self, q: (f64, f64)) -> f64 {
        let (u, v) = self.norm.unit_of(q);
        self.factor_at(u * u + v * v)
    }

    #[inline]
    fn factor_at(&self, r2: f64) -> f64 {
        let mut g = 0.0;
        let mut p = r2;
        for k in &self.k {
            g += k * p;
            p *= r2;
        }
        let g = 1.0 + self.amount * g;
        if self.divide { 1.0 / g } else { g }
    }

    fn is_identity(&self) -> bool {
        self.amount == 0.0 || self.k.iter().all(|&k| k == 0.0)
    }
}

/// A lens correction planned for a canvas: what to warp and gain, the frame
/// it produces, and the report.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LensPlan {
    canvas: (u32, u32),
    /// The corrected frame, in canvas pixels.
    frame: MaskBounds,
    /// `None` when nothing moves: no warp.
    geometry: Option<Geometry>,
    vignetting: Option<VignettingPlan>,
    /// The flat-field's factor per canvas pixel (and channel), when one
    /// applies.
    flat: Option<FlatPlan>,
    outside: Option<Outside>,
    resampler: Resampler,
    /// A developed RAW's camera planes where the warp places channels apart
    /// in them (a DNG per-plane warp, or lateral CA stated in
    /// `ChannelPlanes::Camera`); `None` is the frame's own primaries.
    warp_camera: Option<crate::metadata::CameraPlanes>,
    /// The same for an RGB flat-field's gains.
    flat_camera: Option<crate::metadata::CameraPlanes>,
    report: LensReport,
}

/// A flat-field planned for the canvas: the factor each sample is
/// multiplied by (`1/g` or `g`), `ch` per pixel (1, or 3 in the source's
/// primaries).
#[derive(Debug, Clone, PartialEq)]
struct FlatPlan {
    factor: Vec<f32>,
    ch: usize,
}

/// Read the gain plane, bring it to the canvas, and turn it into factors,
/// refusing a gain at or below 0 anywhere. Returns the plan and its report
/// line.
fn plan_flat(
    ff: &FlatField,
    field: &str,
    (w, h): (u32, u32),
    grey: bool,
    cap: Cap<'_>,
) -> Result<(FlatPlan, String), PixlError> {
    let at = format!("{field}.plane");
    let (img, what) = crate::color::mask_run::read_raster_image(&ff.plane, &at, cap)?;
    let format = ff.plane.format_name();
    let ch = match img.channels {
        1 => 1usize,
        3 => 3,
        n => {
            return Err(PixlError::invalid(
                &what,
                format!("a gain plane is grey or RGB, and this {format} has {n} channels"),
            ));
        }
    };
    if ch == 3 && grey {
        return Err(PixlError::invalid(
            &what,
            "an RGB gain plane on a one-channel picture — write a grey plane",
        ));
    }
    let samples: Vec<f32> = match img.depth {
        crate::request::Depth::Eight => img.data.iter().map(|&v| v as f32 / 255.0).collect(),
        crate::request::Depth::Sixteen => {
            img.as_u16().iter().map(|&v| v as f32 / 65535.0).collect()
        }
        // Refused by `read_raster_image`; never reached.
        crate::request::Depth::F32 => {
            return Err(PixlError::invalid(
                &what,
                "a gain plane is an 8- or 16-bit image",
            ));
        }
    };
    let (rw, rh) = (img.width, img.height);
    crate::color::mask_run::check_aspect_ref(rw, rh, w, h, &at)?;
    // Plan time has no thread count; one band is the same arithmetic.
    let mut plane = crate::resize::resize_f32(samples, rw, rh, ch as u8, w, h, ff.resampler, 1)?;
    let (full, amount, divide) = (
        ff.full_scale as f64,
        ff.amount as f64,
        ff.apply == VignettingApply::Divide,
    );
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for (i, v) in plane.iter_mut().enumerate() {
        let p = v.clamp(0.0, 1.0) as f64 * full;
        let g = 1.0 + amount * (p - 1.0);
        if g.is_nan() || g <= 1e-6 {
            let px = i / ch;
            return Err(PixlError::invalid(
                &at,
                format!(
                    "the gain reaches {g:.4} at canvas pixel ({}, {}), and a gain must stay positive — a falloff of 0 cannot be divided out",
                    px % w as usize,
                    px / w as usize
                ),
            ));
        }
        let f = if divide { 1.0 / g } else { g };
        lo = lo.min(f);
        hi = hi.max(f);
        *v = f as f32;
    }
    let line = format!(
        "flat field: plane {rw}x{rh} ({}) → {w}x{h} ({:?}), {:?}, full scale {}, amount {}; factor {lo:.4}–{hi:.4}",
        if ch == 1 {
            "grey"
        } else {
            "RGB, in the source's primaries"
        },
        ff.resampler,
        ff.apply,
        ff.full_scale,
        ff.amount
    );
    Ok((FlatPlan { factor: plane, ch }, line))
}

/// Where a lens correction reads and writes in one run: the buffer it is
/// handed covers `source` of the canvas; it produces `out` of the canvas
/// (the frame, or a region's context of it).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LensStage<'a> {
    pub plan: &'a LensPlan,
    pub source: MaskBounds,
    pub out: MaskBounds,
}

/// The grid a plan checks the map's derivatives on: every 4th pixel, and
/// every pixel of the frame's edge.
const GRID: u32 = 4;

impl LensPlan {
    /// The corrected frame's size.
    pub(crate) fn frame_size(&self) -> (u32, u32) {
        (self.frame.width, self.frame.height)
    }

    /// Whether any pixel changes: a warp or a gain.
    #[cfg(test)]
    pub(crate) fn touches_pixels(&self) -> bool {
        self.geometry.is_some() || self.vignetting.is_some() || self.flat.is_some()
    }

    /// Whether the run must know the source's primaries: channels placed
    /// apart, or a flat-field gaining each channel on its own.
    pub(crate) fn needs_primaries(&self) -> bool {
        self.aligns_channels() || self.flat.as_ref().is_some_and(|f| f.ch == 3)
    }

    /// The matrix from the planes a stage works in to the working space,
    /// given the source's primaries `M` (`working = M · frame`): `M`
    /// itself, or in a developed RAW's camera planes `M · C`, `C` the
    /// develop's camera → frame matrix.
    fn planes_to_working(
        primaries: [[f32; 3]; 3],
        camera: Option<&crate::metadata::CameraPlanes>,
    ) -> [[f64; 3]; 3] {
        let m = primaries.map(|row| row.map(f64::from));
        match camera {
            None => m,
            Some(c) => c.to_working(m),
        }
    }

    /// Whether channels are placed apart (lateral CA, or a warp per plane):
    /// then the warp must know which primaries red and blue are.
    pub(crate) fn aligns_channels(&self) -> bool {
        match &self.geometry {
            Some(Geometry::Relative { red, blue, .. }) => red.is_some() || blue.is_some(),
            Some(Geometry::Planes(_)) => true,
            None => false,
        }
    }

    pub(crate) fn report(&self) -> LensReport {
        self.report.clone()
    }

    /// A rectangle of the corrected frame, in canvas pixels.
    pub(crate) fn frame_rect_on_canvas(&self, rect: MaskBounds) -> MaskBounds {
        MaskBounds {
            x: self.frame.x + rect.x,
            y: self.frame.y + rect.y,
            ..rect
        }
    }

    /// The rectangle of the canvas a warp of `out` (canvas pixels) reads:
    /// every tap of every channel of every pixel, clamped to the canvas.
    /// Without a warp, `out` itself.
    pub(crate) fn source_rect(&self, out: MaskBounds, threads: usize) -> MaskBounds {
        let Some(geometry) = &self.geometry else {
            return out;
        };
        let canvas = self.canvas;
        let kernel = self.resampler;
        let spans = par::map_ranges(out.height as usize, threads, |first, count| {
            let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
            // The warp's own samples, so the rectangle holds exactly its taps.
            let mut sampler = geometry.sampler(3, out);
            for j in first..first + count {
                for i in 0..out.width {
                    let Sample { at, scale } = sampler.sample(i, j as u32);
                    for (p, s) in at.iter().zip(scale.iter()) {
                        let (lx, hx) = warp::tap_span(p.0, kernel, s.0, canvas.0);
                        let (ly, hy) = warp::tap_span(p.1, kernel, s.1, canvas.1);
                        x0 = x0.min(lx);
                        x1 = x1.max(hx);
                        y0 = y0.min(ly);
                        y1 = y1.max(hy);
                    }
                }
            }
            (x0, y0, x1, y1)
        });
        let (x0, y0, x1, y1) = spans.into_iter().fold(
            (u32::MAX, u32::MAX, 0, 0),
            |(a, b, c, d), (x0, y0, x1, y1)| (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
        );
        if x0 > x1 || y0 > y1 {
            return out;
        }
        MaskBounds {
            x: x0,
            y: y0,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
        }
    }
}

/// A plan's warp and gains as the device runs them (`ops/lens.wgsl`,
/// `ops/lens_gain.wgsl`).
pub(crate) struct DeviceWarp {
    /// Each plane's map is its own; otherwise green's (the distortion) comes
    /// first and red's and blue's go on from it.
    pub absolute: bool,
    /// Red's, green's and blue's map, [`PlaneMap::words`] each.
    pub maps: [f32; 3 * MAP_WORDS],
    pub resampler: Resampler,
    /// `Outside::Transparent`: alpha falls to 0 past the picture's edge.
    pub transparent: bool,
    /// Into the planes the channels are placed apart in, and back.
    pub planes: Option<[[[f64; 3]; 3]; 2]>,
}

/// A vignetting's numbers: divide, amount, the centre and the radii; then
/// its coefficients.
pub(crate) struct DeviceVignetting<'a> {
    pub at_source: bool,
    pub numbers: [f32; 6],
    pub k: &'a [f64],
}

/// A flat field's factors over the canvas, `ch` a pixel, and the planes they
/// gain (into them, and back).
pub(crate) struct DeviceFlat<'a> {
    pub factor: &'a [f32],
    pub ch: usize,
    pub planes: Option<[[[f64; 3]; 3]; 2]>,
}

/// A device map's words: on, kind, centre (2), radii (2), amount, 1 / zoom,
/// then eight of its model's.
pub(crate) const MAP_WORDS: usize = 16;

impl PlaneMap {
    /// The map as the device reads it. Its model's numbers are the *excess*
    /// over the identity (`k − 1` for a scale), so a displacement is worked
    /// out by itself and never as the difference of two canvas points.
    fn words(&self) -> [f32; MAP_WORDS] {
        let radial = |m: Radial| -> (f64, [f64; 8]) {
            let of = |v: &[f64]| std::array::from_fn(|k| v.get(k).copied().unwrap_or(0.0));
            match m {
                Radial::Poly3 { k1 } => (0.0, of(&[k1])),
                Radial::Poly5 { k1, k2 } => (1.0, of(&[k1, k2])),
                Radial::PtLens { a, b, c } => (2.0, of(&[a, b, c])),
                Radial::Tca { v, c, b } => (3.0, of(&[v - 1.0, c, b])),
                Radial::Scale { k } => (3.0, of(&[k - 1.0])),
                Radial::DngFisheye { k } => (4.0, of(&[k[0], k[1], k[2], k[3], k[0] - 1.0])),
                Radial::Fisheye { proj, f, poly } => {
                    let (proj, t1, t2) = match proj {
                        Proj::Equidistant => (0.0, 0.0, 0.0),
                        Proj::Equisolid => (1.0, 0.0, 0.0),
                        Proj::Orthographic => (2.0, 0.0, 0.0),
                        Proj::Stereographic => (3.0, 0.0, 0.0),
                        Proj::Thoby { k1, k2 } => (4.0, k1, k2),
                    };
                    let (kind, a, b, c) = match poly {
                        Poly::None => (-1.0, 0.0, 0.0, 0.0),
                        Poly::Poly3 { k1 } => (0.0, k1, 0.0, 0.0),
                        Poly::Poly5 { k1, k2 } => (1.0, k1, k2, 0.0),
                        Poly::PtLens { a, b, c } => (2.0, a, b, c),
                    };
                    (5.0, [f, proj, t1, t2, kind, a, b, c])
                }
            }
        };
        let (kind, model) = match self.map {
            UnitMap::Radial(m) => radial(m),
            UnitMap::Rectilinear([k0, k1, k2, k3, p1, p2]) => {
                (6.0, [k0 - 1.0, k1, k2, k3, p1, p2, 0.0, 0.0])
            }
        };
        let n = &self.norm;
        let head = [
            1.0,
            kind,
            n.cx,
            n.cy,
            n.rx,
            n.ry,
            self.amount,
            1.0 / self.zoom,
        ];
        let mut words = [0.0; MAP_WORDS];
        for (w, v) in words.iter_mut().zip(head.into_iter().chain(model)) {
            *w = v as f32;
        }
        words
    }
}

impl LensPlan {
    /// `camera`'s planes, or the frame's own primaries: into them, and back.
    fn planes_apart(
        primaries: [[f32; 3]; 3],
        camera: Option<&crate::metadata::CameraPlanes>,
    ) -> Result<[[[f64; 3]; 3]; 2], PixlError> {
        let back = LensPlan::planes_to_working(primaries, camera);
        let into = invert(&back).ok_or_else(|| {
            PixlError::color("lens", "the source's primaries are not independent")
        })?;
        Ok([into, back])
    }

    pub(crate) fn device_warp(
        &self,
        primaries: [[f32; 3]; 3],
        ch: usize,
    ) -> Result<Option<DeviceWarp>, PixlError> {
        let Some(geometry) = &self.geometry else {
            return Ok(None);
        };
        let (absolute, maps) = match geometry {
            Geometry::Relative {
                distortion,
                red,
                blue,
            } => (
                false,
                [red, distortion, blue].map(|m| m.as_ref().map(PlaneMap::words)),
            ),
            Geometry::Planes(p) => (true, p.map(|m| Some(m.words()))),
        };
        let mut flat = [0.0; 3 * MAP_WORDS];
        for (to, map) in flat.as_chunks_mut::<MAP_WORDS>().0.iter_mut().zip(maps) {
            to.copy_from_slice(&map.unwrap_or([0.0; MAP_WORDS]));
        }
        let planes = match self.aligns_channels() && ch == 3 {
            true => Some(LensPlan::planes_apart(
                primaries,
                self.warp_camera.as_ref(),
            )?),
            false => None,
        };
        Ok(Some(DeviceWarp {
            absolute,
            maps: flat,
            resampler: self.resampler,
            transparent: self.outside == Some(Outside::Transparent),
            planes,
        }))
    }

    pub(crate) fn device_vignetting(&self) -> Option<DeviceVignetting<'_>> {
        let v = self.vignetting.as_ref()?;
        let n = &v.norm;
        let divide = if v.divide { 1.0 } else { 0.0 };
        Some(DeviceVignetting {
            at_source: v.at_source,
            numbers: [divide, v.amount, n.cx, n.cy, n.rx, n.ry].map(|v| v as f32),
            k: &v.k,
        })
    }

    pub(crate) fn device_flat(
        &self,
        primaries: [[f32; 3]; 3],
    ) -> Result<Option<DeviceFlat<'_>>, PixlError> {
        let Some(f) = &self.flat else {
            return Ok(None);
        };
        let planes = match f.ch {
            3 => Some(LensPlan::planes_apart(
                primaries,
                self.flat_camera.as_ref(),
            )?),
            _ => None,
        };
        Ok(Some(DeviceFlat {
            factor: &f.factor,
            ch: f.ch,
            planes,
        }))
    }

    /// The corrected frame's origin on the canvas.
    pub(crate) fn origin(&self) -> (u32, u32) {
        (self.frame.x, self.frame.y)
    }

    pub(crate) fn canvas(&self) -> (u32, u32) {
        self.canvas
    }
}

/// What a plan knows of the source's camera planes.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SourceCamera<'a> {
    /// The source is decoded: a developed RAW's camera planes, or none.
    Known(Option<&'a crate::metadata::CameraPlanes>),
    /// There is no source (`lens_frame`): the frame does not depend on the
    /// planes, so `ChannelPlanes::Camera` is taken at its word.
    Unread,
}

/// Plan a lens correction for a `w × h` canvas of `colour_ch` colour
/// channels: every check that needs the frame (a map that folds over, one
/// that shrinks the picture past the widening cap, a gain that is not
/// positive, `Refuse` with pixels outside, a `Crop` that keeps nothing), the
/// corrected frame, and the report. Pure; reads no pixels.
pub(crate) fn plan(
    lens: &LensCorrection,
    field: &str,
    (w, h): (u32, u32),
    colour_ch: u8,
    camera: SourceCamera<'_>,
    threads: usize,
    cap: Cap<'_>,
) -> Result<LensPlan, PixlError> {
    let grey = colour_ch == 1;
    lens.validate(field, grey)?;
    // `Camera` says the source has camera planes, which only a developed
    // RAW does: a false statement is refused, identity or not.
    let camera = match camera {
        SourceCamera::Known(c) => Some(c),
        SourceCamera::Unread => None,
    };
    if camera == Some(None) {
        let stated = [
            (lens.lateral_ca.as_ref().map(|c| c.planes), "lateral_ca"),
            (lens.flat_field.as_ref().map(|f| f.planes), "flat_field"),
        ];
        for (planes, at) in stated {
            if planes == Some(ChannelPlanes::Camera) {
                return Err(PixlError::invalid(
                    &format!("{field}.{at}.planes"),
                    "ChannelPlanes::Camera names a developed RAW's camera planes, and this source has none (only a RAW developed by RawMode::Develop or Scene from a three-colour sensor has them) — name ChannelPlanes::Frame",
                ));
            }
        }
    }
    let canvas = (w, h);
    let mut lines = Vec::new();

    // The maps, with everything that moves nothing dropped.
    let plane = |model: UnitMap, g: &LensGeometry, amount: f32, zoom: f32| PlaneMap {
        map: model,
        norm: Norm::of(g, canvas),
        amount: amount as f64,
        zoom: zoom as f64,
    };
    enum Dist {
        One(PlaneMap),
        Planes(Box<[PlaneMap; 3]>),
    }
    let distortion = lens.distortion.as_ref().map(|d| {
        let one = |m| plane(m, &d.geometry, d.amount, d.scale);
        match &d.model {
            DistortionModel::Poly3 { k1 } => {
                Dist::One(one(UnitMap::Radial(Radial::Poly3 { k1: *k1 as f64 })))
            }
            DistortionModel::Poly5 { k1, k2 } => Dist::One(one(UnitMap::Radial(Radial::Poly5 {
                k1: *k1 as f64,
                k2: *k2 as f64,
            }))),
            DistortionModel::PtLens { a, b, c } => {
                Dist::One(one(UnitMap::Radial(Radial::PtLens {
                    a: *a as f64,
                    b: *b as f64,
                    c: *c as f64,
                })))
            }
            DistortionModel::Rectilinear(r) => Dist::One(one(UnitMap::rectilinear(r))),
            DistortionModel::RectilinearPlanes { red, green, blue } => Dist::Planes(Box::new([
                one(UnitMap::rectilinear(red)),
                one(UnitMap::rectilinear(green)),
                one(UnitMap::rectilinear(blue)),
            ])),
            DistortionModel::Fisheye(fe) => Dist::One(one(UnitMap::Radial(Radial::Fisheye {
                proj: match fe.projection {
                    FisheyeProjection::Equidistant => Proj::Equidistant,
                    FisheyeProjection::Equisolid => Proj::Equisolid,
                    FisheyeProjection::Orthographic => Proj::Orthographic,
                    FisheyeProjection::Stereographic => Proj::Stereographic,
                    FisheyeProjection::Thoby { k1, k2 } => Proj::Thoby {
                        k1: k1 as f64,
                        k2: k2 as f64,
                    },
                },
                f: fe.focal as f64,
                poly: Poly::of(fe.polynomial),
            }))),
            DistortionModel::WarpFisheye(w) => Dist::One(one(UnitMap::dng_fisheye(w))),
            DistortionModel::WarpFisheyePlanes { red, green, blue } => Dist::Planes(Box::new([
                one(UnitMap::dng_fisheye(red)),
                one(UnitMap::dng_fisheye(green)),
                one(UnitMap::dng_fisheye(blue)),
            ])),
        }
    });
    let ca = lens.lateral_ca.as_ref().map(|ca| {
        let one = |m| plane(m, &ca.geometry, ca.amount, 1.0);
        match &ca.model {
            LateralCaModel::Scale { red, blue } => (
                one(UnitMap::Radial(Radial::Scale { k: *red as f64 })),
                one(UnitMap::Radial(Radial::Scale { k: *blue as f64 })),
            ),
            LateralCaModel::Poly3 { red, blue } => {
                let tca = |p: &TcaPoly3| {
                    UnitMap::Radial(Radial::Tca {
                        v: p.v as f64,
                        c: p.c as f64,
                        b: p.b as f64,
                    })
                };
                (one(tca(red)), one(tca(blue)))
            }
            LateralCaModel::Rectilinear { red, blue } => (
                one(UnitMap::rectilinear(red)),
                one(UnitMap::rectilinear(blue)),
            ),
        }
    });
    let geometry = match (distortion, ca) {
        (Some(Dist::Planes(planes)), _) => planes
            .iter()
            .any(PlaneMap::moves)
            .then_some(Geometry::Planes(*planes)),
        (d, ca) => {
            let distortion = match d {
                Some(Dist::One(m)) => Some(m).filter(PlaneMap::moves),
                _ => None,
            };
            let (red, blue) = match ca {
                Some((r, b)) => (
                    Some(r).filter(PlaneMap::moves),
                    Some(b).filter(PlaneMap::moves),
                ),
                None => (None, None),
            };
            (distortion.is_some() || red.is_some() || blue.is_some()).then_some(
                Geometry::Relative {
                    distortion,
                    red,
                    blue,
                },
            )
        }
    };
    let vignetting = lens
        .vignetting
        .as_ref()
        .map(|v| VignettingPlan {
            k: v.k.iter().map(|&k| k as f64).collect(),
            divide: v.apply == VignettingApply::Divide,
            at_source: v.at == VignettingAt::Source,
            norm: Norm::of(&v.geometry, canvas),
            amount: v.amount as f64,
        })
        .filter(|v| !v.is_identity());

    // The radial models fold over where `r s(r)` stops increasing: checked
    // exactly, in one dimension, out to the farthest corner. The lateral
    // CA radial maps (Scale, TcaPoly3) get the same exact check — they
    // used to rely on the 4 px grid determinant alone, which a narrow
    // folded annulus between grid points passed.
    {
        let mut radial: Vec<(&PlaneMap, &str)> = Vec::new();
        match &geometry {
            Some(Geometry::Relative {
                distortion,
                red,
                blue,
            }) => {
                if let Some(pm) = distortion {
                    radial.push((pm, "distortion.model"));
                }
                if let Some(pm) = red {
                    radial.push((pm, "lateral_ca"));
                }
                if let Some(pm) = blue {
                    radial.push((pm, "lateral_ca"));
                }
            }
            Some(Geometry::Planes(planes)) => {
                for pm in planes {
                    radial.push((pm, "distortion.model"));
                }
            }
            None => {}
        }
        for (pm, what) in radial {
            if let UnitMap::Radial(m) = pm.map {
                // The zoom runs first, so the model sees radii up to the
                // farthest corner's over the zoom.
                let r_max = pm.norm.max_radius(canvas) / pm.zoom;
                const STEPS: usize = 4096;
                for i in 0..=STEPS {
                    let r = r_max * i as f64 / STEPS as f64;
                    let slope = 1.0 + pm.amount * (m.slope(r) - 1.0);
                    // NaN-aware (Pass 98): a slope that is not a number folds.
                    if slope.is_nan() || slope <= 0.0 {
                        return Err(PixlError::invalid(
                            &format!("{field}.{what}"),
                            format!(
                                "folds over at r = {r:.3} ({:.0} px from the centre): past there two points of the frame would show one point of the picture — the coefficients are outside the range they were fitted for",
                                r * pm.norm.rx
                            ),
                        ));
                    }
                }
            }
        }
    }

    // Derivatives on a grid: every map is folded nowhere (its Jacobian's
    // determinant is positive) and shrinks the picture no more than the
    // widening allows.
    let mut max_minification = 1f64;
    if let Some(g) = &geometry {
        let channels: &[usize] = if grey { &[1] } else { &[0, 1, 2] };
        let rows: Vec<u32> = (0..h)
            .filter(|y| y.is_multiple_of(GRID) || *y == h - 1)
            .collect();
        let found = par::map_ranges(rows.len(), threads, |first, count| {
            let mut worst = 1f64;
            let mut fold: Option<(u32, u32, usize, f64)> = None;
            for &y in &rows[first..first + count] {
                let edge_row = y == 0 || y == h - 1;
                for x in 0..w {
                    if !(edge_row || x.is_multiple_of(GRID) || x == w - 1) {
                        continue;
                    }
                    let q = (x as f64 + 0.5, y as f64 + 0.5);
                    for &c in channels {
                        let j = g.jacobian(q, c);
                        let det = j[0] * j[3] - j[1] * j[2];
                        // NaN-aware (Pass 98): a map that is not a number folds.
                        if (det.is_nan() || det <= 0.0) && fold.is_none() {
                            fold = Some((x, y, c, det));
                        }
                        // Every channel's stretch: a squeeze in red or blue
                        // alone (extreme lateral CA) minifies too, and the
                        // report and the 8x refusal must say so — green-only
                        // reported 1.000 while red aliased.
                        // `max` drops a NaN; a NaN stretch is infinite.
                        let stretch = j[0].hypot(j[1]).max(j[2].hypot(j[3]));
                        worst = worst.max(if stretch.is_nan() {
                            f64::INFINITY
                        } else {
                            stretch
                        });
                    }
                }
            }
            (worst, fold)
        });
        for (worst, fold) in found {
            if let Some((x, y, c, det)) = fold {
                let what = if matches!(g, Geometry::Relative { .. }) && c != 1 {
                    "lateral_ca"
                } else {
                    "distortion"
                };
                return Err(PixlError::invalid(
                    &format!("{field}.{what}"),
                    format!(
                        "folds over at frame pixel ({x}, {y}) (the {} channel's map has determinant {det:.3}) — the coefficients are outside the range they were fitted for",
                        ["red", "green", "blue"][c]
                    ),
                ));
            }
            max_minification = max_minification.max(worst);
        }
        if max_minification > warp::MAX_MINIFICATION {
            return Err(PixlError::invalid(
                &format!("{field}.distortion"),
                format!(
                    "shrinks the picture {max_minification:.2}× somewhere, and the sampler widens its kernel at most {}× — the coefficients are outside the range they were fitted for",
                    warp::MAX_MINIFICATION
                ),
            ));
        }
    }

    // Vignetting: a gain that is positive everywhere the frame reaches.
    let (mut gain_min, mut gain_max) = (None, None);
    if let Some(v) = &vignetting {
        let r_max = v.norm.max_radius(canvas);
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        const STEPS: usize = 4096;
        for i in 0..=STEPS {
            let r = r_max * i as f64 / STEPS as f64;
            let g = {
                let mut g = 0.0;
                let mut p = r * r;
                for k in &v.k {
                    g += k * p;
                    p *= r * r;
                }
                1.0 + v.amount * g
            };
            if g.is_nan() || g <= 1e-6 {
                return Err(PixlError::invalid(
                    &format!("{field}.vignetting.k"),
                    format!(
                        "the polynomial reaches {g:.4} at r = {r:.3} inside the frame, and a gain must stay positive — the coefficients are outside the range they were fitted for"
                    ),
                ));
            }
            let f = v.factor_at(r * r);
            lo = lo.min(f);
            hi = hi.max(f);
        }
        gain_min = Some(lo as f32);
        gain_max = Some(hi as f32);
    }

    // Which pixels have a picture behind them: a full scan, since an
    // `Outside::Crop` must know exactly which rectangle is clean. For each
    // outside pixel, `τ` is the largest canvas-centred rectangle scale that
    // still excludes it; the crop keeps every pixel strictly inside the
    // smallest `τ`.
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let tau =
        |q: (f64, f64)| ((q.0 - cx).abs() * 2.0 / w as f64).max((q.1 - cy).abs() * 2.0 / h as f64);
    let scan = |rect: MaskBounds| -> (u64, f64, [f64; 3]) {
        let Some(g) = &geometry else {
            return (0, f64::INFINITY, [0.0; 3]);
        };
        let ch = if grey { 1 } else { 3 };
        let found = par::map_ranges(rect.height as usize, threads, |first, count| {
            let mut outside = 0u64;
            let mut min_tau = f64::INFINITY;
            let mut shift = [0f64; 3];
            for j in first..first + count {
                for i in 0..rect.width {
                    let q = ((rect.x + i) as f64 + 0.5, (rect.y + j as u32) as f64 + 0.5);
                    let at = g.positions(q, ch);
                    let mut out = false;
                    for (c, p) in at[..ch].iter().enumerate() {
                        out |= outside_by(*p, canvas) > 0.5;
                        shift[c] = shift[c].max((p.0 - q.0).hypot(p.1 - q.1));
                    }
                    if out {
                        outside += 1;
                        min_tau = min_tau.min(tau(q));
                    }
                }
            }
            (outside, min_tau, shift)
        });
        found
            .into_iter()
            .fold((0, f64::INFINITY, [0.0; 3]), |(n, t, s), (n2, t2, s2)| {
                (
                    n + n2,
                    t.min(t2),
                    [s[0].max(s2[0]), s[1].max(s2[1]), s[2].max(s2[2])],
                )
            })
    };
    let whole = MaskBounds {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let (outside_pixels, min_tau, shift) = scan(whole);
    let frame = match (lens.outside, outside_pixels) {
        (Some(Outside::Crop), n) if n > 0 => {
            // Pixels strictly inside the rectangle of scale `min_tau`.
            let keep = |len: u32, centre: f64| -> Option<(u32, u32)> {
                let inside =
                    |k: u32| ((k as f64 + 0.5) - centre).abs() * 2.0 / (len as f64) < min_tau;
                let first = (0..len).find(|&k| inside(k))?;
                let last = (0..len).rev().find(|&k| inside(k))?;
                Some((first, last - first + 1))
            };
            let (Some((x0, fw)), Some((y0, fh))) = (keep(w, cx), keep(h, cy)) else {
                return Err(PixlError::invalid(
                    &format!("{field}.outside"),
                    "no rectangle of the frame is clear of pixels with no picture behind them — the correction is outside the range it was fitted for",
                ));
            };
            MaskBounds {
                x: x0,
                y: y0,
                width: fw,
                height: fh,
            }
        }
        (Some(Outside::Refuse), n) if n > 0 => {
            return Err(PixlError::invalid(
                &format!("{field}.outside"),
                format!(
                    "{n} pixel(s) of the corrected {w}x{h} frame show a point outside the picture — name Outside::Crop to keep the largest clean rectangle, or Outside::Transparent"
                ),
            ));
        }
        _ => whole,
    };
    // The numbers the report states are the frame's.
    let (outside_pixels, shift) = if frame == whole {
        (outside_pixels, shift)
    } else {
        let (n, _, s) = scan(frame);
        (n, s)
    };

    if let Some(d) = &lens.distortion {
        let norm = Norm::of(&d.geometry, canvas);
        let moved = geometry.is_some() && (d.amount != 0.0 || d.scale != 1.0);
        lines.push(format!(
            "distortion: {:?}, amount {}, scale {}, {}{}",
            d.model,
            d.amount,
            d.scale,
            norm.describe(),
            if moved {
                ""
            } else {
                "; identity, nothing to do"
            }
        ));
    }
    if let Some(ca) = &lens.lateral_ca {
        let norm = Norm::of(&ca.geometry, canvas);
        lines.push(format!(
            "lateral CA: {:?}, amount {}, in the {} planes, {}",
            ca.model,
            ca.amount,
            match ca.planes {
                ChannelPlanes::Frame => "frame's",
                ChannelPlanes::Camera => "camera's",
            },
            norm.describe()
        ));
    }
    if let Some(v) = &lens.vignetting {
        let norm = Norm::of(&v.geometry, canvas);
        lines.push(match (&vignetting, gain_min, gain_max) {
            (Some(_), Some(lo), Some(hi)) => format!(
                "vignetting: {:?} by 1 + Σ k r^2i with k {:?}, amount {}, {:?}, {}; gain {lo:.4}–{hi:.4}",
                v.apply,
                v.k,
                v.amount,
                v.at,
                norm.describe()
            ),
            _ => "vignetting: identity, nothing to do".to_string(),
        });
    }
    let flat = match &lens.flat_field {
        Some(ff) if ff.amount != 0.0 => {
            let (plan, line) = plan_flat(ff, &format!("{field}.flat_field"), canvas, grey, cap)?;
            lines.push(line);
            Some(plan)
        }
        Some(_) => {
            lines.push("flat field: amount 0, nothing to do".to_string());
            None
        }
        None => None,
    };
    if geometry.is_some() {
        lines.push(format!(
            "warp: {:?}, outside {:?}: frame {}x{} at ({}, {}) of the {w}x{h} canvas, {} pixel(s) outside, largest shift {:.2} px, largest minification {:.3}×",
            lens.resampler.unwrap_or(Resampler::Bilinear),
            lens.outside,
            frame.width,
            frame.height,
            frame.x,
            frame.y,
            outside_pixels,
            shift.iter().fold(0f64, |a, &b| a.max(b)),
            max_minification
        ));
    }

    // Which planes per-channel work runs in on a developed RAW: a DNG
    // per-plane warp in the camera's (the spec's), lateral CA and an RGB
    // flat-field in the ones the caller named.
    let warp_camera = match &geometry {
        Some(Geometry::Planes(_)) if !grey => camera.flatten().copied(),
        Some(Geometry::Relative { red, blue, .. })
            if !grey
                && (red.is_some() || blue.is_some())
                && lens
                    .lateral_ca
                    .as_ref()
                    .is_some_and(|c| c.planes == ChannelPlanes::Camera) =>
        {
            camera.flatten().copied()
        }
        _ => None,
    };
    let flat_camera = camera.flatten().copied().filter(|_| {
        !grey
            && flat.as_ref().is_some_and(|f| f.ch == 3)
            && lens
                .flat_field
                .as_ref()
                .is_some_and(|f| f.planes == ChannelPlanes::Camera)
    });
    if let Some(c) = warp_camera.as_ref().or(flat_camera.as_ref()) {
        let what = match (warp_camera.is_some(), flat_camera.is_some()) {
            (true, true) => "placed and gained by the flat-field",
            (true, false) => "placed",
            _ => "gained by the flat-field",
        };
        lines.push(match c.clipped_pixels {
            None | Some(0) => format!("channels: {what} in the camera's own planes (the develop's camera → frame matrix), exactly"),
            Some(n) => format!(
                "channels: {what} in the camera's own planes (the develop's camera → frame matrix); {n} pixel(s) the develop's highlight rule changed after it are not the camera's values there, so the move back is not exact"
            ),
        });
    }

    let report = LensReport {
        canvas_width: w,
        canvas_height: h,
        frame,
        outside: lens.outside,
        outside_pixels,
        max_displacement_px: if geometry.is_some() {
            shift[..if grey { 1 } else { 3 }]
                .iter()
                .map(|&s| s as f32)
                .collect()
        } else {
            Vec::new()
        },
        gain_min,
        gain_max,
        max_minification: max_minification as f32,
        lines,
    };
    Ok(LensPlan {
        canvas,
        frame,
        geometry,
        vignetting,
        flat,
        outside: lens.outside,
        resampler: lens.resampler.unwrap_or(Resampler::Bilinear),
        warp_camera,
        flat_camera,
        report,
    })
}

/// Apply a matrix to every pixel of interleaved RGB, in place.
fn apply_matrix(buf: &mut [f32], m: &[[f64; 3]; 3], threads: usize) {
    par::for_each_run(buf, 3, threads, |_, run| {
        for px in run.as_chunks_mut::<3>().0 {
            let v = [px[0] as f64, px[1] as f64, px[2] as f64];
            for (o, row) in px.iter_mut().zip(m) {
                *o = (row[0] * v[0] + row[1] * v[1] + row[2] * v[2]) as f32;
            }
        }
    });
}

/// The inverse of a 3 × 3 matrix, or `None` when it has none.
fn invert(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    // NaN-aware (Pass 98), as framing.rs's inverse is.
    if det.is_nan() || det.abs() < 1e-12 {
        return None;
    }
    Some([
        [
            (e * i - f * h) / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
        ],
        [
            (f * g - d * i) / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
        ],
        [
            (d * h - e * g) / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ],
    ])
}

/// Corrected colour, its alpha, and their size.
pub(crate) type Corrected = (Vec<f32>, Option<Vec<f32>>, u32, u32);

/// Apply a lens correction to linear-light colour (`ch` channels, 1 or 3,
/// covering `stage.source` of the canvas) and its straight alpha: gain at
/// the source, warp to `stage.out`, gain on the corrected frame. Returns the
/// corrected colour and alpha and their size. `primaries` is the source's
/// own primaries (see [`primaries_refused`]), needed exactly when the plan
/// places channels apart.
pub(crate) fn run(
    mut colour: Vec<f32>,
    alpha: Option<Vec<f32>>,
    ch: usize,
    stage: &LensStage,
    primaries: Option<[[f32; 3]; 3]>,
    threads: usize,
    cancel: Cancel,
) -> Result<Corrected, PixlError> {
    let plan = stage.plan;
    let src = stage.source;
    if colour.len() != src.width as usize * src.height as usize * ch {
        return Err(PixlError::grade(
            "lens",
            format!(
                "a {}x{} buffer of {ch} channel(s) needs {} samples, got {}",
                src.width,
                src.height,
                src.width as usize * src.height as usize * ch,
                colour.len()
            ),
        ));
    }
    let gain = |buf: &mut [f32], rect: MaskBounds, v: &VignettingPlan| {
        par::for_each_run(buf, ch, threads, |first, run| {
            for (k, px) in run.chunks_exact_mut(ch).enumerate() {
                let idx = first + k;
                let q = (
                    (rect.x + (idx % rect.width as usize) as u32) as f64 + 0.5,
                    (rect.y + (idx / rect.width as usize) as u32) as f64 + 0.5,
                );
                let f = v.factor(q) as f32;
                for c in px {
                    *c *= f;
                }
            }
        });
    };
    if let Some(fl) = &plan.flat {
        // The flat-field, on the picture as the sensor recorded it: each
        // source pixel's own factor, per channel in the source's primaries.
        let to_source = match (fl.ch, primaries) {
            (3, Some(m)) if ch == 3 => {
                let m = LensPlan::planes_to_working(m, plan.flat_camera.as_ref());
                let inv = invert(&m).ok_or_else(|| {
                    PixlError::color("lens", "the source's primaries are not independent")
                })?;
                Some((m, inv))
            }
            (3, _) => {
                return Err(PixlError::grade(
                    "lens",
                    "a per-channel flat-field reached the pixels without the source's primaries",
                ));
            }
            _ => None,
        };
        if let Some((_, inv)) = &to_source {
            apply_matrix(&mut colour, inv, threads);
        }
        let cw = plan.canvas.0 as usize;
        let fch = fl.ch;
        par::for_each_run(&mut colour, ch, threads, |first, run| {
            for (k, px) in run.chunks_exact_mut(ch).enumerate() {
                let idx = first + k;
                let x = src.x as usize + idx % src.width as usize;
                let y = src.y as usize + idx / src.width as usize;
                let at = (y * cw + x) * fch;
                if fch == 1 {
                    let f = fl.factor[at];
                    for c in px {
                        *c *= f;
                    }
                } else {
                    for (c, f) in px.iter_mut().zip(&fl.factor[at..at + 3]) {
                        *c *= f;
                    }
                }
            }
        });
        if let Some((m, _)) = &to_source {
            apply_matrix(&mut colour, m, threads);
        }
    }
    if let Some(v) = plan.vignetting.as_ref().filter(|v| v.at_source) {
        gain(&mut colour, src, v);
    }
    cancel.check("lens")?;
    let (mut colour, alpha, rect) = match &plan.geometry {
        None => {
            // Nothing moves: the source is the output, cut to it.
            let out = stage.out;
            if out == src {
                (colour, alpha, out)
            } else {
                let local = MaskBounds {
                    x: out.x - src.x,
                    y: out.y - src.y,
                    ..out
                };
                (
                    crate::framing::crop_rows(&colour, ch, src.width, local),
                    alpha.map(|a| crate::framing::crop_rows(&a, 1, src.width, local)),
                    out,
                )
            }
        }
        Some(geometry) => {
            // Channels placed apart are the source's own.
            let into_source = match (plan.aligns_channels() && ch == 3, primaries) {
                (false, _) => None,
                (true, Some(m)) => {
                    let m = LensPlan::planes_to_working(m, plan.warp_camera.as_ref());
                    let inv = invert(&m).ok_or_else(|| {
                        PixlError::color("lens", "the source's primaries are not independent")
                    })?;
                    Some((m, inv))
                }
                (true, None) => {
                    return Err(PixlError::grade(
                        "lens",
                        "a warp placing channels apart reached the pixels without the source's primaries",
                    ));
                }
            };
            if let Some((_, inv)) = &into_source {
                apply_matrix(&mut colour, inv, threads);
            }
            if let Some(a) = &alpha {
                crate::resize::premultiply(&mut colour, a, ch as u8, threads);
            }
            let out = stage.out;
            let (warped, mut warped_alpha) = warp::warp(
                &WarpSource {
                    colour: &colour,
                    alpha: alpha.as_deref(),
                    ch,
                    rect: src,
                    canvas: plan.canvas,
                },
                (out.width, out.height),
                plan.resampler,
                &crate::par::Threads::Scoped(threads as u32),
                || {
                    let mut sampler = geometry.sampler(ch, out);
                    move |i, j| sampler.sample(i, j)
                },
            );
            drop(colour);
            let mut warped = warped;
            if let Some((m, _)) = &into_source {
                apply_matrix(&mut warped, m, threads);
            }
            if plan.outside == Some(Outside::Transparent) {
                // Alpha becomes the picture's coverage times its own alpha;
                // the colour stays what the clamped taps read, the edge's.
                let Some(a) = warped_alpha.as_mut() else {
                    return Err(PixlError::grade(
                        "lens",
                        "Outside::Transparent reached the warp without an alpha channel",
                    ));
                };
                let canvas = plan.canvas;
                par::for_each_run(a, 1, threads, |first, run| {
                    for (k, v) in run.iter_mut().enumerate() {
                        let idx = first + k;
                        let q = (
                            (out.x + (idx % out.width as usize) as u32) as f64 + 0.5,
                            (out.y + (idx / out.width as usize) as u32) as f64 + 0.5,
                        );
                        let d = outside_by(geometry.green(q), canvas);
                        *v *= (0.5 - d).clamp(0.0, 1.0) as f32;
                    }
                });
            }
            (warped, warped_alpha, out)
        }
    };
    cancel.check("lens")?;
    if let Some(v) = plan.vignetting.as_ref().filter(|v| !v.at_source) {
        gain(&mut colour, rect, v);
    }
    Ok((colour, alpha, rect.width, rect.height))
}

/// Plan a lens correction for a `width × height` oriented frame, as
/// `convert` would (colour, so lateral CA is allowed), without reading a
/// pixel: the corrected frame, how many pixels would be outside, the
/// largest shift, the gains. A host's "constrain crop" and its readout.
///
/// `limits` is the call's size cap: a frame the cap does not admit is
/// refused by the `lens` field before any plan buffer is made (`None`:
/// the caller stated no cap).
pub fn lens_frame(
    lens: LensCorrection,
    width: u32,
    height: u32,
    threads: u32,
    limits: Option<Limits>,
) -> Result<LensReport, PixlError> {
    if width == 0 || height == 0 {
        return Err(PixlError::invalid(
            "width",
            format!("the frame must have a size, got {width}x{height}"),
        ));
    }
    if !(1..=1024).contains(&threads) {
        return Err(PixlError::invalid(
            "threads",
            format!("must be 1–1024, got {threads}"),
        ));
    }
    if let Some(l) = &limits {
        l.validate("limits")?;
    }
    // The canvas is what the plan scans and allocates for.
    Cap::new(limits.as_ref(), "lens").check(width.into(), height.into())?;
    Ok(plan(
        &lens,
        "lens",
        (width, height),
        3,
        SourceCamera::Unread,
        threads as usize,
        Cap::new(limits.as_ref(), "lens"),
    )?
    .report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn centred(unit: RadiusUnit) -> LensGeometry {
        LensGeometry {
            centre: Point { x: 0.5, y: 0.5 },
            unit,
        }
    }

    fn barrel(k1: f32, outside: Outside) -> LensCorrection {
        LensCorrection {
            distortion: Some(Distortion {
                model: DistortionModel::Poly3 { k1 },
                geometry: centred(RadiusUnit::HalfShorterSide),
                amount: 1.0,
                scale: 1.0,
            }),
            lateral_ca: None,
            vignetting: None,
            outside: Some(outside),
            resampler: Some(Resampler::Bilinear),
            flat_field: None,
        }
    }

    /// The sampler's answers are `positions` and `scale_at`, bit for bit,
    /// for every pixel — whichever pixel a run begins at, so whatever the
    /// cache holds.
    #[test]
    fn the_sampler_is_positions_and_scale_at_bit_for_bit() {
        let ca = |red, blue| {
            Some(LateralCa {
                model: LateralCaModel::Scale { red, blue },
                geometry: centred(RadiusUnit::HalfDiagonal),
                amount: 1.0,
                planes: ChannelPlanes::Frame,
            })
        };
        let mut both = barrel(-0.04, Outside::Transparent);
        both.lateral_ca = ca(1.002, 0.998);
        let mut ca_only = barrel(0.0, Outside::Transparent);
        ca_only.distortion = None;
        ca_only.lateral_ca = ca(1.003, 0.997);
        let mut fisheye = barrel(0.0, Outside::Transparent);
        fisheye.distortion = Some(Distortion {
            model: DistortionModel::Fisheye(Fisheye {
                projection: FisheyeProjection::Equisolid,
                focal: 1.3,
                polynomial: None,
            }),
            geometry: centred(RadiusUnit::HalfShorterSide),
            amount: 1.0,
            scale: 0.8,
        });
        let w = WarpRectilinear {
            k0: 1.0,
            k1: -0.03,
            k2: 0.004,
            k3: 0.0,
            p1: 0.001,
            p2: -0.002,
        };
        let mut planes = barrel(0.0, Outside::Transparent);
        planes.distortion = Some(Distortion {
            model: DistortionModel::RectilinearPlanes {
                red: WarpRectilinear { k1: -0.031, ..w },
                green: w,
                blue: WarpRectilinear { k1: -0.029, ..w },
            },
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
            scale: 1.0,
        });
        let (cw, chh) = (67u32, 41u32);
        for (name, lens) in [
            ("distortion", barrel(-0.05, Outside::Transparent)),
            ("distortion + ca", both),
            ("ca alone", ca_only),
            ("fisheye", fisheye),
            ("planes", planes),
        ] {
            let p = plan(
                &lens,
                "lens",
                (cw, chh),
                3,
                SourceCamera::Known(None),
                1,
                Cap::NONE,
            )
            .unwrap();
            let g = p.geometry.as_ref().expect(name);
            // A window of the canvas, as a region's warp has.
            let out = MaskBounds {
                x: 5,
                y: 3,
                width: 40,
                height: 30,
            };
            for ch in [1usize, 3] {
                // Runs that begin at the first pixel, mid-row, and at a
                // row's first pixel.
                for start in [0u32, 17, 40, 40 * 11 + 39] {
                    let mut sampler = g.sampler(ch, out);
                    for idx in start..out.width * out.height {
                        let (i, j) = (idx % out.width, idx / out.width);
                        let q = ((out.x + i) as f64 + 0.5, (out.y + j) as f64 + 0.5);
                        let got = sampler.sample(i, j);
                        let at = g.positions(q, ch);
                        let bits = |p: (f64, f64)| (p.0.to_bits(), p.1.to_bits());
                        for (a, b) in got.at.into_iter().zip(at) {
                            assert_eq!(bits(a), bits(b), "{name}, point ({i}, {j})");
                        }
                        // Each channel's scale is its own Jacobian's, bit
                        // for bit (grey reads green's entry, as its map is
                        // green's — its other entries are copies of it).
                        for c in 0..3 {
                            if ch == 1 && c != 1 {
                                continue;
                            }
                            let jj = g.jacobian(q, c);
                            let want = (jj[0].hypot(jj[1]), jj[2].hypot(jj[3]));
                            assert_eq!(
                                bits(got.scale[c]),
                                bits(want),
                                "{name}, scale channel {c} ({i}, {j})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_red_only_squeeze_counts_toward_minification() {
        // Lateral CA alone, red scaled 4x about the centre: green stays,
        // red minifies 4x everywhere. The plan's minification is every
        // channel's (it reported 1.000 and never refused here), and past
        // the sampler's 8x widening it refuses by lens.distortion.
        let ca_only = |red: f32| LensCorrection {
            distortion: None,
            lateral_ca: Some(LateralCa {
                model: LateralCaModel::Scale { red, blue: 1.0 },
                geometry: centred(RadiusUnit::HalfDiagonal),
                amount: 1.0,
                planes: ChannelPlanes::Frame,
            }),
            vignetting: None,
            outside: Some(Outside::Transparent),
            resampler: Some(Resampler::Bilinear),
            flat_field: None,
        };
        let p = plan(
            &ca_only(4.0),
            "lens",
            (200, 150),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        )
        .unwrap();
        let m = p.report().max_minification;
        assert!(m > 3.9 && m < 4.1, "red's 4x squeeze reported as {m}");
        match plan(
            &ca_only(9.0),
            "lens",
            (200, 150),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        ) {
            Err(PixlError::InvalidRequest { ref field, .. }) => {
                assert_eq!(field, "lens.distortion");
            }
            other => panic!("expected a lens.distortion refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_ca_radial_fold_between_grid_points_is_refused_exactly() {
        // s(r) = 0.2 − 0.5r + 0.3r²: its derivative d(rs)/dr = 0.2 − r + 0.9r²
        // dips below zero near r = 0.55 — a folded annulus. The exact
        // 1-D check now covers the CA maps (the 4 px grid determinant is
        // the backstop, and named lens.lateral_ca for its folds).
        let mut lens = barrel(0.0, Outside::Transparent);
        lens.distortion = None;
        lens.lateral_ca = Some(LateralCa {
            model: LateralCaModel::Poly3 {
                red: TcaPoly3 {
                    v: 0.2,
                    c: -0.5,
                    b: 0.3,
                },
                blue: TcaPoly3 {
                    v: 1.0,
                    c: 0.0,
                    b: 0.0,
                },
            },
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
            planes: ChannelPlanes::Frame,
        });
        match plan(
            &lens,
            "lens",
            (200, 150),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        ) {
            Err(PixlError::InvalidRequest { ref field, .. }) => {
                assert_eq!(field, "lens.lateral_ca");
            }
            other => panic!("expected a lens.lateral_ca refusal, got {other:?}"),
        }
    }

    #[test]
    fn identity_coefficients_move_nothing() {
        let p = plan(
            &barrel(0.0, Outside::Refuse),
            "lens",
            (300, 200),
            3,
            SourceCamera::Known(None),
            2,
            Cap::NONE,
        )
        .unwrap();
        assert!(!p.touches_pixels());
        assert_eq!(p.frame_size(), (300, 200));
        let mut zero = barrel(-0.1, Outside::Refuse);
        zero.distortion.as_mut().unwrap().amount = 0.0;
        assert!(
            !plan(
                &zero,
                "lens",
                (300, 200),
                3,
                SourceCamera::Known(None),
                2,
                Cap::NONE
            )
            .unwrap()
            .touches_pixels()
        );
    }

    #[test]
    fn a_poly3_map_is_lensfuns_formula() {
        let p = plan(
            &barrel(0.05, Outside::Transparent),
            "lens",
            (400, 200),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        )
        .unwrap();
        let g = p.geometry.as_ref().unwrap();
        // A point at r_u = 0.8 (80 px right of the centre, r = 1 at 100 px).
        let q = (200.0 + 80.0, 100.0);
        let p = g.positions(q, 3)[1];
        let r_d = 0.8 * (1.0 - 0.05 + 0.05 * 0.64);
        // k1 is stated in f32.
        assert!((p.0 - (200.0 + 100.0 * r_d)).abs() < 1e-5, "{p:?}");
        assert!((p.1 - 100.0).abs() < 1e-9);
    }

    #[test]
    fn crop_keeps_exactly_the_clean_rectangle() {
        // k1 > 0 reads the rim from farther out than it is (r_d > r past
        // r = 1): the corners read past the picture.
        let lens = barrel(0.08, Outside::Crop);
        let p = plan(
            &lens,
            "lens",
            (301, 201),
            3,
            SourceCamera::Known(None),
            3,
            Cap::NONE,
        )
        .unwrap();
        let f = p.frame;
        assert!(f.width < 301 && f.height < 201, "{f:?}");
        assert_eq!(p.report.outside_pixels, 0);
        let g = p.geometry.as_ref().unwrap();
        // Every kept pixel is inside; growing the rectangle by one pixel on
        // any side takes in an outside one.
        let inside = |x: u32, y: u32| {
            g.positions((x as f64 + 0.5, y as f64 + 0.5), 3)
                .iter()
                .all(|&q| outside_by(q, (301, 201)) <= 0.5)
        };
        for y in f.y..f.y + f.height {
            for x in f.x..f.x + f.width {
                assert!(inside(x, y), "({x}, {y})");
            }
        }
        let grown_bad = (f.x.saturating_sub(1)..f.x + f.width + 1)
            .flat_map(|x| [(x, f.y.saturating_sub(1)), (x, f.y + f.height)])
            .chain(
                (f.y..f.y + f.height)
                    .flat_map(|y| [(f.x.saturating_sub(1), y), (f.x + f.width, y)]),
            )
            .any(|(x, y)| x < 301 && y < 201 && !inside(x, y));
        assert!(grown_bad);
        // The same numbers with Refuse are refused, naming the field.
        match plan(
            &barrel(0.08, Outside::Refuse),
            "lens",
            (301, 201),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        ) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "lens.outside"),
            other => panic!("{other:?}"),
        }
        // And the thread count changes nothing.
        let q = plan(
            &lens,
            "lens",
            (301, 201),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        )
        .unwrap();
        assert_eq!(q.frame, f);
    }

    #[test]
    fn every_knob_is_checked_by_name() {
        let base = barrel(0.01, Outside::Crop);
        let cases: Vec<(LensCorrection, &str)> = vec![
            (
                LensCorrection {
                    distortion: None,
                    ..base.clone()
                },
                "lens",
            ),
            (
                LensCorrection {
                    outside: None,
                    ..base.clone()
                },
                "lens.outside",
            ),
            (
                LensCorrection {
                    resampler: Some(Resampler::Ai),
                    ..base.clone()
                },
                "lens.resampler",
            ),
            (
                {
                    let mut l = base.clone();
                    l.distortion.as_mut().unwrap().amount = 2.5;
                    l
                },
                "lens.distortion.amount",
            ),
            (
                {
                    let mut l = base.clone();
                    l.distortion.as_mut().unwrap().geometry.centre.x = 1.5;
                    l
                },
                "lens.distortion.geometry.centre.x",
            ),
            (
                {
                    let mut l = base.clone();
                    l.distortion.as_mut().unwrap().model = DistortionModel::Poly3 { k1: f32::NAN };
                    l
                },
                "lens.distortion.model.k1",
            ),
            (
                LensCorrection {
                    distortion: None,
                    lateral_ca: None,
                    vignetting: Some(Vignetting {
                        k: vec![0.1; 6],
                        apply: VignettingApply::Divide,
                        at: VignettingAt::Source,
                        geometry: centred(RadiusUnit::HalfDiagonal),
                        amount: 1.0,
                    }),
                    outside: None,
                    resampler: None,
                    flat_field: None,
                },
                "lens.vignetting.k",
            ),
        ];
        for (lens, want) in cases {
            match lens.validate("lens", false) {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
                other => panic!("{want}: {other:?}"),
            }
        }
        // Lateral CA on a grey image has nothing to align.
        let ca = LensCorrection {
            distortion: None,
            lateral_ca: Some(LateralCa {
                model: LateralCaModel::Scale {
                    red: 1.001,
                    blue: 0.999,
                },
                geometry: centred(RadiusUnit::HalfDiagonal),
                amount: 1.0,
                planes: ChannelPlanes::Frame,
            }),
            vignetting: None,
            outside: Some(Outside::Crop),
            resampler: Some(Resampler::Lanczos3),
            flat_field: None,
        };
        match ca.validate("lens", true) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "lens.lateral_ca"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_gain_that_crosses_zero_is_refused() {
        let lens = LensCorrection {
            distortion: None,
            lateral_ca: None,
            vignetting: Some(Vignetting {
                k: vec![-2.0],
                apply: VignettingApply::Divide,
                at: VignettingAt::Source,
                geometry: centred(RadiusUnit::HalfDiagonal),
                amount: 1.0,
            }),
            outside: None,
            resampler: None,
            flat_field: None,
        };
        match plan(
            &lens,
            "lens",
            (100, 100),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        ) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "lens.vignetting.k"),
            other => panic!("{other:?}"),
        }
    }

    fn dng_fisheye(model: DistortionModel, scale: f32) -> LensCorrection {
        let mut lens = barrel(0.0, Outside::Transparent);
        lens.distortion = Some(Distortion {
            model,
            geometry: LensGeometry {
                centre: Point { x: 0.45, y: 0.55 },
                unit: RadiusUnit::Focal { x: 0.6, y: 0.6 },
            },
            amount: 1.0,
            scale,
        });
        lens
    }

    /// The largest distance between two plans' points for every pixel of a
    /// canvas, each channel.
    fn farthest_apart(a: &LensCorrection, b: &LensCorrection, (w, h): (u32, u32)) -> f64 {
        let pa = plan(
            a,
            "lens",
            (w, h),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        )
        .unwrap();
        let pb = plan(
            b,
            "lens",
            (w, h),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        )
        .unwrap();
        let (ga, gb) = (pa.geometry.unwrap(), pb.geometry.unwrap());
        let mut worst = 0f64;
        for j in 0..h {
            for i in 0..w {
                let q = (i as f64 + 0.5, j as f64 + 0.5);
                for (p, r) in ga.positions(q, 3).into_iter().zip(gb.positions(q, 3)) {
                    worst = worst.max((p.0 - r.0).hypot(p.1 - r.1));
                }
            }
        }
        worst
    }

    /// WarpFisheye without its θ⁷ term is Pass 17's equidistant fisheye with
    /// Lensfun's Poly5 on it: focal `kr0`, the frame magnified by `kr0`
    /// (scale `1/kr0`), `k1 = kr1/kr0³`, `k2 = kr2/kr0⁵`. To float rounding:
    /// the two evaluate the same polynomial in another order (and, past
    /// `kr0 = 1`, from coefficients rounded to `f32`).
    #[test]
    fn a_warp_fisheye_without_kr3_is_equidistant_with_poly5() {
        for (kr0, kr1, kr2) in [
            (1.0f32, -0.06f32, 0.008f32),
            (1.25, -0.09, 0.012),
            (0.8, 0.03, -0.004),
        ] {
            let dng = dng_fisheye(
                DistortionModel::WarpFisheye(WarpFisheye {
                    kr0,
                    kr1,
                    kr2,
                    kr3: 0.0,
                }),
                1.0,
            );
            let (k0, k1, k2) = (f64::from(kr0), f64::from(kr1), f64::from(kr2));
            let pass17 = dng_fisheye(
                DistortionModel::Fisheye(Fisheye {
                    projection: FisheyeProjection::Equidistant,
                    focal: kr0,
                    polynomial: Some(FisheyePolynomial::Poly5 {
                        k1: (k1 / k0.powi(3)) as f32,
                        k2: (k2 / k0.powi(5)) as f32,
                    }),
                }),
                (1.0 / k0) as f32,
            );
            let worst = farthest_apart(&dng, &pass17, (97, 61));
            eprintln!("kr0 {kr0}: {worst:.3e} px apart");
            let bound = if kr0 == 1.0 { 1e-12 } else { 1e-4 };
            assert!(worst <= bound, "kr0 {kr0}: {worst} px apart");
        }
    }

    /// Each plane of WarpFisheyePlanes is its own WarpFisheye, and green's
    /// is the one-plane model's.
    #[test]
    fn warp_fisheye_planes_place_each_channel_by_its_own_set() {
        let w = WarpFisheye {
            kr0: 1.0,
            kr1: -0.05,
            kr2: 0.006,
            kr3: -0.0004,
        };
        let planes = dng_fisheye(
            DistortionModel::WarpFisheyePlanes {
                red: WarpFisheye { kr0: 1.002, ..w },
                green: w,
                blue: WarpFisheye { kr0: 0.998, ..w },
            },
            1.0,
        );
        let one = |w| dng_fisheye(DistortionModel::WarpFisheye(w), 1.0);
        let pp = plan(
            &planes,
            "lens",
            (80, 50),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        )
        .unwrap();
        let gp = pp.geometry.unwrap();
        for (ch, set) in [
            (0, WarpFisheye { kr0: 1.002, ..w }),
            (1, w),
            (2, WarpFisheye { kr0: 0.998, ..w }),
        ] {
            let p1 = plan(
                &one(set),
                "lens",
                (80, 50),
                3,
                SourceCamera::Known(None),
                1,
                Cap::NONE,
            )
            .unwrap();
            let g1 = p1.geometry.unwrap();
            for q in [(0.5, 0.5), (40.5, 25.5), (79.5, 49.5), (13.5, 44.5)] {
                assert_eq!(
                    gp.positions(q, 3)[ch],
                    g1.positions(q, 3)[ch],
                    "{ch} at {q:?}"
                );
            }
        }
    }

    #[test]
    fn a_warp_fisheye_that_folds_or_cannot_apply_is_refused_by_name() {
        // θ − θ³: its slope turns back at θ = 1/√3, inside the frame.
        let folds = dng_fisheye(
            DistortionModel::WarpFisheye(WarpFisheye {
                kr0: 1.0,
                kr1: -1.0,
                kr2: 0.0,
                kr3: 0.0,
            }),
            1.0,
        );
        match plan(
            &folds,
            "lens",
            (300, 200),
            3,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        ) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "lens.distortion.model")
            }
            other => panic!("{:?}", other.map(|p| p.report)),
        }
        let w = WarpFisheye {
            kr0: 1.0,
            kr1: -0.02,
            kr2: 0.0,
            kr3: 0.0,
        };
        let mut planes = dng_fisheye(
            DistortionModel::WarpFisheyePlanes {
                red: w,
                green: w,
                blue: w,
            },
            1.0,
        );
        let refused = |lens: &LensCorrection, ch: u8| match plan(
            lens,
            "lens",
            (300, 200),
            ch,
            SourceCamera::Known(None),
            1,
            Cap::NONE,
        ) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{:?}", other.map(|p| p.report)),
        };
        assert_eq!(
            refused(&planes, 1),
            "lens.distortion.model.WarpFisheyePlanes"
        );
        planes.lateral_ca = Some(LateralCa {
            model: LateralCaModel::Scale {
                red: 1.001,
                blue: 0.999,
            },
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
            planes: ChannelPlanes::Frame,
        });
        assert_eq!(refused(&planes, 3), "lens.lateral_ca");
        let nan = dng_fisheye(
            DistortionModel::WarpFisheye(WarpFisheye { kr2: f32::NAN, ..w }),
            1.0,
        );
        assert_eq!(refused(&nan, 3), "lens.distortion.model.WarpFisheye.kr2");
    }
}
