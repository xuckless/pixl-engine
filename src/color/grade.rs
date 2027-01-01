//! Colour grading — the request model, its validation and its reports.
//!
//! A grade is a caller-supplied look: an ordered list of *stages*, each an
//! ordered list of operations run in a colour space the caller names. The
//! stages run inside one `f32` excursion, moving between spaces with float
//! transforms, so however many stages there are the pixels are quantised once,
//! at the output depth. The maths of every operation is written out on its
//! type, because "lift gamma gain", "highlights" and "vibrance" mean different
//! things in different applications and this engine does not get to pick.
//!
//! Nothing here has a default. Identity is a value the caller writes
//! (`gain: Rgb { 1, 1, 1 }`, `contrast: 1.0`), not a value the engine fills in.
//! The executor lives in [`super::grade_run`].

use crate::color::mask::{Mask, MaskReport};
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::error::PixlError;

/// A look, as an ordered list of layers. See the module documentation.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Grade {
    /// Run in order, each on what the one before it produced — a stack, not a
    /// set of independent contributions. Two layers that each add a stop add
    /// two stops. At least one layer.
    ///
    /// A look with no masking is one layer over the whole frame; the layer
    /// list exists so that a host can put the rest of a look somewhere.
    pub layers: Vec<GradeLayer>,
}

/// One masked, blended group of stages.
///
/// The composite, stated once and true of every layer:
///
/// ```text
/// b   = stages(in)                        the layer's own result
/// c   = blend.mode(in, b)   in blend.space
/// w   = opacity × mask                    mask is 1 everywhere when None
/// out = in                  if w == 0     bit-identical, nothing is run
///     = c                   if w == 1     exactly the layer, with no lerp
///     = in + w × (c − in)
/// ```
///
/// With `BlendMode::Normal` this reduces to a plain masked blend, and every
/// identity stays bit-exact.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradeLayer {
    /// Carried into the report so a host can match a line to its own UI.
    /// Never interpreted, never required to be unique, and may be empty.
    pub name: String,
    /// `false` leaves the pixels exactly as the layer found them.
    ///
    /// The layer is still validated and still planned — an unreadable `.cube`
    /// in a disabled layer is still an `Io` error — so toggling this can never
    /// change whether a request is valid. It still appears in the report,
    /// marked `applied: false`. Every layer disabled is an ordinary state for
    /// an editor to be in, not an error.
    pub enabled: bool,
    /// `0.0..=1.0`, the weight of the whole layer. `0.0` is the identity and
    /// the stages are not run; a slider at zero is a normal thing to pass.
    pub opacity: f32,
    /// Where the layer applies. `None` is the whole frame.
    ///
    /// **Evaluated on the layer's input** — the pixels as this layer received
    /// them, before its own stages — not on what it produced. A mask keyed to
    /// blue must select what the caller saw when they made it; a layer that
    /// shifts hue would otherwise move its own selection out from under
    /// itself.
    pub mask: Option<Mask>,
    /// How the layer's result combines with what it was given.
    pub blend: Blend,
    /// Run in order. Each stage names its own space, so a layer can white
    /// balance in linear light and then apply a display-referred LUT in sRGB
    /// without a second conversion. At least one stage, each with at least one
    /// operation — an empty layer is a contradiction, not a no-op.
    pub stages: Vec<GradeStage>,
}

/// How a layer's result combines with the pixels it was given, and where that
/// arithmetic happens.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Blend {
    /// Which formula combines the layer's result with its input.
    pub mode: BlendMode,
    /// The space the formula is evaluated in — the same choice a
    /// [`GradeStage`] makes, for the same reason. A blend mode is defined on
    /// numbers, and `Multiply` on scene-linear light is not `Multiply` on
    /// sRGB code values.
    ///
    /// `Encoded { space: Srgb, .. }` reproduces what a compositing
    /// application does. `LinearWorking` is the physical version and costs no
    /// transform at all, which is why `Normal` there is the cheapest layer
    /// there is.
    pub space: GradeSpace,
}

impl Blend {
    /// Pass the layer's result through unchanged, in the working space. The
    /// cheapest blend, and the one a plain masked adjustment wants.
    pub const NORMAL: Blend = Blend {
        mode: BlendMode::Normal,
        space: GradeSpace::LinearWorking,
    };
}

/// The blend formulas, per channel, with `a` the layer's input and `b` its
/// result.
///
/// ```text
/// Normal      b
/// Dissolve    b where the pixel's hash is below its weight, else a
/// Darken      min(a, b)          Lighten     max(a, b)
/// Multiply    a · b              Screen      1 − (1 − a)(1 − b)
/// ColourBurn   burn(a, b)         ColourDodge  dodge(a, b)
/// LinearBurn  max(a + b − 1, 0)  Add         a + b        (Linear Dodge)
/// Overlay     a ≤ 0.5 ? 2ab : 1 − 2(1 − a)(1 − b)
/// SoftLight   W3C Compositing and Blending 1, § 11.4
/// HardLight   Overlay(b, a)
/// VividLight  b ≤ 0.5 ? ColourBurn(a, 2b) : ColourDodge(a, 2b − 1)
/// LinearLight clamp(a + 2b − 1, 0, 1)
/// PinLight    b ≤ 0.5 ? min(a, 2b) : max(a, 2b − 1)
/// HardMix     VividLight(a, b) ≥ 0.5 ? 1 : 0
/// Difference  |a − b|            Exclusion   a + b − 2ab
/// Subtract    max(a − b, 0)      Divide      b ≤ 0 ? (a ≤ 0 ? 0 : 1) : min(a / b, 1)
/// Hue / Saturation / Colour / Luminosity  whole-colour, see apply_rgb
/// DarkerColour / LighterColour             the darker / lighter whole colour
/// ```
///
/// The any-range modes (Normal, Dissolve, Darken, Multiply, LinearBurn,
/// DarkerColour, Lighten, Add, LighterColour, Difference, Subtract, Divide —
/// [`BlendMode::needs_display_range`] decides, and says why for each) may
/// be used in any space. The display-range modes are defined on values in
/// `0..=1`:
/// `Screen` is unbounded above 1 and `Overlay`'s pivot at 0.5 means nothing
/// on scene-linear light, where a highlight is 8.0. So, by where their
/// values can go:
///
/// - **Refused** by name in the linear spaces (`LinearWorking`, `Encoded {
///   LinearSrgb }`, `Encoded { LinearPixlRgb }`), where values exceed 1 by
///   design.
/// - **On PQ's scale** in an SDR `Encoded` space of an HDR pipeline that has
///   headroom (the master, a PQ/HLG source graded with `hdr`, an `Expand`;
///   Pass 77), where everything above 1.0 is a highlight rather than an
///   accident: each channel's linear light, in the space's primaries, is
///   read as `PQ⁻¹(v × white) / PQ⁻¹(peak)` — the effects' tone scale, to
///   1000 cd/m² in the master and to the stated peak otherwise — the
///   formula runs there, and the result goes back. A channel past the peak
///   or below 0 is clamped into `0..=1` and counted, as below. A caller's
///   profile names no primaries, and is refused there.
/// - **Allowed** in `Encoded { Rec2100Pq | Rec2100Hlg }`: the signal is
///   `0..=1` by construction.
/// - **Clamped and counted** in an SDR `Encoded` space of an SDR pipeline.
///   No encoding clips on the way in, so an earlier stage (an exposure in
///   `LinearWorking`, say) can still leave a value outside `0..=1`; both of
///   the formula's inputs are clamped to `0..=1` there, and every clamped
///   sample of a pixel the layer reaches (`w > 0`) is counted in
///   `GradeReport::clamped_samples`.
///
/// The full Photoshop layer-blend set (PhotoCraft's `crates/color/src/blend.rs`
/// menu order, formulas from the public W3C/PDF definitions with Photoshop's
/// variants), in menu order. `Add` is Photoshop's **Linear Dodge (Add)** under
/// the name earlier PIXL presets already carry; its PSD key is `lddg`.
/// `Dissolve` is not a per-channel formula: it selects the source at a pixel
/// when [`dissolve_fraction`] of the pixel's index is below the pixel's weight
/// (opacity × mask × alpha) and the backdrop otherwise — deterministic, and
/// the same at any thread count. The six whole-colour modes
/// ([`BlendMode::Hue`]…[`BlendMode::LighterColour`]) have no per-channel form;
/// [`BlendMode::apply`] returns the source for them and the caller runs
/// [`BlendMode::apply_rgb`] instead (refused on a one-channel image).
///
/// Paint.NET-only modes PhotoCraft also carries (Reflect, Glow, Negation, XOR)
/// are not Photoshop modes and are not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum BlendMode {
    /// The layer's result, unchanged.
    Normal,
    /// The result at a hashed fraction of pixels, set by the weight.
    Dissolve,
    /// The lesser of the two, per channel.
    Darken,
    /// The product: darkens at and below white.
    Multiply,
    /// Darkens by dividing the inverse; values in `0..=1`.
    ColourBurn,
    /// `a + b − 1`, held at 0 from below.
    LinearBurn,
    /// Whichever whole colour is darker.
    DarkerColour,
    /// The greater of the two, per channel.
    Lighten,
    /// The inverse of the product of the inverses; values in `0..=1`.
    Screen,
    /// Brightens by dividing by the inverse; values in `0..=1`.
    ColourDodge,
    /// Linear Dodge (Add): `a + b`, unbounded above 1 like [`BlendMode::Multiply`]'s
    /// partner modes — defined at any range, never clamped by the formula.
    Add,
    /// Whichever whole colour is lighter.
    LighterColour,
    /// Multiply or screen, chosen by the input; values in `0..=1`.
    Overlay,
    /// The W3C soft light; values in `0..=1`.
    SoftLight,
    /// Overlay with input and result swapped; values in `0..=1`.
    HardLight,
    /// Colour burn or dodge, chosen by the result; values in `0..=1`.
    VividLight,
    /// `a + 2b − 1`, clamped to `0..=1`.
    LinearLight,
    /// Darken or lighten, chosen by the result; values in `0..=1`.
    PinLight,
    /// Each channel to 0 or 1; values in `0..=1`.
    HardMix,
    /// The absolute difference.
    Difference,
    /// Difference with lower contrast; values in `0..=1`.
    Exclusion,
    /// Input less result, held at 0 from below.
    Subtract,
    /// Input over result, at most 1.
    Divide,
    /// The result's hue on the input's saturation and luminance.
    Hue,
    /// The result's saturation on the input's hue and luminance.
    Saturation,
    /// The result's hue and saturation on the input's luminance.
    Colour,
    /// The result's luminance on the input's hue and saturation.
    Luminosity,
}

/// Dissolve's per-pixel fraction in `0..=1`: SplitMix64 of the pixel index,
/// so a dissolve is bit-identical at any thread count and any run split (the
/// caller knows each pixel's index). A pixel takes the source when its
/// fraction is below its weight.
#[inline]
pub(crate) fn dissolve_fraction(pixel: u64) -> f32 {
    let mut z = pixel.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 40) as f32 / (1u32 << 24) as f32
}

/// Photoshop's layer modes in menu order — the rows of the table every
/// caller of [`BlendMode::apply`]/[`BlendMode::apply_rgb`] and of PSD
/// import/export reads.
pub const BLEND_MODES: [BlendMode; 27] = [
    BlendMode::Normal,
    BlendMode::Dissolve,
    BlendMode::Darken,
    BlendMode::Multiply,
    BlendMode::ColourBurn,
    BlendMode::LinearBurn,
    BlendMode::DarkerColour,
    BlendMode::Lighten,
    BlendMode::Screen,
    BlendMode::ColourDodge,
    BlendMode::Add,
    BlendMode::LighterColour,
    BlendMode::Overlay,
    BlendMode::SoftLight,
    BlendMode::HardLight,
    BlendMode::VividLight,
    BlendMode::LinearLight,
    BlendMode::PinLight,
    BlendMode::HardMix,
    BlendMode::Difference,
    BlendMode::Exclusion,
    BlendMode::Subtract,
    BlendMode::Divide,
    BlendMode::Hue,
    BlendMode::Saturation,
    BlendMode::Colour,
    BlendMode::Luminosity,
];

impl BlendMode {
    /// The mode's name in words ("colour burn"), as error and report
    /// lines state it.
    pub fn name(self) -> &'static str {
        match self {
            BlendMode::Normal => "normal",
            BlendMode::Dissolve => "dissolve",
            BlendMode::Darken => "darken",
            BlendMode::Multiply => "multiply",
            BlendMode::ColourBurn => "colour burn",
            BlendMode::LinearBurn => "linear burn",
            BlendMode::DarkerColour => "darker colour",
            BlendMode::Lighten => "lighten",
            BlendMode::Screen => "screen",
            BlendMode::ColourDodge => "colour dodge",
            BlendMode::Add => "add",
            BlendMode::LighterColour => "lighter colour",
            BlendMode::Overlay => "overlay",
            BlendMode::SoftLight => "soft light",
            BlendMode::HardLight => "hard light",
            BlendMode::VividLight => "vivid light",
            BlendMode::LinearLight => "linear light",
            BlendMode::PinLight => "pin light",
            BlendMode::HardMix => "hard mix",
            BlendMode::Difference => "difference",
            BlendMode::Exclusion => "exclusion",
            BlendMode::Subtract => "subtract",
            BlendMode::Divide => "divide",
            BlendMode::Hue => "hue",
            BlendMode::Saturation => "saturation",
            BlendMode::Colour => "colour",
            BlendMode::Luminosity => "luminosity",
        }
    }

    /// Whether the formula is only meaningful on display-referred values in
    /// `0..=1`: the original four plus every mode whose public definition is
    /// on that range (burn/dodge and their light partners, the whole-colour
    /// modes, exclusion). The rest — darken/multiply family, add, difference,
    /// subtract, divide, darker/lighter colour, dissolve — are defined at any
    /// range and run in linear light like the original six.
    pub(crate) fn needs_display_range(self) -> bool {
        matches!(
            self,
            BlendMode::Screen
                | BlendMode::Overlay
                | BlendMode::HardLight
                | BlendMode::SoftLight
                | BlendMode::ColourBurn
                | BlendMode::ColourDodge
                | BlendMode::VividLight
                | BlendMode::LinearLight
                | BlendMode::PinLight
                | BlendMode::HardMix
                | BlendMode::Exclusion
                | BlendMode::Hue
                | BlendMode::Saturation
                | BlendMode::Colour
                | BlendMode::Luminosity
        )
    }

    /// Whether the mode blends a whole colour, not each channel on its own:
    /// it needs three channels and [`BlendMode::apply_rgb`].
    pub(crate) fn is_nonseparable(self) -> bool {
        matches!(
            self,
            BlendMode::Hue
                | BlendMode::Saturation
                | BlendMode::Colour
                | BlendMode::Luminosity
                | BlendMode::DarkerColour
                | BlendMode::LighterColour
        )
    }

    /// The PSD four-character blend key. Every mode here has one.
    pub fn psd_key(self) -> [u8; 4] {
        *match self {
            BlendMode::Normal => b"norm",
            BlendMode::Dissolve => b"diss",
            BlendMode::Darken => b"dark",
            BlendMode::Multiply => b"mul ",
            BlendMode::ColourBurn => b"idiv",
            BlendMode::LinearBurn => b"lbrn",
            BlendMode::DarkerColour => b"dkCl",
            BlendMode::Lighten => b"lite",
            BlendMode::Screen => b"scrn",
            BlendMode::ColourDodge => b"div ",
            BlendMode::Add => b"lddg",
            BlendMode::LighterColour => b"lgCl",
            BlendMode::Overlay => b"over",
            BlendMode::SoftLight => b"sLit",
            BlendMode::HardLight => b"hLit",
            BlendMode::VividLight => b"vLit",
            BlendMode::LinearLight => b"lLit",
            BlendMode::PinLight => b"pLit",
            BlendMode::HardMix => b"hMix",
            BlendMode::Difference => b"diff",
            BlendMode::Exclusion => b"smud",
            BlendMode::Subtract => b"fsub",
            BlendMode::Divide => b"fdiv",
            BlendMode::Hue => b"hue ",
            BlendMode::Saturation => b"sat ",
            BlendMode::Colour => b"colr",
            BlendMode::Luminosity => b"lum ",
        }
    }

    /// The mode a PSD blend key names, or `None` for a key PSD does not use
    /// for layers (the caller refuses it by the key's field).
    pub fn from_psd_key(key: [u8; 4]) -> Option<BlendMode> {
        BLEND_MODES.iter().copied().find(|m| m.psd_key() == key)
    }

    /// The separable formula for one channel, `a` the backdrop and `b` the
    /// source. Whole-colour modes and `Dissolve` return `b` here — their
    /// caller handles them whole (see the enum's documentation).
    #[inline]
    pub(crate) fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            BlendMode::Normal | BlendMode::Dissolve => b,
            BlendMode::Multiply => a * b,
            BlendMode::Add => a + b,
            BlendMode::Darken => a.min(b),
            BlendMode::Lighten => a.max(b),
            BlendMode::Difference => (a - b).abs(),
            BlendMode::Screen => 1.0 - (1.0 - a) * (1.0 - b),
            BlendMode::Overlay => hard_light(b, a),
            BlendMode::HardLight => hard_light(a, b),
            BlendMode::SoftLight => soft_light(a, b),
            BlendMode::ColourBurn => color_burn(a, b),
            BlendMode::LinearBurn => (a + b - 1.0).max(0.0),
            BlendMode::ColourDodge => color_dodge(a, b),
            BlendMode::VividLight if b <= 0.0 => 0.0,
            BlendMode::VividLight if b >= 1.0 => 1.0,
            BlendMode::VividLight if b <= 0.5 => color_burn(a, 2.0 * b),
            BlendMode::VividLight => color_dodge(a, 2.0 * (b - 0.5)),
            BlendMode::LinearLight => (a + 2.0 * b - 1.0).clamp(0.0, 1.0),
            BlendMode::PinLight if b <= 0.5 => a.min(2.0 * b),
            BlendMode::PinLight => a.max(2.0 * b - 1.0),
            BlendMode::HardMix => {
                if vivid_light(a, b) >= 0.5 - 1e-6 {
                    1.0
                } else {
                    0.0
                }
            }
            BlendMode::Exclusion => a + b - 2.0 * a * b,
            BlendMode::Subtract => (a - b).max(0.0),
            BlendMode::Divide => {
                if b <= 0.0 {
                    if a <= 0.0 { 0.0 } else { 1.0 }
                } else {
                    (a / b).min(1.0)
                }
            }
            BlendMode::Hue
            | BlendMode::Saturation
            | BlendMode::Colour
            | BlendMode::Luminosity
            | BlendMode::DarkerColour
            | BlendMode::LighterColour => b,
        }
    }

    /// The whole-colour formula for one pixel, `a` the backdrop and `b` the
    /// source: the six non-separable modes by luminosity/saturation surgery
    /// (W3C Compositing §11 with Photoshop's grey point), the rest channel
    /// by channel.
    #[inline]
    pub(crate) fn apply_rgb(self, a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        match self {
            BlendMode::Hue => set_lum(set_sat(b, sat(a)), lum(a)),
            BlendMode::Saturation => set_lum(set_sat(a, sat(b)), lum(a)),
            BlendMode::Colour => set_lum(b, lum(a)),
            BlendMode::Luminosity => set_lum(a, lum(b)),
            BlendMode::DarkerColour => {
                if lum(b) < lum(a) {
                    b
                } else {
                    a
                }
            }
            BlendMode::LighterColour => {
                if lum(b) > lum(a) {
                    b
                } else {
                    a
                }
            }
            m => [
                m.apply(a[0], b[0]),
                m.apply(a[1], b[1]),
                m.apply(a[2], b[2]),
            ],
        }
    }
}

/// Vivid Light, the value Hard Mix thresholds (with its saturation edges
/// guarded exactly as in PhotoCraft's measurement of Photoshop).
#[inline]
fn vivid_light(a: f32, b: f32) -> f32 {
    const EDGE: f32 = 1e-4;
    if b <= 0.5 {
        if a >= 1.0 - EDGE {
            1.0
        } else if b <= 0.0 {
            0.0
        } else {
            1.0 - ((1.0 - a) / (2.0 * b)).min(1.0)
        }
    } else if a <= EDGE {
        0.0
    } else if b >= 1.0 {
        1.0
    } else {
        (a / (2.0 * (1.0 - b))).min(1.0)
    }
}

#[inline]
fn color_burn(a: f32, b: f32) -> f32 {
    if a >= 1.0 {
        1.0
    } else if b <= 0.0 {
        0.0
    } else {
        1.0 - ((1.0 - a) / b).min(1.0)
    }
}

#[inline]
fn color_dodge(a: f32, b: f32) -> f32 {
    if a <= 0.0 {
        0.0
    } else if b >= 1.0 {
        1.0
    } else {
        (a / (1.0 - b)).min(1.0)
    }
}

/// W3C luminosity: `0.3R + 0.59G + 0.11B`, the weights the whole-colour modes
/// are defined with (not the working space's luma — the modes name these).
#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

/// `c` rescaled to saturation `s`, channel order kept and the minimum at 0.
fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mut idx = [0usize, 1, 2];
    idx.sort_by(|&a, &b| c[a].total_cmp(&c[b]));
    let mut out = [0.0f32; 3];
    if c[idx[2]] > c[idx[0]] {
        out[idx[1]] = (c[idx[1]] - c[idx[0]]) * s / (c[idx[2]] - c[idx[0]]);
        out[idx[2]] = s;
    }
    out
}

/// `c` with its luminosity moved to `l`, clipped back into `0..=1` towards
/// its grey (W3C ClipColor). Inputs outside `0..=1` have been clamped by the
/// display-range plumbing before this runs; the guards keep a stray value
/// from turning the colour inside out.
fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    let moved = [c[0] + d, c[1] + d, c[2] + d];
    let lum_moved = lum(moved);
    let (n, x) = (
        moved[0].min(moved[1]).min(moved[2]),
        moved[0].max(moved[1]).max(moved[2]),
    );
    let mut out = moved;
    if n < 0.0 {
        let den = lum_moved - n;
        for v in &mut out {
            *v = if lum_moved > 0.0 && den > 0.0 {
                lum_moved + (*v - lum_moved) * lum_moved / den
            } else {
                lum_moved
            };
        }
    }
    if x > 1.0 {
        let den = x - lum_moved;
        for v in &mut out {
            *v = if lum_moved < 1.0 && den > 0.0 {
                lum_moved + (*v - lum_moved) * (1.0 - lum_moved) / den
            } else {
                lum_moved
            };
        }
    }
    out
}

/// `HardLight(a, b)` = `Overlay(b, a)`: the one formula, written once.
#[inline]
fn hard_light(a: f32, b: f32) -> f32 {
    if b <= 0.5 {
        2.0 * a * b
    } else {
        1.0 - 2.0 * (1.0 - a) * (1.0 - b)
    }
}

/// W3C Compositing and Blending Level 1, § 11.4, verbatim.
#[inline]
fn soft_light(a: f32, b: f32) -> f32 {
    if b <= 0.5 {
        a - (1.0 - 2.0 * b) * a * (1.0 - a)
    } else {
        let d = if a <= 0.25 {
            ((16.0 * a - 12.0) * a + 4.0) * a
        } else {
            a.sqrt()
        };
        a + (2.0 * b - 1.0) * (d - a)
    }
}

/// One space and the operations to run in it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradeStage {
    /// Where the operations run and in which encoding.
    pub space: GradeSpace,
    /// Run in order. Order is not commutative: a LUT after a curve is not a
    /// curve after a LUT.
    pub ops: Vec<GradeOp>,
}

/// Where a stage's operations run.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum GradeSpace {
    /// PIXL's own working space: scene-linear PixlRGB, D65 (Pass 78; its
    /// primaries enclose every visible colour, so no real colour is negative
    /// here). No transform at all — the cheapest stage, and the right place
    /// for exposure, white balance and anything else that is physics rather
    /// than perception. Values may exceed 1.0 here; nothing is clipped until
    /// the output. A per-channel edit can push a pixel past every colour, to
    /// a mixture of the primaries no light makes.
    LinearWorking,
    /// A space the caller names, entered and left with the stated intent —
    /// analytically for the RGB spaces PIXL defines (bit-identical to Little
    /// CMS's own float pipeline), through Little CMS for a caller's profile.
    /// Where display-referred work belongs: `.cube` LUTs, tone curves and the
    /// Lightroom-style panels are all defined on encoded values, and `Srgb` is
    /// the usual choice. Nothing is clipped on the way in: the parametric
    /// curves are unbounded above, the pure-gamma spaces send a negative to 0,
    /// and sRGB and Display P3 carry one through their linear toe; the output
    /// clips.
    ///
    /// A log space (`AcesCct`, `DavinciIntermediate`, `PixlLog`; E73) is
    /// entered and left by its published formulas (`src/color/log.rs`; no
    /// profile, so `intent` and `black_point_compensation` change nothing
    /// there). It is where a colourist's tools behave as they expect:
    /// [`LogWheels`], and `Primary`'s contrast about a log pivot (ACEScct's
    /// 18% grey is 0.4135884). It is neither linear nor display-referred:
    /// a curve may place points above 1, `WhiteBalance` is refused (no
    /// linear light), and so are the formulas defined on `0..=1` (a
    /// parametric curve, a paint-overlay vignette, the display-range blend
    /// modes).
    Encoded {
        /// The colour space the stage's values are encoded in.
        space: ColourSpaceRef,
        /// How the stage is entered and left; no effect on a log space.
        intent: RenderingIntent,
        /// Black point compensation on entry and exit; no effect on a log space.
        black_point_compensation: bool,
    },
}

impl GradeSpace {
    /// The space in words, as reports and errors state it.
    pub fn name(&self) -> String {
        match self {
            GradeSpace::LinearWorking => "linear PixlRGB (working space)".to_string(),
            GradeSpace::Encoded { space, .. } => match crate::color::log::LogCurve::of(space) {
                // A log space names its primaries, white and curve in the
                // report: it has no profile to say so.
                Some(curve) => curve.describe().to_string(),
                None => space.name().to_string(),
            },
        }
    }

    /// Whether values here are display-referred — an encoding whose white is
    /// 1.0, which is what the `0..=1` blend formulas and the display-range
    /// curves assume. The linear spaces are proportional to light, and a
    /// highlight there is well above 1. No space *clips* on the way in (see
    /// `cms::SpaceMove`), so a display-referred space can still receive a
    /// stray value outside `0..=1`; what happens to one is stated where it
    /// matters (on [`BlendMode`] and [`Curves`]).
    ///
    /// A log space (E73) is neither: its values are scene-referred, white
    /// is not 1.0 (ACEScct's is 0.555) and a highlight runs past 1.
    pub(crate) fn is_display_referred(&self) -> bool {
        !self.is_linear_light() && !self.is_log()
    }

    /// Whether values here are linear light: the linear RGB spaces and
    /// linear Display P3 (which [`Self::is_linear_rgb`] leaves out, as the
    /// adaptation always has).
    pub(crate) fn is_linear_light(&self) -> bool {
        self.is_linear_rgb()
            || matches!(
                self,
                GradeSpace::Encoded {
                    space: ColourSpaceRef::LinearDisplayP3,
                    ..
                }
            )
    }

    /// Whether this is a log grading space (`Encoded { AcesCct |
    /// DavinciIntermediate | PixlLog }`, E73).
    pub(crate) fn is_log(&self) -> bool {
        matches!(self, GradeSpace::Encoded { space, .. } if space.is_log())
    }

    /// What a space that is not display-referred carries, in words, for a
    /// refusal of a display-range formula there.
    pub(crate) fn not_display_range(&self) -> &'static str {
        if self.is_log() {
            "is a log encoding, whose white is not 1.0 and whose highlights run past 1"
        } else {
            "carries linear light where a highlight is well above 1"
        }
    }

    /// Whether values in this space are proportional to light, with known RGB
    /// primaries — what a chromatic adaptation needs.
    pub(crate) fn is_linear_rgb(&self) -> bool {
        match self {
            GradeSpace::LinearWorking => true,
            GradeSpace::Encoded { space, .. } => matches!(
                space,
                ColourSpaceRef::LinearSrgb | ColourSpaceRef::LinearPixlRgb
            ),
        }
    }
}

/// What a [`GradeOp::Lut`] does with an input outside its table's domain.
///
/// With `D` the table's `DOMAIN_MAX` per axis and `T` the table:
///
/// ```text
/// Clamp          T(clamp(v, DOMAIN_MIN, D))                 per sample
/// ScaleHeadroom  T(v / m) × m,  m = max(1, max_c v_c / D_c)  per pixel
/// ExtendSlope    the edge cell's interpolant, continued      per sample
/// ```
///
/// - `Clamp` gives a value above the domain the table's value at its top,
///   so an HDR highlight comes out flat at the table's white. Every clamp is
///   counted in `GradeReport::clamped_samples`.
/// - `ScaleHeadroom` brings a pixel that is above the domain down until its
///   largest channel reaches the top, looks the table up there, and scales
///   the answer back up by the same factor. The channels keep their ratios,
///   so the hue is kept and the headroom survives, and at `m = 1` it is the
///   table itself, so it is continuous at white. It suits a look built for
///   display-referred values. It needs a domain whose top is above 0. A
///   value below the domain is still clamped and counted.
/// - `ExtendSlope` lets the cell at the domain's edge go on: linearly along
///   a shaper's last (or first) segment, and along the edge cell's
///   tetrahedral interpolant for a cube, which stays continuous and keeps a
///   neutral neutral. A steep last segment runs a long way, which is the
///   point and the risk.
///
/// The report line counts the pixels scaled or the samples extended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum OutOfDomain {
    /// Hold the input to the domain; every clamp is counted.
    Clamp,
    /// Scale the pixel into the domain, look up, and scale back.
    ScaleHeadroom,
    /// Continue the slope of the table's edge cell.
    ExtendSlope,
}

impl OutOfDomain {
    pub(crate) fn name(self) -> &'static str {
        match self {
            OutOfDomain::Clamp => "clamp",
            OutOfDomain::ScaleHeadroom => "scale headroom",
            OutOfDomain::ExtendSlope => "extend slope",
        }
    }
}

/// One operation. The variants are the op set; the maths is on each type.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum GradeOp {
    /// A `.cube` lookup table, 3D (tetrahedral interpolation) or 1D (linear).
    /// `amount` blends: `out = src + amount × (lut(src) − src)`, `0.0..=1.0`.
    /// Above 1 is extrapolation and is refused. What an input outside the
    /// table's domain (its `DOMAIN_MIN`/`DOMAIN_MAX`, usually `0..=1`) gets
    /// is `out_of_domain`, stated every time: a LUT built for `0..=1` meets
    /// values above 1 in a linear stage and in an HDR pipeline's headroom,
    /// and no one answer is right for every table.
    Lut {
        /// The table, read at plan time.
        lut: LutRef,
        /// The blend with the input, `0.0..=1.0`; refused outside it.
        amount: f32,
        /// What an input outside the table's domain gets.
        out_of_domain: OutOfDomain,
    },
    /// A primary correction over the whole frame.
    Primary(Primary),
    /// 0.21.0 (E78): one lift/gamma/gain moving luminance alone, mixed with
    /// its per-channel application — a grading panel's master (Y) ring and
    /// its luminance mix. Place it beside the `Primary` it belongs with.
    LumaPrimary(LumaPrimary),
    /// Key a region by hue, saturation and/or luma, then apply a correction
    /// through the resulting mask. A qualifier only *selects*; the correction is
    /// what it selects for.
    ///
    /// This is also a RAW converter's **Point Color**, built by the host: the
    /// sampled colour's HSV hue, saturation and value (in the stage's space)
    /// are the three bands' `centre`s; its Range slider and the per-axis
    /// refine sliders are the bands' `width` and `softness` — the host's
    /// mapping from its own slider units, which the engine does not guess;
    /// and the Hue, Saturation and Luminance shifts are the correction's
    /// `hue_shift`, `saturation` and `exposure`. For a correction a
    /// `Primary` cannot express (HSL bands, curves, a LUT), use the same
    /// `HslKey` as a `MaskShape::Range` in a `GradeOp::Masked` group.
    /// `qualifier_coverage` reports what the key found, so a sampled colour
    /// that selected nothing can be told from one that worked.
    Qualifier {
        /// Which pixels the correction applies to.
        key: HslKey,
        /// The correction applied through the key's mask.
        correction: Primary,
        /// Pass 94a: the correction smoothed where the picture is flat;
        /// `None` is the op as it always ran.
        smoothing: Option<AdjustmentSmoothing>,
    },
    /// Lightroom-style tonal bands: highlights, shadows, whites, blacks.
    Tone(Tone),
    /// A chromatic adaptation — the "temperature / tint" sliders — done as
    /// physics, so it needs a linear-light stage.
    WhiteBalance(WhiteBalance),
    /// 0.21.0 (E75): the same temperature and tint as a per-channel gain on
    /// the stage's values as they stand — a grading panel's Temp/Tint, which
    /// sits with the primaries after the display transform. Any stage whose
    /// primaries PIXL knows.
    GainBalance(GainBalance),
    /// Saturation weighted toward the least saturated pixels, with optional
    /// skin protection.
    Vibrance(Vibrance),
    /// Master, per-channel and hue/saturation curves as control points.
    Curves(Curves),
    /// The region curve: four tonal sliders over three split points, built
    /// into one monotone master curve.
    ParametricCurve(ParametricCurve),
    /// Lightroom's HSL panel: eight fixed hue bands, each with a hue,
    /// saturation and luminance adjustment.
    HslBands(HslBands),
    /// A perceptual HSL (Pass 82): the same eight bands and sliders, in
    /// ICtCp, each band centred on its named hue as the eye sees it and
    /// each slider scaled so a step is the same visible change in every
    /// band ([`perceptual`](crate::color::perceptual)). Per pixel: the
    /// stage's value to linear light, then ICtCp (white at 203 cd/m²); hue
    /// `h` and chroma `C` from Ct, Cp; the bands blended periodically and
    /// piecewise-linearly in `h`, weighted by a smoothstep of `C` up to
    /// `CHROMA_FULL` so neutrals are untouched; `h += hue`, `C ×= 1 +
    /// saturation × scale`, `I` moved as linear light `× 2^(luminance ×
    /// scale)`; back to the stage's space. Pointwise; every identity
    /// returns before it allocates; refused on grey. A colour pushed out of
    /// the visible range is the guard's in the master; elsewhere it is
    /// written as computed. `HslBands` stays as it was, for saved presets.
    PerceptualHsl(HslBands),
    /// ASC CDL: slope, offset, power and saturation, as the ASC specifies.
    Cdl(Cdl),
    /// Wavelet noise reduction with separate luminance and colour strength,
    /// the four sliders of a RAW converter's Detail panel.
    Denoise(Denoise),
    /// Capture sharpening on the stage's luminance, with the four knobs of a
    /// RAW converter's Detail panel.
    Sharpen(Sharpen),
    /// Edge-aware local contrast at a caller-named scale: "clarity" at a
    /// coarse radius, "texture" at a fine one.
    LocalContrast(LocalContrast),
    /// Haze removal (or addition) by the dark-channel prior.
    Dehaze(Dehaze),
    /// A vignette placed by the caller in frame coordinates, so a host can
    /// centre it on its crop ("post-crop vignetting").
    Vignette(Vignette),
    /// Reproducible film grain, seeded by the caller.
    Grain(Grain),
    /// E41: film halation — a coloured glow spread around the highlights
    /// ([`Halation`]; the maths in `src/color/glow.rs`).
    Halation(Halation),
    /// E42: bloom or diffusion — a blurred copy of the picture (or of its
    /// highlights only) mixed or added back ([`Bloom`]; the same kernel as
    /// [`Halation`]).
    Bloom(Bloom),
    /// E44: subtractive colour density — a colour darkened in proportion to
    /// its chroma, per hue band ([`Density`]; the maths in
    /// `src/color/perceptual.rs`).
    Density(Density),
    /// Photoshop's Levels: an input black point, white point and midtone
    /// gamma, per channel ([`Levels`]).
    Levels(Levels),
    /// Photoshop's Threshold: luminance at or above the level becomes white,
    /// below it black ([`Threshold`]).
    Threshold(Threshold),
    /// Photoshop's Posterize: each channel quantised to a stated number of
    /// evenly spaced steps ([`Posterize`]).
    Posterize(Posterize),
    /// Photoshop's Gradient Map: luminance mapped through a caller-stated
    /// colour gradient ([`GradientMap`]).
    GradientMap(GradientMap),
    /// Photoshop's Selective Color: per-family cyan/magenta/yellow/black
    /// adjustments in CMYK ([`SelectiveColour`]; PIXL's stated weights are on
    /// the type).
    SelectiveColour(SelectiveColour),
    /// A separable Gaussian blur in pixels ([`GaussianBlur`]; the maths in
    /// `src/color/detail.rs`).
    GaussianBlur(GaussianBlur),
    /// Photoshop's Motion Blur: a straight-line average of taps along an
    /// angle ([`MotionBlur`]; the maths in `src/color/detail.rs`).
    MotionBlur(MotionBlur),
    /// Photoshop's High Pass: the detail above a Gaussian blur, on a grey
    /// pedestal ([`HighPass`]; the maths in `src/color/detail.rs`).
    HighPass(HighPass),
    /// Three-way colour grading: shadow, midtone and highlight wheels plus a
    /// global one.
    ColourGrade(ColourGrade),
    /// Log wheels (E74): shadow, midtone, highlight and offset RGB
    /// offsets, the ranges split by a caller-stated low and high, in a
    /// partition of unity so equal wheels are an offset. Defined on encoded
    /// values; meant for a log stage.
    LogWheels(LogWheels),
    /// A 3 × 3 matrix over the stage's channels — the channel mixer, and the
    /// primaries of a calibration panel.
    ChannelMixer(ChannelMixer),
    /// Purple and green fringes along high-contrast edges (longitudinal
    /// chromatic aberration) pulled toward grey.
    Defringe(Defringe),
    /// Add light of a named colour: `v + amount × c`. Where it lands is a
    /// mask's job (a layer's, or a `Masked` group's).
    AddColour(AddColour),
    /// Every sample set to a named colour — for a layer's blend to
    /// composite (a Multiply filter, a Screen wash, a Soft-light tint), or a
    /// `Masked` group to paint through its mask.
    Fill(Fill),
    /// Run `ops` through `mask`, inside this stage, on this stage's values:
    ///
    /// ```text
    /// v = v + opacity × mask × (ops(v) − v)
    /// ```
    ///
    /// The mask is evaluated on the values as the group *begins*, not as it
    /// ends — the same rule a layer's mask follows — and a key reads them in
    /// the space its mask names. The composite is always `Normal`;
    /// a group inside a stage is a local adjustment, and a blend mode belongs
    /// to the layer that owns the whole result.
    ///
    /// A masked group may not contain another. Nest by using a second layer:
    /// that bound is what keeps the executor to one scratch buffer, and it is
    /// refused by name.
    Masked {
        /// Where `ops` apply, and how strongly.
        mask: Mask,
        /// `0.0..=1.0`. `0.0` is the identity and `ops` are not run.
        opacity: f32,
        /// At least one, and none of them another `Masked`.
        ops: Vec<GradeOp>,
    },
}

/// Light of a named colour added to the stage's values:
///
/// ```text
/// v_c = v_c + amount × c_c        every channel
/// ```
///
/// `c` is `colour` as stated in `space`, moved once at plan time into the
/// stage's space (out of `space` into the linear working space, relative
/// colorimetric without black point compensation, then into the stage's
/// space exactly as the stage enters it) — "orange" is different numbers in
/// sRGB and in scene-linear PixlRGB, so `space` is required. A colour
/// outside the stage's gamut keeps its negative component there (float,
/// unclamped; the output clips, as everywhere).
///
/// **The stage decides what adding means.** In `LinearWorking` it is adding
/// light — physically right, unbounded above (it clips at an SDR egress,
/// and is headroom an HDR egress measures). In an `Encoded` stage it adds to
/// code values: a lift toward the colour that raises the blacks as much as
/// the whites.
///
/// **Where it lands is the mask's job.** The op covers the whole buffer its
/// stage runs on; a layer's mask or a `Masked` group places it, and their
/// composite `v + w × ((v + a c) − v) = v + w a c` scales it by coverage, so
/// a pixel the mask leaves out stays bit-identical.
///
/// **Neutralising a cast by adding its complement** is this op's own use:
/// skin that reads too red, `(R, G, B)`, takes `c = (0, R − G, R − B)`
/// stated in a space where adding means what the stage's adding means — the
/// stage's own space for an `Encoded` stage, `LinearSrgb` for `LinearWorking`
/// (a matrix away, and a matrix carries neutral to neutral). A complement
/// worked out on sRGB code values and added in `LinearWorking` does not
/// neutralise: the curve is not additive. The engine adds what it is given
/// and never derives the complement. Added light is light: the report line
/// states the luminance it adds (`amount × Y(c)`, the stage's luma weights).
///
/// `amount` is linear, `≥ 0`, with no upper bound. Refused: a negative or
/// non-finite component or amount (a negative colour is not light — taking
/// colour away is the subtractive operations' job), a colour whose
/// components differ on a single-channel image, and a `space` of
/// `Rec2100Pq`/`Rec2100Hlg` outside an HDR pipeline. `amount` `0` (or a
/// black colour) is the identity.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AddColour {
    /// The light's colour, as stated in `space`; each component finite, at least 0.
    pub colour: Rgb,
    /// The colour space `colour` is stated in.
    pub space: crate::color::ColourSpaceRef,
    /// Linear multiplier on `colour`, finite and at least 0; 0 adds nothing.
    pub amount: f32,
}

/// Every sample of the stage set to `colour`, stated in `space` and moved into
/// the stage's space as [`AddColour`]'s colour is. On its own it paints; under
/// a layer's [`Blend`] it is the other input of the blend — `Multiply` a
/// coloured filter, `Screen` a wash of light, `Overlay`/`SoftLight` a tint,
/// `Add` the same as [`AddColour`] at amount 1 — and in a `Masked` group it
/// paints through the mask at its coverage. Refused as `AddColour`'s colour
/// is (negative or non-finite, not neutral on one channel, an HDR space
/// outside an HDR pipeline).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Fill {
    /// The colour written, as stated in `space`; each component finite, at least 0.
    pub colour: Rgb,
    /// The colour space `colour` is stated in.
    pub space: crate::color::ColourSpaceRef,
}

/// Longitudinal chromatic aberration taken out: the purple and green
/// fringes a lens draws along high-contrast edges, pulled toward grey.
///
/// Per pixel, in the stage's space, with `L` its luminance (the stage's luma
/// weights) and the edge weight of [`crate::color::mask::EdgeKey`]:
///
/// ```text
/// E   = smoothstep(edges.low, edges.high, √(2π) σ |∇ (G_σ ∗ L)|)
/// H_p = the purple band's weight at the pixel's HSV hue, 0 for a neutral
/// H_g = the green band's
/// d   = E × max(purple.amount × H_p, green.amount × H_g)
/// v_c = L + (1 − d) × (v_c − L)                   every channel
/// ```
///
/// So a fringe pixel keeps its luminance and loses `d` of its chroma; a
/// pixel off every edge, or outside both bands, keeps every sample
/// bit-identical (the change is skipped where `d` is 0). The bands are
/// [`KeyBand`]s on hue in degrees: Lightroom's purple hue slider is about
/// 270–330°, its green about 80–150°. The edge key reads neighbours, so a
/// region renders it exactly once its margin reaches `⌈3σ⌉ + 1` pixels; it
/// measures on the stage's values as the op begins. Refused on a
/// single-channel image. Both amounts `0` is the identity.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Defringe {
    /// The purple fringe's hues and how much chroma goes.
    pub purple: FringeBand,
    /// The green fringe's hues and how much chroma goes.
    pub green: FringeBand,
    /// Which edges count: a fringe is only taken out along them.
    pub edges: crate::color::mask::EdgeKey,
}

/// One fringe colour: which hues, and how much of their chroma goes.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FringeBand {
    /// HSV hue, degrees, wrapping.
    pub hue: KeyBand,
    /// `0.0..=1.0`: the fraction of a fully keyed pixel's chroma removed.
    pub amount: f32,
}

impl Defringe {
    /// Both amounts 0: nothing changes.
    pub fn is_identity(&self) -> bool {
        self.purple.amount == 0.0 && self.green.amount == 0.0
    }
}

/// Where a LUT comes from. Read at plan time, before any pixel moves.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LutRef {
    /// A `.cube` file on disk. Read once, in `plan`; an unreadable path is an
    /// `Io` error before a single pixel is decoded into the working space.
    Path(String),
    /// The text of a `.cube` file, in memory.
    Cube(String),
}

/// A triple of per-channel values, a record rather than an array.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Rgb {
    /// The red channel; unit and range are those of the field holding the triple.
    pub r: f32,
    /// The green channel, in the same unit as `r`.
    pub g: f32,
    /// The blue channel, in the same unit as `r`.
    pub b: f32,
}

impl Rgb {
    /// All three channels 0.
    pub const ZERO: Rgb = Rgb {
        r: 0.0,
        g: 0.0,
        b: 0.0,
    };
    /// All three channels 1.
    pub const ONE: Rgb = Rgb {
        r: 1.0,
        g: 1.0,
        b: 1.0,
    };

    pub(crate) fn as_array(self) -> [f32; 3] {
        [self.r, self.g, self.b]
    }

    fn is_finite(self) -> bool {
        self.r.is_finite() && self.g.is_finite() && self.b.is_finite()
    }
}

/// A primary correction. The order is fixed, stated, and not commutative:
///
/// ```text
/// 1. exposure    v = v × 2^exposure
/// 2. lift/gain   v = lift_c + v × (gain_c − lift_c)        per channel
/// 3. gamma       v = max(v, 0)^(1 / gamma_c)               per channel
/// 4. contrast    v = pivot + (v − pivot) × contrast
/// 5. saturation  l = luma(v);  v = l + (v − l) × saturation
/// 6. hue_shift   rgb → hsv, h = (h + shift) mod 360, hsv → rgb
/// ```
///
/// Step 6 needs non-negative channels, which step 2 can produce below zero in
/// a linear space; that pixel is clamped to ≥ 0 first and the clamp is counted
/// in `GradeReport::clamped_samples`. `luma` uses the luminance weights of the
/// stage's space where PIXL knows them, and BT.709's for a caller-supplied ICC
/// profile — wrong for a wide-gamut profile, and noted in the report line.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Primary {
    /// In stops. Only means stops in a linear space; in an encoded space it is
    /// a plain multiplier of 2^exposure on the encoded value.
    pub exposure: f32,
    /// `0,0,0` is the identity.
    pub lift: Rgb,
    /// `1,1,1` is the identity; every component must be > 0.
    pub gamma: Rgb,
    /// `1,1,1` is the identity.
    pub gain: Rgb,
    /// `1.0` is the identity, about `contrast_pivot`.
    pub contrast: f32,
    /// 0.18 for scene-linear mid grey, ~0.435 for display-referred sRGB.
    pub contrast_pivot: f32,
    /// `1.0` is the identity, `0.0` is monochrome, above 1 over-saturates.
    pub saturation: f32,
    /// Degrees. `0.0` is the identity; 360 is too.
    pub hue_shift: f32,
}

/// One lift, gamma and gain on luminance (0.21.0, E78): a grading panel's
/// master (Y) ring, and its luminance mix. With `f` the transfer
///
/// ```text
/// f(v)  = lift + v × (gain − lift),  then  f(v)^(1 / gamma) where ≥ 0
/// ```
///
/// (exactly `Primary`'s steps 2 and 3, a negative value passing the gamma
/// unchanged, Pass 126b) and `y` the stage's luma of the pixel:
///
/// ```text
/// m_pc = f(v_c)                                   per channel
/// m_lr = f(0) + v_c × (f(y) − f(0)) / y           y > 0: luminance alone, hue and
///      = m_pc                                     saturation kept; y ≤ 0: per channel
/// v_c  = m_lr + (1 − mix) × (m_pc − m_lr)
/// ```
///
/// the same luminance move `Curves::refine_saturation` makes of a master
/// curve, with `y` held at 1e-6 where it is smaller (counted in
/// `clamped_samples`). `mix` 1 moves luminance alone; `mix` 0 is the
/// per-channel lift/gamma/gain, bit for bit the `Primary` with the same
/// value on each channel. On a single-channel image both are the same and
/// it runs per channel. `(0, 1, 1)` is the identity and touches no sample.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LumaPrimary {
    /// `0.0` is the identity.
    pub lift: f32,
    /// `1.0` is the identity; must be > 0.
    pub gamma: f32,
    /// `1.0` is the identity.
    pub gain: f32,
    /// `0.0..=1.0`: 1 luminance alone, 0 per channel.
    pub mix: f32,
}

impl LumaPrimary {
    pub(crate) fn is_identity(&self) -> bool {
        self.lift == 0.0 && self.gamma == 1.0 && self.gain == 1.0
    }

    /// `f`, with each step skipped at its identity as `Primary`'s are.
    #[inline]
    pub(crate) fn transfer(&self, v: f32) -> f32 {
        let mut v = v;
        if self.lift != 0.0 || self.gain != 1.0 {
            v = self.lift + v * (self.gain - self.lift);
        }
        if self.gamma != 1.0 && v >= 0.0 {
            v = v.powf(1.0 / self.gamma);
        }
        v
    }
}

impl Primary {
    /// Every knob at its identity value. A named constant, not a `Default`:
    /// the caller still writes it.
    pub const IDENTITY: Primary = Primary {
        exposure: 0.0,
        lift: Rgb::ZERO,
        gamma: Rgb::ONE,
        gain: Rgb::ONE,
        contrast: 1.0,
        contrast_pivot: 0.18,
        saturation: 1.0,
        hue_shift: 0.0,
    };

    /// Whether this correction touches hue or saturation — the two steps that
    /// have no meaning on a single-channel image.
    pub(crate) fn touches_chroma(&self) -> bool {
        self.saturation != 1.0 || self.hue_shift != 0.0
    }

    /// Whether every step is at its identity (a hue shift by a whole turn
    /// included), so the correction leaves a sample exactly where it was.
    pub(crate) fn is_identity(&self) -> bool {
        self.exposure == 0.0
            && self.lift == Rgb::ZERO
            && self.gain == Rgb::ONE
            && self.gamma == Rgb::ONE
            && self.contrast == 1.0
            && self.saturation == 1.0
            && self.hue_shift.rem_euclid(360.0) == 0.0
    }
}

/// A band on one axis of a key: full weight within `width / 2` of `centre`,
/// zero beyond `width / 2 + softness`, and a smoothstep between — one ramp
/// shape, documented, not a knob. A linear ramp has a first-derivative
/// discontinuity that shows as a contour in a smooth gradient.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct KeyBand {
    /// Middle of the band: degrees for hue (any finite value, wrapping),
    /// otherwise `0.0..=1.0`.
    pub centre: f32,
    /// Full-weight span around `centre`: `0.0..=360.0` degrees for hue,
    /// otherwise `0.0..=1.0`.
    pub width: f32,
    /// Ramp beyond each side of the width, in the same unit and range as `width`.
    pub softness: f32,
}

/// Which pixels a qualifier selects. `None` on an axis means that axis does not
/// constrain the key — a statement, not a default; all three `None` selects the
/// whole image and is refused (that is `GradeOp::Primary`).
///
/// Hue is HSV hue in degrees and wraps; saturation is HSV `S` in `0..=1`; luma
/// is the stage's luminance in `0..=1`. A neutral pixel (chroma 0) has no hue:
/// its hue weight is 0 when a hue band is present and 1 when it is absent.
///
/// `mask = w_hue × w_sat × w_luma`, inverted if asked, then box-blurred
/// (three passes, so nearly Gaussian) by `blur_radius` pixels, then
/// `out = src + mask × (correction(src) − src)`. Beyond the frame's edges the
/// blur sees an unselected mask; where a region's context stops short of
/// them it averages the taps it has, so a region whose margin is at least
/// `3 × blur_radius` keys its output exactly as the full frame does.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HslKey {
    /// HSV hue band in degrees; `None` does not constrain hue.
    pub hue: Option<KeyBand>,
    /// HSV saturation band, `0.0..=1.0`; `None` does not constrain it.
    pub saturation: Option<KeyBand>,
    /// Band on the stage's luminance, `0.0..=1.0`; `None` does not constrain it.
    pub luma: Option<KeyBand>,
    /// In pixels. 0 is no blur. Must not exceed half the frame's shorter side
    /// (the frame's, whatever part of it a region renders).
    pub blur_radius: u32,
    /// Select what the bands leave out instead.
    pub invert: bool,
}

/// Lightroom-style tonal bands, each `-1.0..=1.0` with `0.0` the identity.
///
/// Per pixel, with `l` the stage's luminance of the pixel and `s(a, b, l)` the
/// smoothstep from 0 at `a` to 1 at `b`:
///
/// ```text
/// w_blacks     = 1 − s(0.00, 0.30, l)
/// w_shadows    = 1 − s(0.15, 0.65, l)
/// w_highlights =     s(0.35, 0.85, l)
/// w_whites     =     s(0.70, 1.00, l)
/// delta = 0.25 × (shadows × w_shadows + highlights × w_highlights)
///       + 0.15 × (blacks × w_blacks + whites × w_whites)
/// v_c   = v_c + delta                                   every channel
/// ```
///
/// The bands are placed on the stage's values, so they mean "dark" and "bright"
/// as a viewer sees them only in a display-referred stage (`Encoded` sRGB); in
/// `LinearWorking` the same thresholds select much brighter tones. Run it where
/// Lightroom runs it: on encoded values.
///
/// Above 1.0 the weights have saturated (`w_highlights = w_whites = 1`), so
/// every value past white moves by the same `0.25 × highlights + 0.15 ×
/// whites`: an offset, not a curve, however far above white it sits.
///
/// With a [`ToneBase`] the weights read `b`, the pixel's luma smoothed by an
/// edge-keeping filter, in place of `l`; `delta` is added as above. Inside a
/// band's ramp the plain op scales local contrast by `1 + ∂delta/∂l` (a
/// quarter of it under highlights −1 at `l` = 0.6); a base keeps it, since
/// texture smaller than the base's radius moves with the same `delta`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Tone {
    /// `-1.0..=1.0`, 0 the identity: raises or lowers tones from 0.35 up.
    pub highlights: f32,
    /// `-1.0..=1.0`, 0 the identity: raises or lowers tones below 0.65.
    pub shadows: f32,
    /// `-1.0..=1.0`, 0 the identity: raises or lowers tones from 0.70 up.
    pub whites: f32,
    /// `-1.0..=1.0`, 0 the identity: raises or lowers tones below 0.30.
    pub blacks: f32,
    /// Pass 94a: the op's adjustment smoothed where the picture is flat
    /// ([`AdjustmentSmoothing`]); `None` is the op as it always ran.
    pub smoothing: Option<AdjustmentSmoothing>,
    /// Passes 106b and 118a: the bands' weights read a smoothed luma
    /// ([`ToneBase`]: the guided filter or the local Laplacian), so texture
    /// keeps its contrast; `None` is the op as it always ran. Which method
    /// stays is open (0.20.0); until then both are selectable.
    pub base: Option<ToneBase>,
}

/// Where [`Tone`]'s weights read the picture: `b`, the stage's luma `l`
/// smoothed by an edge-keeping filter (the same `l` the weights read without
/// a base, in the stage's own values: encoded in an `Encoded` stage, linear
/// in `LinearWorking`). Two methods, both kept (2026-10-11: "keep
/// variants"); every field required, refused by `….base.<Method>.<field>`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ToneBase {
    /// Pass 106b's: a self-guided fast guided filter, frame-anchored as the
    /// masks' refine is. Cheap, and halos beside a large edge.
    Guided(GuidedBase),
    /// Pass 118a's: a local Laplacian filter (Paris, Hasinoff & Kautz 2011,
    /// in Aubry et al.'s fast form, 2014), edge-aware by construction.
    LocalLaplacian(LocalLaplacianBase),
}

impl ToneBase {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            ToneBase::Guided(g) => g.validate(&format!("{field}.base.Guided")),
            ToneBase::LocalLaplacian(l) => l.validate(&format!("{field}.base.LocalLaplacian")),
        }
    }
}

/// [`ToneBase::Guided`] (Pass 106b): `b` is the self-guided fast guided
/// filter of `l`.
///
/// - `radius`: `0.001..=0.1` of the frame's shorter side, so the same value
///   gives the same base at a proxy's size and the export's. Texture smaller
///   than it keeps its contrast.
/// - `epsilon`: `1e-4..=1`, in the luma's units squared. An edge whose
///   variance within the window is well above it is kept in the base (no
///   halo across it); variance well below it is smoothed away. Absolute, so
///   the same edge counts for more in an encoded stage than a linear one,
///   where shadows' steps are small (docs/engine/grading.md).
///
/// Its reach is the filter's, so a region and a masked group stay exact. It
/// halos beside a large edge (T0: 79.6% of the output's step at ε 0.01,
/// radius 0.02). Recommended: radius 0.005, ε 0.01.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GuidedBase {
    /// `0.001..=0.1` of the frame's shorter side: the filter's window.
    pub radius: f32,
    /// `1e-4..=1.0`, in luma units squared: variance above it is kept as edge.
    pub epsilon: f32,
}

impl GuidedBase {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.radius"), self.radius, 0.001, 0.1)?;
        within(&format!("{field}.epsilon"), self.epsilon, 1e-4, 1.0)
    }

    /// The base's box radius on a frame whose shorter side is `shorter`,
    /// in its pixels: `round(radius × shorter)`, at least 1.
    pub(crate) fn radius_px(&self, shorter: u32) -> usize {
        ((self.radius as f64 * shorter as f64).round() as usize).max(1)
    }
}

/// [`ToneBase::LocalLaplacian`] (Pass 118a): `b` is the local Laplacian
/// filter of `l` that removes its detail (`docs/engine/grading.md`, Tone's
/// base): every intensity level `γ_j = j × spacing` remaps `l` by `r(i) =
/// i − (i − γ)·exp(−(i − γ)² / 2σ²)` (Aubry et al.'s remap at α = −1:
/// detail within `sigma` of `γ` flattened, edges past it kept), each output
/// Laplacian coefficient is interpolated between the two levels around the
/// input's Gaussian value there, and the pyramid collapses onto `l`'s own
/// coarsest level. Nothing is measured: `b` is a function of `l` alone.
///
/// - `radius`: `0.001..=0.1` of the frame's shorter side, the coarsest
///   scale: the pyramid's depth is `n = max(1, round(log2(radius px)))`,
///   fixed by the frame (never a region), so the reach is stated (`6 · 2ⁿ`
///   px) and a region is the full render cut.
/// - `sigma`: `0.01..=1`, in the stage's luma: a step larger than it is an
///   edge and stays in the base; detail smaller is smoothed out of it.
/// - `spacing`: the levels' step, `sigma / 8..=sigma` (coarser sampling
///   aliases). The levels built are those the picture's luma spans, so the
///   time grows with the luma's range over `spacing` (a `LinearWorking`
///   stage with headroom builds more); the report line states them. Past
///   16 384 levels the base refuses rather than builds (each level is a
///   full pyramid): raise `spacing`, or narrow the luma range first.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LocalLaplacianBase {
    /// `0.001..=0.1` of the frame's shorter side: the coarsest scale.
    pub radius: f32,
    /// `0.01..=1.0`, in the stage's luma: detail smaller than it is not an edge.
    pub sigma: f32,
    /// `sigma / 8..=sigma`, in the stage's luma: the gap between intensity levels.
    pub spacing: f32,
}

impl LocalLaplacianBase {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(&format!("{field}.radius"), self.radius, 0.001, 0.1)?;
        within(&format!("{field}.sigma"), self.sigma, 0.01, 1.0)?;
        within(
            &format!("{field}.spacing"),
            self.spacing,
            self.sigma / 8.0,
            self.sigma,
        )
    }

    /// The pyramid's depth on a frame whose shorter side is `shorter`:
    /// `round(log2(radius × shorter))`, at least 1.
    pub(crate) fn depth(&self, shorter: u32) -> u32 {
        let px = (self.radius as f64 * shorter as f64).max(1.0);
        (px.log2().round() as u32).max(1)
    }
}

impl Tone {
    /// All four bands at zero: skipped, so not even a `−0.0` moves.
    pub(crate) fn is_identity(&self) -> bool {
        self.highlights == 0.0 && self.shadows == 0.0 && self.whites == 0.0 && self.blacks == 0.0
    }
}

/// A chromatic adaptation, the way a RAW converter's temperature and tint
/// sliders work on a rendered image.
///
/// The stage's white is D65. The op treats the image's neutral as having been
/// lit by an illuminant at `temperature_kelvin` (the CIE daylight locus from
/// 4000 K up, the Planckian locus below, joined without a step), offset from
/// the locus by `tint` in CIE 1960 `Δuv` with the CIE sign (positive is above
/// the locus, toward green), and adapts that white to D65 with the Bradford
/// transform. So 6504 K with tint 0 is the identity; a lower temperature cools
/// the image, a higher one warms it, and a positive tint makes it more magenta
/// — the slider directions of every RAW converter, which arise because the
/// correction is the opposite of the illuminant. Needs a linear-light stage
/// with known primaries (`LinearWorking`, `Encoded { LinearSrgb }` or
/// `Encoded { LinearPixlRgb }`, the same as `LinearWorking`); refused
/// elsewhere, because an adaptation on encoded values is not an adaptation.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WhiteBalance {
    /// `1667.0..=25000.0`, the range of the CIE daylight/Planckian
    /// approximation used.
    pub temperature_kelvin: f32,
    /// `-0.1..=0.1` in `Δuv`; 0.01 is a visible shift.
    pub tint: f32,
}

impl WhiteBalance {
    /// 6504 K and no tint: the reference white adapted to itself, skipped
    /// rather than run through a matrix that is the identity only to 1e-5.
    pub(crate) fn is_identity(&self) -> bool {
        self.temperature_kelvin == 6504.0 && self.tint == 0.0
    }
}

/// Temperature and tint as a gain balance (0.21.0, E75): one gain per
/// channel, applied to the stage's values as they stand, so it runs in an
/// encoded (display-referred) stage beside the primaries, where a grading
/// panel's Temp/Tint sits. [`WhiteBalance`] is the same pair of numbers as
/// a chromatic adaptation and needs linear light.
///
/// With `W` the white of `temperature_kelvin` and `tint` (the same CIE
/// daylight/Planckian locus and `Δuv` tint `WhiteBalance` uses) and `D` the
/// reference white, 6504 K with no tint, both at `Y = 1` and taken into the
/// stage's linear RGB through its primaries:
///
/// ```text
/// g_c = D_c / W_c                         per channel: W's colour to D's
/// g   = g / (L · g)   with hold_luminance  L the primaries' luminance row
/// v_c = v_c × g_c
/// ```
///
/// The light read as `W` is made neutral, as `WhiteBalance` does, but by a
/// diagonal in the stage's RGB (a von Kries in RGB, not Bradford's cone
/// space). In an encoded stage the gain multiplies the encoded value, not
/// light — which is what a grading panel's Temp/Tint does there; the light
/// read as `W` then comes out near neutral, not exactly. `hold_luminance`
/// scales the gains so a grey keeps its luma (`L · g = 1`). Refused where the
/// stage's primaries are unknown (a caller's ICC profile, grey) and on a
/// single-channel image; refused at plan by `temperature_kelvin` (or `tint`,
/// when the white without it would do) where the stated white lies outside
/// the stage's primaries — a channel of `W` at or below 1e-6, so no gain
/// could balance it (sRGB at 1667 K: blue is below 0). 6504 K and no tint is the identity and touches no
/// sample.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GainBalance {
    /// `1667.0..=25000.0`, as [`WhiteBalance::temperature_kelvin`].
    pub temperature_kelvin: f32,
    /// `-0.1..=0.1` in `Δuv`, as [`WhiteBalance::tint`].
    pub tint: f32,
    /// Scale the gains so the stage's luma weights sum them to 1.
    pub hold_luminance: bool,
}

impl GainBalance {
    pub(crate) fn is_identity(&self) -> bool {
        self.temperature_kelvin == 6504.0 && self.tint == 0.0
    }
}

/// Saturation that favours the pixels that have the least of it, with the HSV
/// saturation `s` of each pixel:
///
/// ```text
/// boost = amount × (1 − s) × (1 − skin_protection × w_skin(hue))
/// v     = l + (v − l) × (1 + boost)              chroma scaled about luma
/// ```
///
/// `w_skin` is a smooth bump over the orange hues, 1 at 30° falling to 0 at
/// 5° and 55°, so skin keeps its colour while skies and foliage gain. Neutral
/// pixels are untouched (their chroma is zero).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Vibrance {
    /// `-1.0..=1.0`; `0.0` is the identity.
    pub amount: f32,
    /// `0.0..=1.0`; `0.0` protects nothing.
    pub skin_protection: f32,
    /// Pass 94a: the op's adjustment smoothed where the picture is flat
    /// ([`AdjustmentSmoothing`]); `None` is the op as it always ran.
    pub smoothing: Option<AdjustmentSmoothing>,
}

impl Vibrance {
    pub(crate) fn is_identity(&self) -> bool {
        self.amount == 0.0
    }
}

/// Tone and colour curves. Each is optional; `None` is a statement that that
/// curve is the identity. All nine `None` is a contradiction.
///
/// `master` then `red`/`green`/`blue` map a stage value `x` to `y` (any finite
/// value; above 1 is allowed and clipped by the output).
/// `luma_vs_saturation` and `hue_vs_saturation` map `x` = luma or hue/360 to a
/// saturation *multiplier* `y` (1.0 identity), applied as chroma scaling about
/// luma. `saturation_vs_saturation` (0.21.0, E72) maps `x` = the pixel's HSV
/// saturation, `0..=1`, to the same kind of multiplier. `hue_vs_hue` maps
/// `x` = hue/360 to a hue *offset* `y` in degrees. `hue_vs_luma` (0.21.0,
/// E71) maps `x` = hue/360 to a luminance move `y` in **stops** (0.0
/// identity): every channel is multiplied by `2^(y × w)`, with `w =
/// smoothstep(0, 0.25, s)` of the pixel's HSV saturation `s` — the weight
/// classic `HslBands`' luminance uses — so a neutral is never touched and,
/// in a linear stage, the pixel's hue and saturation are kept.
/// The hue curves are periodic: make the first and last `y` equal or there is
/// a seam at red.
///
/// The four hue and saturation curves read one key: the pixel's HSV hue and
/// saturation, of its in-gamut colour (channels below 0 read as 0, Pass 126),
/// as the pixel reaches them — after `master`, the RGB curves and
/// `luma_vs_saturation`. They then run in the order `hue_vs_saturation`,
/// `saturation_vs_saturation`, `hue_vs_hue`, `hue_vs_luma`, each keyed by
/// that one hue and saturation (so `hue_vs_luma` follows the hue the pixel
/// had, not the one `hue_vs_hue` gave it). A pixel whose in-gamut
/// saturation is 0 is left to the tonal curves.
///
/// Where `x` may go follows the stage's values. The hue curves, and every
/// curve in a display-referred stage, take `x` in `0..=1`. The tonal curves
/// (`master`, `red`/`green`/`blue`, `luma_vs_saturation`) may also place
/// points above 1 where values exceed 1 by design: in a linear stage
/// (`LinearWorking`, `Encoded { LinearSrgb }`, `Encoded { LinearPixlRgb }`),
/// and in an SDR `Encoded` stage of an HDR pipeline with headroom (a PQ/HLG
/// source graded with `hdr`, an `Expand`), where a highlight at 4.0 is two
/// stops over white. That is
/// checked when the conversion is planned, naming the point. The HDR tone
/// curve proper is a curve in an `Encoded { Rec2100Pq }` stage: its `0..=1`
/// is the PQ signal, 0 to 10 000 cd/m².
///
/// Interpolation is monotone cubic (Fritsch–Carlson), which never overshoots
/// between control points; outside the first and last point the curve is flat
/// at that point's value. So a curve whose last point is at `x = 1` clips a
/// linear stage's highlights at that point's `y`: to shape headroom, put the
/// last point at the top of the range the stage's values reach.
///
/// Identities: a `hue_vs_hue` or `hue_vs_luma` whose every `y` is 0, and a
/// `hue_vs_saturation`, `saturation_vs_saturation` or `luma_vs_saturation`
/// whose every `y` is 1, are the identity and are skipped (no HSV round
/// trip, no clamp). A `master` or RGB curve with `y = x`
/// is *not* an identity — it is flat outside its points — and runs.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Curves {
    /// Applied to all three channels, first; `x` and `y` in the stage's values.
    pub master: Option<Curve>,
    /// Applied to red after `master`.
    pub red: Option<Curve>,
    /// Applied to green after `master`.
    pub green: Option<Curve>,
    /// Applied to blue after `master`.
    pub blue: Option<Curve>,
    /// Luma to a saturation multiplier (1 the identity).
    pub luma_vs_saturation: Option<Curve>,
    /// Hue / 360 to a saturation multiplier (1 the identity).
    pub hue_vs_saturation: Option<Curve>,
    /// Hue / 360 to a hue offset in degrees (0 the identity).
    pub hue_vs_hue: Option<Curve>,
    /// 0.21.0 (E71): hue/360 → a luminance move in stops, periodic; see
    /// above. A finite `y` so large that `2^y` overflows makes an infinite
    /// sample, which the float pass's check refuses (`Invariant`).
    pub hue_vs_luma: Option<Curve>,
    /// 0.21.0 (E72): HSV saturation (`x` in `0..=1`) → a saturation
    /// multiplier, scaled about the pixel's luma as `hue_vs_saturation` is.
    pub saturation_vs_saturation: Option<Curve>,
    /// How much of the saturation a master curve's per-channel application
    /// brings with it, `0.0..=1.0` — the Refine Saturation slider under a
    /// point curve. `None` is the master curve as it has always run (the
    /// same as `Some(1.0)`, bit for bit). With `f` the master curve and `y`
    /// the stage's luminance of the pixel `v`:
    ///
    /// ```text
    /// m_pc = f(v_c)                                   per channel: steepens, and saturates
    /// m_lr = f(0) + v_c × (f(y) − f(0)) / y           y > 0: the luminance move, hue and
    ///      = m_pc                                     saturation kept; y ≤ 0: per channel
    /// v_c  = m_lr + r × (m_pc − m_lr)
    /// ```
    ///
    /// `m_lr` separates the curve's offset `f(0)` before scaling, so a lifted
    /// black does not blow up as `y → 0`. Needs a `master` curve and three
    /// channels; refused by name otherwise.
    pub refine_saturation: Option<f32>,
}

/// Four tonal sliders over three split points, the parametric (region) curve
/// of a RAW converter's Tone Curve panel, built into one master curve and
/// applied to every channel as a `master` curve is. Every number is the
/// caller's.
///
/// The splits cut `0..=1` into shadows, darks, lights and highlights. Each
/// region's slider moves the curve at the region's centre; the points are
/// fed to the same monotone cubic (Fritsch–Carlson) a `Curves` op uses:
///
/// ```text
/// c = [low / 2, (low + mid) / 2, (mid + high) / 2, (high + 1) / 2]
/// x = [0, c₁, c₂, c₃, c₄, 1]                  gaps g_k = x_{k+1} − x_k
/// δ_k = ½ × min(g_{k−1}, g_k)                 the room each centre has
/// points: (0, 0), (c_k, c_k + a_k × δ_k), (1, 1)
/// ```
///
/// with `a` = shadows, darks, lights, highlights in order, under
/// [`CurveReach::HalfGap`]. Neighbouring points can move towards each other
/// by at most the whole gap between them, so the points never descend and
/// the curve is monotone at every setting — flat only where two neighbours
/// sit at opposite extremes (where `f32` rounding would put the second an
/// ulp below the first, it is lifted to it).
///
/// [`CurveReach::Range`]`(r)` (0.21.0, E19) moves each centre by a stated
/// fraction of the whole range instead, held so the curve stays monotone
/// and inside its pinned ends:
///
/// ```text
/// y_k = clamp(c_k + a_k × r, y_{k−1}, 1)      y_0 = 0, r in (0, 0.5]
/// ```
///
/// At ±1 a region then moves by `r` (0.25 is the reach of a common 17-point
/// slider curve), where `HalfGap` moves it by half the room it has (at the
/// default splits 0.25/0.5/0.75, 0.0625 for shadows and highlights and
/// 0.125 for darks and lights; a `Range` of that size there gives the same
/// points, bit for bit). A point held at its neighbour or at 1 makes the
/// curve flat there, never descending. Values
/// outside `0..=1` are left where they are (the curve is the identity past
/// its pinned ends), so nothing above white is clipped. It is defined on
/// display-referred values and refused in a linear stage. All four sliders
/// at 0 is the identity and leaves every sample bit-identical.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ParametricCurve {
    /// `-1.0..=1.0` each; `0.0` is the identity.
    pub shadows: f32,
    /// `-1.0..=1.0`: the region between the `low` and `mid` splits.
    pub darks: f32,
    /// `-1.0..=1.0`: the region between the `mid` and `high` splits.
    pub lights: f32,
    /// `-1.0..=1.0`: the region above the `high` split.
    pub highlights: f32,
    /// Where the four regions the sliders move meet.
    pub splits: CurveSplits,
    /// How far a slider at ±1 moves its region (0.21.0, E19, required).
    pub reach: CurveReach,
}

/// How far a [`ParametricCurve`]'s slider at ±1 moves its region's centre.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CurveReach {
    /// Half the smaller gap to the neighbouring points: the curve as it ran
    /// before 0.21.0, bit for bit.
    HalfGap,
    /// A fraction of the whole `0..=1` range, in `(0, 0.5]`; the point is
    /// held between the point before it and 1.
    Range(f32),
}

/// The least distance in `x` between two of a curve's control points (Pass
/// 98): closer, a segment's slope is infinite in `f32`.
pub const CURVE_DX_MIN: f32 = 1e-6;

/// The three split points of a [`ParametricCurve`], strictly increasing,
/// each strictly inside `0..1`. A record rather than an array.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CurveSplits {
    /// Where shadows end and darks begin.
    pub low: f32,
    /// Where darks end and lights begin.
    pub mid: f32,
    /// Where lights end and highlights begin.
    pub high: f32,
}

impl ParametricCurve {
    pub(crate) fn is_identity(&self) -> bool {
        self.shadows == 0.0 && self.darks == 0.0 && self.lights == 0.0 && self.highlights == 0.0
    }

    /// The control points the doc comment states.
    pub(crate) fn points(&self) -> Vec<CurvePoint> {
        let CurveSplits { low, mid, high } = self.splits;
        let c = [
            low / 2.0,
            (low + mid) / 2.0,
            (mid + high) / 2.0,
            (high + 1.0) / 2.0,
        ];
        let x = [0.0, c[0], c[1], c[2], c[3], 1.0];
        let a = [self.shadows, self.darks, self.lights, self.highlights];
        let mut points = vec![CurvePoint { x: 0.0, y: 0.0 }];
        for k in 0..4 {
            let prev = points[k].y;
            let y = match self.reach {
                CurveReach::HalfGap => {
                    let delta = 0.5 * (x[k + 1] - x[k]).min(x[k + 2] - x[k + 1]);
                    // Never below the point before: exact arithmetic cannot
                    // put it there, and `f32` rounding of two neighbours
                    // that meet must not.
                    (c[k] + a[k] * delta).max(prev)
                }
                // Held between the point before and the pinned end at 1.
                CurveReach::Range(r) => (c[k] + a[k] * r).max(prev).min(1.0),
            };
            points.push(CurvePoint { x: c[k], y });
        }
        points.push(CurvePoint { x: 1.0, y: 1.0 });
        points
    }
}

/// Control points, at least two, `x` strictly increasing: within `0..=1`, or
/// any finite value ≥ 0 for a tonal curve in a stage whose values exceed 1
/// (see [`Curves`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Curve {
    /// At least two, in order of strictly increasing `x`.
    pub points: Vec<CurvePoint>,
}

/// One control point of a [`Curve`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CurvePoint {
    /// The input, in the unit the curve's field states; finite.
    pub x: f32,
    /// The output at `x`, in the unit the curve's field states; finite.
    pub y: f32,
}

/// Lightroom's HSL panel. The eight bands are centred at 0° (red), 30°
/// (orange), 60° (yellow), 120° (green), 180° (aqua), 240° (blue), 275°
/// (purple) and 315° (magenta); a pixel between two centres gets the linear
/// blend of their adjustments, so the panel is a periodic piecewise-linear
/// function of hue. The effect is weighted by the pixel's HSV saturation
/// through a smoothstep from 0 at `s = 0` to 1 at `s = 0.25`, so neutrals are
/// never touched. Then, in HSV: `h += hue`, `s ×= 1 + saturation`,
/// `v ×= 2^(k · luminance)` with `k` =
/// [`HSL_LUMINANCE_STOPS`](crate::color::grade_run::HSL_LUMINANCE_STOPS)
/// stops per unit (Pass 94a; until 0.18.0 `v ×= 1 + luminance`, which took
/// a colour to black at −1). PerceptualHsl's luminance is in stops too.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HslBands {
    /// The band at 0°.
    pub red: BandAdjust,
    /// The band at 30°.
    pub orange: BandAdjust,
    /// The band at 60°.
    pub yellow: BandAdjust,
    /// The band at 120°.
    pub green: BandAdjust,
    /// The band at 180°.
    pub aqua: BandAdjust,
    /// The band at 240°.
    pub blue: BandAdjust,
    /// The band at 275°.
    pub purple: BandAdjust,
    /// The band at 315°.
    pub magenta: BandAdjust,
    /// Pass 94a: the op's adjustment smoothed where the picture is flat
    /// ([`AdjustmentSmoothing`]); `None` is the op as it always ran.
    pub smoothing: Option<AdjustmentSmoothing>,
}

/// One band's adjustments. `hue` in degrees `-180..=180`, `saturation` and
/// `luminance` in `-1.0..=1.0`; zero is the identity for all three.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BandAdjust {
    /// Hue shift in degrees, `-180.0..=180.0`.
    pub hue: f32,
    /// `-1.0..=1.0`: saturation is scaled by `1 + saturation`.
    pub saturation: f32,
    /// `-1.0..=1.0`: luminance move; the op scales it into stops.
    pub luminance: f32,
}

impl BandAdjust {
    /// No change to hue, saturation or luminance.
    pub const IDENTITY: BandAdjust = BandAdjust {
        hue: 0.0,
        saturation: 0.0,
        luminance: 0.0,
    };
}

/// The ASC Color Decision List, exactly as the ASC specifies it:
///
/// ```text
/// v_c = max(v_c × slope_c + offset_c, 0)^power_c          per channel
/// l   = 0.2126 R + 0.7152 G + 0.0722 B                     Rec.709, by the spec
/// v   = l + (v − l) × saturation
/// ```
///
/// The clamp before the power is counted in `GradeReport::clamped_samples`.
/// The luma weights are Rec.709 whatever the stage's space, because that is
/// what every other CDL implementation does and a CDL exchanged with one must
/// mean the same thing here.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Cdl {
    /// `1,1,1` is the identity; every component ≥ 0.
    pub slope: Rgb,
    /// `0,0,0` is the identity.
    pub offset: Rgb,
    /// `1,1,1` is the identity; every component > 0.
    pub power: Rgb,
    /// `1.0` is the identity; ≥ 0.
    pub saturation: f32,
}

impl Cdl {
    /// Every component at its identity. The whole op is then skipped — so
    /// the formula's clamp of a negative before the power does not happen
    /// there either: an identity leaves a sample bit-identical, negative or
    /// not.
    pub(crate) fn is_identity(&self) -> bool {
        self.slope == Rgb::ONE
            && self.offset == Rgb::ZERO
            && self.power == Rgb::ONE
            && self.saturation == 1.0
    }
}

/// Noise reduction, with the four knobs of Lightroom's Detail panel, a
/// reach, and the maths they drive written out here.
///
/// The pixel is split into the stage's luminance `L = Σ w_i v_i` and two
/// chroma differences `c_i = v_i − L` for the two channels with the smaller
/// luminance weights (red and blue for every space PIXL knows); the third
/// channel is derived from `Σ w_i c_i = 0` after the fact, so `L` is never
/// changed by the colour half. Each of those three planes is decomposed by
/// the à trous (stationary) wavelet transform with the B3-spline kernel
/// `[1 4 6 4 1] / 16`, separable, holes doubling per level, edges mirrored,
/// into `K` detail bands `d_0..d_{K−1}` (finest first) and a residual `a_K`:
///
/// ```text
/// a_0 = plane;  a_{k+1} = a_k ⊛ B3(hole 2^k);  d_k = a_k − a_{k+1}
/// ```
///
/// `K` is what `reach` takes on this frame: the fewest levels whose blurs
/// reach `2 × (2^K − 1) ≥ reach × min(width, height)` pixels, at least 1 and
/// at most [`crate::color::denoise::MAX_LEVELS`] (10). So the same `reach`
/// removes noise of the same size relative to the picture at any
/// resolution: a 2560 px preview and the 6000 px export it stands for take
/// one level apart and denoise the same structures. Under a `region` the
/// frame is the full render's, as for every op that measures the whole
/// frame.
///
/// Each band's noise level is *measured*, not asked for, on its own and per
/// brightness. Demosaiced noise is spatially correlated, so a coarse band
/// holds more of it than white noise of the finest band's level would put
/// there; and in linear light noise grows with the signal (shot noise), so
/// a bright flat area holds more than a dark one.
///
/// The noise is taken as separable, `σ_k(x) = A(x) × r_k`: its amplitude
/// `A` follows the signal, its shape across bands `r_k` does not (a demosaic
/// correlates dark and bright noise alike).
///
/// Every plane has a *key*, the signal its amplitude follows: the luminance
/// plane's is `L`, a chroma plane `c_i`'s is its own channel `v_i` (a
/// saturated red's red channel carries far more shot noise than its
/// luminance says), a single channel's is itself. The frame is cut into
/// 32 × 32 tiles (tiles clipped by the frame to fewer than 256 samples are
/// left out); each tile's mean key and its median `|d_k|` in every band are
/// taken.
///
/// - **The shape**, once per plane: on the frame's flattest tiles overall
///   (the 10 %, at least 16, with the smallest median `|d_0|`, ties by
///   position), `r_k = m_k / m_0`, `m_k` the median of their medians in band
///   `k`, then capped so it never rises across bands, `r'_k = min(r_k,
///   r'_{k−1})`: noise does not grow with scale (that would take a spectrum
///   rising fourfold per octave downwards), so a coarse band reading higher
///   is slow shading inside the flat tiles. The tiles are chosen on the
///   finest band and only measured on the coarse ones, because a coarse
///   band's tile holds few independent samples and a low percentile of its
///   own medians would read low.
/// - **The amplitude**, per brightness: the tiles, in order of mean key, are
///   cut into up to 8 bins of equal count (at least 16 tiles a bin; one bin
///   on a smaller frame). In each bin the flat tiles are its 10 % (at least
///   8) with the smallest median `|d_0|`; the bin's level is the median of
///   their mean keys and its amplitude `A = m_0 / 0.6745`, the Gaussian MAD
///   constant. A bin whose amplitude reads more than 1.5 × its neighbours'
///   (their mean, the one neighbour's at an end) still holds texture in its
///   flattest tiles, and is held to that. Only the finest band is read per
///   bin: a textured bin's coarse bands read its texture.
///
/// Each pixel's amplitude is the bins' interpolated linearly at the box mean
/// of its key over 17 × 17 pixels (edges mirrored), held at the end bins'
/// values beyond them. Near white a clamped or compressed highlight holds
/// less noise, its bin reads less, and it is denoised less: that is the
/// measurement, not a fault (a 24 MP RAW's top bins read half the mid-tones').
/// A frame with no tile is one bin, measured whole. On a frame with no flat
/// area at all, `A` still overstates the noise by the texture it could not
/// tell apart; `detail` is how the caller answers. The report prints every
/// held value beside what it read, as `(read r)`.
///
/// Each band is shrunk with the non-negative garrote and the plane rebuilt:
///
/// ```text
/// t_k   = (3 − 2.5 × detail) × A(x) × r'_k
/// d_k  ← d_k × max(1 − t_k² / d_k², 0)
/// plane' = a_K + Σ d_k
/// ```
///
/// The garrote is zero up to `t_k` like a soft threshold, but its shrinkage
/// fades as `t_k² / d_k`, so real structure well above the noise is left
/// almost exactly alone rather than moved by `t_k`. So `detail` is the
/// threshold: `0` removes every coefficient up to 3σ̂ (smoothest), `1` keeps
/// everything above 0.5σ̂ (most texture kept, most noise kept). Then the
/// strength blends: `L ← L + luminance × (L' − L)` and
/// `c_i ← c_i + colour × (c_i' − c_i)`, and the pixel is `v_i = L + c_i`.
/// Luminance noise reduction therefore never changes a pixel's chroma
/// differences, and colour noise reduction never changes its luminance.
///
/// `luminance` and `colour` at `0.0` are the identity and skip that half
/// entirely; both at `0.0` is a contradiction and is refused. Every value is
/// `0.0..=1.0`. The transform is linear, so nothing is clamped and values
/// outside `0..=1` (a linear stage) pass through it untouched. On a
/// single-channel image there is no chroma, so `colour` must be `0.0`.
///
/// Where to run it: sensor noise is closest to additive and Gaussian in linear
/// light, so a RAW or a linear source is best denoised in `LinearWorking`
/// before anything else; a display-referred JPEG is best denoised in the
/// encoded stage, where the noise it carries was shaped. The report line
/// prints `K`, the reach in pixels and each plane's shape and bins (level,
/// flat tiles of tiles, amplitude), so a
/// host can tell "there was nothing to remove" from "the slider was too
/// low".
///
/// Cost: six planes of `f32` (luminance, the plane being worked on, its
/// key, the amplitude map and two of scratch) and one of `i64` (the key's
/// row sums) beyond the working buffer, a band's worth on a tall frame, and
/// a few seconds for a 24 MP frame on one core.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Denoise {
    /// Strength on the luminance plane, `0.0..=1.0`; `0.0` is the identity.
    pub luminance: f32,
    /// Threshold on the luminance plane, `0.0..=1.0`; higher keeps more.
    pub luminance_detail: f32,
    /// Strength on the chroma planes, `0.0..=1.0`; `0.0` is the identity.
    pub colour: f32,
    /// Threshold on the chroma planes, `0.0..=1.0`; higher keeps more.
    pub colour_detail: f32,
    /// How large a structure counts as noise: the coarsest band's reach as
    /// a fraction of the frame's shorter side, `0.0 < reach ≤ 0.25`. It sets
    /// the level count `K` above, so a preview and an export of the same
    /// picture denoise alike. Playroom's 2560 px preview: see the
    /// integration guide's host rules (HR-0.18).
    pub reach: f32,
}

impl Denoise {
    /// Every number in range, each refused by its own field under `field`;
    /// `grey` refuses a colour strength on a one-channel image.
    pub(crate) fn check(&self, field: &str, grey: bool) -> Result<(), PixlError> {
        within(&format!("{field}.luminance"), self.luminance, 0.0, 1.0)?;
        within(
            &format!("{field}.luminance_detail"),
            self.luminance_detail,
            0.0,
            1.0,
        )?;
        within(&format!("{field}.colour"), self.colour, 0.0, 1.0)?;
        within(
            &format!("{field}.colour_detail"),
            self.colour_detail,
            0.0,
            1.0,
        )?;
        // Written so a NaN fails it.
        let in_range = self.reach > 0.0 && self.reach <= 0.25;
        if !in_range {
            return Err(PixlError::invalid(
                &format!("{field}.reach"),
                format!(
                    "must be above 0.0 and at most 0.25 (a fraction of the frame's shorter side), got {}",
                    self.reach
                ),
            ));
        }
        if self.luminance == 0.0 && self.colour == 0.0 {
            return Err(PixlError::invalid(
                field,
                "luminance and colour are both 0.0, which does nothing — remove it",
            ));
        }
        if grey && self.colour != 0.0 {
            return Err(PixlError::invalid(
                &format!("{field}.colour"),
                "a single-channel image has no colour noise — set it to 0.0, or set pixel.channels to 3",
            ));
        }
        Ok(())
    }

    /// The standard deviation of the first five detail bands for unit white
    /// noise on the plane, finest band first, for the 2D B3-spline à trous
    /// transform. The denoiser measures every band's own noise; `analyze`'s
    /// noise estimate (`denoise::noise_sigma`) states its σ̂ as white noise
    /// through the first of these.
    pub const BAND_GAIN: [f32; 5] = [0.8908, 0.2007, 0.0855, 0.0412, 0.0204];

    /// Threshold multiplier of `σ̂ × g_k` for a detail setting.
    pub(crate) fn threshold_factor(detail: f32) -> f32 {
        3.0 - 2.5 * detail
    }
}

/// Capture sharpening: an unsharp mask on the stage's luminance, with a halo
/// limiter and an edge mask — the Amount / Radius / Detail / Masking sliders
/// of a RAW converter's Detail panel.
///
/// Only the luminance is sharpened, and the change is added to every channel
/// equally, so sharpening never shifts a hue or fringes an edge with colour.
/// `radius` is in **pixels** of the buffer the stage runs over: sharpening is
/// a pixel-scale operation, and a host rendering a downscaled preview scales
/// it itself. The exact maths — a Gaussian unsharp mask, a halo limiter whose
/// knee `detail` moves, and an edge mask on the local gradient — is stated in
/// `src/color/detail.rs`. Its constants are set for display-referred values:
/// run it in an `Encoded` stage.
///
/// Above 1.0 nothing is clamped, but the halo limiter's knee and the edge
/// mask's threshold are absolute values on a `0..=1` scale: detail that is
/// large only because the values are large is limited as a halo, so a
/// highlight above white is sharpened relatively less than a midtone.
///
/// `amount` `0.0` is the identity and leaves every sample bit-identical.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Sharpen {
    /// `0.0..=3.0`, the gain on the high-pass detail. `0.0` is the identity.
    pub amount: f32,
    /// `0.5..=3.0` pixels: the standard deviation of the blur the detail is
    /// measured against.
    pub radius: f32,
    /// `0.0..=1.0`: how much of the strongest detail (the halo-prone edges)
    /// is let through at full gain. Low values limit halos; high values
    /// sharpen fine texture as hard as edges.
    pub detail: f32,
    /// `0.0..=1.0`: the edge mask. `0.0` sharpens everywhere; higher values
    /// confine sharpening to ever stronger edges, sparing flat areas (and
    /// their noise).
    pub masking: f32,
}

/// Sharpening for the output's size (`ConvertRequest::output_sharpen`):
/// [`Sharpen`]'s maths, run once on the resized picture — after the grade,
/// framing and the resize, before the overlays and the egress — so an export
/// sized for a screen or a print is sharpened for that size, and a downscale
/// does not soften it away as it softens a grade's sharpening.
///
/// `sharpen.radius` is in **output** pixels. `space` is where it runs, as a
/// grade stage's space: its constants are set for display-referred values,
/// so an `Encoded` space (`Srgb`, say) is the usual choice; a `Rec2100Pq` or
/// `Rec2100Hlg` space needs an HDR pipeline, as a stage does. Screen, matte
/// and glossy, and their strengths, are the host's presets over these
/// numbers.
///
/// It is float work, rounded with everything else, once. A resize with
/// `linear_resample: false` happens after the egress, on integers, so the
/// combination is refused by name; so is a `region` (a 1:1 preview of part
/// of the frame, not the output), `inspect`, `Resampler::Ai`, and the paths
/// that never decode pixels. `sharpen.amount` `0.0` sharpens nothing, but the
/// request still takes the float pass.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OutputSharpen {
    /// The space the sharpening runs in.
    pub space: GradeSpace,
    /// The sharpening; its `radius` is in output pixels.
    pub sharpen: Sharpen,
}

impl OutputSharpen {
    /// Every number in its range and a space with the picture's channel
    /// count, errors naming `output_sharpen.…`. `channels` is
    /// `pixel.channels`, as for [`Grade::validate`].
    pub(crate) fn validate(&self, channels: Option<u8>) -> Result<(), PixlError> {
        let grey = matches!(channels, Some(1) | Some(2));
        if let GradeSpace::Encoded { space, .. } = &self.space
            && let Some(c) = channels.filter(|&c| !space.holds_channels(matches!(c, 1 | 2)))
        {
            return Err(PixlError::invalid(
                "output_sharpen.space",
                format!(
                    "{} does not describe a {c}-channel image; pick a space with the same channel count as pixel.channels",
                    space.name()
                ),
            ));
        }
        validate_op(
            &GradeOp::Sharpen(self.sharpen),
            "output_sharpen.sharpen",
            &self.space,
            grey,
            false,
        )
    }
}

/// Local contrast: the stage's luminance split into an edge-aware base (a
/// guided filter at `radius`) and the detail above it, and the detail scaled.
/// Positive `amount` adds contrast at that scale ("clarity" at a coarse
/// radius, "texture" at a fine one); negative smooths it.
///
/// `radius` is a **fraction of the frame's shorter side**, like a mask's
/// feather, so the same look on a preview and on the export works at the same
/// scale of the picture (the box radius is that fraction of the shorter side,
/// rounded, at least one pixel). The change is added to every channel
/// equally, so chroma differences never move. The exact maths is stated in
/// `src/color/detail.rs`; its `ε` is set for display-referred values, so run
/// it in an `Encoded` stage.
///
/// Above 1.0, in an SDR pipeline, the midtone weight reads the luminance
/// clamped to `0..=1`, so everything past white is weighted as white
/// (`1 − midtones`); in an HDR pipeline with headroom it reads the tone on
/// PQ's scale (white at 0.77 in the master, so the weight carries on above
/// white and falls toward 1000 cd/m²; Pass 77). The guided
/// filter's `ε` is absolute, so a bright region's base follows its edges
/// more closely and loses less detail to the split.
///
/// `amount` `0.0` is the identity and leaves every sample bit-identical.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LocalContrast {
    /// `-1.0..=1.0`; `0.0` is the identity.
    pub amount: f32,
    /// `0.0005..=0.2` of the frame's shorter side.
    pub radius: f32,
    /// `0.0..=1.0`: how strongly the effect is confined to the midtones.
    /// `0.0` applies it at every tone; `1.0` fades it to nothing at black
    /// and at white.
    pub midtones: f32,
}

/// Photoshop's Levels, per channel in the stage's values:
///
/// ```text
/// t   = (v − black) / (white − black), clamped to 0..=1
/// out = t^(1 / gamma)                    Photoshop's gamma: the exponent is 1/γ
/// ```
///
/// A sample outside `[black, white]` is clamped and counted in
/// `GradeReport::clamped_samples`. `black` `0`, `white` `1`, `gamma` `1` is
/// the identity and leaves every sample — including one above 1 in a
/// headroom stage — bit-identical. Display-referred: refused in a linear or
/// log stage, as a parametric curve is. Runs on one channel.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Levels {
    /// The input value that maps to 0. Any finite value, below `white`.
    pub black: f32,
    /// The input value that maps to 1. Any finite value, above `black`.
    pub white: f32,
    /// The midtone gamma, `> 0`; `1.0` is the identity's gamma.
    pub gamma: f32,
}

impl Levels {
    /// `black` 0, `white` 1, `gamma` 1: nothing changes.
    pub(crate) fn is_identity(&self) -> bool {
        self.black == 0.0 && self.white == 1.0 && self.gamma == 1.0
    }
}

/// Photoshop's Threshold: the stage's luminance of the pixel decides:
///
/// ```text
/// out_c = 1.0  if luma(v) >= level
///       = 0.0  otherwise          every channel alike
/// ```
///
/// `luma` is the stage's own luma, unclamped, as the Qualifier computes it
/// (the sample itself on one channel). `level` `0..=1`; a pixel at exactly
/// the level is white. Display-referred: refused in a linear or log stage.
/// Runs on one channel.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Threshold {
    /// `0.0..=1.0`: the luminance at and above which a pixel becomes white.
    pub level: f32,
}

/// Photoshop's Posterize: each channel quantised to `levels` evenly spaced
/// steps between 0 and 1:
///
/// ```text
/// k   = min(levels − 1, floor(clamp(v, 0, 1) × levels))
/// out = k / (levels − 1)
/// ```
///
/// So `levels` 2 maps `0.49` to 0 and `0.51` to 1, and 1.0 to 1 (the last
/// step, not past it). A sample outside `0..=1` is clamped and counted.
/// `levels` below 2 is refused (one step can only say everything is black).
/// Display-referred: refused in a linear or log stage. Runs on one channel.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Posterize {
    /// The number of steps, at least 2.
    pub levels: u32,
}

/// One stop of a [`GradientMap`]: at `position` in `0..=1` on the luminance
/// axis, the colour `colour`, stated in the stage's own values.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradientStop {
    /// `0.0..=1.0`, strictly increasing across the stops.
    pub position: f32,
    /// The colour at this position, in the stage's space. Finite; on a
    /// single-channel image it must be neutral.
    pub colour: Rgb,
}

/// Photoshop's Gradient Map: the stage's luminance mapped through a
/// piecewise-linear colour gradient:
///
/// ```text
/// l   = clamp(luma(v), 0, 1)          the stage's luma, counted if clamped
/// out = stops interpolated linearly at l, per channel
/// ```
///
/// At least two stops, the first at `0` and the last at `1`, positions
/// strictly increasing — anything else is refused by the stop's `position`
/// field rather than guessed at. A luminance outside `0..=1` takes the
/// nearest end stop. Display-referred: refused in a linear or log stage.
/// On one channel the stops must be neutral, and the one channel takes the
/// interpolated value.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradientMap {
    /// At least two, from `0` to `1`.
    pub stops: Vec<GradientStop>,
}

/// One of Photoshop's nine Selective Color families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ColourFamily {
    /// The red hue family.
    Reds,
    /// The yellow hue family.
    Yellows,
    /// The green hue family.
    Greens,
    /// The cyan hue family.
    Cyans,
    /// The blue hue family.
    Blues,
    /// The magenta hue family.
    Magentas,
    /// The light achromatic share of a pixel.
    Whites,
    /// The middle achromatic share of a pixel.
    Neutrals,
    /// The dark achromatic share of a pixel.
    Blacks,
}

impl ColourFamily {
    /// The family's name in a report line.
    pub(crate) fn name(self) -> &'static str {
        match self {
            ColourFamily::Reds => "Reds",
            ColourFamily::Yellows => "Yellows",
            ColourFamily::Greens => "Greens",
            ColourFamily::Cyans => "Cyans",
            ColourFamily::Blues => "Blues",
            ColourFamily::Magentas => "Magentas",
            ColourFamily::Whites => "Whites",
            ColourFamily::Neutrals => "Neutrals",
            ColourFamily::Blacks => "Blacks",
        }
    }

    /// This family's row in the weights table of [`SelectiveColour`]: its
    /// index there (Reds 0 … Blacks 8).
    pub(crate) fn index(self) -> usize {
        match self {
            ColourFamily::Reds => 0,
            ColourFamily::Yellows => 1,
            ColourFamily::Greens => 2,
            ColourFamily::Cyans => 3,
            ColourFamily::Blues => 4,
            ColourFamily::Magentas => 5,
            ColourFamily::Whites => 6,
            ColourFamily::Neutrals => 7,
            ColourFamily::Blacks => 8,
        }
    }
}

/// One family's Selective Color adjustment: deltas on the CMYK channels,
/// each `-1.0..=1.0`. All four at 0 adjusts nothing.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SelectiveAdjustment {
    /// Which family the deltas apply to.
    pub colour: ColourFamily,
    /// `-1.0..=1.0` on the cyan channel.
    pub cyan: f32,
    /// `-1.0..=1.0` on the magenta channel.
    pub magenta: f32,
    /// `-1.0..=1.0` on the yellow channel.
    pub yellow: f32,
    /// `-1.0..=1.0` on the black (key) channel.
    pub black: f32,
}

impl SelectiveAdjustment {
    /// Every delta at 0.
    pub(crate) fn is_identity(&self) -> bool {
        self.cyan == 0.0 && self.magenta == 0.0 && self.yellow == 0.0 && self.black == 0.0
    }

    /// The deltas as `[cyan, magenta, yellow, black]`.
    pub(crate) fn deltas(&self) -> [f32; 4] {
        [self.cyan, self.magenta, self.yellow, self.black]
    }
}

/// Photoshop's Selective Color, with PIXL's own stated definition (the
/// engine makes no silent choice): a pixel is read in CMYK, each family's
/// weight is taken from that pixel's CMYK quadruple, the adjustments move
/// the CMYK channels, and the pixel is converted back:
///
/// ```text
/// rgb clamped to 0..=1 (counted);  k = 1 − max(r,g,b)
/// c = (1 − r − k) / (1 − k), m, y likewise;  0 when k = 1 (black)
/// w_f        the family's weight below; the nine sum to 1
/// absolute:  Δ_channel = Σ_f w_f × adj_f,channel
/// relative:  Δ_channel = Σ_f w_f × adj_f,channel × cmyk_channel
/// cmyk' = clamp(cmyk + Δ, 0, 1)             per channel, counted
/// r' = (1 − c')(1 − k'),  g', b' likewise
/// ```
///
/// The weights are data — stated here, held as the tables in
/// `grade_run::selective_weights`:
///
/// - **Hue families** share `max(c, m, y)` (the pixel's distance from grey
///   in CMYK): at most two neighbours take it, split by the middle CMYK
///   channel over the largest, in the pixel's hue sector (the ordering of
///   c, m, y). The sector table, `(a, b)` with weight `(1 − t)` on `a` and
///   `t` on `b`, `t` the middle over the largest:
///
///   | c ≤ m ≤ y | c ≤ y ≤ m | m ≤ c ≤ y | m ≤ y ≤ c | y ≤ c ≤ m | y ≤ m ≤ c |
///   |---|---|---|---|---|---|
///   | Yellows, Reds | Magentas, Reds | Yellows, Greens | Greens, Cyans | Cyans, Blues | Blues, Magentas |
///
/// - **Achromatic families** share the rest, `1 − max(c, m, y)`, split by
///   `k` in triangles summing to 1: Whites `max(1 − 2k, 0)`, Neutrals
///   `1 − |2k − 1|`, Blacks `max(2k − 1, 0)`.
///
/// So a pure red pixel is wholly Reds, a mid grey wholly Neutrals, white
/// wholly Whites and black wholly Blacks; a pastel red is part Reds, part
/// Whites. Several adjustments for one family add (in list order) before
/// the clamp. Every delta at 0 — and an empty list is refused, as it does
/// nothing — is the identity and touches no sample. Display-referred:
/// refused in a linear or log stage, and on one channel.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SelectiveColour {
    /// At least one; several for one family add.
    pub adjustments: Vec<SelectiveAdjustment>,
    /// `false` is Photoshop's Absolute: the delta is added to the channel.
    /// `true` is Relative: the delta is scaled by the channel as it stands,
    /// so a channel at 0 does not move.
    pub relative: bool,
}

impl SelectiveColour {
    /// Every adjustment at 0.
    pub(crate) fn is_identity(&self) -> bool {
        self.adjustments
            .iter()
            .all(SelectiveAdjustment::is_identity)
    }
}

/// A separable Gaussian blur, `sigma` in **pixels** of the buffer the stage
/// runs over (as [`Sharpen::radius`] is): the kernel `exp(−j² / 2σ²)` for
/// `|j| ≤ ⌈3σ⌉`, normalised, applied horizontally then vertically, edges
/// mirrored (`−1 → 1`, as Sharpen's reads do). The sums are taken in `f64`
/// and rounded once per pass, so a constant frame is bit-identical after
/// the blur and a region whose margin covers the reach `⌈3σ⌉` is the full
/// render cut. Any stage, any channel count.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GaussianBlur {
    /// `0.5..=3.0` pixels (Sharpen's radius bounds): the standard deviation.
    pub sigma: f32,
}

/// Photoshop's Motion Blur: the average of taps along a straight line
/// through the pixel:
///
/// ```text
/// n       = max(1, ceil(distance))              taps; 1 at distance 0
/// off_i   = −distance/2 + i × distance/(n−1)    i = 0..n−1 (0 when n = 1)
/// out     = (1/n) × Σ bilinear(v, x + off_i × cos θ, y + off_i × sin θ)
/// ```
///
/// `θ` is `angle_degrees` (any finite value, taken modulo 360), 0 along +x,
/// increasing toward +y (down the frame). Samples off the buffer are read
/// with mirrored edges, as Sharpen's are. The reach is
/// `⌈distance / 2⌉ + 1` pixels. `distance` `0` is the identity — one tap on
/// the pixel itself — and touches no sample. Any stage, any channel count.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MotionBlur {
    /// `0.0..=1000.0` pixels, the length of the line; `0.0` is the identity.
    pub distance: f32,
    /// Degrees, any finite value: the line's direction.
    pub angle_degrees: f32,
}

impl MotionBlur {
    /// No line to average along.
    pub(crate) fn is_identity(&self) -> bool {
        self.distance == 0.0
    }
}

/// The most pixels a [`MotionBlur`] may average over: past this the tap
/// count alone (`ceil(distance)` taps a pixel) is the refusal's reason, so
/// it is stated here rather than discovered in a buffer.
pub const MOTION_BLUR_MAX_DISTANCE: f32 = 1000.0;

/// Photoshop's High Pass: the detail above a Gaussian, on a pedestal so it
/// can be carried in an ordinary picture:
///
/// ```text
/// out_c = v_c − G_σ(v)_c + 0.5          per channel
/// ```
///
/// `G_σ` is [`GaussianBlur`]'s blur at the same `sigma` (pixels, mirrored
/// edges, the same reach `⌈3σ⌉`). A constant frame comes out at exactly
/// `0.5` in every channel. Nothing is clamped: detail in a bright area may
/// take a sample above 1 (or, with a negative detail, below 0), as any
/// op's result may. Any stage, any channel count.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HighPass {
    /// `0.5..=3.0` pixels (Sharpen's radius bounds): the standard deviation
    /// of the blur the detail is measured against.
    pub sigma: f32,
}

/// Haze removal from the dark-channel prior (He, Sun and Tang, 2009), v2
/// (Pass 94d, 0.18.0): how hazy each place is, `t`, is estimated from the
/// darkest channel over a patch around it against the luminance of the
/// atmospheric light `A` (the mean of the haziest pixels), smoothed across
/// small subjects by a guided filter; each channel's contrast about its own
/// local level is then raised by `1/t`, `(I − M)/t + M`, and held inside
/// the sample's own range by a soft toe and shoulder. A place keeps its
/// brightness and its hue; a dark subject stays dark against its water.
/// Negative `amount` adds a uniform veil of `A` (its colour), as before. The
/// exact maths is stated in `src/color/detail.rs`.
///
/// v1 (0.17 and earlier) inverted the haze model `I = J·t + A·(1 − t)`
/// about `A` itself: on a hazy sunset it shifted the hue (a pink sea went
/// green), darkened the frame about threefold and inverted small dark
/// subjects. v2 replaces it: a positive `amount` gives different pixels.
///
/// `A` is *measured*, over the buffer the operation is given — the whole
/// frame normally, the region and its margin in a region render — and the
/// report line prints it. Needs three channels.
///
/// Above 1.0 nothing is clamped. `A` is the mean of the haziest pixels, and a
/// specular highlight above white can be among them and raise it; the model
/// then treats everything dimmer than `A` as veiled.
///
/// `radius` is a **fraction of the frame's shorter side**. `amount` `0.0` is
/// the identity and leaves every sample bit-identical.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Dehaze {
    /// `-1.0..=1.0`; `0.0` is the identity.
    pub amount: f32,
    /// `0.001..=0.1` of the frame's shorter side: the dark-channel patch.
    pub radius: f32,
    /// Pass 94a: the op's adjustment smoothed where the picture is flat
    /// ([`AdjustmentSmoothing`]); `None` is the op as it always ran.
    pub smoothing: Option<AdjustmentSmoothing>,
}

/// Adjustment smoothing (Pass 94a): an op's change to the picture,
/// smoothed where the picture is flat and kept across its edges, so that
/// noise and a JPEG's blocks in a uniform subject (a sea, a sky, clouds)
/// no longer drive the op pixel by pixel. On Dehaze, HslBands,
/// PerceptualHsl, Tone, Qualifier, ColourGrade, LogWheels and Vibrance.
///
/// The op runs as it always does (`in → out`, in its stage's values), and
/// its change is taken as a field of the input, with `Y` the stage's luma
/// (its own weights) and `k` each channel:
///
/// ```text
/// ℓ    = log2(max(Y_out, 1e-6) / max(Y_in, 1e-6))   the luminance gain, in stops
/// Δc_k = out_k − in_k · 2^ℓ                          what is left: the chroma change
/// G    = log2(max(Y_in, 2^−12))                      the guide: the input's luminance, in stops
/// ℓ', Δc'  = the fast guided filter of ℓ and of each Δc_k by G, frame-anchored,
///            box radius r = radius × the frame's shorter side, with
///            ε_ℓ = strength² × SMOOTHING_LUMA_EPSILON and
///            ε_c = strength² × SMOOTHING_CHROMA_EPSILON (both stops² of G)
/// out'_k = in_k · 2^ℓ' + Δc'_k
/// ```
///
/// Where the guide's local variance is below ε (a flat sea or sky) the
/// filter's slope goes to 0 and the field is averaged; across an edge the
/// slope goes to 1 and the field is kept. The guide is the luminance for
/// both parts: a strong dehaze's blotches are its exact linear response to
/// the input's block-quantised chromaticity, so a chromaticity guide keeps
/// them (Pass 94a run 1b: ×3.8–5.7 the luminance-only result, against
/// ×1.0).
///
/// **Which parts, per op (fixed, stated in the report line):** `ℓ` and
/// `Δc` on Tone, Qualifier, ColourGrade and Vibrance, whose luminance gain
/// follows each pixel's own noisy colour or tone (a cloud's blocks).
///
/// **HslBands and PerceptualHsl decide on smoothed chroma** instead: the op
/// runs on a copy of the input whose opponent chroma (`v_k − Y`, luma kept)
/// is smoothed by the fast guided filter guided by itself (radius `r`,
/// `ε = strength² × SMOOTHING_DECISION_EPSILON`, the stage's units²), and
/// its field against that copy is applied to the input as it is,
/// `out'_k = in_k · 2^ℓ + Δc_k`. The band and `w(s)` are decided on clean
/// chroma, so a hue edge stays exactly where it was (a luma guide cannot
/// see it: an orange balloon took the sky's darkening, run 2) and a
/// near-neutral pixel's noise no longer reads as a colour: under blue −1 a
/// grey cloud stays grey and only the sky darkens (2026-10-07:
/// the intended behaviour). A pixel the op leaves alone is the input, bit
/// for bit.
///
/// `Δc` only on Dehaze, whose luminance change is
/// the local contrast asked for: smoothing it softened small subjects'
/// detail (Pass 94a run 1e: edge sharpness 0.76 of unsmoothed, against
/// 1.00), and its blotches are chroma (×1.11 the luminance-only result
/// with `Δc` alone). Around small dark subjects the smoothing does not add
/// a ring: it takes dehaze's own (run 1d). Unsmoothed, the field
/// gives `out` back within a few `f32` ulps. `strength` 0 skips it, so the
/// op's bytes are the op's own. A pixel whose `Y_in` or `Y_out` lies below
/// the floor is counted in the report. Its reach is the fast guided
/// filter's; a region is the full render cut; any thread count gives the
/// same samples.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AdjustmentSmoothing {
    /// `0.001..=0.1` of the frame's shorter side: the filter's box radius.
    pub radius: f32,
    /// `0.0..=1.0`: how flat an area must be for its field to be averaged.
    /// `0.0` smooths nothing.
    pub strength: f32,
}

/// [`AdjustmentSmoothing`]'s ε for the luminance gain at `strength` 1, in
/// stops² of its guide (Tone, Qualifier, ColourGrade, Vibrance; Pass 94a
/// run 1c).
pub const SMOOTHING_LUMA_EPSILON: f32 = 0.002;

/// [`AdjustmentSmoothing`]'s ε for the chroma remainder at `strength` 1,
/// in stops² of the guide (Tone, Qualifier, ColourGrade, Vibrance and
/// Dehaze; run 1c, and R3 on Dehaze v2: the smallest that takes its
/// blotches to 18% and its cloud blocks to 11% with the horizon kept).
/// One slider sets every ε.
pub const SMOOTHING_CHROMA_EPSILON: f32 = 0.032;

/// [`AdjustmentSmoothing`]'s ε at `strength` 1 for HslBands and
/// PerceptualHsl, which decide on the input's chroma smoothed (self-guided,
/// per opponent plane `v_k − Y`), in the stage's units²: an orange/blue step
/// (var ≈ 0.06) is kept, a JPEG's chroma noise (var ≈ 1e-4) averaged (Pass
/// 94a run R4: the coloured subjects' sharpness 0.947, a hue step exact,
/// a sky photo's cloud spots 24.5 → 0.0 per MP).
pub const SMOOTHING_DECISION_EPSILON: f32 = 1e-3;

impl AdjustmentSmoothing {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        within(
            &format!("{field}.smoothing.radius"),
            self.radius,
            0.001,
            0.1,
        )?;
        within(
            &format!("{field}.smoothing.strength"),
            self.strength,
            0.0,
            1.0,
        )
    }
}

/// How a [`Vignette`] changes the pixels it reaches, with `f` its falloff
/// (0 inside the midpoint, 1 at full strength).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum VignetteStyle {
    /// A gain, `v × 2^(2 × amount × f)` on every channel, which keeps hue
    /// and saturation; a RAW converter's Highlight Priority. `highlights`,
    /// `0.0..=1.0`, spares bright values from a darkening vignette:
    /// `e × (1 − highlights × smoothstep(0.5, 1, l))`. A lightening is the
    /// plain gain, so a bright colour's largest channel may pass white.
    Exposure {
        /// `0.0..=1.0`: how much a darkening vignette spares bright values.
        highlights: f32,
    },
    /// Colour Priority (E24, 0.21.0): the same gain with no protection, and
    /// a lightening held per pixel so the largest channel stops at white,
    /// `m = min(2^e, max(1, 1 / max_c v_c))` (a pixel with no positive
    /// channel takes `2^e`): every channel is scaled alike, so hue and
    /// saturation are kept, and no lightened colour clips one channel
    /// toward white; a colour already at or past white is not lightened.
    /// A darkening is `Exposure { highlights: 0.0 }`'s, to the bit. White
    /// is 1.0, so a lightening is refused (by `style`) in a pipeline with
    /// headroom, where values carry highlights above it.
    ColourPriority,
    /// A mix toward black (negative `amount`) or white (positive):
    /// `v + |amount| × f × (t − v)`, `t` 0 or 1 — the Paint Overlay style,
    /// which flattens the corners rather than scaling them. Defined on
    /// display-referred values: refused in a linear stage and in an SDR
    /// stage of an HDR pipeline with headroom, where "white" is not 1.
    PaintOverlay,
}

/// A vignette, placed by the caller and fitted to a rectangle: centred at
/// `centre` with half-extents `half_size` (both in normalised frame
/// coordinates, like a mask polygon — x a fraction of the frame's width, y of
/// its height), turned `rotation_degrees` clockwise about its centre. A host
/// fits it to its crop to get post-crop vignetting. `midpoint`, `roundness`
/// and `feather` shape the falloff, measured so that the rectangle's corners
/// are always at 1; `style` says what it does there (a gain, with optional
/// highlight protection, or a paint overlay). The exact maths is stated in
/// `src/color/effects.rs`.
///
/// Above 1.0 the `Exposure` style is a pure multiplier (`2^(2 × amount ×
/// f)`), so it scales a highlight as it scales a midtone; highlight
/// protection reads the luminance clamped to `0..=1` in an SDR pipeline,
/// so everything past white is fully bright, and the tone on PQ's scale in
/// an HDR pipeline with headroom (white 0.57 protected in the master, 4×
/// white 0.99; Pass 77). `PaintOverlay` is refused where values exceed 1.
///
/// The grade runs on the frame *before* framing straightens it. A crop taken
/// after `framing.rotate_degrees = θ` covers, in the graded frame, the crop
/// rectangle turned back by `−θ` about the frame's centre: give its centre
/// mapped back that way and `rotation_degrees = −θ` (`framing_crop` gives
/// the crop in pixels, `Outside::Crop` included). Under a `framing.transform`
/// the crop maps back to a quadrilateral, not a rectangle, and this fit is
/// only an approximation of it.
///
/// `amount` `0.0` is the identity and leaves every sample bit-identical.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Vignette {
    /// `-1.0..=1.0`: negative darkens the corners, positive lightens them.
    pub amount: f32,
    /// `0.0..=1.0`: where the falloff begins, from the centre (0) to the
    /// corners (1).
    pub midpoint: f32,
    /// `-1.0..=1.0`: `-1` follows the rectangle, `0` is the ellipse through
    /// its edges, `1` is a circle in pixels (the rectangle's shorter
    /// half-extent).
    pub roundness: f32,
    /// `0.0..=1.0`: the width of the transition.
    pub feather: f32,
    /// What the vignette does to a pixel it reaches.
    pub style: VignetteStyle,
    /// The centre, in normalised frame coordinates.
    pub centre: crate::color::mask::Point,
    /// Half the width and half the height of the rectangle the vignette is
    /// fitted to, in normalised frame coordinates. Both > 0.
    pub half_size: crate::color::mask::Point,
    /// `-45.0..=45.0`: the rectangle's rotation about `centre`, positive
    /// clockwise on screen (the direction `framing.rotate_degrees` turns a
    /// picture), so a straightened crop gets a vignette that follows it.
    pub rotation_degrees: f32,
}

/// Film grain: smooth value noise on a lattice laid over the frame, hashed
/// from the caller's `seed` and the lattice position, so it is reproducible
/// byte for byte and lands on the same parts of the picture on a region
/// render and on the export. Added to the stage's luminance (no colour),
/// weighted toward the midtones, zero-mean. The exact maths is stated in
/// `src/color/effects.rs`; its weights are placed for display-referred
/// values, so run it in an `Encoded` stage.
///
/// Above 1.0, in an SDR pipeline, the midtone weight `4l(1 − l)` reads the
/// luminance clamped to `0..=1`, so it is 0: nothing past white gets grain.
/// In an HDR pipeline with headroom it reads the tone on PQ's scale (Pass
/// 77): in the master the weight is 0.70 at white, 0.45 at 2× and 0.12 at
/// 4×, so grain carries on into the headroom and fades toward 1000 cd/m².
///
/// 0.21.0 (E43): the strength by tone is stated (`response`), and a colour
/// grain may ride beside the luminance grain (`chroma`). Both are required;
/// `response: Midtones` with `chroma.amount` 0 is 0.20.0's grain, byte for
/// byte.
///
/// `amount` and `chroma.amount` both `0.0` is the identity and leaves every
/// sample bit-identical.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Grain {
    /// `0.0..=1.0`: the luminance grain; `0.0` adds none.
    pub amount: f32,
    /// `0.0002..=0.02` of the frame's shorter side: the lattice cell, the
    /// grain's size. A preview downscaled far enough puts several cells in
    /// a pixel and shows the grain as fine noise; that is what it is.
    pub size: f32,
    /// `0.0..=1.0`: `0` is smooth, uniform grain; `1` mixes in coarser
    /// clumps.
    pub roughness: f32,
    /// Reproducibility is the caller's: the same seed gives the same grain.
    pub seed: u64,
    /// How strong the grain is at each tone `l` (the same `l` as before:
    /// the stage's luminance clamped to `0..=1`, or the tone on PQ's scale
    /// in an HDR pipeline with headroom). The weight multiplies both the
    /// luminance and the colour grain.
    pub response: GrainResponse,
    /// A colour grain beside the luminance grain: what a colour negative's
    /// dye clouds add. `amount` 0 adds none.
    pub chroma: ChromaGrain,
}

/// How strong [`Grain`] is at each tone `l` in `0..=1`: the weight `w(l)`
/// the grain is multiplied by.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GrainResponse {
    /// `w = 4 l (1 − l)`: 1 at mid grey, 0 at black and white — print
    /// film's grain, strongest in the midtones (0.20.0's only response).
    Midtones,
    /// The caller's curve: `x` the tone `l` in `0..=1`, `y` the weight in
    /// `0..=2`, at least two points, `x` strictly increasing, a monotone
    /// cubic between them and flat past the ends (as [`Curves`]' are). A
    /// flat `y = 1` is one strength everywhere; a scanned negative's grain,
    /// strongest in the shadows, is a curve falling from the left.
    Curve(Curve),
}

/// The colour grain of a [`Grain`]: two more noises, each built as the
/// luminance grain's is (the same roughness, from their own streams of the
/// same seed), on a lattice `size` times the luminance grain's cell, added
/// along two directions that carry no luminance in the stage's weights. The
/// maths is in `src/color/effects.rs`. Refused on a single-channel image
/// unless `amount` is 0.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ChromaGrain {
    /// `0.0..=1.0`, on the luminance grain's scale (at 1 each of the two
    /// directions has the spread the luminance grain has at 1); `0.0` adds
    /// none.
    pub amount: f32,
    /// `1.0..=4.0`: the colour grain's cell as a multiple of the luminance
    /// grain's (dye clouds are larger than silver grains).
    pub size: f32,
}

impl ChromaGrain {
    /// No colour grain.
    pub const NONE: ChromaGrain = ChromaGrain {
        amount: 0.0,
        size: 1.0,
    };
}

/// E41: halation, the red-orange glow film without an anti-halation layer
/// puts around bright highlights — light that passed through the emulsion,
/// bounced off the base and came back into the red layer around where it
/// went in.
///
/// ```text
/// L   = Σ luma_i v_i                     the stage's luminance (the sample on grey)
/// l   = clamp(L, 0, 1), or the tone on PQ's scale in an HDR pipeline with headroom
/// k   = smoothstep(threshold, threshold + softness, l)   a step when softness = 0
/// e   = k × max(L, 0)                    the excitation: the light the highlight sends back
/// g   = B³(e)                            three exact box means of radius r (`glow.rs`)
/// v_c = v_c + amount × c_c × g           c: `colour` moved into the stage's space
/// ```
///
/// `r = max(1, round(√(σ² + ¼) − ½))` pixels with `σ = radius × the frame's
/// shorter side`: three boxes of radius `r` are a Gaussian of standard
/// deviation `√(r(r + 1))`, the nearest to `σ`. The op reads `3r` pixels
/// past the one it writes, which is its reach: a region whose margin covers
/// it is the full render cut, and the sums are exact (fixed point), so the
/// glow is the same at any thread count.
///
/// **In a linear stage** (LinearWorking, Encoded `LinearSrgb` or
/// `LinearPixlRgb`) this is light: `e` is linear luminance, so a highlight
/// four times white sends back four times the light, and the glow is added
/// as light. **In an encoded stage** the same arithmetic runs on the encoded
/// values: `e` is the encoded luminance above the threshold and the glow is
/// added to encoded values, as an editor's Add layer over a blurred
/// highlight copy — softer in the highlights, stronger in the shadows than
/// the same numbers in light, and what a host's "look stage" after the grade
/// gives. Nothing is clamped either way.
///
/// `colour` is stated in `space` and moved once at plan time into the stage's
/// space exactly as [`AddColour`]'s is (refused as it is: negative or
/// non-finite, not neutral on one channel, an HDR space outside an HDR
/// pipeline). `amount` `0.0` is the identity and leaves every sample
/// bit-identical.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Halation {
    /// `0.0..=1.0`: how much of the excitation comes back as glow; `0.0`
    /// is the identity.
    pub amount: f32,
    /// `0.0..=1.0`, on `l`: where the highlights that glow begin.
    pub threshold: f32,
    /// `0.0..=1.0`, on `l`: the width of the knee above `threshold`.
    pub softness: f32,
    /// `0.001..=0.1` of the frame's shorter side: the glow's spread, the
    /// Gaussian's standard deviation.
    pub radius: f32,
    /// The glow's colour (red to orange for film), each component ≥ 0.
    pub colour: Rgb,
    /// The space `colour` is stated in.
    pub space: crate::color::ColourSpaceRef,
}

/// Where a [`Bloom`]'s light comes from.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum BloomSource {
    /// The whole picture, mixed back (a Pro-Mist or Glimmerglass filter:
    /// the shadows lift, the edges soften, a flat field keeps its level).
    All,
    /// The highlights only, added back (a glow). `threshold` and
    /// `softness`, each `0.0..=1.0` on `l`, place the knee as
    /// [`Halation`]'s do.
    Highlights {
        /// `0.0..=1.0` on the tone `l`: where the highlights begin.
        threshold: f32,
        /// `0.0..=1.0` on the tone `l`: the width of the knee above `threshold`.
        softness: f32,
    },
}

/// E42: bloom or diffusion, on [`Halation`]'s kernel.
///
/// ```text
/// k   = 1                                            All
///     = smoothstep(threshold, threshold + softness, l)   Highlights
/// s_c = k × v_c                                      per channel
/// b_c = B³(s_c)                                      three exact box means of radius r
/// All:        v_c = (1 − amount) × v_c + amount × c_c × b_c   a mix: a flat field under a white c keeps its level
/// Highlights: v_c = v_c + amount × c_c × b_c                   an add: the glow of the highlights' own colour
/// ```
///
/// `l`, `r`, the reach `3r`, `colour` and the linear or encoded stage are
/// [`Halation`]'s: in a linear stage the blur spreads light, in an encoded
/// stage it spreads encoded values (an editor's blurred-copy look). A
/// `colour` other than white is the warmth: a warm diffusion filter is
/// `(1.0, 0.92, 0.8)`, say. Nothing is clamped. `amount` `0.0` is the
/// identity and leaves every sample bit-identical.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Bloom {
    /// `0.0..=1.0`; `0.0` is the identity.
    pub amount: f32,
    /// `0.001..=0.1` of the frame's shorter side: the blur's standard
    /// deviation.
    pub radius: f32,
    /// What is blurred, and whether it is mixed or added back.
    pub source: BloomSource,
    /// The tint the blurred light comes back in, each component ≥ 0;
    /// white for none.
    pub colour: Rgb,
    /// The space `colour` is stated in.
    pub space: crate::color::ColourSpaceRef,
}

/// E44: subtractive colour density. Slide and dye-transfer film darken a
/// colour as they saturate it; this darkens a colour in proportion to its
/// chroma, more or less per hue band, and leaves neutrals alone. Per pixel,
/// in ICtCp as [`GradeOp::PerceptualHsl`] (the stage's value to linear
/// light, Rec.2020 at 203 cd/m², LMS, PQ, ICtCp):
///
/// ```text
/// C, h  = hypot(Ct, Cp), atan2(Cp, Ct)
/// d(h)  = the eight `bands` blended periodically and piecewise-linearly
///         between PerceptualHsl's band centres
/// t     = min(C / 0.25, 1)             0.25: about an sRGB primary's chroma
/// I'    = PQ(PQ⁻¹(I) × 2^(−amount × d(h) × t))   moved as linear light
/// Ct, Cp kept
/// ```
///
/// So at `amount` 1 and a band at 1 a fully saturated colour loses one
/// stop, a half-saturated one half a stop, a neutral nothing; a negative
/// `amount` lightens saturated colour instead. Keeping `Ct, Cp` while `I`
/// falls makes the colour denser, not greyer. Pointwise, so a region and
/// any thread count give the same pixels. A pixel outside Rec.2020's LMS
/// cone is left as it was and counted, as PerceptualHsl's is; a colour
/// pushed out of the visible range is the guard's in the master and written
/// as computed elsewhere. Refused on a single-channel image. `amount` 0 or
/// every band 0 is the identity and leaves every sample bit-identical; a
/// pixel whose change is 0, or whose chroma is below 1e-4 (a neutral to
/// rounding; there the darkening would be 0.0004 stop), keeps its bits.
///
/// A hue swap beyond ±30° needs no new op: [`BandAdjust::hue`] takes
/// `-180..=180` per band, and [`Curves::hue_vs_hue`] any offset.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Density {
    /// `-1.0..=1.0`, in stops at full chroma: positive darkens saturated
    /// colour; `0.0` is the identity.
    pub amount: f32,
    /// Per band, `-1.0..=1.0`: how much of `amount` each hue takes.
    pub bands: DensityBands,
}

/// [`Density`]'s eight band weights, named as [`HslBands`]' bands are.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DensityBands {
    /// Weight of the red band, `-1.0..=1.0`.
    pub red: f32,
    /// Weight of the orange band, `-1.0..=1.0`.
    pub orange: f32,
    /// Weight of the yellow band, `-1.0..=1.0`.
    pub yellow: f32,
    /// Weight of the green band, `-1.0..=1.0`.
    pub green: f32,
    /// Weight of the aqua band, `-1.0..=1.0`.
    pub aqua: f32,
    /// Weight of the blue band, `-1.0..=1.0`.
    pub blue: f32,
    /// Weight of the purple band, `-1.0..=1.0`.
    pub purple: f32,
    /// Weight of the magenta band, `-1.0..=1.0`.
    pub magenta: f32,
}

impl DensityBands {
    /// Every band at 1: `amount` alone decides.
    pub const ALL: DensityBands = DensityBands {
        red: 1.0,
        orange: 1.0,
        yellow: 1.0,
        green: 1.0,
        aqua: 1.0,
        blue: 1.0,
        purple: 1.0,
        magenta: 1.0,
    };

    pub(crate) fn weights(&self) -> [f32; 8] {
        [
            self.red,
            self.orange,
            self.yellow,
            self.green,
            self.aqua,
            self.blue,
            self.purple,
            self.magenta,
        ]
    }
}

impl Density {
    /// `amount` 0 or every band 0.
    pub(crate) fn is_identity(&self) -> bool {
        self.amount == 0.0 || self.bands.weights().iter().all(|&w| w == 0.0)
    }
}

/// One colour wheel: a hue and saturation that tint, and a luminance that
/// lifts or lowers.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Wheel {
    /// Degrees, `0.0..=360.0`, the direction of the tint.
    pub hue: f32,
    /// `0.0..=1.0`, the strength of the tint; `0.0` tints nothing.
    pub saturation: f32,
    /// `-1.0..=1.0`; `0.0` is the identity.
    pub luminance: f32,
}

impl Wheel {
    /// No tint and no luminance change.
    pub const IDENTITY: Wheel = Wheel {
        hue: 0.0,
        saturation: 0.0,
        luminance: 0.0,
    };
}

/// Three-way colour grading, as a RAW converter's Color Grading panel has it:
/// a wheel for the shadows, the midtones and the highlights (each weighted by
/// the pixel's luminance), and a global wheel over all of them. `blending`
/// widens the overlap between the three ranges and `balance` hands more of
/// the tonal range to the highlights wheel (positive) or to the shadows wheel
/// (negative), as the panel's Balance slider does. Tints move chroma only and
/// leave the stage's luminance where it was; the wheels' luminance moves
/// luminance only. The exact maths is stated in `src/color/effects.rs`; its
/// ranges are placed for display-referred values, so run it in an `Encoded`
/// stage.
///
/// A Calibration panel's Shadows tint — a green–magenta shift confined to
/// the shadows — is the shadows wheel at hue 120° (green) or 300°
/// (magenta), with `balance` and `blending` placing the range; the panel's
/// primaries are a [`ChannelMixer`].
///
/// Above 1.0 the ranges read the luminance clamped to `0..=1` in an SDR
/// pipeline, so everything past white is highlights; in an HDR pipeline
/// with headroom they read the tone on PQ's scale (Pass 77; in the master
/// white is 0.87 highlights, 2× white wholly). The tints and lifts are absolute amounts, added
/// as they are to a highlight at 4.0 as to one at 1.0.
///
/// Every wheel at [`Wheel::IDENTITY`] is the identity and leaves every sample
/// bit-identical.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ColourGrade {
    /// Tint and luminance weighted toward the darks.
    pub shadows: Wheel,
    /// Tint and luminance weighted toward the middle.
    pub midtones: Wheel,
    /// Tint and luminance weighted toward the lights.
    pub highlights: Wheel,
    /// Tint and luminance over every tone.
    pub global: Wheel,
    /// `0.0..=1.0`: overlap between the three ranges.
    pub blending: f32,
    /// `-1.0..=1.0`: positive gives more of the tonal range to the
    /// highlights (the crossovers move down), negative to the shadows;
    /// `0.0` leaves the crossovers at a third and two thirds.
    pub balance: f32,
    /// Pass 94a: the op's adjustment smoothed where the picture is flat
    /// ([`AdjustmentSmoothing`]); `None` is the op as it always ran.
    pub smoothing: Option<AdjustmentSmoothing>,
}

/// Log wheels (E74): an RGB offset for the shadows, the midtones and the
/// highlights, split by the stage's luma at `low_range` and `high_range`,
/// and an `offset` over all of them — a colourist's Log wheels. The
/// partition is PIXL's own, stated here (the form Resolve uses is
/// unpublished; match it by eye). Per pixel, with `y = Σ luma_c v_c` the
/// stage's luma over its own values (the luma weights of the space's
/// primaries; the sample itself on one channel), unclamped and in every
/// pipeline (no tone scale: the ranges are in the stage's values), and
/// `t = transition`:
///
/// ```text
/// w_s = 1 − S(low − t, low + t, y)          the shadows' weight
/// w_h = S(high − t, high + t, y)            the highlights' weight
/// w_m = 1 − w_s − w_h                       the midtones'
/// Δ_c = offset_c + midtone_c + w_s (shadow_c − midtone_c) + w_h (highlight_c − midtone_c)
/// v_c = v_c + Δ_c                           Δ_c = 0 adds nothing (not even −0)
/// ```
///
/// `S(a, b, y)` is smoothstep (0 at and below `a`, 1 at and above `b`,
/// `u²(3 − 2u)` between, `u = (y − a)/(b − a)`); at `t = 0` it is a step,
/// 1 from `y = low` (`high`) up. `Δ` is `offset + w_s shadow + w_m midtone +
/// w_h highlight`, written so that the three wheels set equal to `k` give
/// `offset + k` exactly: **equal wheels are an offset, bit for bit**, and
/// `shadow` alone leaves every pixel with `y ≥ low + t` untouched. Between
/// the ranges the weights sum to 1, so no tone is moved twice or missed.
///
/// Where it runs: any `Encoded` stage that is not linear light — a log
/// space (`AcesCct`, `DavinciIntermediate`, `PixlLog`; where its ranges
/// mean what a colourist expects: ACEScct's 18% grey is 0.414 and white
/// 0.555), a display-referred space or a PQ/HLG signal. In linear light
/// (`LinearWorking`, `Encoded { LinearSrgb | LinearPixlRgb |
/// LinearDisplayP3 }`) an offset is a flare and the ranges are crowded into
/// the bottom of the scale, so it is refused by the stage's `space`.
///
/// Refused by field: a non-finite value; `transition < 0`; `low_range +
/// transition > high_range − transition` (the midtones' weight would go
/// negative); on a single-channel image a wheel or offset whose three
/// components differ. Every wheel and the offset at zero is the identity,
/// bit-identical. Pointwise: a region is the full render cut, at any thread
/// count.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LogWheels {
    /// Added in the shadows (`y` below `low_range`), per channel, in the
    /// stage's values.
    pub shadow: Rgb,
    /// Added between the ranges.
    pub midtone: Rgb,
    /// Added in the highlights (`y` above `high_range`).
    pub highlight: Rgb,
    /// Added everywhere.
    pub offset: Rgb,
    /// The luma where the shadows hand over to the midtones.
    pub low_range: f32,
    /// The luma where the midtones hand over to the highlights.
    pub high_range: f32,
    /// The half-width of each handover, `≥ 0`; `0` is a hard step.
    pub transition: f32,
    /// The op's adjustment smoothed where the picture is flat
    /// ([`AdjustmentSmoothing`]); `None` is the op as stated.
    pub smoothing: Option<AdjustmentSmoothing>,
}

impl LogWheels {
    /// Whether every wheel and the offset are zero.
    pub(crate) fn is_identity(&self) -> bool {
        [self.shadow, self.midtone, self.highlight, self.offset]
            .iter()
            .all(|w| w.r == 0.0 && w.g == 0.0 && w.b == 0.0)
    }
}

/// A 3 × 3 matrix over the stage's RGB, one row per output channel:
///
/// ```text
/// R' = red.r   · R + red.g   · G + red.b   · B
/// G' = green.r · R + green.g · G + green.b · B
/// B' = blue.r  · R + blue.g  · G + blue.b  · B
/// ```
///
/// The identity is `red = (1, 0, 0)`, `green = (0, 1, 0)`, `blue = (0, 0, 1)`
/// and leaves every sample bit-identical. In a linear stage this is also how
/// a **Calibration** panel's primary shifts are expressed: the host builds
/// the matrix that moves the primaries it wants moved (a primary's hue
/// slider turns its column toward a neighbour, its saturation slider scales
/// the column away from the neutral axis; keep each column's luminance, the
/// stage's luma weights dotted with it, where it was if the slider should
/// not brighten). The panel's shadow tint is a [`ColourGrade`] shadows
/// wheel. It is linear, so it means the same above 1.0 as below it.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ChannelMixer {
    /// The red output's weights on the input's red, green and blue.
    pub red: Rgb,
    /// The green output's weights on the input's red, green and blue.
    pub green: Rgb,
    /// The blue output's weights on the input's red, green and blue.
    pub blue: Rgb,
}

impl ChannelMixer {
    /// Each output is its own input channel.
    pub const IDENTITY: ChannelMixer = ChannelMixer {
        red: Rgb {
            r: 1.0,
            g: 0.0,
            b: 0.0,
        },
        green: Rgb {
            r: 0.0,
            g: 1.0,
            b: 0.0,
        },
        blue: Rgb {
            r: 0.0,
            g: 0.0,
            b: 1.0,
        },
    };

    pub(crate) fn rows(&self) -> [[f32; 3]; 3] {
        [
            self.red.as_array(),
            self.green.as_array(),
            self.blue.as_array(),
        ]
    }
}

// ── Reports ──────────────────────────────────────────────────────────────────

/// What the grade did, with the numbers it actually used.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradeReport {
    /// One entry per layer, in order — including the ones that did nothing.
    pub layers: Vec<GradeLayerReport>,
    /// Samples that had to be clamped, or the device's statement that it did
    /// not count them.
    ///
    /// Counted over what the ops ran over: a masked layer or group runs over
    /// its `MaskReport::ran_over` (E37), so a sample outside it, whose result
    /// the mask discards, is not counted. A layer's composite counts only
    /// the pixels it reaches.
    pub clamped_samples: ClampedSamples,
    /// One entry per `Qualifier`, in order across the whole grade: the
    /// fraction of pixels its mask selected at all (`mask > 0.001`), so a key
    /// that found nothing can be told from one that worked. Inside a masked
    /// layer or group, a fraction of its `MaskReport::ran_over`.
    pub qualifier_coverage: Vec<f32>,
    /// Under `ColourPolicy::Master`, on colour: the pixels the guard pulled
    /// back onto the visible range's edge after a step pushed them out,
    /// counted once per step that did (Pass 78; the maths is on
    /// `color::pixlrgb::Guard`). `None` where no guard runs. A step inside
    /// a masked layer counts over its `MaskReport::ran_over`; the step after
    /// its composite, over the whole buffer.
    pub guarded_pixels: Option<u64>,
    /// Wall-clock time of the whole grade, in milliseconds.
    pub grade_ms: u64,
}

/// Samples a grade clamped, or a device that did not count them.
///
/// A GPU grade does not count sampled clamps yet; it reports [`NotCounted`]
/// rather than a zero that could be mistaken for an exact count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ClampedSamples {
    /// The exact number of samples clamped.
    Counted(u64),
    /// The device ran the grade without counting clamped samples.
    NotCounted,
}

/// What one layer did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradeLayerReport {
    /// Whatever the request called it.
    pub name: String,
    /// `false` when the layer was disabled, or its opacity was `0.0`, or its
    /// mask selected nothing: the stages did not run and `stages` is empty.
    /// The pixels are bit-identical to what the layer was given.
    pub applied: bool,
    /// The layer's opacity as the request stated it, `0.0..=1.0`.
    pub opacity: f32,
    /// The blend, as words: `"normal"`, `"multiply in sRGB"`.
    pub blend: String,
    /// The layer's own mask, when it had one.
    pub mask: Option<MaskReport>,
    /// One entry per `GradeOp::Masked` inside this layer, in the order they
    /// were evaluated.
    pub masks: Vec<MaskReport>,
    /// One entry per stage that ran, in order.
    pub stages: Vec<GradeStageReport>,
    /// Wall-clock time of the layer, in milliseconds.
    pub layer_ms: u64,
}

/// What one stage of a layer did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradeStageReport {
    /// The stage's space in words, noting where its luma weights were assumed.
    pub space: String,
    /// One line per operation, in order, e.g.
    /// `"3D LUT film_look.cube (size 33, tetrahedral, amount 1.00)"`.
    pub ops: Vec<String>,
}

// ── Validation ───────────────────────────────────────────────────────────────

fn finite(field: impl std::fmt::Display, v: f32) -> Result<(), PixlError> {
    if !v.is_finite() {
        return Err(PixlError::invalid(
            &field.to_string(),
            format!("must be a finite number, got {v}"),
        ));
    }
    Ok(())
}

pub(crate) fn within(field: &str, v: f32, lo: f32, hi: f32) -> Result<(), PixlError> {
    finite(field, v)?;
    if !(lo..=hi).contains(&v) {
        return Err(PixlError::invalid(
            field,
            format!("must be {lo}–{hi}, got {v}"),
        ));
    }
    Ok(())
}

fn rgb_finite(field: impl std::fmt::Display, v: Rgb) -> Result<(), PixlError> {
    if !v.is_finite() {
        return Err(PixlError::invalid(
            &field.to_string(),
            format!("every component must be finite, got {v:?}"),
        ));
    }
    Ok(())
}

/// A colour of light: every component finite and `≥ 0`, and neutral on a
/// single-channel image.
fn check_light(field: &str, v: Rgb, grey: bool) -> Result<(), PixlError> {
    rgb_each(
        field,
        v,
        |c| c >= 0.0,
        "must be ≥ 0 — a colour of light has no negative component",
    )?;
    if grey && !(v.r == v.g && v.g == v.b) {
        return Err(PixlError::invalid(
            field,
            "a single-channel image takes only a neutral colour (r = g = b) — set pixel.channels to 3 for a coloured one",
        ));
    }
    Ok(())
}

fn rgb_each(field: &str, v: Rgb, ok: impl Fn(f32) -> bool, rule: &str) -> Result<(), PixlError> {
    rgb_finite(field, v)?;
    for (name, c) in [("r", v.r), ("g", v.g), ("b", v.b)] {
        if !ok(c) {
            return Err(PixlError::invalid(
                &format!("{field}.{name}"),
                format!("{rule}, got {c}"),
            ));
        }
    }
    Ok(())
}

impl Primary {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        finite(format_args!("{field}.exposure"), self.exposure)?;
        rgb_finite(format_args!("{field}.lift"), self.lift)?;
        rgb_each(
            &format!("{field}.gamma"),
            self.gamma,
            |c| c > 0.0,
            "must be > 0",
        )?;
        rgb_finite(format_args!("{field}.gain"), self.gain)?;
        finite(format_args!("{field}.contrast"), self.contrast)?;
        finite(format_args!("{field}.contrast_pivot"), self.contrast_pivot)?;
        finite(format_args!("{field}.saturation"), self.saturation)?;
        finite(format_args!("{field}.hue_shift"), self.hue_shift)?;
        Ok(())
    }

    /// The parts of a primary that have no meaning on one channel.
    fn validate_for_grey(&self, field: &str) -> Result<(), PixlError> {
        if self.saturation != 1.0 {
            return Err(PixlError::invalid(
                &format!("{field}.saturation"),
                "a single-channel image has no saturation to change — set it to 1.0, or set pixel.channels to 3",
            ));
        }
        if self.hue_shift != 0.0 {
            return Err(PixlError::invalid(
                &format!("{field}.hue_shift"),
                "a single-channel image has no hue to shift — set it to 0.0, or set pixel.channels to 3",
            ));
        }
        Ok(())
    }
}

impl KeyBand {
    fn validate(&self, field: &str, hue: bool) -> Result<(), PixlError> {
        if hue {
            finite(format_args!("{field}.centre"), self.centre)?;
            within(&format!("{field}.width"), self.width, 0.0, 360.0)?;
            within(&format!("{field}.softness"), self.softness, 0.0, 360.0)?;
        } else {
            within(&format!("{field}.centre"), self.centre, 0.0, 1.0)?;
            within(&format!("{field}.width"), self.width, 0.0, 1.0)?;
            within(&format!("{field}.softness"), self.softness, 0.0, 1.0)?;
        }
        Ok(())
    }
}

impl HslKey {
    pub(super) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.hue.is_none() && self.saturation.is_none() && self.luma.is_none() {
            return Err(PixlError::invalid(
                field,
                "a key with no hue, saturation or luma band selects the whole image — use GradeOp::Primary",
            ));
        }
        if let Some(b) = &self.hue {
            b.validate(&format!("{field}.hue"), true)?;
        }
        if let Some(b) = &self.saturation {
            b.validate(&format!("{field}.saturation"), false)?;
        }
        if let Some(b) = &self.luma {
            b.validate(&format!("{field}.luma"), false)?;
        }
        Ok(())
    }
}

impl Curve {
    /// `bounded` for the hue curves, whose `x` is hue/360, and the
    /// saturation curve, whose `x` is an HSV saturation: neither leaves
    /// `0..=1`. The others take any `x ≥ 0` here, and the stage decides at
    /// plan time whether above 1 means anything.
    fn validate(&self, field: &str, bounded: bool) -> Result<(), PixlError> {
        if self.points.len() < 2 {
            return Err(PixlError::invalid(
                field,
                format!(
                    "a curve needs at least two control points, got {}",
                    self.points.len()
                ),
            ));
        }
        let mut last_x = f32::NEG_INFINITY;
        for (i, p) in self.points.iter().enumerate() {
            let x_field = format!("{field}.points[{i}].x");
            if bounded {
                within(&x_field, p.x, 0.0, 1.0)?;
            } else {
                finite(&x_field, p.x)?;
                if p.x < 0.0 {
                    return Err(PixlError::invalid(
                        &x_field,
                        format!("must be at least 0, got {}", p.x),
                    ));
                }
            }
            finite(format_args!("{field}.points[{i}].y"), p.y)?;
            if p.x <= last_x {
                return Err(PixlError::invalid(
                    &format!("{field}.points[{i}].x"),
                    format!(
                        "control points must have strictly increasing x, but {} follows {last_x}",
                        p.x
                    ),
                ));
            }
            // Pass 98: closer than this, a segment's Δy/Δx is infinite.
            if p.x - last_x < CURVE_DX_MIN {
                return Err(PixlError::invalid(
                    &format!("{field}.points[{i}].x"),
                    format!(
                        "control points must be at least {CURVE_DX_MIN} apart in x, but {} follows {last_x}",
                        p.x
                    ),
                ));
            }
            last_x = p.x;
        }
        Ok(())
    }
}

impl Curves {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        let all = [
            ("master", &self.master),
            ("red", &self.red),
            ("green", &self.green),
            ("blue", &self.blue),
            ("luma_vs_saturation", &self.luma_vs_saturation),
            ("hue_vs_saturation", &self.hue_vs_saturation),
            ("hue_vs_hue", &self.hue_vs_hue),
            ("hue_vs_luma", &self.hue_vs_luma),
            ("saturation_vs_saturation", &self.saturation_vs_saturation),
        ];
        if all.iter().all(|(_, c)| c.is_none()) {
            return Err(PixlError::invalid(
                field,
                "every curve is None, which does nothing — remove the op",
            ));
        }
        for (name, curve) in all {
            if let Some(c) = curve {
                // The hue curves' x is hue/360 and the saturation curve's
                // an HSV saturation: both stay within 0..=1.
                let bounded = matches!(
                    name,
                    "hue_vs_saturation" | "hue_vs_hue" | "hue_vs_luma" | "saturation_vs_saturation"
                );
                c.validate(&format!("{field}.{name}"), bounded)?;
            }
        }
        Ok(())
    }

    /// The first control point of a tonal curve that sits above 1, as
    /// `(field suffix, x)`: what a display-referred stage refuses.
    pub(crate) fn first_point_above_one(&self) -> Option<(String, f32)> {
        [
            ("master", &self.master),
            ("red", &self.red),
            ("green", &self.green),
            ("blue", &self.blue),
            ("luma_vs_saturation", &self.luma_vs_saturation),
        ]
        .into_iter()
        .find_map(|(name, curve)| {
            let c = curve.as_ref()?;
            c.points
                .iter()
                .position(|p| p.x > 1.0)
                .map(|i| (format!("{name}.points[{i}].x"), c.points[i].x))
        })
    }

    /// Whether any curve here needs three channels.
    fn touches_chroma(&self) -> bool {
        self.red.is_some()
            || self.green.is_some()
            || self.blue.is_some()
            || self.luma_vs_saturation.is_some()
            || self.hue_vs_saturation.is_some()
            || self.hue_vs_hue.is_some()
            || self.hue_vs_luma.is_some()
            || self.saturation_vs_saturation.is_some()
    }
}

impl HslBands {
    /// Every band at [`BandAdjust::IDENTITY`].
    pub(crate) fn is_identity(&self) -> bool {
        self.bands().iter().all(|b| *b == BandAdjust::IDENTITY)
    }

    pub(crate) fn bands(&self) -> [BandAdjust; 8] {
        [
            self.red,
            self.orange,
            self.yellow,
            self.green,
            self.aqua,
            self.blue,
            self.purple,
            self.magenta,
        ]
    }

    fn validate(&self, field: &str) -> Result<(), PixlError> {
        const NAMES: [&str; 8] = [
            "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
        ];
        for (name, b) in NAMES.iter().zip(self.bands()) {
            within(&format!("{field}.{name}.hue"), b.hue, -180.0, 180.0)?;
            within(
                &format!("{field}.{name}.saturation"),
                b.saturation,
                -1.0,
                1.0,
            )?;
            within(&format!("{field}.{name}.luminance"), b.luminance, -1.0, 1.0)?;
        }
        Ok(())
    }
}

impl GradeOp {
    /// The op's adjustment smoothing (Pass 94a), on the ops that take one.
    pub(crate) fn smoothing(&self) -> Option<AdjustmentSmoothing> {
        match self {
            GradeOp::Dehaze(Dehaze { smoothing, .. })
            | GradeOp::HslBands(HslBands { smoothing, .. })
            | GradeOp::PerceptualHsl(HslBands { smoothing, .. })
            | GradeOp::Tone(Tone { smoothing, .. })
            | GradeOp::Qualifier { smoothing, .. }
            | GradeOp::ColourGrade(ColourGrade { smoothing, .. })
            | GradeOp::LogWheels(LogWheels { smoothing, .. })
            | GradeOp::Vibrance(Vibrance { smoothing, .. }) => *smoothing,
            _ => None,
        }
    }

    /// Everything that can be checked without pixels or I/O. `grey` is set when
    /// the request already states a single-channel output, so the operations
    /// that need hue or saturation can be refused by field name now rather than
    /// after decoding.
    fn validate(&self, field: &str, grey: bool) -> Result<(), PixlError> {
        if let Some(s) = self.smoothing() {
            s.validate(field)?;
        }
        match self {
            GradeOp::Lut { amount, lut, .. } => {
                within(&format!("{field}.amount"), *amount, 0.0, 1.0)?;
                match lut {
                    LutRef::Path(p) if p.is_empty() => {
                        return Err(PixlError::invalid(
                            &format!("{field}.lut"),
                            "must name a .cube file",
                        ));
                    }
                    LutRef::Cube(t) if t.trim().is_empty() => {
                        return Err(PixlError::invalid(
                            &format!("{field}.lut"),
                            "the .cube text is empty",
                        ));
                    }
                    _ => {}
                }
            }
            GradeOp::Primary(p) => {
                p.validate(field)?;
                if grey {
                    p.validate_for_grey(field)?;
                }
            }
            GradeOp::Qualifier {
                key, correction, ..
            } => {
                key.validate(&format!("{field}.key"))?;
                correction.validate(&format!("{field}.correction"))?;
                if grey {
                    if key.hue.is_some() || key.saturation.is_some() {
                        return Err(PixlError::invalid(
                            &format!("{field}.key"),
                            "a single-channel image has no hue or saturation to key on — use a luma band only, or set pixel.channels to 3",
                        ));
                    }
                    correction.validate_for_grey(&format!("{field}.correction"))?;
                }
            }
            GradeOp::Tone(t) => {
                within(&format!("{field}.highlights"), t.highlights, -1.0, 1.0)?;
                within(&format!("{field}.shadows"), t.shadows, -1.0, 1.0)?;
                within(&format!("{field}.whites"), t.whites, -1.0, 1.0)?;
                within(&format!("{field}.blacks"), t.blacks, -1.0, 1.0)?;
                if let Some(b) = t.base {
                    b.validate(field)?;
                }
            }
            GradeOp::WhiteBalance(wb) => {
                within(
                    &format!("{field}.temperature_kelvin"),
                    wb.temperature_kelvin,
                    1667.0,
                    25000.0,
                )?;
                within(&format!("{field}.tint"), wb.tint, -0.1, 0.1)?;
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no white to balance — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::GainBalance(gb) => {
                within(
                    &format!("{field}.temperature_kelvin"),
                    gb.temperature_kelvin,
                    1667.0,
                    25000.0,
                )?;
                within(&format!("{field}.tint"), gb.tint, -0.1, 0.1)?;
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no white to balance — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::LumaPrimary(l) => {
                finite(format_args!("{field}.lift"), l.lift)?;
                finite(format_args!("{field}.gain"), l.gain)?;
                finite(format_args!("{field}.gamma"), l.gamma)?;
                if l.gamma <= 0.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.gamma"),
                        format!("must be > 0, got {}", l.gamma),
                    ));
                }
                within(&format!("{field}.mix"), l.mix, 0.0, 1.0)?;
            }
            GradeOp::Vibrance(v) => {
                within(&format!("{field}.amount"), v.amount, -1.0, 1.0)?;
                within(
                    &format!("{field}.skin_protection"),
                    v.skin_protection,
                    0.0,
                    1.0,
                )?;
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no saturation — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::ParametricCurve(p) => {
                for (name, a) in [
                    ("shadows", p.shadows),
                    ("darks", p.darks),
                    ("lights", p.lights),
                    ("highlights", p.highlights),
                ] {
                    within(&format!("{field}.{name}"), a, -1.0, 1.0)?;
                }
                if let CurveReach::Range(r) = p.reach {
                    finite(format_args!("{field}.reach"), r)?;
                    if !(r > 0.0 && r <= 0.5) {
                        return Err(PixlError::invalid(
                            &format!("{field}.reach"),
                            format!("Range must be in (0, 0.5] of the 0..=1 range, got {r}"),
                        ));
                    }
                }
                let CurveSplits { low, mid, high } = p.splits;
                for (name, v) in [("low", low), ("mid", mid), ("high", high)] {
                    finite(format_args!("{field}.splits.{name}"), v)?;
                }
                if !(0.0 < low && low < mid && mid < high && high < 1.0) {
                    return Err(PixlError::invalid(
                        &format!("{field}.splits"),
                        format!("must satisfy 0 < low < mid < high < 1, got {low}, {mid}, {high}"),
                    ));
                }
                // Pass 98: splits that close make control points that meet
                // in f32, and the curve 0/0 between them.
                let xs: Vec<f32> = p.points().iter().map(|q| q.x).collect();
                if xs.windows(2).any(|w| w[1] - w[0] < CURVE_DX_MIN) {
                    return Err(PixlError::invalid(
                        &format!("{field}.splits"),
                        format!(
                            "{low}, {mid}, {high} make control points closer than {CURVE_DX_MIN} — move the splits apart, or from 0 and 1"
                        ),
                    ));
                }
            }
            GradeOp::Curves(c) => {
                c.validate(field)?;
                if let Some(r) = c.refine_saturation {
                    within(&format!("{field}.refine_saturation"), r, 0.0, 1.0)?;
                    if c.master.is_none() {
                        return Err(PixlError::invalid(
                            &format!("{field}.refine_saturation"),
                            "refines what the master curve does to saturation, and there is no master curve — set it to None, or add a master",
                        ));
                    }
                    if grey && r != 1.0 {
                        return Err(PixlError::invalid(
                            &format!("{field}.refine_saturation"),
                            "a single-channel image has no saturation to refine — set it to None",
                        ));
                    }
                }
                if grey && c.touches_chroma() {
                    return Err(PixlError::invalid(
                        field,
                        "only the master curve applies to a single-channel image — set the others to None, or set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::HslBands(h) | GradeOp::PerceptualHsl(h) => {
                h.validate(field)?;
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no hue bands — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::Cdl(c) => {
                rgb_each(
                    &format!("{field}.slope"),
                    c.slope,
                    |v| v >= 0.0,
                    "must be ≥ 0",
                )?;
                rgb_finite(format_args!("{field}.offset"), c.offset)?;
                rgb_each(
                    &format!("{field}.power"),
                    c.power,
                    |v| v > 0.0,
                    "must be > 0",
                )?;
                finite(format_args!("{field}.saturation"), c.saturation)?;
                if c.saturation < 0.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.saturation"),
                        format!("must be ≥ 0, got {}", c.saturation),
                    ));
                }
                if grey && c.saturation != 1.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.saturation"),
                        "a single-channel image has no saturation — set it to 1.0, or set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::Denoise(d) => d.check(field, grey)?,
            GradeOp::Sharpen(s) => {
                within(&format!("{field}.amount"), s.amount, 0.0, 3.0)?;
                within(&format!("{field}.radius"), s.radius, 0.5, 3.0)?;
                within(&format!("{field}.detail"), s.detail, 0.0, 1.0)?;
                within(&format!("{field}.masking"), s.masking, 0.0, 1.0)?;
            }
            GradeOp::LocalContrast(l) => {
                within(&format!("{field}.amount"), l.amount, -1.0, 1.0)?;
                within(&format!("{field}.radius"), l.radius, 0.0005, 0.2)?;
                within(&format!("{field}.midtones"), l.midtones, 0.0, 1.0)?;
            }
            GradeOp::Dehaze(d) => {
                within(&format!("{field}.amount"), d.amount, -1.0, 1.0)?;
                within(&format!("{field}.radius"), d.radius, 0.001, 0.1)?;
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "the dark-channel prior needs colour channels — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::Vignette(v) => {
                within(&format!("{field}.amount"), v.amount, -1.0, 1.0)?;
                within(&format!("{field}.midpoint"), v.midpoint, 0.0, 1.0)?;
                within(&format!("{field}.roundness"), v.roundness, -1.0, 1.0)?;
                within(&format!("{field}.feather"), v.feather, 0.0, 1.0)?;
                if let VignetteStyle::Exposure { highlights } = v.style {
                    within(&format!("{field}.style.highlights"), highlights, 0.0, 1.0)?;
                }
                finite(format_args!("{field}.centre.x"), v.centre.x)?;
                finite(format_args!("{field}.centre.y"), v.centre.y)?;
                for (name, h) in [("x", v.half_size.x), ("y", v.half_size.y)] {
                    finite(format_args!("{field}.half_size.{name}"), h)?;
                    if h <= 0.0 {
                        return Err(PixlError::invalid(
                            &format!("{field}.half_size.{name}"),
                            format!("must be > 0, got {h}"),
                        ));
                    }
                }
                within(
                    &format!("{field}.rotation_degrees"),
                    v.rotation_degrees,
                    -45.0,
                    45.0,
                )?;
            }
            GradeOp::Grain(g) => {
                within(&format!("{field}.amount"), g.amount, 0.0, 1.0)?;
                within(&format!("{field}.size"), g.size, 0.0002, 0.02)?;
                within(&format!("{field}.roughness"), g.roughness, 0.0, 1.0)?;
                if let GrainResponse::Curve(c) = &g.response {
                    let at = format!("{field}.response.Curve");
                    // x on the tone's own 0..=1, as a hue curve's is.
                    c.validate(&at, true)?;
                    for (i, p) in c.points.iter().enumerate() {
                        within(&format!("{at}.points[{i}].y"), p.y, 0.0, 2.0)?;
                    }
                }
                within(&format!("{field}.chroma.amount"), g.chroma.amount, 0.0, 1.0)?;
                within(&format!("{field}.chroma.size"), g.chroma.size, 1.0, 4.0)?;
                if grey && g.chroma.amount != 0.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.chroma.amount"),
                        "a single-channel image has no colour to grain — set it to 0.0, or set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::Halation(h) => {
                within(&format!("{field}.amount"), h.amount, 0.0, 1.0)?;
                within(&format!("{field}.threshold"), h.threshold, 0.0, 1.0)?;
                within(&format!("{field}.softness"), h.softness, 0.0, 1.0)?;
                within(&format!("{field}.radius"), h.radius, 0.001, 0.1)?;
                check_light(&format!("{field}.colour"), h.colour, grey)?;
            }
            GradeOp::Bloom(b) => {
                within(&format!("{field}.amount"), b.amount, 0.0, 1.0)?;
                within(&format!("{field}.radius"), b.radius, 0.001, 0.1)?;
                if let BloomSource::Highlights {
                    threshold,
                    softness,
                } = b.source
                {
                    within(
                        &format!("{field}.source.Highlights.threshold"),
                        threshold,
                        0.0,
                        1.0,
                    )?;
                    within(
                        &format!("{field}.source.Highlights.softness"),
                        softness,
                        0.0,
                        1.0,
                    )?;
                }
                check_light(&format!("{field}.colour"), b.colour, grey)?;
            }
            GradeOp::Density(d) => {
                within(&format!("{field}.amount"), d.amount, -1.0, 1.0)?;
                const NAMES: [&str; 8] = [
                    "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
                ];
                for (name, w) in NAMES.iter().zip(d.bands.weights()) {
                    within(&format!("{field}.bands.{name}"), w, -1.0, 1.0)?;
                }
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no chroma to make dense — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::Levels(l) => {
                finite(format_args!("{field}.black"), l.black)?;
                finite(format_args!("{field}.white"), l.white)?;
                finite(format_args!("{field}.gamma"), l.gamma)?;
                if l.gamma <= 0.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.gamma"),
                        format!("must be > 0, got {}", l.gamma),
                    ));
                }
                if l.black >= l.white {
                    return Err(PixlError::invalid(
                        &format!("{field}.white"),
                        format!(
                            "must be above black ({}), got {} — the range white − black is the divisor",
                            l.black, l.white
                        ),
                    ));
                }
            }
            GradeOp::Threshold(t) => {
                within(&format!("{field}.level"), t.level, 0.0, 1.0)?;
            }
            GradeOp::Posterize(p) => {
                if p.levels < 2 {
                    return Err(PixlError::invalid(
                        &format!("{field}.levels"),
                        format!(
                            "must be at least 2 (evenly spaced steps from 0 to 1), got {}",
                            p.levels
                        ),
                    ));
                }
            }
            GradeOp::GradientMap(g) => {
                if g.stops.len() < 2 {
                    return Err(PixlError::invalid(
                        &format!("{field}.stops"),
                        format!(
                            "a gradient map needs at least two stops (at 0 and at 1), got {}",
                            g.stops.len()
                        ),
                    ));
                }
                let mut last = f32::NEG_INFINITY;
                for (i, s) in g.stops.iter().enumerate() {
                    let at = format!("{field}.stops[{i}]");
                    within(&format!("{at}.position"), s.position, 0.0, 1.0)?;
                    if s.position <= last {
                        return Err(PixlError::invalid(
                            &format!("{at}.position"),
                            format!(
                                "stops must have strictly increasing positions, but {} follows {last}",
                                s.position
                            ),
                        ));
                    }
                    rgb_finite(format_args!("{at}.colour"), s.colour)?;
                    if grey && !(s.colour.r == s.colour.g && s.colour.g == s.colour.b) {
                        return Err(PixlError::invalid(
                            &format!("{at}.colour"),
                            "a single-channel image takes only a neutral stop colour (r = g = b) — set pixel.channels to 3 for a coloured gradient",
                        ));
                    }
                    last = s.position;
                }
                if g.stops[0].position != 0.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.stops[0].position"),
                        format!("the first stop must be at 0, got {}", g.stops[0].position),
                    ));
                }
                let last_i = g.stops.len() - 1;
                if g.stops[last_i].position != 1.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.stops[{last_i}].position"),
                        format!(
                            "the last stop must be at 1, got {}",
                            g.stops[last_i].position
                        ),
                    ));
                }
            }
            GradeOp::SelectiveColour(s) => {
                if s.adjustments.is_empty() {
                    return Err(PixlError::invalid(
                        &format!("{field}.adjustments"),
                        "no adjustments, which does nothing — add one, or remove the op",
                    ));
                }
                for (i, a) in s.adjustments.iter().enumerate() {
                    for (name, d) in [
                        ("cyan", a.cyan),
                        ("magenta", a.magenta),
                        ("yellow", a.yellow),
                        ("black", a.black),
                    ] {
                        within(&format!("{field}.adjustments[{i}].{name}"), d, -1.0, 1.0)?;
                    }
                }
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no colour families to adjust — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::GaussianBlur(g) => {
                within(&format!("{field}.sigma"), g.sigma, 0.5, 3.0)?;
            }
            GradeOp::MotionBlur(m) => {
                finite(format_args!("{field}.distance"), m.distance)?;
                if m.distance < 0.0 || m.distance > MOTION_BLUR_MAX_DISTANCE {
                    return Err(PixlError::invalid(
                        &format!("{field}.distance"),
                        format!(
                            "must be 0 to {MOTION_BLUR_MAX_DISTANCE} pixels (past that, ceil(distance) taps a pixel is the cost), got {}",
                            m.distance
                        ),
                    ));
                }
                finite(format_args!("{field}.angle_degrees"), m.angle_degrees)?;
            }
            GradeOp::HighPass(h) => {
                within(&format!("{field}.sigma"), h.sigma, 0.5, 3.0)?;
            }
            GradeOp::ColourGrade(c) => {
                for (name, w) in [
                    ("shadows", c.shadows),
                    ("midtones", c.midtones),
                    ("highlights", c.highlights),
                    ("global", c.global),
                ] {
                    within(&format!("{field}.{name}.hue"), w.hue, 0.0, 360.0)?;
                    within(
                        &format!("{field}.{name}.saturation"),
                        w.saturation,
                        0.0,
                        1.0,
                    )?;
                    within(&format!("{field}.{name}.luminance"), w.luminance, -1.0, 1.0)?;
                    if grey && w.saturation != 0.0 {
                        return Err(PixlError::invalid(
                            &format!("{field}.{name}.saturation"),
                            "a single-channel image cannot be tinted — set it to 0.0, or set pixel.channels to 3",
                        ));
                    }
                }
                within(&format!("{field}.blending"), c.blending, 0.0, 1.0)?;
                within(&format!("{field}.balance"), c.balance, -1.0, 1.0)?;
            }
            GradeOp::AddColour(a) => {
                check_light(&format!("{field}.colour"), a.colour, grey)?;
                if !(a.amount.is_finite() && a.amount >= 0.0) {
                    return Err(PixlError::invalid(
                        &format!("{field}.amount"),
                        format!("must be a finite number ≥ 0, got {}", a.amount),
                    ));
                }
            }
            GradeOp::Fill(f) => check_light(&format!("{field}.colour"), f.colour, grey)?,
            GradeOp::Defringe(d) => {
                for (name, band) in [("purple", d.purple), ("green", d.green)] {
                    band.hue.validate(&format!("{field}.{name}.hue"), true)?;
                    within(&format!("{field}.{name}.amount"), band.amount, 0.0, 1.0)?;
                }
                d.edges.validate(&format!("{field}.edges"))?;
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no fringe colour to take out — set pixel.channels to 3",
                    ));
                }
            }
            GradeOp::LogWheels(w) => {
                for (name, v) in [
                    ("shadow", w.shadow),
                    ("midtone", w.midtone),
                    ("highlight", w.highlight),
                    ("offset", w.offset),
                ] {
                    for (c, x) in [("r", v.r), ("g", v.g), ("b", v.b)] {
                        finite(format_args!("{field}.{name}.{c}"), x)?;
                    }
                    // Unequal components on a grey picture are refused by
                    // the grade node (`grade_run`), which knows the
                    // picture's channels even when none are stated here.
                }
                finite(format_args!("{field}.low_range"), w.low_range)?;
                finite(format_args!("{field}.high_range"), w.high_range)?;
                finite(format_args!("{field}.transition"), w.transition)?;
                if w.transition < 0.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.transition"),
                        format!(
                            "must be 0 or more (the half-width of each handover), got {}",
                            w.transition
                        ),
                    ));
                }
                if w.low_range + w.transition > w.high_range - w.transition {
                    return Err(PixlError::invalid(
                        &format!("{field}.high_range"),
                        format!(
                            "the highlights' handover must start at or above the shadows' end: high_range − transition ({}) is below low_range + transition ({}), where the midtones' weight would go negative — raise high_range, lower low_range or narrow transition",
                            w.high_range - w.transition,
                            w.low_range + w.transition
                        ),
                    ));
                }
            }
            GradeOp::ChannelMixer(m) => {
                rgb_finite(format_args!("{field}.red"), m.red)?;
                rgb_finite(format_args!("{field}.green"), m.green)?;
                rgb_finite(format_args!("{field}.blue"), m.blue)?;
                if grey {
                    return Err(PixlError::invalid(
                        field,
                        "a single-channel image has no channels to mix — set pixel.channels to 3",
                    ));
                }
            }
            // A masked group is validated by `validate_op`, which knows the
            // stage's space and whether nesting is still allowed. Reaching
            // here would mean it had been bypassed.
            GradeOp::Masked { .. } => {
                return Err(PixlError::invalid(
                    field,
                    "a masked group must be validated in the context of its stage",
                ));
            }
        }
        Ok(())
    }
}

impl Grade {
    /// Reject every contradiction that can be seen without reading a pixel or a
    /// file: empty lists, numbers out of range, non-finite values, operations
    /// that cannot apply to the channel count the request already states, and
    /// physics in a space that cannot carry it.
    ///
    /// `channels` is `pixel.channels` from the request — the channel count the
    /// grade will actually see, since the channel stage runs first.
    ///
    /// Everything that needs the frame's size instead (a feather wider than
    /// the picture, a raster mask at the wrong aspect) is checked in
    /// `grade_run::plan`, which still runs before a pixel moves.
    pub fn validate(&self, channels: Option<u8>) -> Result<(), PixlError> {
        self.validate_at("grade", channels)
    }

    /// [`Grade::validate`], with refusals named under `prefix` (`sdr.grade`
    /// for the SDR rendition's look).
    pub(crate) fn validate_at(&self, prefix: &str, channels: Option<u8>) -> Result<(), PixlError> {
        if self.layers.is_empty() {
            return Err(PixlError::invalid(
                &format!("{prefix}.layers"),
                format!("an empty grade does nothing — set {prefix} to None"),
            ));
        }
        let grey = matches!(channels, Some(1) | Some(2));
        for (li, layer) in self.layers.iter().enumerate() {
            layer.validate(&format!("{prefix}.layers[{li}]"), channels, grey)?;
        }
        Ok(())
    }
}

impl GradeLayer {
    fn validate(&self, field: &str, channels: Option<u8>, grey: bool) -> Result<(), PixlError> {
        within(&format!("{field}.opacity"), self.opacity, 0.0, 1.0)?;

        if self.blend.mode.needs_display_range() && !self.blend.space.is_display_referred() {
            return Err(PixlError::unsupported(
                if self.blend.space.is_log() {
                    "blend mode in a log space"
                } else {
                    "blend mode in a scene-linear space"
                },
                format!(
                    "{field}.blend.space: {} is defined on display-referred values in 0..=1, and {} {} — name a display-referred Encoded space (Srgb, say), or pick a mode that is defined at any range (Normal, Multiply, Add, Darken, Lighten, Difference)",
                    self.blend.mode.name(),
                    self.blend.space.name(),
                    self.blend.space.not_display_range()
                ),
            ));
        }
        if let Some(mask) = &self.mask {
            mask.validate(&format!("{field}.mask"), grey)?;
        }

        if self.stages.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.stages"),
                "a layer with no stages does nothing — remove the layer",
            ));
        }
        for (si, stage) in self.stages.iter().enumerate() {
            stage.validate(&format!("{field}.stages[{si}]"), channels, grey)?;
        }
        Ok(())
    }
}

impl GradeStage {
    fn validate(&self, field: &str, channels: Option<u8>, grey: bool) -> Result<(), PixlError> {
        if self.ops.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.ops"),
                "a stage with no operations does nothing — remove it",
            ));
        }
        if let GradeSpace::Encoded { space, .. } = &self.space {
            match channels {
                Some(c) if !space.holds_channels(matches!(c, 1 | 2)) => {
                    return Err(PixlError::invalid(
                        &format!("{field}.space"),
                        format!(
                            "{} does not describe a {c}-channel image; pick a space with the same channel count as pixel.channels",
                            space.name()
                        ),
                    ));
                }
                _ => {}
            }
        }
        for (oi, op) in self.ops.iter().enumerate() {
            validate_op(op, &format!("{field}.ops[{oi}]"), &self.space, grey, true)?;
        }
        Ok(())
    }
}

/// One operation, in the space its stage names. `nesting_allowed` is false
/// inside a `Masked` group, which is how the depth-1 rule is enforced.
fn validate_op(
    op: &GradeOp,
    field: &str,
    space: &GradeSpace,
    grey: bool,
    nesting_allowed: bool,
) -> Result<(), PixlError> {
    if let GradeOp::Masked { mask, opacity, ops } = op {
        if !nesting_allowed {
            return Err(PixlError::invalid(
                field,
                "a masked group may not contain another — flatten the two masks into one, or use a second layer",
            ));
        }
        within(&format!("{field}.opacity"), *opacity, 0.0, 1.0)?;
        mask.validate(&format!("{field}.mask"), grey)?;
        if ops.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.ops"),
                "a masked group with no operations does nothing — remove it",
            ));
        }
        for (i, inner) in ops.iter().enumerate() {
            validate_op(inner, &format!("{field}.ops[{i}]"), space, grey, false)?;
        }
        return Ok(());
    }

    op.validate(field, grey)?;
    let display_only = match op {
        GradeOp::ParametricCurve(_) => Some("a parametric curve"),
        GradeOp::Levels(_) => Some("levels"),
        GradeOp::Threshold(_) => Some("threshold"),
        GradeOp::Posterize(_) => Some("posterize"),
        GradeOp::GradientMap(_) => Some("a gradient map"),
        GradeOp::SelectiveColour(_) => Some("selective colour"),
        GradeOp::Vignette(Vignette {
            style: VignetteStyle::PaintOverlay,
            ..
        }) => Some("a paint-overlay vignette"),
        _ => None,
    };
    if let (Some(what), false) = (display_only, space.is_display_referred()) {
        return Err(PixlError::unsupported(
            if space.is_log() {
                "display-referred operation in a log space"
            } else {
                "display-referred operation in linear light"
            },
            format!(
                "{field}: {what} is defined on display-referred values in 0..=1, and {} {} — run it in a display-referred Encoded stage (Srgb, say)",
                space.name(),
                space.not_display_range()
            ),
        ));
    }
    if matches!(op, GradeOp::LogWheels(_)) && space.is_linear_light() {
        return Err(PixlError::unsupported(
            "log wheels in linear light",
            format!(
                "{field}: log wheels add offsets split by ranges of the stage's encoded values, and {} carries linear light, where an offset is a flare and the ranges crowd into the shadows — run it in a log stage (Encoded {{ AcesCct }}, {{ DavinciIntermediate }} or {{ PixlLog }}) or another encoded one",
                space.name()
            ),
        ));
    }
    if matches!(op, GradeOp::WhiteBalance(_)) && !space.is_linear_rgb() {
        return Err(PixlError::unsupported(
            "white balance in an encoded space",
            format!(
                "{field}: a chromatic adaptation needs linear light with known primaries — run it in a GradeSpace::LinearWorking stage (or Encoded {{ LinearSrgb }} or {{ LinearPixlRgb }}), not in {}",
                space.name()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(op: GradeOp) -> Grade {
        layered(vec![GradeStage {
            space: GradeSpace::LinearWorking,
            ops: vec![op],
        }])
    }

    /// One plain layer over the whole frame, for every test that is about an
    /// operation rather than about layers.
    fn layered(stages: Vec<GradeStage>) -> Grade {
        Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages,
            }],
        }
    }

    fn field_of(grade: &Grade, channels: Option<u8>) -> String {
        match grade.validate(channels) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    #[test]
    fn a_grade_with_no_operations_is_a_contradiction() {
        let empty = Grade { layers: vec![] };
        assert_eq!(field_of(&empty, None), "grade.layers");
        let no_stages = layered(vec![]);
        assert_eq!(field_of(&no_stages, None), "grade.layers[0].stages");
        let stage = layered(vec![GradeStage {
            space: GradeSpace::LinearWorking,
            ops: vec![],
        }]);
        assert_eq!(field_of(&stage, None), "grade.layers[0].stages[0].ops");
    }

    #[test]
    fn every_grade_knob_is_checked_by_name() {
        let mut p = Primary::IDENTITY;
        p.gamma.g = 0.0;
        assert_eq!(
            field_of(&one(GradeOp::Primary(p)), None),
            "grade.layers[0].stages[0].ops[0].gamma.g"
        );

        let mut p = Primary::IDENTITY;
        p.exposure = f32::NAN;
        assert_eq!(
            field_of(&one(GradeOp::Primary(p)), None),
            "grade.layers[0].stages[0].ops[0].exposure"
        );

        assert_eq!(
            field_of(
                &one(GradeOp::Lut {
                    lut: LutRef::Cube("LUT_3D_SIZE 2".into()),
                    amount: 1.5,
                    out_of_domain: OutOfDomain::Clamp,
                }),
                None
            ),
            "grade.layers[0].stages[0].ops[0].amount"
        );

        let key = HslKey {
            hue: Some(KeyBand {
                centre: 200.0,
                width: 400.0,
                softness: 10.0,
            }),
            saturation: None,
            luma: None,
            blur_radius: 0,
            invert: false,
        };
        assert_eq!(
            field_of(
                &one(GradeOp::Qualifier {
                    key,
                    correction: Primary::IDENTITY,
                    smoothing: None,
                }),
                None
            ),
            "grade.layers[0].stages[0].ops[0].key.hue.width"
        );

        assert_eq!(
            field_of(
                &one(GradeOp::Tone(Tone {
                    highlights: 0.0,
                    shadows: 2.0,
                    whites: 0.0,
                    blacks: 0.0,
                    smoothing: None,
                    base: None,
                })),
                None
            ),
            "grade.layers[0].stages[0].ops[0].shadows"
        );

        assert_eq!(
            field_of(
                &one(GradeOp::WhiteBalance(WhiteBalance {
                    temperature_kelvin: 100.0,
                    tint: 0.0
                })),
                None
            ),
            "grade.layers[0].stages[0].ops[0].temperature_kelvin"
        );

        let curve = Curve {
            points: vec![
                CurvePoint { x: 0.0, y: 0.0 },
                CurvePoint { x: 0.5, y: 0.6 },
                CurvePoint { x: 0.5, y: 0.7 },
            ],
        };
        assert_eq!(
            field_of(
                &one(GradeOp::Curves(Curves {
                    master: Some(curve),
                    red: None,
                    green: None,
                    blue: None,
                    luma_vs_saturation: None,
                    hue_vs_saturation: None,
                    hue_vs_hue: None,
                    hue_vs_luma: None,
                    saturation_vs_saturation: None,
                    refine_saturation: None,
                })),
                None
            ),
            "grade.layers[0].stages[0].ops[0].master.points[2].x"
        );

        let mut cdl = Cdl {
            slope: Rgb::ONE,
            offset: Rgb::ZERO,
            power: Rgb::ONE,
            saturation: 1.0,
        };
        cdl.power.b = -1.0;
        assert_eq!(
            field_of(&one(GradeOp::Cdl(cdl)), None),
            "grade.layers[0].stages[0].ops[0].power.b"
        );

        let denoise = |luminance, colour| {
            one(GradeOp::Denoise(Denoise {
                luminance,
                luminance_detail: 0.5,
                colour,
                colour_detail: 0.5,
                reach: 0.25,
            }))
        };
        assert_eq!(
            field_of(&denoise(1.2, 0.0), None),
            "grade.layers[0].stages[0].ops[0].luminance"
        );
        // Both halves off is a no-op, which is a contradiction.
        assert_eq!(
            field_of(&denoise(0.0, 0.0), None),
            "grade.layers[0].stages[0].ops[0]"
        );
        assert!(denoise(0.5, 0.0).validate(None).is_ok());
    }

    #[test]
    fn a_key_with_no_bands_selects_everything_and_is_refused() {
        let key = HslKey {
            hue: None,
            saturation: None,
            luma: None,
            blur_radius: 0,
            invert: false,
        };
        assert_eq!(
            field_of(
                &one(GradeOp::Qualifier {
                    key,
                    correction: Primary::IDENTITY,
                    smoothing: None,
                }),
                None
            ),
            "grade.layers[0].stages[0].ops[0].key"
        );
    }

    #[test]
    fn chroma_operations_are_refused_by_name_when_the_output_is_grey() {
        let mut p = Primary::IDENTITY;
        p.saturation = 0.5;
        assert_eq!(
            field_of(&one(GradeOp::Primary(p)), Some(1)),
            "grade.layers[0].stages[0].ops[0].saturation"
        );
        assert!(one(GradeOp::Primary(p)).validate(Some(3)).is_ok());
        assert!(
            one(GradeOp::Vibrance(Vibrance {
                amount: 0.3,
                skin_protection: 0.5,
                smoothing: None,
            }))
            .validate(Some(2))
            .is_err()
        );
        // Per-channel lift/gamma/gain is perfectly well defined on grey.
        let mut p = Primary::IDENTITY;
        p.gain.r = 1.2;
        assert!(one(GradeOp::Primary(p)).validate(Some(1)).is_ok());
        // Luminance noise reduction is; colour noise reduction is not.
        let nr = Denoise {
            luminance: 0.5,
            luminance_detail: 0.5,
            colour: 0.5,
            colour_detail: 0.5,
            reach: 0.25,
        };
        assert_eq!(
            field_of(&one(GradeOp::Denoise(nr)), Some(1)),
            "grade.layers[0].stages[0].ops[0].colour"
        );
        assert!(
            one(GradeOp::Denoise(Denoise { colour: 0.0, ..nr }))
                .validate(Some(1))
                .is_ok()
        );
        // The reach is a fraction of the shorter side, above 0, at most 0.25.
        for reach in [0.0, -0.1, 0.26, f32::NAN] {
            assert_eq!(
                field_of(&one(GradeOp::Denoise(Denoise { reach, ..nr })), Some(3)),
                "grade.layers[0].stages[0].ops[0].reach",
                "{reach}"
            );
        }
    }

    #[test]
    fn white_balance_needs_a_linear_stage() {
        let grade = layered(vec![GradeStage {
            space: GradeSpace::Encoded {
                space: ColourSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ops: vec![GradeOp::WhiteBalance(WhiteBalance {
                temperature_kelvin: 5000.0,
                tint: 0.0,
            })],
        }]);
        assert!(matches!(
            grade.validate(None),
            Err(PixlError::Unsupported { .. })
        ));
        assert!(
            one(GradeOp::WhiteBalance(WhiteBalance {
                temperature_kelvin: 5000.0,
                tint: 0.0
            }))
            .validate(None)
            .is_ok()
        );
    }

    /// 0.21.0's shapes on the wire: `reach` is required on a parametric
    /// curve; the two new curves may be left out (None); the two new ops.
    #[test]
    fn the_0_21_shapes_read_from_json() {
        let without = r#"{"ParametricCurve":{"shadows":0.5,"darks":0,"lights":0,"highlights":0,"splits":{"low":0.25,"mid":0.5,"high":0.75}}}"#;
        assert!(serde_json::from_str::<GradeOp>(without).is_err());
        let ranged = r#"{"ParametricCurve":{"shadows":0.5,"darks":0,"lights":0,"highlights":0,"splits":{"low":0.25,"mid":0.5,"high":0.75},"reach":{"Range":0.25}}}"#;
        match serde_json::from_str::<GradeOp>(ranged).unwrap() {
            GradeOp::ParametricCurve(p) => assert_eq!(p.reach, CurveReach::Range(0.25)),
            other => panic!("{other:?}"),
        }
        let half = r#"{"ParametricCurve":{"shadows":0.5,"darks":0,"lights":0,"highlights":0,"splits":{"low":0.25,"mid":0.5,"high":0.75},"reach":"HalfGap"}}"#;
        assert!(serde_json::from_str::<GradeOp>(half).is_ok());
        let curves = r#"{"Curves":{"hue_vs_luma":{"points":[{"x":0,"y":0.5},{"x":1,"y":0.5}]}}}"#;
        match serde_json::from_str::<GradeOp>(curves).unwrap() {
            GradeOp::Curves(c) => {
                assert!(c.hue_vs_luma.is_some() && c.saturation_vs_saturation.is_none());
                assert!(c.master.is_none());
            }
            other => panic!("{other:?}"),
        }
        let luma = r#"{"LumaPrimary":{"lift":0.02,"gamma":1.1,"gain":0.95,"mix":1}}"#;
        assert!(serde_json::from_str::<GradeOp>(luma).is_ok());
        let gain =
            r#"{"GainBalance":{"temperature_kelvin":5200,"tint":0.004,"hold_luminance":true}}"#;
        assert!(serde_json::from_str::<GradeOp>(gain).is_ok());
    }

    fn red() -> Rgb {
        Rgb {
            r: 1.0,
            g: 0.3,
            b: 0.05,
        }
    }

    fn halation() -> Halation {
        Halation {
            amount: 0.5,
            threshold: 0.7,
            softness: 0.1,
            radius: 0.01,
            colour: red(),
            space: ColourSpaceRef::Srgb,
        }
    }

    fn bloom() -> Bloom {
        Bloom {
            amount: 0.4,
            radius: 0.02,
            source: BloomSource::Highlights {
                threshold: 0.6,
                softness: 0.2,
            },
            colour: red(),
            space: ColourSpaceRef::Srgb,
        }
    }

    fn grain() -> Grain {
        Grain {
            amount: 0.5,
            size: 0.002,
            roughness: 0.3,
            seed: 1,
            response: GrainResponse::Midtones,
            chroma: ChromaGrain {
                amount: 0.3,
                size: 2.0,
            },
        }
    }

    /// E41–E44: every new field is checked by name, in a linear stage and
    /// an encoded one alike (halation and bloom run in either).
    #[test]
    fn the_looks_are_checked_by_name_and_run_in_either_kind_of_stage() {
        let at = "grade.layers[0].stages[0].ops[0]";
        let f = |op: GradeOp, ch: Option<u8>| field_of(&one(op), ch);
        for (op, field) in [
            (
                GradeOp::Halation(Halation {
                    amount: 1.5,
                    ..halation()
                }),
                "amount",
            ),
            (
                GradeOp::Halation(Halation {
                    threshold: -0.1,
                    ..halation()
                }),
                "threshold",
            ),
            (
                GradeOp::Halation(Halation {
                    radius: 0.2,
                    ..halation()
                }),
                "radius",
            ),
            (
                GradeOp::Halation(Halation {
                    colour: Rgb { r: -1.0, ..red() },
                    ..halation()
                }),
                "colour.r",
            ),
            (
                GradeOp::Bloom(Bloom {
                    source: BloomSource::Highlights {
                        threshold: 0.5,
                        softness: f32::NAN,
                    },
                    ..bloom()
                }),
                "source.Highlights.softness",
            ),
            (
                GradeOp::Bloom(Bloom {
                    radius: 0.0,
                    ..bloom()
                }),
                "radius",
            ),
            (
                GradeOp::Grain(Grain {
                    chroma: ChromaGrain {
                        amount: 0.3,
                        size: 0.5,
                    },
                    ..grain()
                }),
                "chroma.size",
            ),
            (
                GradeOp::Grain(Grain {
                    response: GrainResponse::Curve(Curve {
                        points: vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.0, y: 2.5 }],
                    }),
                    ..grain()
                }),
                "response.Curve.points[1].y",
            ),
            (
                GradeOp::Grain(Grain {
                    response: GrainResponse::Curve(Curve {
                        points: vec![CurvePoint { x: 0.0, y: 1.0 }, CurvePoint { x: 1.5, y: 1.0 }],
                    }),
                    ..grain()
                }),
                "response.Curve.points[1].x",
            ),
            (
                GradeOp::Density(Density {
                    amount: 0.5,
                    bands: DensityBands {
                        aqua: 1.5,
                        ..DensityBands::ALL
                    },
                }),
                "bands.aqua",
            ),
        ] {
            assert_eq!(f(op, Some(3)), format!("{at}.{field}"));
        }
        // One channel: a colour grain, a density and a coloured glow are
        // refused by field; a neutral glow and a luminance grain are not.
        assert_eq!(
            f(GradeOp::Grain(grain()), Some(1)),
            format!("{at}.chroma.amount")
        );
        assert_eq!(
            f(
                GradeOp::Density(Density {
                    amount: 0.5,
                    bands: DensityBands::ALL,
                }),
                Some(1)
            ),
            at
        );
        assert_eq!(
            f(GradeOp::Halation(halation()), Some(1)),
            format!("{at}.colour")
        );
        let neutral = Rgb {
            r: 1.0,
            g: 1.0,
            b: 1.0,
        };
        for op in [
            GradeOp::Grain(Grain {
                chroma: ChromaGrain::NONE,
                ..grain()
            }),
            GradeOp::Halation(Halation {
                colour: neutral,
                ..halation()
            }),
            GradeOp::Bloom(Bloom {
                colour: neutral,
                ..bloom()
            }),
        ] {
            assert!(one(op).validate(Some(1)).is_ok());
        }
        // Linear or encoded, the same ops pass.
        for space in [
            GradeSpace::LinearWorking,
            GradeSpace::Encoded {
                space: ColourSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
        ] {
            let grade = layered(vec![GradeStage {
                space,
                ops: vec![
                    GradeOp::Halation(halation()),
                    GradeOp::Bloom(bloom()),
                    GradeOp::Grain(grain()),
                    GradeOp::Density(Density {
                        amount: 0.5,
                        bands: DensityBands::ALL,
                    }),
                ],
            }]);
            assert!(grade.validate(Some(3)).is_ok());
        }
    }
}

#[cfg(test)]
mod blend_mode_tests {
    use super::{BLEND_MODES, BlendMode, dissolve_fraction};

    /// PhotoCraft/Photoshop separable formulas at hand-computed points:
    /// (mode, backdrop a, source b, expected), each row verified against
    /// the public definition written on the variant, not against the code.
    #[test]
    fn separable_modes_match_their_definitions() {
        let cases: &[(BlendMode, f32, f32, f32)] = &[
            (BlendMode::ColourBurn, 0.8, 0.5, 0.6), // 1 − (1−a)/b
            (BlendMode::ColourBurn, 0.8, 0.0, 0.0),
            (BlendMode::ColourBurn, 1.0, 0.3, 1.0),
            (BlendMode::ColourDodge, 0.2, 0.5, 0.4), // a / (1−b)
            (BlendMode::ColourDodge, 0.2, 1.0, 1.0),
            (BlendMode::ColourDodge, 0.0, 0.5, 0.0),
            (BlendMode::LinearBurn, 0.3, 0.4, 0.0),
            (BlendMode::LinearBurn, 0.8, 0.5, 0.3),
            (BlendMode::Add, 0.8, 0.5, 1.3),
            (BlendMode::VividLight, 0.8, 0.25, 0.6),
            (BlendMode::VividLight, 0.2, 0.75, 0.4),
            (BlendMode::VividLight, 0.5, 0.0, 0.0),
            (BlendMode::VividLight, 0.5, 1.0, 1.0),
            (BlendMode::LinearLight, 0.5, 0.75, 1.0),
            (BlendMode::LinearLight, 0.5, 0.25, 0.0),
            (BlendMode::LinearLight, 0.6, 0.5, 0.6),
            (BlendMode::PinLight, 0.8, 0.25, 0.5),
            (BlendMode::PinLight, 0.2, 0.75, 0.5),
            (BlendMode::HardMix, 0.8, 0.5, 1.0),
            (BlendMode::HardMix, 0.2, 0.5, 0.0),
            (BlendMode::HardMix, 0.9, 0.9, 1.0),
            (BlendMode::Exclusion, 0.2, 0.3, 0.38),
            (BlendMode::Subtract, 0.8, 0.3, 0.5),
            (BlendMode::Subtract, 0.3, 0.8, 0.0),
            (BlendMode::Divide, 0.2, 0.4, 0.5),
            (BlendMode::Divide, 0.2, 0.0, 1.0),
            (BlendMode::Divide, 0.0, 0.0, 0.0),
            (BlendMode::Divide, 0.9, 0.3, 1.0),
            (BlendMode::Screen, 0.5, 0.5, 0.75),
            // Overlay pivots on the backdrop: a ≤ 0.5 multiplies (2ab),
            // a > 0.5 screens (1 − 2(1−a)(1−b)); HardLight swaps the roles.
            (BlendMode::Overlay, 0.25, 0.5, 0.25),
            (BlendMode::Overlay, 0.8, 0.25, 0.7),
            (BlendMode::Overlay, 0.2, 0.75, 0.3),
            (BlendMode::HardLight, 0.25, 0.8, 0.7),
            (BlendMode::HardLight, 0.8, 0.25, 0.4),
        ];
        for &(mode, a, b, want) in cases {
            let got = mode.apply(a, b);
            assert!(
                (got - want).abs() < 1e-6,
                "{mode:?}({a}, {b}) = {got}, want {want}"
            );
        }
    }

    #[test]
    fn whole_colour_modes_move_only_what_they_name() {
        let a = [0.2f32, 0.4, 0.6]; // lum 0.362, sat 0.4
        let b = [0.9f32, 0.1, 0.1]; // lum 0.34, sat 0.8
        let lum = |c: [f32; 3]| 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2];
        let sat = |c: [f32; 3]| c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
        let close = |x: f32, y: f32| (x - y).abs() < 1e-6;
        // Color: source hue/saturation at the backdrop's luminosity.
        let r = BlendMode::Colour.apply_rgb(a, b);
        assert!(close(lum(r), lum(a)), "Color lum {} != {}", lum(r), lum(a));
        assert!(close(r[0], 0.922) && close(r[1], 0.122), "Color = {r:?}");
        // Luminosity: backdrop colour at the source's luminosity.
        let r = BlendMode::Luminosity.apply_rgb(a, b);
        assert!(
            close(lum(r), lum(b)),
            "Luminosity lum {} != {}",
            lum(r),
            lum(b)
        );
        // Saturation: backdrop hue at the source's saturation.
        let r = BlendMode::Saturation.apply_rgb(a, b);
        assert!(
            close(sat(r), sat(b)) && close(lum(r), lum(a)),
            "Saturation = {r:?}"
        );
        // Hue: source hue at backdrop saturation and luminosity.
        let r = BlendMode::Hue.apply_rgb(a, b);
        assert!(
            close(sat(r), sat(a)) && close(lum(r), lum(a)),
            "Hue = {r:?}"
        );
        // Darker/Lighter Color pick a whole pixel by luminosity.
        assert_eq!(BlendMode::DarkerColour.apply_rgb(a, b), b); // 0.34 < 0.362
        assert_eq!(BlendMode::LighterColour.apply_rgb(a, b), a);
        // Lab-like grey backdrop: Hue of a grey is the grey (no saturation).
        let r = BlendMode::Hue.apply_rgb([0.5, 0.5, 0.5], b);
        assert!(r.iter().all(|v| close(*v, 0.5)), "Hue on grey = {r:?}");
    }

    #[test]
    fn display_range_and_nonseparable_partition_the_set() {
        for mode in BLEND_MODES {
            assert_eq!(
                mode.is_nonseparable(),
                matches!(
                    mode,
                    BlendMode::Hue
                        | BlendMode::Saturation
                        | BlendMode::Colour
                        | BlendMode::Luminosity
                        | BlendMode::DarkerColour
                        | BlendMode::LighterColour
                ),
                "{mode:?}"
            );
        }
        // The any-range modes run in linear light; the rest refuse there.
        for mode in BLEND_MODES {
            let any = matches!(
                mode,
                BlendMode::Normal
                    | BlendMode::Dissolve
                    | BlendMode::Darken
                    | BlendMode::Multiply
                    | BlendMode::LinearBurn
                    | BlendMode::DarkerColour
                    | BlendMode::Lighten
                    | BlendMode::Add
                    | BlendMode::LighterColour
                    | BlendMode::Difference
                    | BlendMode::Subtract
                    | BlendMode::Divide
            );
            assert_eq!(mode.needs_display_range(), !any, "{mode:?}");
        }
        assert_eq!(BLEND_MODES.len(), 27);
    }

    #[test]
    fn psd_keys_round_trip_and_unknown_keys_are_none() {
        for mode in BLEND_MODES {
            assert_eq!(
                BlendMode::from_psd_key(mode.psd_key()),
                Some(mode),
                "{mode:?}"
            );
        }
        assert_eq!(BlendMode::from_psd_key(*b"xxxx"), None);
        assert_eq!(BlendMode::Add.psd_key(), *b"lddg");
        assert_eq!(BlendMode::Multiply.psd_key(), *b"mul ");
    }

    #[test]
    fn dissolve_fraction_is_deterministic_and_spreads() {
        for i in [0u64, 1, 2, 3, 999, 1 << 20] {
            let f = dissolve_fraction(i);
            assert_eq!(f, dissolve_fraction(i));
            assert!((0.0..1.0).contains(&f), "{f}");
        }
        let under_half = (0..10_000u64)
            .filter(|&i| dissolve_fraction(i) < 0.5)
            .count();
        assert!(
            (4_000..6_000).contains(&under_half),
            "{under_half} of 10000 below 0.5"
        );
    }
}
