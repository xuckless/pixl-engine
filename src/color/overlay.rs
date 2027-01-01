//! Overlays: pictures composited onto the output — a watermark, a logo, a
//! caption a host rendered as a PNG. The engine renders no text and places
//! nothing on its own: the host names the picture, the rectangle, the
//! opacity and the blend, and the engine composites exactly that.
//!
//! An overlay is composited **after** framing and the resize, on the
//! output-sized buffer inside the one float pass, so it is sharp at any export
//! size, never resampled with the photograph, and never touched by the grade.
//! That needs the resize to happen inside the float pass: with a resize and
//! `linear_resample: false` the request is refused, naming `linear_resample`.

use crate::color::grade::Blend;
use crate::color::mask::RasterRef;
use crate::error::PixlError;
use crate::request::Resampler;

/// One picture composited onto the output.
///
/// Placement is normalised, like every other PIXL geometry: `rect.x` and
/// `rect.y` are the top-left corner as fractions of the output's width and
/// height, `rect.width` the width as a fraction of the output's width, and
/// the height follows the picture's own aspect. On a `W × H` output:
///
/// ```text
/// x₀ = round(x × W)   y₀ = round(y × H)
/// w  = max(1, round(width × W))   h = max(1, round(w × picture_h / picture_w))
/// ```
///
/// and the rectangle must lie inside the output (refused by name otherwise).
/// Anchors, insets and "fit"/"fill" are the host's arithmetic on these
/// numbers.
///
/// The picture's colour is resolved as a source's is (its ICC profile, its
/// `cICP`, else assumed sRGB) and taken into the working space; a PQ/HLG
/// picture is refused. Its alpha is its coverage: with `αs = opacity × α` and
/// `B` the blend of the output `Cb` and the picture `Cs` (in `blend.space`),
///
/// ```text
/// no output alpha:  C = Cb + αs × (B − Cb)      (Cb where αs = 0, B where αs = 1)
/// output alpha αb:  αo = αs + αb × (1 − αs)
///                   C  = [αs(1 − αb)·Cs + αs·αb·B + (1 − αs)·αb·Cb] / αo
/// ```
///
/// — W3C Compositing's source-over with a blend. In an HDR pipeline the
/// picture's 1.0 is the working white (the reference white, or SDR white
/// under `Expand`). A grey picture on a colour output is three equal
/// channels; a colour picture on a grey output is refused.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Overlay {
    /// An 8- or 16-bit PNG, TIFF or JPEG XL (the [`RasterRef`] variant names
    /// which), grey or RGB, with or without alpha.
    pub source: RasterRef,
    /// Where on the output it sits; its height follows the picture's aspect.
    pub rect: OverlayRect,
    /// `0.0..=1.0`, multiplying the picture's own alpha.
    pub opacity: f32,
    /// The blend, with the space it is computed in — `Blend::NORMAL` for a
    /// plain watermark. The display-range modes follow the layer blend's
    /// rules (refused in linear light and above an HDR white, clamped and
    /// counted in an SDR space).
    pub blend: Blend,
    /// How the picture reaches its rectangle's size. `Resampler::Ai` is
    /// refused.
    pub resampler: Resampler,
}

/// Where an [`Overlay`] sits on the output, as fractions of it.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OverlayRect {
    /// `0.0..1.0`: the left edge, as a fraction of the output's width.
    pub x: f32,
    /// `0.0..1.0`: the top edge, as a fraction of the output's height.
    pub y: f32,
    /// `(0.0, 1.0]`: the width, as a fraction of the output's width.
    pub width: f32,
}

impl Overlay {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(PixlError::invalid(
                &format!("{field}.opacity"),
                format!("must be within 0..=1, got {}", self.opacity),
            ));
        }
        let OverlayRect { x, y, width } = self.rect;
        if !((0.0..1.0).contains(&x) && (0.0..1.0).contains(&y) && width > 0.0 && width <= 1.0) {
            return Err(PixlError::invalid(
                &format!("{field}.rect"),
                format!(
                    "x and y must be within 0..1 and width within (0, 1] — fractions of the output — got x {x}, y {y}, width {width}"
                ),
            ));
        }
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                &format!("{field}.resampler"),
                "an overlay reaches its rectangle through a kernel, not a model — name one",
            ));
        }
        if self.blend.mode.needs_display_range() && !self.blend.space.is_display_referred() {
            return Err(PixlError::unsupported(
                if self.blend.space.is_log() {
                    "blend mode in a log space"
                } else {
                    "blend mode in a scene-linear space"
                },
                format!(
                    "{field}.blend.space: {} is defined on display-referred values in 0..=1, and {} {} — name a display-referred Encoded space, or a mode defined at any range",
                    self.blend.mode.name(),
                    self.blend.space.name(),
                    self.blend.space.not_display_range()
                ),
            ));
        }
        Ok(())
    }
}
