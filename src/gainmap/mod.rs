//! Gain maps: a base rendition plus a map that lifts it to another.
//!
//! One model, three dialects:
//!
//! * **ISO 21496-1** (`iso`): the standard's binary metadata, in a HEIF/AVIF
//!   `tmap` item or a JPEG gain map's APP2 — what an iPhone (iOS 18),
//!   Android and libultrahdr write.
//! * **UltraHDR / Adobe `hdrgm` XMP** (`xmp`): the same numbers as XMP
//!   properties in the gain map image, from before the standard.
//! * **Apple's legacy map** (`apple`): an auxiliary image with no metadata of
//!   its own, its headroom in the map's XMP (`HDRGainMapHeadroom`, a ratio)
//!   or in the MakerNote, applied as Core Image applies it (a linear blend
//!   on the map raised to 2.2, measured against macOS 27.0's renders).
//!
//! [`Metadata`] is that model, in log2 units; [`Metadata::applier`] evaluates
//! it by the map's [`Formula`] (ISO 21496-1 § 5, as libultrahdr's
//! `applyGain` evaluates it, or as Core Image applies Apple's).

pub(crate) mod apple;
pub(crate) mod apply;
pub(crate) mod heif_boxes;
pub(crate) mod iso;
pub(crate) mod mpf;
pub(crate) mod read;
pub(crate) mod write;
pub(crate) mod xmp;

use crate::error::PixlError;

/// The numbers that take a base rendition to its alternate, per colour
/// channel (all three equal for a one-channel map). Every gain and headroom
/// is in stops (log2).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Metadata {
    /// The map holds three gains per pixel rather than one.
    pub multichannel: bool,
    /// The gain applies to the base's linear values in the base's own
    /// primaries; otherwise in the alternate rendition's.
    pub use_base_colour_space: bool,
    /// The display headroom, in stops, the base is meant for (0 for an SDR
    /// base).
    pub base_headroom: f32,
    /// The headroom the alternate rendition needs; at or above it the map
    /// applies in full.
    pub alternate_headroom: f32,
    /// log2 of the gain a map value of 0 stands for.
    pub min: [f32; 3],
    /// log2 of the gain a map value of 1 stands for.
    pub max: [f32; 3],
    /// The map's values are stored raised to `1/gamma`.
    pub gamma: [f32; 3],
    /// Added to the base's linear values before the gain.
    pub offset_base: [f32; 3],
    /// Subtracted from the result after it.
    pub offset_alternate: [f32; 3],
    /// How a map value and the weight become the alternate rendition.
    pub formula: Formula,
}

/// The two ways a map is applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Formula {
    /// ISO 21496-1 (and `hdrgm`): `(e + offset_base) · 2^(w · lerp(min,
    /// max, v^(1/gamma))) − offset_alternate`.
    Iso21496,
    /// Apple's legacy map, as Core Image applies it: `e · (1 + (min(H, h)
    /// − 1) · v^2.2)`, with `h = 2^alternate_headroom` the file's headroom
    /// and `H` the display's as ratios. The base's headroom is 0, so
    /// `min(H, h) = 2^(w · alternate_headroom)` with the ISO weight `w`.
    ///
    /// Measured per pixel against macOS 27.0's renders of five legacy-only
    /// iPhone HEICs, at the file's headroom and at one stop: the map is
    /// linearised by a plain 2.2 power even where it carries an ICC profile
    /// of its own (`IMG_1361`'s says Linear Gray), and a smaller display
    /// takes `min(H, h)`, linear in the ratio. Apple's document ("Applying
    /// Apple HDR effect to your photos") says `rec709⁻¹(v)`; Core Image is
    /// the reference.
    AppleLegacy,
}

/// The most stops a gain or headroom read from a file may hold (Pass 98).
/// Past about 128 a gain is infinite in `f32`, and with an offset of 0 on
/// black, NaN; no display has 2^64 of headroom, so 64 refuses only maps
/// that are broken in practice. PIXL writes at most 32.
pub(crate) const READ_STOPS_MAX: f32 = 64.0;

/// The power Core Image linearises an Apple legacy map with.
const APPLE_MAP_GAMMA: f32 = 2.2;

impl Metadata {
    /// Every number finite, gammas positive, headrooms not negative, and
    /// every gain and headroom within [`READ_STOPS_MAX`] stops (Pass 98).
    pub(crate) fn check(&self) -> Result<(), PixlError> {
        let bad = |detail: &str| {
            Err(PixlError::metadata(
                "gain map",
                format!("the gain map metadata is not usable: {detail}"),
            ))
        };
        let all = [self.base_headroom, self.alternate_headroom]
            .into_iter()
            .chain(self.min)
            .chain(self.max)
            .chain(self.gamma)
            .chain(self.offset_base)
            .chain(self.offset_alternate);
        if !all.into_iter().all(f32::is_finite) {
            return bad("a value is not a finite number");
        }
        if self.gamma.iter().any(|g| *g <= 0.0) {
            return bad("a gamma is not positive");
        }
        if self.base_headroom < 0.0 || self.alternate_headroom < 0.0 {
            return bad("a headroom is negative");
        }
        let stops = [self.base_headroom, self.alternate_headroom]
            .into_iter()
            .chain(self.min)
            .chain(self.max);
        if let Some(v) = stops.into_iter().find(|v| v.abs() > READ_STOPS_MAX) {
            return bad(&format!(
                "a gain or headroom of {v} stops, beyond the {READ_STOPS_MAX} PIXL reads"
            ));
        }
        Ok(())
    }

    /// Whether the base is the HDR rendition (and the map takes it down).
    pub(crate) fn base_is_hdr(&self) -> bool {
        self.base_headroom > self.alternate_headroom
    }

    /// How much of the map applies on a display with `headroom` stops above
    /// SDR white: `clamp((H − base)/(alternate − base), 0, 1)`, the same
    /// expression for either direction.
    pub(crate) fn weight(&self, headroom: f32) -> f32 {
        let span = self.alternate_headroom - self.base_headroom;
        if span == 0.0 {
            return 1.0;
        }
        ((headroom - self.base_headroom) / span).clamp(0.0, 1.0)
    }

    /// The multiplier a map value `v` (0..=1) stands for in channel `c`, at
    /// weight `w`: `2^(w · lerp(min, max, v^(1/gamma)))`.
    #[inline]
    pub(crate) fn gain(&self, c: usize, v: f32, w: f32) -> f32 {
        let v = v.clamp(0.0, 1.0);
        let v = if self.gamma[c] != 1.0 {
            v.powf(1.0 / self.gamma[c])
        } else {
            v
        };
        let log = self.min[c] * (1.0 - v) + self.max[c] * v;
        (log * w).exp2()
    }

    /// The alternate rendition's linear value from the base's `e`, by the
    /// map's [`Formula`], at weight `w`: `(channel, e, map value)`. What the
    /// weight alone decides is worked once, here.
    pub(crate) fn applier(&self, w: f32) -> impl Fn(usize, f32, f32) -> f32 + Sync + '_ {
        // Apple's headroom is the picture's.
        let headroom = (self.alternate_headroom * w).exp2();
        move |c, e, v| match self.formula {
            Formula::Iso21496 => {
                (e + self.offset_base[c]) * self.gain(c, v, w) - self.offset_alternate[c]
            }
            Formula::AppleLegacy => {
                e * (1.0 + (headroom - 1.0) * v.clamp(0.0, 1.0).powf(APPLE_MAP_GAMMA))
            }
        }
    }

    /// The map value (0..=1) that stands for a gain of `log` stops in
    /// channel `c` at full weight — [`Metadata::gain`] inverted, clamped
    /// into the metadata's range; `true` when it had to be clamped.
    pub(crate) fn encode(&self, c: usize, log: f32) -> (f32, bool) {
        let span = self.max[c] - self.min[c];
        if span <= 0.0 {
            return (0.0, log != self.min[c]);
        }
        let v = (log - self.min[c]) / span;
        let clamped = !(0.0..=1.0).contains(&v);
        let v = v.clamp(0.0, 1.0);
        let v = if self.gamma[c] != 1.0 {
            v.powf(self.gamma[c])
        } else {
            v
        };
        (v, clamped)
    }
}

/// The matrix from a base's own linear primaries to the linear working
/// space (PixlRGB): the columns are its three encoded primaries, `(1,0,0)`
/// and so on, moved through `profile` — exact for any matrix-shaper profile,
/// whose curves send 0 to 0 and 1 to 1, and what "the base's colour space"
/// means for a three-channel map (ISO 21496-1 `use_base_colour_space`).
pub(crate) fn base_to_working(
    profile: &lcms2::Profile,
    known: Option<&crate::color::ColourSpaceRef>,
) -> Result<crate::color::hdr::Mat3, PixlError> {
    let mut unit = [1f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    crate::color::cms::SpaceMove::out_of_space(
        known,
        profile,
        3,
        crate::color::RenderingIntent::RelativeColorimetric,
        true,
    )?
    .apply(&mut unit, 1)?;
    let mut m = [[0f64; 3]; 3];
    for (column, px) in unit.as_chunks::<3>().0.iter().enumerate() {
        for (row, v) in px.iter().enumerate() {
            m[row][column] = *v as f64;
        }
    }
    Ok(m)
}

/// A gain map image, decoded: `channels` (1 or 3) values in `0..=1` per
/// pixel, interleaved, at the map's own geometry.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MapImage {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub samples: Vec<f32>,
}

// ── The public model ──────────────────────────────────────────────────────────

/// Which rendition of a gain-map file a request reads. A file with a gain map
/// has two, and neither is the obvious one: `ConvertRequest::gain_map` and
/// `DecodeFile::gain_map` are required exactly when the source
/// carries a map, and refused when it does not.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum GainMapMode {
    /// The base image as stored — what a display without HDR shows. The map
    /// is not read, and nothing carries it into the output.
    Base,
    /// The rendition for a display with `headroom_stops` above SDR white: the
    /// map applied with weight `clamp((headroom − base)/(alternate − base),
    /// 0, 1)` (ISO 21496-1), on the base's linear light. The frame is then
    /// HDR, with 1.0 = the base's white, and behaves exactly like a PQ/HLG
    /// source described as `signal` (`Rec2100Pq` or `Rec2100Hlg`, primaries
    /// Rec.2020): it needs `hdr`, whose `reference_white_nits` is what the
    /// base's white stands for; `Preserve` writes `signal`; `ToneMap` and
    /// `sdr` take it down.
    Apply {
        /// The display's headroom above SDR white in stops, finite and at
        /// least 0.
        headroom_stops: f32,
        /// The HDR signal the result is described as.
        signal: crate::color::ColourSpaceRef,
    },
}

/// Which gain-map dialect a file speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GainMapKind {
    /// ISO 21496-1 metadata (a HEIF `tmap` item, a JPEG APP2).
    Iso21496,
    /// Adobe's `hdrgm` XMP (UltraHDR v1).
    UltraHdrXmp,
    /// Apple's legacy map: an auxiliary image and a headroom.
    AppleLegacy,
}

/// What `probe` finds of a gain map.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GainMapInfo {
    /// Which dialect the file speaks.
    pub kind: GainMapKind,
    /// The map image's own geometry and channels (1 or 3).
    pub width: u32,
    /// The map image's height in pixels.
    pub height: u32,
    /// The map image's channels, 1 or 3.
    pub channels: u8,
    /// The headroom, in stops, the base is meant for (0 for an SDR base).
    /// `None` for an Apple map whose headroom the file does not state.
    pub base_headroom_stops: Option<f32>,
    /// The headroom the alternate rendition needs: what the file can reach.
    pub alternate_headroom_stops: Option<f32>,
}

/// A gain map to write beside the SDR base: the base is `ConvertRequest::sdr`'s
/// rendition, the alternate the HDR master the policy states, and the map
/// their ratio. Every number is the caller's; the report measures what the
/// pixels needed, so a host can refine the range.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GainMapEncode {
    /// The map's size as a divisor of the output's, rounded up: 1, 2, 4 or
    /// 8. The log gains are resampled to it with the bilinear (triangle)
    /// filter, which widens with the ratio.
    pub scale: u8,
    /// 1: one gain from the luminances (the base's luma weights); 3: one
    /// gain per channel.
    pub channels: u8,
    /// The map image's own encoder quality, 1–100.
    pub quality: u8,
    /// Map values are stored raised to `gamma` (> 0; 1 stores them as is).
    pub gamma: f32,
    /// Added to the SDR and HDR linear values before the ratio, so a black
    /// pixel has a gain (1/64 is Adobe's default).
    pub offset_sdr: f32,
    /// As `offset_sdr`, for the HDR value; 0..=1.
    pub offset_hdr: f32,
    /// The gains, in stops, a map value of 0 and of 1 stand for. A pixel
    /// whose ratio falls outside is clamped and counted.
    pub gain_min_log2: f32,
    /// The gain a map value of 1 stands for, in stops; within ±32 and above
    /// `gain_min_log2`.
    pub gain_max_log2: f32,
    /// The display headrooms, in stops, between which a reader blends from
    /// the base (at `hdr_capacity_min`) to the full alternate (at max).
    pub hdr_capacity_min: f32,
    /// The display headroom in stops at which the full alternate is shown;
    /// 0..=32 and above `hdr_capacity_min`.
    pub hdr_capacity_max: f32,
}

impl GainMapEncode {
    /// Every number in its stated range, named by its field.
    pub(crate) fn check(&self) -> Result<(), PixlError> {
        let bad = |field: &str, detail: String| {
            Err(PixlError::invalid(
                &format!("encode.gain_map.{field}"),
                detail,
            ))
        };
        if ![1, 2, 4, 8].contains(&self.scale) {
            return bad("scale", format!("must be 1, 2, 4 or 8, got {}", self.scale));
        }
        if ![1, 3].contains(&self.channels) {
            return bad("channels", format!("must be 1 or 3, got {}", self.channels));
        }
        if !(1..=100).contains(&self.quality) {
            return bad("quality", format!("must be 1–100, got {}", self.quality));
        }
        // ISO 21496-1 stores it in millionths in an i32 (Pass 98): below
        // 5e-7 it was written as 0, a file no reader takes, and above
        // 2147.48 it saturated while the map was encoded with the true one.
        if !(self.gamma.is_finite() && (1e-6..=2147.0).contains(&self.gamma)) {
            return bad(
                "gamma",
                format!("must be 0.000001–2147, got {}", self.gamma),
            );
        }
        for (field, v) in [
            ("offset_sdr", self.offset_sdr),
            ("offset_hdr", self.offset_hdr),
        ] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return bad(field, format!("must be 0–1 (1/64 is Adobe's), got {v}"));
            }
        }
        for (field, v) in [
            ("gain_min_log2", self.gain_min_log2),
            ("gain_max_log2", self.gain_max_log2),
        ] {
            if !(v.is_finite() && v.abs() <= 32.0) {
                return bad(field, format!("must be a gain within ±32 stops, got {v}"));
            }
        }
        if self.gain_max_log2 <= self.gain_min_log2 {
            return bad(
                "gain_max_log2",
                format!(
                    "must be above gain_min_log2 ({}), got {}",
                    self.gain_min_log2, self.gain_max_log2
                ),
            );
        }
        for (field, v) in [
            ("hdr_capacity_min", self.hdr_capacity_min),
            ("hdr_capacity_max", self.hdr_capacity_max),
        ] {
            if !(v.is_finite() && (0.0..=32.0).contains(&v)) {
                return bad(field, format!("must be a headroom of 0–32 stops, got {v}"));
            }
        }
        if self.hdr_capacity_max <= self.hdr_capacity_min {
            return bad(
                "hdr_capacity_max",
                format!(
                    "must be above hdr_capacity_min ({}), got {}",
                    self.hdr_capacity_min, self.hdr_capacity_max
                ),
            );
        }
        Ok(())
    }
}

/// A gain map applied to its base.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct GainMapRead {
    pub kind: GainMapKind,
    /// The display headroom asked for, and the weight it gave.
    pub headroom_stops: f32,
    pub weight: f32,
    pub alternate_headroom_stops: f32,
    pub map_width: u32,
    pub map_height: u32,
    pub map_channels: u8,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn iphone() -> Metadata {
        Metadata {
            multichannel: false,
            use_base_colour_space: true,
            base_headroom: 0.0,
            alternate_headroom: 2.294922,
            min: [-0.569336; 3],
            max: [2.294922; 3],
            gamma: [1.058594; 3],
            offset_base: [1e-5; 3],
            offset_alternate: [1e-5; 3],
            formula: Formula::Iso21496,
        }
    }

    #[test]
    fn the_weight_is_linear_in_headroom_between_the_two_renditions() {
        let m = iphone();
        assert_eq!(m.weight(0.0), 0.0);
        assert_eq!(m.weight(10.0), 1.0);
        assert!((m.weight(m.alternate_headroom / 2.0) - 0.5).abs() < 1e-6);
        // An HDR base: the map takes it down as the display loses headroom.
        let down = Metadata {
            base_headroom: 2.0,
            alternate_headroom: 0.0,
            ..iphone()
        };
        assert!(down.base_is_hdr());
        assert_eq!(down.weight(2.0), 0.0);
        assert_eq!(down.weight(0.0), 1.0);
    }

    #[test]
    fn apples_formula_is_a_linear_blend_on_the_map_raised_to_two_point_two() {
        let m = apple::metadata(3.0);
        // Map 0: the base; map 1: ×8; in between, linear in v^2.2.
        assert_eq!(m.applier(1.0)(0, 0.25, 0.0), 0.25);
        assert!((m.applier(1.0)(0, 0.25, 1.0) - 2.0).abs() < 1e-6);
        let v = 0.5f32;
        assert!((m.applier(1.0)(0, 0.25, v) - 0.25 * (1.0 + 7.0 * v.powf(2.2))).abs() < 1e-6);
        // A display of 2^1.5: min(H, h) = 2^1.5, linear in the ratio.
        let h = 2f32.powf(1.5);
        assert!((m.applier(0.5)(0, 0.25, 1.0) - 0.25 * h).abs() < 1e-6);
        assert!((m.applier(0.5)(0, 0.25, v) - 0.25 * (1.0 + (h - 1.0) * v.powf(2.2))).abs() < 1e-6);
        assert_eq!(m.applier(0.0)(0, 0.25, 1.0), 0.25);
        // Two pixels' gains as Core Image applied them on macOS 27.0:
        // IMG_1361 (3 stops) at its full headroom, map 0.302 → 1.501, where
        // rec709⁻¹ gives 1.745; IMG_1348 (1.792 stops) shown at one stop,
        // map 0.349 → 1.099, where rec709⁻¹ gives 1.136.
        let full = apple::metadata(3.0);
        assert!((full.applier(1.0)(0, 1.0, 0.302) - 1.501).abs() < 3e-3);
        let one = apple::metadata(1.792);
        assert!((one.applier(one.weight(1.0))(0, 1.0, 0.349) - 1.099).abs() < 1e-3);
    }

    /// ISO 21496-1 § 5 by hand, at half weight with a gamma and unequal
    /// offsets: 0.25^(1/2) = 0.5, halfway from −1 to 3 stops is 1 stop, and
    /// (0.3 + 0.1) · 2^0.5 − 0.05.
    #[test]
    fn the_iso_formula_with_gamma_offsets_and_half_weight() {
        let m = Metadata {
            gamma: [2.0; 3],
            min: [-1.0; 3],
            max: [3.0; 3],
            offset_base: [0.1; 3],
            offset_alternate: [0.05; 3],
            ..iphone()
        };
        let want = 0.4 * std::f32::consts::SQRT_2 - 0.05;
        assert!((m.applier(0.5)(0, 0.3, 0.25) - want).abs() < 1e-6);
    }

    #[test]
    fn a_map_value_and_its_gain_invert_each_other() {
        let m = iphone();
        for log in [-0.5f32, 0.0, 1.0, 2.2] {
            let (v, clamped) = m.encode(0, log);
            assert!(!clamped);
            assert!((m.gain(0, v, 1.0).log2() - log).abs() < 1e-5, "{log}");
        }
        assert!(m.encode(0, 5.0).1, "beyond max is clamped and says so");
        // At weight 0 nothing moves but the offsets, which cancel.
        assert!((m.applier(0.0)(0, 0.3, 0.9) - 0.3).abs() < 1e-7);
    }
}
