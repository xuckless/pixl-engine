//! `EncodeGainMapFile`: an SDR base written with a gain map back to an HDR
//! alternate — an UltraHDR JPEG (ISO 21496-1 and Adobe's `hdrgm` XMP, MPF)
//! or an AVIF with a `tmap` item. The base leaves through `EncodeFile`'s
//! egress (an `Sdr` signal, rounded once); the map is made from the base's
//! rounded samples as a reader will decode them and the alternate's light.
//! Replaces `gainmap::write`'s place in `convert` (the `sdr` rendition's
//! map and the master's `BaseAndMap` output).

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::encode_file::{
    HdrTransfer, OutputSignal, SdrSignal, carried_meta, egress, interleave, source_meta,
};
use super::{cut_to, image_in};
use crate::color::cms;
use crate::color::master::WHITE_NITS;
use crate::error::PixlError;
use crate::gainmap::GainMapEncode;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::request::{Depth, Dither, Encode, MetadataPolicy};

/// Where the map's gain range comes from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum MapRange {
    /// The gains, in stops, a map value of 0 and of 1 stand for; a pixel
    /// whose ratio falls outside is clamped and counted.
    Stated {
        /// The gain, in stops, a map value of 0 stands for; within ±32.
        gain_min_log2: f32,
        /// The gain a map value of 1 stands for; above `gain_min_log2`.
        gain_max_log2: f32,
        /// The headroom in stops, `0..=32`, at which a reader shows the
        /// full alternate; above `GainMapSpec::hdr_capacity_min`.
        hdr_capacity_max: f32,
    },
    /// Each channel's range fitted to what the pixels need, its top held
    /// to the gain that takes the base's white to the ceiling: the stated
    /// `ceiling_nits`, or (`None`) the alternate image's own headroom —
    /// the ceiling a `HeadroomCeiling` held it to. The map's capacity is
    /// measured on the alternate at eval: `log2(min(MaxCLL, ceiling) /
    /// white)`. An alternate with nothing above white writes the base
    /// alone, no map.
    Fitted {
        /// The ceiling in cd/m²; `None` takes the alternate image's headroom.
        ceiling_nits: Option<f32>,
    },
}

/// The map's own encoding (`GainMapEncode` with its range stated by
/// [`MapRange`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GainMapSpec {
    /// The map's size as a divisor of the output's: 1, 2, 4 or 8.
    pub scale: u8,
    /// 1: one gain from the luminances; 3: one gain per channel.
    pub channels: u8,
    /// The map image's encoder quality, 1–100.
    pub quality: u8,
    /// Map values stored raised to `gamma` (> 0).
    pub gamma: f32,
    /// Added to the base's linear value before the ratio, `0.0..=1.0` (white is 1).
    pub offset_sdr: f32,
    /// Added to the alternate's linear value before the ratio, `0.0..=1.0`.
    pub offset_hdr: f32,
    /// The gains the map's values stand for.
    pub range: MapRange,
    /// The display headroom, in stops, at which a reader starts to blend
    /// from the base to the full alternate.
    pub hdr_capacity_min: f32,
}

impl GainMapSpec {
    /// The old writer's spec and its fit. A fitted range's gains and
    /// capacity are the writer's to fill.
    fn encode(&self, base_white_nits: f32) -> (GainMapEncode, Option<crate::gainmap::write::Fit>) {
        let (gain_min_log2, gain_max_log2, hdr_capacity_max, fit) = match self.range {
            MapRange::Stated {
                gain_min_log2,
                gain_max_log2,
                hdr_capacity_max,
            } => (gain_min_log2, gain_max_log2, hdr_capacity_max, None),
            // A fitted range's gains and capacity are resolved in `eval`
            // from the alternate; these only let `validate` check the
            // stated fields (32 stops is the most a capacity holds).
            MapRange::Fitted { ceiling_nits } => (
                0.0,
                1.0,
                32.0,
                Some(crate::gainmap::write::Fit {
                    ceiling: ceiling_nits.unwrap_or(base_white_nits) / base_white_nits,
                }),
            ),
        };
        (
            GainMapEncode {
                scale: self.scale,
                channels: self.channels,
                quality: self.quality,
                gamma: self.gamma,
                offset_sdr: self.offset_sdr,
                offset_hdr: self.offset_hdr,
                gain_min_log2,
                gain_max_log2,
                hdr_capacity_min: self.hdr_capacity_min,
                hdr_capacity_max,
            },
            fit,
        )
    }

    /// A stated `GainMapEncode` as a spec.
    pub fn stated(m: &GainMapEncode) -> GainMapSpec {
        GainMapSpec {
            scale: m.scale,
            channels: m.channels,
            quality: m.quality,
            gamma: m.gamma,
            offset_sdr: m.offset_sdr,
            offset_hdr: m.offset_hdr,
            range: MapRange::Stated {
                gain_min_log2: m.gain_min_log2,
                gain_max_log2: m.gain_max_log2,
                hdr_capacity_max: m.hdr_capacity_max,
            },
            hdr_capacity_min: m.hdr_capacity_min,
        }
    }
}

/// An SDR picture written with a gain map back to its HDR version, as an UltraHDR JPEG or an AVIF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EncodeGainMapFile {
    /// `Jpeg` or `Avif`, with `gain_map: None` (the map is `map`).
    pub encode: Encode,
    /// The base's egress.
    pub base: SdrSignal,
    /// The base's sample depth.
    pub depth: Depth,
    /// Noise added when the base is rounded.
    pub dither: Dither,
    /// Keep alpha (opaque where the image has none) or drop it.
    pub alpha: bool,
    /// Which of the source's blocks and the colour description are written.
    pub metadata: MetadataPolicy,
    /// Rewrite the carried EXIF Orientation to 1.
    pub reset_exif_orientation: bool,
    /// The map's own encoding and range.
    pub map: GainMapSpec,
    /// The luminance the base's white stands for, cd/m² (203 for a base
    /// made by `DisplayToneMap`; a `ToneMap`'s target peak).
    pub base_white_nits: f32,
    /// How the alternate is described in the file.
    pub alternate: HdrTransfer,
}

const BASE: usize = 0;
const ALTERNATE: usize = 1;
const METADATA: usize = 2;

/// A fitted map's `hdr_capacity_max`, in stops over the base's white, for
/// an alternate peaking at `peak_nits` held to `ceiling_nits`; `None` when
/// nothing lies above that white, and so no map is written. A capacity not
/// above `capacity_min` would state the base as the HDR rendition.
fn fitted_capacity(
    peak_nits: f32,
    ceiling_nits: f32,
    base_white_nits: f32,
    capacity_min: f32,
) -> Result<Option<f32>, PixlError> {
    let peak = peak_nits.min(ceiling_nits);
    if peak <= base_white_nits {
        return Ok(None);
    }
    let capacity = (peak / base_white_nits).log2();
    if capacity <= capacity_min {
        return Err(PixlError::invalid(
            "map.hdr_capacity_min",
            format!("must be below the measured capacity of {capacity} stops, got {capacity_min}"),
        ));
    }
    Ok(Some(capacity))
}

impl Op for EncodeGainMapFile {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("base", ValueType::Image, Arity::Required),
            PortSpec::new("alternate", ValueType::Image, Arity::Required),
            PortSpec::new("metadata", ValueType::Measurement, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Encoded
    }

    fn validate(&self) -> Result<(), PixlError> {
        match &self.encode {
            Encode::Jpeg { gain_map: None, .. } | Encode::Avif { gain_map: None, .. } => {}
            Encode::Jpeg {
                gain_map: Some(_), ..
            }
            | Encode::Avif {
                gain_map: Some(_), ..
            }
            | Encode::JxlLossy { .. }
            | Encode::JxlLossless { .. }
            | Encode::JxlJpegRepack { .. }
            | Encode::JpegFromJxl
            | Encode::Png { .. }
            | Encode::Tiff { .. }
            | Encode::WebP { .. }
            | Encode::Dng { .. }
            | Encode::LinearDng { .. }
            | Encode::Pixels { .. }
            | Encode::MasterCache { .. } => {
                return Err(PixlError::invalid(
                    "encode",
                    "a gain map is written around a JPEG or an AVIF, with its gain_map None (the map is `map`)",
                ));
            }
        }
        crate::encode::available(&self.encode)?;
        if !(self.base_white_nits > 0.0 && self.base_white_nits.is_finite()) {
            return Err(PixlError::invalid(
                "base_white_nits",
                "must be a luminance above 0",
            ));
        }
        self.map
            .encode(self.base_white_nits)
            .0
            .check()
            .map_err(|e| super::renamed(e, "encode.gain_map", "map"))
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(BASE))
    }

    fn reach(&self, out: Rect, port: usize, _cx: &PlanCx) -> Reach {
        if port == BASE || port == ALTERNATE {
            Reach::Rect(out)
        } else {
            Reach::Whole
        }
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let base = &cut_to(image_in(inputs, BASE, cx)?, cx)?;
        let alternate = &cut_to(image_in(inputs, ALTERNATE, cx)?, cx)?;
        if base.rect != alternate.rect || base.channels != alternate.channels {
            return Err(PixlError::invalid(
                "inputs",
                "the base and the alternate must cover one rectangle with the same channels",
            ));
        }
        let signal = OutputSignal::Sdr(self.base.clone());
        let source = source_meta(inputs, METADATA)?;
        let (space, built_in) = self.base.space.resolve(source, "base.space")?;
        let space = &space;
        let (colour, described) = egress(
            base,
            &signal,
            self.depth,
            self.dither,
            source,
            ("base", "depth"),
            cx,
        )?;
        let grey = base.channels == 1;
        let dst = match (grey, space.is_grey()) {
            (true, false) => cms::grey_profile_for(space)?,
            _ => cms::profile_for(space)?,
        };
        let known = built_in.then_some(space);
        let nits: Vec<f32> = alternate
            .rgb
            .cpu()?
            .iter()
            .map(|v| v * WHITE_NITS)
            .collect();
        cx.cancel.check(&cx.field)?;
        // A fitted map resolves its ceiling and capacity here, where the
        // alternate exists: the ceiling stated, or the alternate's own
        // headroom; the capacity from its measured MaxCLL (in Rec.2020
        // primaries, as an HDR output states it), held to the ceiling.
        // Nothing above white in the alternate: no map, the base alone.
        let (spec, fit, nothing_above) = match self.map.range {
            MapRange::Stated { .. } => {
                let (spec, fit) = self.map.encode(self.base_white_nits);
                (spec, fit, false)
            }
            MapRange::Fitted { ceiling_nits } => {
                let ceiling = ceiling_nits
                    .or(alternate.colour.headroom_nits)
                    .ok_or_else(|| {
                        PixlError::invalid(
                            "map.ceiling_nits",
                            "a fitted gain map needs a stated ceiling or an alternate holding headroom (its ColourState) — state one",
                        )
                    })?;
                let to_2020 = (base.channels == 3).then(crate::color::pixlrgb::to_rec2020);
                let (max_rel, _) = crate::color::hdr::light_level_in(
                    alternate.rgb.cpu()?,
                    base.channels,
                    to_2020.as_ref(),
                );
                let mut spec = self.map.encode(self.base_white_nits).0;
                match fitted_capacity(
                    max_rel * WHITE_NITS,
                    ceiling,
                    self.base_white_nits,
                    spec.hdr_capacity_min,
                )? {
                    None => (spec, None, true),
                    Some(capacity) => {
                        spec.hdr_capacity_max = capacity;
                        let fit = crate::gainmap::write::Fit {
                            ceiling: ceiling / self.base_white_nits,
                        };
                        (spec, Some(fit), false)
                    }
                }
            }
        };
        let made = if nothing_above {
            None
        } else {
            let made = crate::gainmap::write::make(
                &spec,
                &nits,
                &colour,
                base.channels,
                self.depth,
                (base.rect.width, base.rect.height),
                self.base_white_nits,
                &dst,
                known,
                fit,
                cx.threads.workers(),
            )?;
            cx.checks.gain_map(&made)?;
            Some(made)
        };
        let caps = self.encode.caps();
        let meta = carried_meta(
            &described,
            source,
            self.metadata,
            self.reset_exif_orientation,
            caps.writes_iptc,
        );
        let out = interleave(
            base,
            colour,
            self.depth,
            self.alpha,
            meta.clone(),
            cx.threads.workers(),
        )?;
        cx.cancel.check(&cx.field)?;
        let bytes = match &self.encode {
            Encode::Jpeg { optimize, .. } => {
                let primary = crate::encode::encode_pixels_with(
                    &out,
                    &self.encode,
                    &meta,
                    cx.threads.workers(),
                )?;
                match &made {
                    Some(made) => {
                        crate::gainmap::write::jpeg(primary, made, meta.xmp.is_some(), *optimize)?.0
                    }
                    None => primary,
                }
            }
            encoding @ Encode::Avif { .. } => {
                let params = crate::encode::heif_params(encoding)
                    .ok_or_else(|| PixlError::encode(encoding.name(), "not a HEIF encoding"))?;
                let alternate_transfer = self.alternate.code();
                crate::encode::heif::encode_file(
                    &out,
                    &params,
                    &meta,
                    made.as_ref().map(|made| crate::encode::heif::TmapGainMap {
                        made,
                        alternate_transfer,
                    }),
                    cx.cancel,
                )?
            }
            Encode::JxlLossy { .. }
            | Encode::JxlLossless { .. }
            | Encode::JxlJpegRepack { .. }
            | Encode::JpegFromJxl
            | Encode::Png { .. }
            | Encode::Tiff { .. }
            | Encode::WebP { .. }
            | Encode::Dng { .. }
            | Encode::LinearDng { .. }
            | Encode::Pixels { .. }
            | Encode::MasterCache { .. } => {
                return Err(PixlError::invariant(
                    &cx.field,
                    "validate refuses this encoding",
                ));
            }
        };
        cx.detail = Some(match &made {
            Some(made) => format!(
                "{}×{} map, {} channel(s), {} bytes",
                made.width,
                made.height,
                made.channels,
                bytes.len()
            ),
            None => format!("no gain map: nothing above white, {} bytes", bytes.len()),
        });
        Ok(Value::Encoded(Arc::new(bytes)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fitted_capacity_is_stops_over_the_bases_own_white() {
        let ok = |p, c, w, m| fitted_capacity(p, c, w, m).unwrap();
        // 400 cd/m² over a 100 cd/m² white is 2 stops; 200 is 1.
        assert_eq!(ok(400.0, 1000.0, 100.0, 0.0), Some(2.0));
        assert_eq!(ok(200.0, 1000.0, 100.0, 0.0), Some(1.0));
        assert_eq!(ok(1600.0, 400.0, 100.0, 0.0), Some(2.0), "the ceiling");
        assert_eq!(ok(100.0, 1000.0, 100.0, 0.0), None);
        assert_eq!(ok(400.0, 100.0, 100.0, 0.0), None);
        for min in [1.0, 2.0] {
            let refused = fitted_capacity(200.0, 1000.0, 100.0, min).unwrap_err();
            assert!(refused.to_string().contains("map.hdr_capacity_min"));
        }
    }
}
