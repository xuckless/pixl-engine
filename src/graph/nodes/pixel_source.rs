//! `PixelSource`: a caller's decoded pixels (`Resources::pixels[key]`) as
//! linear PixlRGB — the door for an OS decoder's output and a video
//! frame. The samples are `u8`, `u16`, `f16` or `f32`, one to four
//! channels interleaved (grey, grey + alpha, RGB, RGBA), row-major from the
//! top-left; they carry no description, so the payload states it: the
//! colour (`PixelColour`: a space with its primaries and transfer, HLG
//! with its display peak, or the working space's own linear light with its
//! headroom), the range of integer samples (`SignalRange`) and the alpha
//! (`PixelAlpha`: none, straight or premultiplied, matching the channel
//! count). Anything else is refused by the field to change, never guessed.
//!
//! Every picture source enters through one ingest
//! ([`super::pipeline::ingest`]): this node, `Still` and `FrameSourceRead`
//! (which read their picture's own ICC or CICP) and the decoders. Integer
//! samples at full range with straight alpha go in at their own depth (the
//! 8- and 16-bit paths exactly); a limited range or premultiplied alpha is
//! undone in `f32` first, so nothing rounds before the one rounding a sink
//! makes. `f16` widens to `f32` exactly.
//!
//! On a GPU the samples are uploaded as they are stored, and the same steps
//! run there (`frame_unpack`); samples stated in an ICC profile have no
//! kernel.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::pipeline::{Decoded, SourceColour, ingest, source_value, stated_colour};
use crate::color::ColourSpaceRef;
use crate::error::PixlError;
use crate::graph::{
    Brings, ColourState, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Resources, Stated,
    Value, ValueType,
};
use crate::image::Image;
use crate::request::Depth;

/// A caller's decoded samples, `width × height × channels` of them.
#[derive(Debug, Clone, PartialEq)]
pub struct CallerPixels {
    /// In pixels.
    pub width: u32,
    /// In pixels.
    pub height: u32,
    /// 1 = grey, 2 = grey + alpha, 3 = RGB, 4 = RGBA.
    pub channels: u8,
    /// `width × height × channels` samples, row by row, channels interleaved.
    pub samples: PixelSamples,
}

/// The samples, by their type.
#[derive(Debug, Clone, PartialEq)]
pub enum PixelSamples {
    /// 8-bit integers.
    U8(Vec<u8>),
    /// 16-bit integers.
    U16(Vec<u16>),
    /// IEEE half floats, as their bits.
    F16(Vec<u16>),
    /// 32-bit floats.
    F32(Vec<f32>),
}

/// What the samples' colour is.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum PixelColour {
    /// Encoded in `space` (its primaries and transfer; SDR, or PQ as
    /// `Rec2100Pq`). `Rec2100Hlg` is refused by `colour.space` (state
    /// `Hlg`).
    Space {
        /// The colour space the samples are encoded in.
        space: ColourSpaceRef,
    },
    /// HLG (Rec.2100), its OOTF evaluated for a display of
    /// `display_peak_nits` (above 0, at most 10 000).
    Hlg {
        /// The display's peak in cd/m², above 0, at most 10 000.
        display_peak_nits: f32,
    },
    /// The working space's own linear light (linear PixlRGB, 1.0 = SDR
    /// white, 203 cd/m²), reaching `peak_nits` (at least 203): taken as it
    /// stands, values above 1.0 kept.
    WorkingLinear {
        /// The highest light the samples reach, in cd/m², at least 203.
        peak_nits: f32,
    },
}

/// The range integer samples use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SignalRange {
    /// `0..=max`.
    Full,
    /// Video range: colour `16..=235` at 8 bits (scaled by `2^(n − 8)`
    /// at `n` bits); alpha is full range. Refused for float samples by
    /// `range`.
    Limited,
}

/// The samples' alpha: `None` exactly for one or three channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PixelAlpha {
    /// No alpha: every pixel is opaque.
    None,
    /// Colour independent of alpha.
    Straight,
    /// Colour already multiplied by alpha (in the encoded values); divided
    /// back, a pixel of alpha 0 being colour 0.
    Premultiplied,
}

/// The caller's pixels under `key`, with their description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PixelSource {
    /// The samples' key in `Resources::pixels`; refused by `key` when absent.
    /// A channel count outside 1–4 or a sample count that does not match
    /// is refused by `pixels/<key>.channels` or `pixels/<key>.samples`.
    pub key: String,
    /// What the samples' colour is.
    pub colour: PixelColour,
    /// The range integer samples use.
    pub range: SignalRange,
    /// How the samples' alpha is to be read.
    pub alpha: PixelAlpha,
}

impl PixelSource {
    pub(crate) fn pixels<'a>(
        &self,
        res: &'a Resources,
    ) -> Result<&'a Arc<CallerPixels>, PixlError> {
        res.pixels.get(&self.key).ok_or_else(|| {
            PixlError::invalid(
                "key",
                format!("no pixels {:?} in the request's resources", self.key),
            )
        })
    }

    /// The channel count and whether the range is limited, refused unless the
    /// samples are what the payload describes.
    pub(crate) fn shape(&self, p: &CallerPixels) -> Result<(usize, bool), PixlError> {
        let ch = usize::from(p.channels);
        if !(1..=4).contains(&ch) {
            return Err(PixlError::invalid(
                &format!("pixels/{}.channels", self.key),
                format!("the pixels hold {ch} channels; 1 to 4"),
            ));
        }
        let has_alpha = ch == 2 || ch == 4;
        match (self.alpha, has_alpha) {
            (PixelAlpha::None, false)
            | (PixelAlpha::Straight | PixelAlpha::Premultiplied, true) => {}
            (PixelAlpha::None, true)
            | (PixelAlpha::Straight | PixelAlpha::Premultiplied, false) => {
                return Err(PixlError::invalid(
                    "alpha",
                    format!(
                        "is {:?} for {ch}-channel pixels — None exactly for one or three channels",
                        self.alpha
                    ),
                ));
            }
        }
        let n = p.width as usize * p.height as usize * ch;
        let len = match &p.samples {
            PixelSamples::U8(v) => v.len(),
            PixelSamples::U16(v) | PixelSamples::F16(v) => v.len(),
            PixelSamples::F32(v) => v.len(),
        };
        if len != n {
            return Err(PixlError::invalid(
                &format!("pixels/{}.samples", self.key),
                format!(
                    "the pixels hold {len} samples; {}×{}×{ch} is {n}",
                    p.width, p.height
                ),
            ));
        }
        let float = matches!(p.samples, PixelSamples::F16(_) | PixelSamples::F32(_));
        let limited = match (self.range, float) {
            (SignalRange::Full, _) => false,
            (SignalRange::Limited, false) => true,
            (SignalRange::Limited, true) => {
                return Err(PixlError::invalid(
                    "range",
                    "float samples have no video range — state Full",
                ));
            }
        };
        Ok((ch, limited))
    }

    /// The samples as an `Image` the ingest reads: at their own depth when
    /// nothing is undone, else in `f32`.
    fn image(&self, p: &CallerPixels) -> Result<Image, PixlError> {
        let (ch, limited) = self.shape(p)?;
        let undo = limited || self.alpha == PixelAlpha::Premultiplied;
        let (depth, data) = match (&p.samples, undo) {
            (PixelSamples::U8(v), false) => (Depth::Eight, v.clone()),
            (PixelSamples::U16(v), false) => (
                Depth::Sixteen,
                v.iter().flat_map(|s| s.to_ne_bytes()).collect(),
            ),
            (PixelSamples::F32(v), false) => (Depth::F32, crate::resize::f32_bytes(v)),
            (PixelSamples::F16(v), false) => {
                let f: Vec<f32> = v
                    .iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect();
                (Depth::F32, crate::resize::f32_bytes(&f))
            }
            (samples, true) => (
                Depth::F32,
                crate::resize::f32_bytes(&self.undone(samples, ch, limited)),
            ),
        };
        Ok(Image {
            width: p.width,
            height: p.height,
            channels: p.channels,
            depth,
            data,
            meta: crate::metadata::Meta::default(),
        })
    }

    /// The samples in `f32`, `0..=1` for integers, the video range and the
    /// premultiplication undone.
    fn undone(&self, samples: &PixelSamples, ch: usize, limited: bool) -> Vec<f32> {
        let (mut v, bits): (Vec<f32>, u32) = match samples {
            PixelSamples::U8(s) => (s.iter().map(|&x| f32::from(x)).collect(), 8),
            PixelSamples::U16(s) => (s.iter().map(|&x| f32::from(x)).collect(), 16),
            PixelSamples::F16(s) => (
                s.iter()
                    .map(|&b| half::f16::from_bits(b).to_f32())
                    .collect(),
                0,
            ),
            PixelSamples::F32(s) => (s.clone(), 0),
        };
        let alpha_at = match ch {
            2 => Some(1),
            4 => Some(3),
            _ => None,
        };
        let full = |bits: u32| ((1u64 << bits) - 1) as f32;
        let k = |bits: u32| (1u64 << (bits - 8)) as f32;
        for px in v.chunks_exact_mut(ch) {
            for (c, s) in px.iter_mut().enumerate() {
                *s = match (bits, limited, Some(c) == alpha_at) {
                    (0, _, _) => *s,
                    (b, true, false) => (*s - 16.0 * k(b)) / (219.0 * k(b)),
                    (b, true, true) | (b, false, _) => *s / full(b),
                };
            }
            if let (Some(a), PixelAlpha::Premultiplied) = (alpha_at, self.alpha) {
                let alpha = px[a];
                for (c, s) in px.iter_mut().enumerate() {
                    if c != a {
                        *s = if alpha > 0.0 { *s / alpha } else { 0.0 };
                    }
                }
            }
        }
        v
    }

    /// `p`, as this node describes it, in the working space.
    pub(crate) fn enter(&self, p: &CallerPixels, cx: &mut EvalCx) -> Result<Value, PixlError> {
        let img = self.image(p)?;
        let (colour, headroom) = self.colour.entry();
        let mut value = ingest(Decoded::Image(img), &colour, "colour", cx)?;
        raise(&mut value.colour, headroom);
        source_value(value, cx)
    }
}

/// `colour` with the headroom its samples state.
pub(crate) fn raise(colour: &mut ColourState, headroom: Option<f32>) {
    if let Some(nits) = headroom {
        colour.headroom_nits = Some(nits);
        colour.unbounded = true;
    }
}

impl Op for PixelSource {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.colour.validate("colour")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let p = self.pixels(cx.resources)?;
        Ok(Some(Rect::new(0, 0, p.width, p.height)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let p = self.pixels(cx.plan.resources)?;
        self.enter(p, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }

    /// Opaque with no alpha; its colour is the one it states.
    fn states(&self, cx: &PlanCx, _inputs: &[Option<Stated>]) -> Option<Stated> {
        if self.alpha != PixelAlpha::None {
            return None;
        }
        let p = self.pixels(cx.resources).ok()?;
        let (ch, limited) = self.shape(p).ok()?;
        let channels = u8::try_from(ch).ok()?;
        let float = limited || matches!(p.samples, PixelSamples::F16(_) | PixelSamples::F32(_));
        let (source, headroom) = self.colour.entry();
        let mut colour = stated_colour(&source, &Default::default(), channels, float)?;
        raise(&mut colour, headroom);
        Some(Stated {
            channels,
            colour,
            opaque: cx.extent?,
        })
    }
}

impl PixelColour {
    /// What the ingest reads these samples as, and the headroom they state
    /// above what it would give them.
    pub(crate) fn entry(&self) -> (SourceColour, Option<f32>) {
        match self {
            PixelColour::Space { space } => (
                SourceColour::Stated {
                    space: space.clone(),
                },
                None,
            ),
            PixelColour::Hlg { display_peak_nits } => (
                SourceColour::Hlg {
                    display_peak_nits: *display_peak_nits,
                },
                None,
            ),
            // The linear profile's move to the working space is the
            // identity, bit for bit; the headroom is stated.
            PixelColour::WorkingLinear { peak_nits } => (
                SourceColour::Stated {
                    space: ColourSpaceRef::LinearPixlRgb,
                },
                (*peak_nits > crate::color::master::WHITE_NITS).then_some(*peak_nits),
            ),
        }
    }

    /// Refused by its own fields under `field`.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            PixelColour::Space {
                space: ColourSpaceRef::Rec2100Hlg,
            } => Err(PixlError::invalid(
                &format!("{field}.space"),
                "HLG's OOTF needs a display peak — state PixelColour::Hlg",
            )),
            PixelColour::WorkingLinear { peak_nits }
                if !(peak_nits.is_finite()
                    && (crate::color::master::WHITE_NITS..=crate::color::master::MAX_NITS)
                        .contains(peak_nits)) =>
            {
                Err(PixlError::invalid(
                    &format!("{field}.peak_nits"),
                    format!("must be 203–10 000 cd/m², got {peak_nits}"),
                ))
            }
            PixelColour::Space { .. }
            | PixelColour::Hlg { .. }
            | PixelColour::WorkingLinear { .. } => Ok(()),
        }
    }
}
