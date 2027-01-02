//! `EncodeFile`: the sink. The image leaves linear PixlRGB through the one
//! egress its `signal` states (an SDR space through its profile, PQ or HLG,
//! or a linear space as it stands), is rounded **once** to `depth` (with
//! `dither`), and is encoded by `encode` with the colour description of
//! exactly those samples — the honesty check: an image whose colour state
//! the signal cannot hold (headroom into SDR), an HDR signal or PixlRGB at
//! 8 bits, a grey image tagged with a colour space are refused by field.
//! The source's metadata blocks come in on the optional `metadata` port
//! (`SourceMetadata`) and are filtered by `metadata`. The bytes come out
//! as `Value::Encoded`; [`write_encoded_file`] puts them on disk.
//! Replaces `convert`'s egress, depth stage, metadata and encode
//! (`apply::egress_linear`, `encode_sdr`, `egress_hdr`, the sink match in
//! `convert_pixels`), `Encode::Pixels` and `Encode::LinearDng` included.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{FileSource, SourceColour, cut_to, image_in};
use crate::color::apply::{SdrTarget, encode_sdr, icc_for};
use crate::color::camera_log::CameraLog;
use crate::color::log::{LogCurve, LogMove};
use crate::color::master::WHITE_NITS;
use crate::color::{
    ColourSpaceRef, GamutMap, HdrLimit, RenderingIntent, cms, dither, hdr, pixlrgb,
};
use crate::error::PixlError;
use crate::graph::nodes::pixel_source::SignalRange;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value,
    ValueType,
};
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::{Depth, Dither, Encode, LightLevel, MetadataPolicy};
use crate::resize;

/// An SDR file space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SdrSpace {
    /// sRGB.
    Srgb,
    /// sRGB's primaries with a linear curve.
    LinearSrgb,
    /// Display P3.
    DisplayP3,
    /// Adobe RGB (1998).
    AdobeRgb,
    /// BT.2020 primaries, gamma 2.4, SDR.
    Rec2020,
    /// HD video's: BT.709 primaries, gamma 2.4.
    Rec709,
    /// 10 bits or more.
    PixlRgb,
    /// Grey pixels only.
    GenericGray22,
    /// An ICC profile, embedded as given.
    Icc(Vec<u8>),
    /// The source file's own description (`ColourPolicy::Preserve`).
    Source,
}

impl SdrSpace {
    /// The space as the colour engine names it, and whether PIXL builds it
    /// (its analytic moves apply) rather than reading it from a profile.
    /// `Source` is the source's own description from the sink's `metadata`
    /// port: its ICC profile, else its CICP's equivalent profile; refused
    /// by `field` when the port is not connected, the source states no
    /// colour, or its CICP is PQ or HLG.
    pub(crate) fn resolve(
        &self,
        source: Option<&Meta>,
        field: &str,
    ) -> Result<(ColourSpaceRef, bool), PixlError> {
        Ok(match self {
            SdrSpace::Srgb => (ColourSpaceRef::Srgb, true),
            SdrSpace::LinearSrgb => (ColourSpaceRef::LinearSrgb, true),
            SdrSpace::DisplayP3 => (ColourSpaceRef::DisplayP3, true),
            SdrSpace::AdobeRgb => (ColourSpaceRef::AdobeRgb, true),
            SdrSpace::Rec2020 => (ColourSpaceRef::Rec2020, true),
            SdrSpace::Rec709 => (ColourSpaceRef::Rec709, true),
            SdrSpace::PixlRgb => (ColourSpaceRef::PixlRgb, true),
            SdrSpace::GenericGray22 => (ColourSpaceRef::GenericGray22, true),
            SdrSpace::Icc(bytes) => (ColourSpaceRef::Icc(bytes.clone()), false),
            SdrSpace::Source => {
                let meta = source.ok_or_else(|| {
                    PixlError::invalid(
                        field,
                        "SdrSpace::Source reads the source's description from the metadata port — connect SourceMetadata",
                    )
                })?;
                match (&meta.icc, meta.cicp) {
                    // PixlRGB's own profiles are built-in spaces, so they take
                    // the analytic moves (which carry values past white and
                    // below black) rather than an lcms transform.
                    (Some(icc), _) if cms::is_linear_pixlrgb(icc) => {
                        (ColourSpaceRef::LinearPixlRgb, true)
                    }
                    (Some(icc), _) if cms::is_pixlrgb(icc) => (ColourSpaceRef::PixlRgb, true),
                    (Some(icc), _) if !icc.is_empty() => (ColourSpaceRef::Icc(icc.clone()), false),
                    (_, Some(cicp)) if !cicp.is_hdr() => (
                        ColourSpaceRef::Icc(cms::icc_bytes(&cms::profile_from_cicp(cicp, false)?)?),
                        false,
                    ),
                    (_, Some(_)) => {
                        return Err(PixlError::invalid(
                            field,
                            "the source is PQ or HLG, not an SDR space — write an Hdr signal",
                        ));
                    }
                    (_, None) => {
                        return Err(PixlError::invalid(
                            field,
                            "the source states no colour — name the output's space",
                        ));
                    }
                }
            }
        })
    }
}

/// An SDR egress: the space, the move into it and what happens to colours
/// past its gamut. Values past white clip, so an image with headroom is
/// refused (tone map it first). `gamut: Compress` eases colours past the
/// space's gamut in, luminance kept, before the move (needs RGB primaries:
/// not `Icc`, not grey).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SdrSignal {
    /// The space the samples are written in.
    pub space: SdrSpace,
    /// How the move into the space treats colours and white.
    pub intent: RenderingIntent,
    /// Map black to black on the move.
    pub black_point_compensation: bool,
    /// What happens to colours past the space's gamut.
    pub gamut: GamutMap,
}

/// An HDR transfer on Rec.2020 primaries.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum HdrTransfer {
    /// SMPTE ST 2084.
    Pq,
    /// ARIB STD-B67.
    Hlg,
}

impl HdrTransfer {
    /// The space as the colour engine names it.
    pub fn space(self) -> ColourSpaceRef {
        match self {
            HdrTransfer::Pq => ColourSpaceRef::Rec2100Pq,
            HdrTransfer::Hlg => ColourSpaceRef::Rec2100Hlg,
        }
    }

    /// Its CICP transfer characteristics (16, 18).
    pub(crate) fn code(self) -> u8 {
        match self {
            HdrTransfer::Pq => 16,
            HdrTransfer::Hlg => 18,
        }
    }
}

/// A linear space written as the values stand.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LinearSpace {
    /// No move.
    PixlRgb,
    /// One matrix; colour pixels only.
    DisplayP3,
}

impl LinearSpace {
    fn space(self) -> ColourSpaceRef {
        match self {
            LinearSpace::PixlRgb => ColourSpaceRef::LinearPixlRgb,
            LinearSpace::DisplayP3 => ColourSpaceRef::LinearDisplayP3,
        }
    }
}

/// What the samples become on their way out of linear PixlRGB.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum OutputSignal {
    /// An SDR file in a stated space.
    Sdr(SdrSignal),
    /// PQ or HLG: 1.0 = 203 cd/m², held to `peak_nits` by `limit` (for
    /// HLG, its OOTF's display peak), MaxCLL and MaxFALL measured on what
    /// is written. 10 bits or more.
    Hdr {
        /// PQ or HLG.
        transfer: HdrTransfer,
        /// The peak the light is held to, cd/m².
        peak_nits: f32,
        /// What happens to light above `peak_nits`.
        limit: HdrLimit,
    },
    /// An integer depth clips to `0..=1` (negatives at 0, above white at
    /// white); `Depth::F32` keeps every sample as it stands.
    Linear {
        /// The linear space written.
        space: LinearSpace,
    },
    /// A camera's log curve in its primaries, for a frame whose receiver is
    /// told so: light above white is kept as far as the curve reaches, and
    /// an integer depth clips what lies outside `0..=1` of the encoded
    /// value. `EncodeFile` refuses it by `signal`: no file says it.
    Camera {
        /// The curve written.
        curve: CameraLog,
    },
}

/// The space `sdr` names and whether it is a built-in one, for a picture in
/// `colour` written at `depth`; refused by field where it cannot hold it.
fn sdr_space(
    sdr: &SdrSignal,
    colour: &ColourState,
    grey: bool,
    source: Option<&Meta>,
    depth: Depth,
    (field, depth_field): (&str, &str),
) -> Result<(ColourSpaceRef, bool), PixlError> {
    let (space, built_in) = sdr.space.resolve(source, &format!("{field}.space"))?;
    if colour.headroom_nits.is_some() {
        return Err(PixlError::invalid(
            field,
            "the image holds light above SDR white, which an SDR space clips — tone map it first (ToneMap, DisplayToneMap), or write an Hdr signal",
        ));
    }
    if space.is_grey() && !grey {
        return Err(PixlError::invalid(
            &format!("{field}.space"),
            "a grey space cannot describe colour pixels — make the image grey first",
        ));
    }
    if depth == Depth::Eight
        && match &space {
            ColourSpaceRef::PixlRgb | ColourSpaceRef::LinearPixlRgb => true,
            ColourSpaceRef::Icc(bytes) => cms::is_pixlrgb(bytes),
            _ => false,
        }
    {
        return Err(PixlError::invalid(
            depth_field,
            "PixlRGB's 8-bit steps are 1.4 ΔE2000 on a smooth gradient, so PIXL writes it at 10 bits or more — set Depth::Sixteen",
        ));
    }
    if sdr.gamut == GamutMap::Compress && (grey || hdr::luma_weights(&space).is_none()) {
        return Err(PixlError::invalid(
            &format!("{field}.gamut"),
            format!(
                "{} has no RGB primaries to compress into — use GamutMap::Clip",
                space.name()
            ),
        ));
    }
    Ok((space, built_in))
}

/// How the device takes a picture out of working light: what [`egress`] does
/// to each pixel before its rounding.
pub(crate) struct WayOut {
    /// The matrix, and the curve of what it leaves.
    pub parts: cms::AnalyticParts,
    /// The luminance weights colours are compressed about between the two.
    pub compress: Option<[f32; 3]>,
    /// What every sample is held to after them.
    pub hold: [f32; 2],
}

/// The way out of `channels` colour samples a pixel in `colour` by `signal`,
/// into floats; refused as [`egress`] refuses it. The inner `Err` says why the
/// device has none.
pub(crate) fn way_out(
    colour: &ColourState,
    channels: u8,
    signal: &OutputSignal,
    (field, depth_field): (&str, &str),
) -> Result<Result<WayOut, &'static str>, PixlError> {
    let grey = channels == 1;
    let free = [f32::NEG_INFINITY, f32::INFINITY];
    Ok(match signal {
        OutputSignal::Sdr(sdr) => {
            let (space, built_in) =
                sdr_space(sdr, colour, grey, None, Depth::F32, (field, depth_field))?;
            let dst = match (grey, space.is_grey()) {
                (true, false) => cms::grey_profile_for(&space)?,
                _ => cms::profile_for(&space)?,
            };
            let way = cms::SpaceMove::into_space(
                built_in.then_some(&space),
                &dst,
                channels,
                sdr.intent,
                sdr.black_point_compensation,
            )?;
            let Some(parts) = way.ingest_parts() else {
                return Ok(Err("a Little CMS move runs on the CPU"));
            };
            match sdr.gamut {
                GamutMap::Clip => Ok(WayOut {
                    parts,
                    compress: None,
                    hold: free,
                }),
                GamutMap::Compress => {
                    let primaries = hdr::primaries_of_space(&space);
                    let (Some(p), Some(luma)) = (primaries, hdr::luma_weights(&space)) else {
                        return Err(PixlError::invariant(field, "a gamut with no primaries"));
                    };
                    Ok(WayOut {
                        parts: cms::AnalyticParts {
                            matrix: Some(pixlrgb::into_primaries(p)),
                            ..parts
                        },
                        compress: Some(luma),
                        hold: free,
                    })
                }
            }
        }
        OutputSignal::Hdr { .. } => {
            Err("an HDR signal's light level is measured on the CPU as it is written")
        }
        OutputSignal::Linear { space } => match (space, grey) {
            (LinearSpace::PixlRgb, true | false) => Ok(WayOut {
                parts: cms::AnalyticParts::SAME,
                compress: None,
                hold: free,
            }),
            (LinearSpace::DisplayP3, false) => Ok(WayOut {
                parts: cms::AnalyticParts {
                    matrix: crate::color::master::to_display_p3(),
                    ..cms::AnalyticParts::SAME
                },
                compress: None,
                hold: [0.0, p3_top(colour)],
            }),
            (LinearSpace::DisplayP3, true) => return Err(grey_p3(field)),
        },
        OutputSignal::Camera { curve } => Ok(WayOut {
            parts: LogMove::new(LogCurve::camera(*curve), usize::from(channels), true)
                .device_parts(),
            compress: None,
            hold: free,
        }),
    })
}

/// The top of Display P3's cube for a picture in `colour`: its headroom over
/// white, 1.0 without.
fn p3_top(colour: &ColourState) -> f32 {
    colour.headroom_nits.map_or(1.0, |n| n / WHITE_NITS)
}

fn grey_p3(field: &str) -> PixlError {
    PixlError::invalid(
        &format!("{field}.space"),
        "Display P3 describes colour pixels — use LinearSpace::PixlRgb for grey",
    )
}

/// The way out of a colour picture straight into a frame's 8-bit codes of
/// `range`, where [`egress`] would clip, move it by a matrix and a curve and
/// round; `None` for every other. Refused as [`egress`] refuses the signal.
pub(crate) fn code_way(
    img: &ImageValue,
    signal: &OutputSignal,
    range: SignalRange,
    names: (&str, &str),
) -> Result<Option<cms::FrameCodes>, PixlError> {
    let OutputSignal::Sdr(sdr) = signal else {
        return Ok(None);
    };
    if img.channels != 3 || sdr.gamut != GamutMap::Clip {
        return Ok(None);
    }
    let (space, built_in) = sdr_space(sdr, &img.colour, false, None, Depth::F32, names)?;
    if !built_in {
        return Ok(None);
    }
    let dst = cms::profile_for(&space)?;
    let way = cms::SpaceMove::into_space(
        Some(&space),
        &dst,
        img.channels,
        sdr.intent,
        sdr.black_point_compensation,
    )?;
    Ok(way.frame_codes(range))
}

/// The egress: `img`'s colour samples at `depth` and the description of
/// exactly those samples (ICC, CICP, light level). Rounds once. Refusals
/// name `field` (the payload's `signal`) and `depth_field`.
pub(crate) fn egress(
    img: &ImageValue,
    signal: &OutputSignal,
    depth: Depth,
    dither: Dither,
    source: Option<&Meta>,
    (field, depth_field): (&str, &str),
    cx: &EvalCx,
) -> Result<(Vec<u8>, Meta), PixlError> {
    let threads = &cx.threads;
    let ch = img.channels;
    let grey = ch == 1;
    // Copied only by a move that works in place.
    let mut lin = std::borrow::Cow::Borrowed(img.rgb.cpu()?);
    let size = (img.rect.width, img.rect.height);
    if depth == Depth::F32 && dither != Dither::None {
        return Err(PixlError::invalid(
            "dither",
            "a 32-bit float output rounds nothing — set dither to Dither::None",
        ));
    }
    let mut meta = Meta::default();
    let bytes = match signal {
        OutputSignal::Sdr(sdr) => {
            let (space, built_in) =
                sdr_space(sdr, &img.colour, grey, source, depth, (field, depth_field))?;
            let space = &space;
            let dst = match (grey, space.is_grey()) {
                (true, false) => cms::grey_profile_for(space)?,
                _ => cms::profile_for(space)?,
            };
            let target = SdrTarget {
                compress: (sdr.gamut == GamutMap::Compress).then_some((space, sdr.gamut)),
                dst: &dst,
                dst_space: built_in.then_some(space),
                intent: sdr.intent,
                black_point_compensation: sdr.black_point_compensation,
            };
            cx.checks
                .pixels(&cx.field, None, &lin, ch as usize, None, size, threads)?;
            let bytes = encode_sdr(lin, ch, depth, &target, dither, threads.workers())?;
            meta.icc = Some(match (grey, space.is_grey()) {
                (true, false) => cms::icc_bytes(&dst)?,
                _ => icc_for(space)?,
            });
            meta.cicp = space.cicp().filter(|_| !grey);
            bytes
        }
        OutputSignal::Hdr {
            transfer,
            peak_nits,
            limit,
        } => {
            let (space, transfer) = (transfer.space(), transfer.code());
            if !(*peak_nits > 0.0 && *peak_nits <= hdr::PQ_PEAK_NITS) {
                return Err(PixlError::invalid(
                    &format!("{field}.peak_nits"),
                    "must be a luminance above 0 and at most 10 000 cd/m²",
                ));
            }
            limit.check(&format!("{field}.limit"), *peak_nits)?;
            // No depth refusal here: an 8-bit PQ/HLG file only copied,
            // resized or retagged keeps its 8 bits, and whether this
            // conversion *computes* its HDR samples is the lowering's to
            // refuse (`convert`'s depth check) — a graph that states an
            // 8-bit HDR signal writes it.
            let limit = hdr::Limit::new(*limit, *peak_nits);
            let c = ch as usize;
            let to_2020 = pixlrgb::to_rec2020();
            // Samples the limit moved: the light level below is measured on
            // what it left.
            let _limited: u64 = crate::par::map_runs_min(
                lin.to_mut(),
                c,
                crate::par::MIN_UNITS_PER_RUN,
                threads,
                |_, run| {
                    if c == 3 {
                        hdr::apply_matrix(run, &to_2020);
                    }
                    let mut n = 0u64;
                    for v in run.iter_mut() {
                        let (out, hit) = limit.apply(*v * WHITE_NITS);
                        *v = out;
                        n += u64::from(hit);
                    }
                    n
                },
            )
            .into_iter()
            .sum();
            let (max_cll, max_fall) = hdr::light_level(&lin, ch);
            let light = LightLevel::measured(max_cll, max_fall, WHITE_NITS);
            crate::par::map_runs_min(
                lin.to_mut(),
                c,
                crate::par::MIN_UNITS_PER_RUN,
                threads,
                |_, run| -> Result<(), PixlError> {
                    hdr::nits_to_signal(run, ch, transfer, *peak_nits)?;
                    for v in run.iter_mut() {
                        *v = v.clamp(0.0, 1.0);
                    }
                    Ok(())
                },
            )
            .into_iter()
            .collect::<Result<(), _>>()?;
            cx.checks
                .pixels(&cx.field, None, &lin, c, None, size, threads)?;
            meta.cicp = space.cicp();
            meta.peak_nits = Some(light.max_cll_nits);
            meta.frame_average_nits = Some(light.max_fall_nits);
            dither::quantise(&lin, depth, dither, threads.workers())
        }
        OutputSignal::Linear { space: linear } => {
            if depth == Depth::Eight && matches!(linear, LinearSpace::PixlRgb) {
                return Err(PixlError::invalid(
                    depth_field,
                    "PixlRGB's 8-bit steps are 1.4 ΔE2000 on a smooth gradient, so PIXL writes it at 10 bits or more — set Depth::Sixteen",
                ));
            }
            let space = &linear.space();
            match (linear, grey) {
                (LinearSpace::PixlRgb, true | false) => {}
                (LinearSpace::DisplayP3, false) => {
                    // Kept in `0..=top`, top the image's headroom over
                    // white (1.0 without): the gamut step brought every
                    // colour into P3's cube at that top already, and this
                    // keeps the move's rounding from passing it by an ulp.
                    let top = p3_top(&img.colour);
                    crate::color::master::into_display_p3(lin.to_mut(), 3, top, threads.workers())
                }
                (LinearSpace::DisplayP3, true) => {
                    return Err(grey_p3(field));
                }
            }
            // No clamp here: an integer depth clips in `quantise` below,
            // and a float depth keeps every sample as it stands —
            // negatives and -0.0 included, as the analytic move that
            // carried them always did.
            cx.checks
                .pixels(&cx.field, None, &lin, ch as usize, None, size, threads)?;
            meta.icc = Some(match grey {
                true => cms::icc_bytes(&cms::linear_working(true)?)?,
                false => icc_for(space)?,
            });
            meta.cicp = space.cicp().filter(|_| !grey);
            dither::quantise(&lin, depth, dither, threads.workers())
        }
        OutputSignal::Camera { curve } => {
            let c = ch as usize;
            LogMove::new(LogCurve::camera(*curve), c, true).apply(lin.to_mut(), threads.workers());
            cx.checks
                .pixels(&cx.field, None, &lin, c, None, size, threads)?;
            dither::quantise(&lin, depth, dither, threads.workers())
        }
    };
    Ok((bytes, meta))
}

/// The egressed colour samples and the image's alpha as an `Image` at
/// `depth`: alpha written when `alpha` (1.0 where the image has none),
/// dropped otherwise.
pub(crate) fn interleave(
    img: &ImageValue,
    colour: Vec<u8>,
    depth: Depth,
    alpha: bool,
    meta: Meta,
    threads: usize,
) -> Result<Image, PixlError> {
    let (data, channels) = match alpha {
        true => {
            let a = match &img.alpha {
                Some(a) => a.cpu()?.to_vec(),
                None => vec![1.0; img.rect.pixels()],
            };
            let a = resize::alpha_from_f32(&a, depth, threads);
            (
                resize::merge_alpha(&colour, Some(&a), img.channels, depth, threads),
                img.channels + 1,
            )
        }
        false => (colour, img.channels),
    };
    Ok(Image {
        width: img.rect.width,
        height: img.rect.height,
        channels,
        depth,
        data,
        meta,
    })
}

/// The colour description `described` beside the source's blocks
/// (`source`), filtered by `policy` and by what the sink has a place for.
pub(crate) fn carried_meta(
    described: &Meta,
    source: Option<&Meta>,
    policy: MetadataPolicy,
    reset_exif_orientation: bool,
    writes_iptc: bool,
) -> Meta {
    let mut m = Meta {
        exif: source.and_then(|s| s.exif.clone()),
        xmp: source.and_then(|s| s.xmp.clone()),
        iptc: source.and_then(|s| s.iptc.clone()),
        ..described.clone()
    }
    .filtered(policy);
    if reset_exif_orientation && let Some(exif) = m.exif.as_mut() {
        crate::metadata::reset_orientation(exif);
    }
    if !writes_iptc {
        m.iptc = None;
    }
    m
}

/// The untouched source behind the sink, for the direct move: set by the
/// convert lowering only when this sink's image is the `DecodeFile` output
/// itself (no node between them changed a sample). Samples written as what
/// they already are are then copied, HDR and float ones included, and the
/// source's integers go to another SDR or linear space in one transform
/// (items 12, 15) instead of staging through linear PixlRGB `f32`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DirectSource {
    /// The encoded file, as `DecodeFile` reads it.
    pub source: FileSource,
    /// The decoder `source` is read by.
    pub input: crate::request::InputFormat,
    /// What the pixels are, as `DecodeFile` ingests them.
    pub colour: SourceColour,
    /// The move's rendering intent, as the caller's colour policy stated
    /// it. An SDR signal carries the same pair for the staged egress; a
    /// linear signal carries none, so the pair lives here too (the
    /// lowering sets both from the one policy).
    pub intent: RenderingIntent,
    /// The move's black-point-compensation setting (see `intent`).
    pub black_point_compensation: bool,
}

/// The direct move's egress: the decoded samples at `depth` in the signal's
/// space, with the description of those samples. Three cases:
///
/// - **a copy**: the samples are already in the signal's space. At their own
///   depth they are the file's, at another they are rounded once. A PQ or HLG
///   sample past the signal's limit is held, and only its pixel is.
/// - **one transform** of SDR integers into another SDR space, or into a
///   linear one at `Depth::F32` (the staged linear egress's clamp to
///   `0..=top` is the master's gamut cube, not this move's).
/// - `None`: the caller stages through [`egress`]. An HDR source into
///   another space, a headroom image into SDR, gamut compression, floats into
///   another space, a size or channel mismatch, a grey space over colour
///   pixels, PixlRGB at 8 bits (which the staged path refuses by depth), a
///   linear signal at an integer depth, or any failure inside (the staged
///   path refuses or succeeds on its own terms).
fn direct_egress(
    img: &ImageValue,
    direct: &DirectSource,
    signal: &OutputSignal,
    depth: Depth,
    source: Option<&Meta>,
    cx: &EvalCx,
) -> Result<Option<(Vec<u8>, Meta)>, PixlError> {
    /// PQ or HLG samples written as themselves.
    fn copy_hdr(
        samples: &[u8],
        (ch, size): (u8, (u32, u32)),
        (from, to): (Depth, Depth),
        (transfer, peak_nits, limit): (HdrTransfer, f32, HdrLimit),
        cx: &EvalCx,
    ) -> Result<(Vec<u8>, Meta), PixlError> {
        let (threads, c) = (cx.threads.workers(), ch as usize);
        let (code, limit) = (transfer.code(), hdr::Limit::new(limit, peak_nits));
        let mut signal = resize::alpha_to_f32(samples, from, threads);
        let mut nits = signal.clone();
        let held = crate::par::map_runs_min(
            &mut nits,
            c,
            crate::par::MIN_UNITS_PER_RUN,
            &cx.threads,
            |_, run| -> Result<u64, PixlError> {
                hdr::signal_to_nits(run, ch, code, peak_nits)?;
                Ok(limit.apply_all(run))
            },
        )
        .into_iter()
        .sum::<Result<u64, PixlError>>()?;
        if held > 0 {
            crate::par::map_runs_min(
                &mut signal,
                c,
                crate::par::MIN_UNITS_PER_RUN,
                &cx.threads,
                |_, run| -> Result<(), PixlError> {
                    let mut px = [0.0f32; 3];
                    for s in run.chunks_exact_mut(c) {
                        let px = &mut px[..c];
                        px.copy_from_slice(s);
                        hdr::signal_to_nits(px, ch, code, peak_nits)?;
                        if limit.apply_all(px) > 0 {
                            hdr::nits_to_signal(px, ch, code, peak_nits)?;
                            for (s, v) in s.iter_mut().zip(px) {
                                *s = v.clamp(0.0, 1.0);
                            }
                        }
                    }
                    Ok(())
                },
            )
            .into_iter()
            .collect::<Result<(), PixlError>>()?;
        }
        cx.checks
            .pixels(&cx.field, None, &signal, c, None, size, &cx.threads)?;
        let (max_cll, max_fall) = hdr::light_level(&nits, ch);
        let light = LightLevel::measured(max_cll, max_fall, WHITE_NITS);
        let meta = Meta {
            cicp: transfer.space().cicp(),
            peak_nits: Some(light.max_cll_nits),
            frame_average_nits: Some(light.max_fall_nits),
            ..Meta::default()
        };
        Ok((dither::quantise(&signal, to, Dither::None, threads), meta))
    }
    fn try_move(
        img: &ImageValue,
        direct: &DirectSource,
        signal: &OutputSignal,
        depth: Depth,
        source: Option<&Meta>,
        cx: &EvalCx,
    ) -> Result<Option<(Vec<u8>, Meta)>, PixlError> {
        let threads = cx.threads.workers();
        let data = direct.source.bytes(cx.plan.resources, "source")?;
        crate::decode::check_declared(direct.input, &data)?;
        let cap = crate::limits::Cap::new(cx.limits, &cx.field);
        let mut decoded = crate::decode::decode_capped(direct.input, &data, threads, cap)?;
        if (decoded.width, decoded.height) != (img.rect.width, img.rect.height) {
            return Ok(None);
        }
        let colour_ch = resize::colour_channels(decoded.channels);
        if colour_ch != img.channels {
            return Ok(None);
        }
        let grey = colour_ch == 1;
        // A stated space rewrites the description, as `DecodeFile` does
        // before ingest.
        if let SourceColour::Stated { space } = &direct.colour {
            (decoded.meta.icc, decoded.meta.cicp) = match space {
                ColourSpaceRef::Icc(b) => (Some(b.clone()), None),
                s if s.cicp().is_some() => (None, s.cicp()),
                s => (Some(cms::icc_bytes(&cms::profile_for(s)?)?), None),
            };
        }
        let resolved = direct.colour.resolve(&decoded.meta, "colour")?;
        let (samples, _) =
            resize::split_alpha(&decoded.data, decoded.channels, decoded.depth, threads);
        let (space, built_in) = match signal {
            OutputSignal::Hdr {
                transfer,
                peak_nits,
                limit,
            } => {
                let same = transfer
                    .space()
                    .cicp()
                    .zip(resolved.cicp)
                    .is_some_and(|(to, from)| {
                        (to.primaries, to.transfer) == (from.primaries, from.transfer)
                    });
                // HLG's light is its display's: another peak is another picture.
                let display = match direct.colour {
                    SourceColour::Hlg { display_peak_nits } => display_peak_nits == *peak_nits,
                    SourceColour::Embedded | SourceColour::Stated { .. } => true,
                };
                return match same && display {
                    true => copy_hdr(
                        &samples,
                        (colour_ch, (decoded.width, decoded.height)),
                        (decoded.depth, depth),
                        (*transfer, *peak_nits, *limit),
                        cx,
                    )
                    .map(Some),
                    false => Ok(None),
                };
            }
            OutputSignal::Sdr(_) | OutputSignal::Linear { .. }
                if img.colour.headroom_nits.is_some() || resolved.is_hdr() =>
            {
                return Ok(None);
            }
            OutputSignal::Sdr(sdr) if sdr.gamut == GamutMap::Compress => return Ok(None),
            OutputSignal::Sdr(sdr) => sdr.space.resolve(source, "signal.space")?,
            OutputSignal::Linear { .. } if depth != Depth::F32 => return Ok(None),
            OutputSignal::Linear { space: linear } => (linear.space(), true),
            OutputSignal::Camera { .. } => return Ok(None),
        };
        if cms::check_embedded(
            &resolved,
            colour_ch,
            "colour",
            "state what the pixels are with SourceColour::Stated",
        )
        .is_err()
        {
            return Ok(None);
        }
        let from = cms::source_profile(&resolved, grey)?;
        if space.is_grey() && !grey {
            return Ok(None);
        }
        if grey
            && matches!(
                signal,
                OutputSignal::Linear {
                    space: LinearSpace::DisplayP3
                }
            )
        {
            // The staged linear egress refuses grey into Display P3 by
            // name; the direct move declines on the same pair and lets
            // it name the refusal.
            return Ok(None);
        }
        if depth == Depth::Eight
            && match &space {
                ColourSpaceRef::PixlRgb | ColourSpaceRef::LinearPixlRgb => true,
                ColourSpaceRef::Icc(bytes) => cms::is_pixlrgb(bytes),
                _ => false,
            }
        {
            return Ok(None);
        }
        let dst = match (grey, space.is_grey()) {
            (true, false) => cms::grey_profile_for(&space)?,
            _ => cms::profile_for(&space)?,
        };
        // Whether the samples are in the signal's space already: the file's own
        // description written back, or the same space by name or profile.
        let own = matches!(
            signal,
            OutputSignal::Sdr(SdrSignal {
                space: SdrSpace::Source,
                ..
            })
        ) && direct.colour == SourceColour::Embedded;
        let same = own
            || match &space {
                ColourSpaceRef::Icc(icc) => resolved.icc.as_ref() == Some(icc),
                named => resolved.space.as_ref() == Some(named),
            };
        let bytes = match (same, decoded.depth) {
            (true, from) if from == depth => samples.into_owned(),
            (true, Depth::F32) => dither::quantise(
                &resize::alpha_to_f32(&samples, Depth::F32, threads),
                depth,
                Dither::None,
                threads,
            ),
            (false, Depth::F32) => return Ok(None),
            (true | false, Depth::Eight | Depth::Sixteen) => cms::direct_int_move(
                &samples,
                colour_ch,
                decoded.depth,
                &from,
                &dst,
                built_in.then_some(&space),
                direct.intent,
                direct.black_point_compensation,
                depth,
                threads,
            )?,
        };
        if depth == Depth::F32 {
            // The move's bytes back to floats (no alignment assumed).
            let floats: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            cx.checks.pixels(
                &cx.field,
                None,
                &floats,
                colour_ch as usize,
                None,
                (img.rect.width, img.rect.height),
                &cx.threads,
            )?;
        }
        let icc = match (grey, space.is_grey()) {
            (true, false) => cms::icc_bytes(&dst)?,
            _ => icc_for(&space)?,
        };
        let meta = Meta {
            icc: Some(icc),
            cicp: space.cicp().filter(|_| !grey),
            ..Meta::default()
        };
        Ok(Some((bytes, meta)))
    }
    // Any failure inside is the staged path's to name, not this one's.
    Ok(try_move(img, direct, signal, depth, source, cx).unwrap_or_default())
}

/// The metadata measurement on `port`, if one is connected.
pub(crate) fn source_meta<'a>(
    inputs: &Inputs<'a>,
    port: usize,
) -> Result<Option<&'a Meta>, PixlError> {
    match inputs.one(port) {
        Some(Value::Measurement(m)) => m.downcast_ref::<Meta>().map(Some).ok_or_else(|| {
            PixlError::invalid(
                "inputs",
                "the metadata port takes SourceMetadata's measurement",
            )
        }),
        None => Ok(None),
        Some(
            Value::Image(_)
            | Value::Plane(_)
            | Value::Geometry(_)
            | Value::Transform(_)
            | Value::Scalar(_)
            | Value::Vector(_)
            | Value::Audio(_)
            | Value::Mosaic(_)
            | Value::Scene(_)
            | Value::Camera(_)
            | Value::Encoded(_)
            | Value::Plates(_)
            | Value::Deep(_)
            | Value::Glyphs(_),
        ) => Err(PixlError::invalid(
            "inputs",
            "the metadata port takes SourceMetadata's measurement",
        )),
    }
}

/// A picture encoded as a file: its format, its colour signal, its depth.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EncodeFile {
    /// The encoder and every parameter it has. Not the byte-exact
    /// transcodes (`transcode`), `MasterCache` (`MasterCacheSink`), `Dng`
    /// (`transcode`), nor a `gain_map` (`EncodeGainMapFile`). `Pixels`
    /// writes the bare samples, with no metadata.
    pub encode: Encode,
    /// The colour the samples are written in.
    pub signal: OutputSignal,
    /// The untouched source behind this sink, for the direct move
    /// ([`DirectSource`]); `None` in every hand-built graph. Stated, `null`
    /// for none.
    #[serde(deserialize_with = "Option::deserialize")]
    pub direct: Option<DirectSource>,
    /// The output's sample depth; every path rounds straight to it.
    pub depth: Depth,
    /// Noise added at the one rounding; `None` for `F32`, refused by `dither` otherwise.
    pub dither: Dither,
    /// `true`: write alpha (opaque where the image has none); `false`:
    /// drop it.
    pub alpha: bool,
    /// Which of the source's blocks (from the `metadata` port) and the
    /// colour description are written.
    pub metadata: MetadataPolicy,
    /// Rewrite the carried EXIF's Orientation tag to 1, for an image the
    /// graph has turned upright.
    pub reset_exif_orientation: bool,
}

const IMAGE: usize = 0;
const METADATA: usize = 1;

impl Op for EncodeFile {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("image", ValueType::Image, Arity::Required),
            PortSpec::new("metadata", ValueType::Measurement, Arity::Optional),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Encoded
    }

    fn validate(&self) -> Result<(), PixlError> {
        match &self.encode {
            Encode::JxlJpegRepack { .. } | Encode::JpegFromJxl | Encode::Dng { .. } => {
                return Err(PixlError::invalid(
                    "encode",
                    "a byte-exact transcode never decodes pixels — call transcode",
                ));
            }
            Encode::MasterCache { .. } => {
                return Err(PixlError::invalid(
                    "encode",
                    "a master cache is MasterCacheSink's",
                ));
            }
            Encode::Jpeg {
                gain_map: Some(_), ..
            }
            | Encode::Avif {
                gain_map: Some(_), ..
            } => {
                return Err(PixlError::invalid(
                    "encode.gain_map",
                    "a gain map is written by EncodeGainMapFile, from the HDR image beside the base — set gain_map to None here",
                ));
            }
            Encode::JxlLossy { .. }
            | Encode::JxlLossless { .. }
            | Encode::Jpeg { gain_map: None, .. }
            | Encode::Png { .. }
            | Encode::Avif { gain_map: None, .. }
            | Encode::Tiff { .. }
            | Encode::WebP { .. }
            | Encode::LinearDng { .. }
            | Encode::Pixels { .. } => {}
        }
        if matches!(self.signal, OutputSignal::Camera { .. }) {
            return Err(PixlError::invalid(
                "signal",
                "no file can say its samples are a camera's log curve — write a frame with EncodeFrame",
            ));
        }
        crate::encode::available(&self.encode)?;
        let caps = self.encode.caps();
        if !caps.depths.contains(&self.depth) {
            return Err(PixlError::invalid(
                "depth",
                format!("{} takes {:?}", caps.name, caps.depths),
            ));
        }
        if matches!(self.signal, OutputSignal::Hdr { .. }) && !caps.hdr_capable {
            return Err(PixlError::invalid(
                "signal",
                format!("{} cannot carry a PQ or HLG transfer", caps.name),
            ));
        }
        Ok(())
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(IMAGE))
    }

    fn reach(&self, out: Rect, port: usize, _cx: &PlanCx) -> Reach {
        if port == IMAGE {
            Reach::Rect(out)
        } else {
            Reach::Whole
        }
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        // Another reader of the same value may have widened it past the
        // region asked of this sink.
        let img = &cut_to(image_in(inputs, IMAGE, cx)?, cx)?;
        let caps = self.encode.caps();
        let channels = img.channels + u8::from(self.alpha);
        if !caps.channels.contains(&channels) {
            return Err(PixlError::invalid(
                "alpha",
                format!(
                    "{} takes {:?} channels, and this makes {channels}",
                    caps.name, caps.channels
                ),
            ));
        }
        let source = source_meta(inputs, METADATA)?;
        // The direct move, when the lowering states the source untouched
        // behind this sink and nothing dithers.
        let direct = match &self.direct {
            Some(d) if self.dither == Dither::None => {
                direct_egress(img, d, &self.signal, self.depth, source, cx)?
            }
            Some(_) | None => None,
        };
        let (colour, described) = match direct {
            Some(x) => x,
            None => egress(
                img,
                &self.signal,
                self.depth,
                self.dither,
                source,
                ("signal", "depth"),
                cx,
            )?,
        };
        // A JPEG XL cannot be written untagged, and libjxl's default is sRGB.
        if matches!(
            self.encode,
            Encode::JxlLossy { .. } | Encode::JxlLossless { .. }
        ) && !self.metadata.icc
            && !cms::describes_srgb(&described)
        {
            return Err(PixlError::invalid(
                "metadata.icc",
                "a JPEG XL always states its colour, and these samples are not sRGB — keep metadata.icc, convert them to sRGB (ColourPolicy::ConvertTo), or write a format that can be untagged",
            ));
        }
        let mut meta = carried_meta(
            &described,
            source,
            self.metadata,
            self.reset_exif_orientation,
            caps.writes_iptc,
        );
        // A CICP-only source kept as itself (`SdrSpace::Source`) into AVIF:
        // the egress synthesised an ICC profile from the code points, and
        // beside it libheif writes the `nclx` unspecified — drop the
        // synthesised profile so the box states the primaries, transfer
        // and matrix the samples carry. A source that stated a profile
        // keeps it (and its unspecified box), as does every other sink.
        if matches!(self.encode, Encode::Avif { .. })
            && img.channels != 1
            && matches!(
                &self.signal,
                OutputSignal::Sdr(SdrSignal {
                    space: SdrSpace::Source,
                    ..
                })
            )
            && source.is_some_and(|s| {
                s.icc.as_ref().is_none_or(|icc| icc.is_empty()) && s.cicp.is_some()
            })
        {
            // The egress described these samples with the profile it
            // synthesised from the source's CICP, whose `cicp()` is
            // `None` — so `meta.cicp` is empty here and the box would
            // state "unspecified" beside that profile. State the
            // source's own code points instead: the matrix libheif
            // converts with is the caller's (`params.matrix`).
            meta.icc = None;
            meta.cicp = source.and_then(|s| s.cicp);
        }
        let mut out = interleave(
            img,
            colour,
            self.depth,
            self.alpha,
            meta.clone(),
            cx.threads.workers(),
        )?;
        cx.cancel.check(&cx.field)?;
        let bytes = match &self.encode {
            encoding @ Encode::Avif { .. } => {
                let params = crate::encode::heif_params(encoding)
                    .ok_or_else(|| PixlError::encode(encoding.name(), "not a HEIF encoding"))?;
                crate::encode::heif::encode_file(&out, &params, &meta, None, cx.cancel)?
            }
            Encode::LinearDng { compression } => {
                let mut bare = meta.clone();
                (bare.icc, bare.cicp) = (None, None);
                crate::dng::write::linear(
                    &out,
                    *compression,
                    &bare,
                    &described,
                    cx.threads.workers(),
                )?
                .0
            }
            Encode::Pixels { sample } => {
                crate::encode::pixels::encode_owned(&mut out, *sample, cx.threads.workers())?
            }
            encoding @ (Encode::JxlLossy { .. }
            | Encode::JxlLossless { .. }
            | Encode::Jpeg { .. }
            | Encode::Png { .. }
            | Encode::Tiff { .. }
            | Encode::WebP { .. }) => {
                crate::encode::encode_pixels_with(&out, encoding, &meta, cx.threads.workers())?
            }
            Encode::JxlJpegRepack { .. }
            | Encode::JpegFromJxl
            | Encode::Dng { .. }
            | Encode::MasterCache { .. } => {
                return Err(PixlError::invariant(
                    &cx.field,
                    "validate refuses this encoding",
                ));
            }
        };
        cx.detail = Some(format!(
            "{} {}×{}×{} {:?}, {} bytes",
            caps.name,
            out.width,
            out.height,
            out.channels,
            out.depth,
            bytes.len()
        ));
        Ok(Value::Encoded(Arc::new(bytes)))
    }
}

/// Write an encoded value to `path` whole or not at all (a temporary file
/// renamed into place).
pub fn write_encoded_file(path: &str, bytes: &[u8]) -> Result<u64, PixlError> {
    crate::atomic_write::write_atomic(path, bytes)?;
    Ok(bytes.len() as u64)
}
