//! The colour stage of a conversion: decide what the output's colour should be,
//! then get the pixels there.
//!
//! Resampling lives here too, because the two cannot be separated when the caller
//! asks for linear light — the round trip through the colour engine *is* how the
//! samples become linear, so doing it once for both jobs is the only sane order.

use lcms2::Profile;

use crate::color::mask::MaskBounds;
use crate::color::{Cicp, ColorSpaceRef, GamutMap, RenderingIntent, Resolved, cms, dither, hdr};
use crate::error::PixlError;
use crate::framing;
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::{Depth, Dither};
use crate::resize;

/// The colour of a frame the enhance chain moves between its models'
/// spaces: the frame's description and the built-in space it names, if any.
pub struct Plan {
    resolved: Resolved,
    /// The space `resolved`'s profile is built from, when it is a built-in
    /// one: its float ends are computed analytically, to lcms2's own
    /// numbers.
    src_space: Option<ColorSpaceRef>,
}

/// Bytes for a named space: a caller-supplied profile is embedded verbatim
/// rather than rebuilt, so nothing about it is lost in translation, and
/// PixlRGB is the published profile (`docs/pixlrgb/`), its ID included.
pub(crate) fn icc_for(space: &ColorSpaceRef) -> Result<Vec<u8>, PixlError> {
    match space {
        ColorSpaceRef::Icc(bytes) => Ok(bytes.clone()),
        ColorSpaceRef::PixlRgb => cms::pixlrgb_icc(false),
        ColorSpaceRef::LinearPixlRgb => cms::pixlrgb_icc(true),
        _ => cms::icc_bytes(&cms::profile_for(space)?),
    }
}

/// The space `cms::source_profile` builds `resolved`'s profile from, when it
/// builds it from a space: an embedded profile comes first there, and is a
/// built-in space only when it is PixlRGB's own, byte for byte (so a PixlRGB
/// file takes the analytic moves as a profile PIXL built does).
fn known_space(resolved: &Resolved) -> Option<ColorSpaceRef> {
    match resolved.icc.as_deref() {
        Some(icc) if cms::is_linear_pixlrgb(icc) => Some(ColorSpaceRef::LinearPixlRgb),
        Some(icc) if cms::is_pixlrgb(icc) => Some(ColorSpaceRef::PixlRgb),
        Some(_) => None,
        None => resolved.space.clone(),
    }
}

impl Plan {
    /// Run `f` with the profile describing the source's pixels as the plan
    /// reads them — the file's own description, or the assigned space under
    /// `Assign` — for work that happens before the colour stage (the
    /// enhance chain's models).
    pub(crate) fn with_source_profile<R>(
        &self,
        grey: bool,
        f: impl FnOnce(&Profile) -> Result<R, PixlError>,
    ) -> Result<R, PixlError> {
        f(&cms::source_profile(&self.resolved, grey)?)
    }

    /// The moves from the working space into the source's own encoding and
    /// back, whatever its curve: `ModelSpace::PixlRgb` shows a model the
    /// working space's linear samples through a curve of its own, so a
    /// linear source is as good as any. `src` is [`with_source_profile`]'s.
    ///
    /// [`with_source_profile`]: Plan::with_source_profile
    pub(crate) fn source_moves(
        &self,
        src: &Profile,
        grey: bool,
    ) -> Result<(cms::SpaceMove, cms::SpaceMove), PixlError> {
        let ch = if grey { 1 } else { 3 };
        Ok((
            cms::SpaceMove::into_space(
                self.src_space.as_ref(),
                src,
                ch,
                RenderingIntent::RelativeColorimetric,
                true,
            )?,
            cms::SpaceMove::out_of_space(
                self.src_space.as_ref(),
                src,
                ch,
                RenderingIntent::RelativeColorimetric,
                true,
            )?,
        ))
    }
}

/// The colour plan of a frame that is already the working space, as the
/// enhance chain reads it: `meta` names the frame's description (linear
/// PixlRGB on the graph), nothing is converted and nothing is written.
pub(crate) fn plan_working(meta: &Meta, channels: u8) -> Result<Plan, PixlError> {
    let resolved =
        crate::color::resolve(meta.icc.as_deref(), meta.cicp, ColorSpaceRef::LinearPixlRgb);
    cms::check_embedded(
        &resolved,
        resize::colour_channels(channels),
        "color",
        "the frame's description does not fit its channels",
    )?;
    Ok(Plan {
        src_space: known_space(&resolved),
        resolved,
    })
}

/// The pixels the colour stage receives: samples as decoded, or a frame
/// the decoder made in `f32` (an applied gain map).
pub enum Pixels {
    Int(Image),
    Float(FloatFrame),
}

impl Pixels {
    /// Colour channels plus alpha, as `Image::channels` counts them.
    pub fn channels(&self) -> u8 {
        match self {
            Pixels::Int(img) => img.channels,
            Pixels::Float(f) => f.channels(),
        }
    }

    /// The source's storage depth: the decoded buffer's, or for a float
    /// frame the depth of the samples it was made from.
    pub fn depth(&self) -> Depth {
        match self {
            Pixels::Int(img) => img.depth,
            Pixels::Float(f) => f.source_depth,
        }
    }
}

/// `f32` pixels made before the colour stage, in the source's own encoding
/// — the values its colour description describes, `0..=1` nominal and
/// unclamped. The colour stage takes them through the float path and rounds
/// them once, at the output depth.
pub struct FloatFrame {
    pub width: u32,
    pub height: u32,
    /// Colour channels: 1 or 3.
    pub colour_ch: u8,
    /// Interleaved, `colour_ch` per pixel.
    pub colour: Vec<f32>,
    /// Straight alpha in `0..=1`, when there is any.
    pub alpha: Option<Vec<f32>>,
    /// The depth of the samples the frame was made from (what `LossReport`
    /// calls the source's bits, and what an unstated `pixel.depth` keeps).
    pub source_depth: Depth,
    pub meta: Meta,
}

impl FloatFrame {
    fn channels(&self) -> u8 {
        self.colour_ch + u8::from(self.alpha.is_some())
    }

    /// A `Depth::F32` image as a float frame: the colour and alpha split
    /// apart, the samples as they stand. How every `f32` source (a
    /// `RawMode::Scene` develop, a float TIFF) enters the colour stage, so the
    /// integer path never sees one.
    pub fn from_f32_image(img: Image, threads: usize) -> FloatFrame {
        let colour_ch = resize::colour_channels(img.channels);
        let (colour, alpha) = if resize::has_alpha(img.channels) {
            let (colour, alpha) = resize::split_alpha(&img.data, img.channels, Depth::F32, threads);
            (
                resize::f32_samples(&colour),
                alpha.map(|a| resize::f32_samples(&a)),
            )
        } else {
            (resize::f32_samples_of(img.data), None)
        };
        FloatFrame {
            width: img.width,
            height: img.height,
            colour_ch,
            colour,
            alpha,
            source_depth: Depth::F32,
            meta: img.meta,
        }
    }

    /// A rectangle of the frame, exactly: colour and alpha cut alike.
    pub(crate) fn crop(self, rect: MaskBounds) -> FloatFrame {
        if rect.x == 0 && rect.y == 0 && rect.width == self.width && rect.height == self.height {
            return self;
        }
        let ch = self.colour_ch as usize;
        FloatFrame {
            colour: framing::crop_f32(&self.colour, ch, self.width, rect),
            alpha: self
                .alpha
                .map(|a| framing::crop_f32(&a, 1, self.width, rect)),
            width: rect.width,
            height: rect.height,
            ..self
        }
    }
}

/// Clamp every sample into `0..=1` in place and count those that moved by
/// more than `ai::CLIP_TOLERANCE` (NaN counts and becomes 0). An integer sum
/// per run.
pub(crate) fn clamp_unit(buf: &mut [f32], threads: usize) -> u64 {
    crate::par::map_runs(buf, 1, threads, |_, run| {
        let mut moved = 0u64;
        for v in run.iter_mut() {
            let kept = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
            moved += u64::from(v.is_nan() || (kept - *v).abs() > crate::ai::CLIP_TOLERANCE);
            *v = kept;
        }
        moved
    })
    .into_iter()
    .sum()
}

/// [`clamp_unit`] into `lo..=hi`: a `ModelSpace::PixlRgb` grid's `−1..=1`
/// after a kernel's overshoot.
pub(crate) fn clamp_into(buf: &mut [f32], (lo, hi): (f32, f32), threads: usize) -> u64 {
    crate::par::map_runs(buf, 1, threads, |_, run| {
        let mut moved = 0u64;
        for v in run.iter_mut() {
            let kept = if v.is_nan() { 0.0 } else { v.clamp(lo, hi) };
            moved += u64::from(v.is_nan() || (kept - *v).abs() > crate::ai::CLIP_TOLERANCE);
            *v = kept;
        }
        moved
    })
    .into_iter()
    .sum()
}

/// Samples to normalised `f32`, the signal value a transfer function takes:
/// integers over their full range, `f32` as they stand.
pub(crate) fn samples_to_f32(data: &[u8], depth: Depth, threads: usize) -> Vec<f32> {
    let mut out = vec![0f32; data.len() / depth.bytes()];
    crate::par::for_each_run(&mut out, 1, threads, |first, run| match depth {
        Depth::Eight => {
            for (o, &v) in run.iter_mut().zip(&data[first..]) {
                *o = v as f32 / 255.0;
            }
        }
        Depth::Sixteen => {
            for (o, c) in run.iter_mut().zip(data[first * 2..].as_chunks::<2>().0) {
                *o = u16::from_ne_bytes([c[0], c[1]]) as f32 / 65535.0;
            }
        }
        Depth::F32 => {
            for (o, c) in run.iter_mut().zip(data[first * 4..].as_chunks::<4>().0) {
                *o = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
    });
    out
}

/// Run a per-sample or per-pixel step (the transfer functions, the tone
/// mapping and expansion operators, a gamut map) over `buf` cut into runs of
/// whole pixels on `threads` scoped threads. Each of those reads only the
/// pixel it writes, so the result does not depend on the cut.
fn in_runs<F>(buf: &mut [f32], colour_ch: u8, threads: usize, step: F) -> Result<(), PixlError>
where
    F: Fn(&mut [f32]) -> Result<(), PixlError> + Sync,
{
    crate::par::map_runs(buf, colour_ch as usize, threads, |_, run| step(run))
        .into_iter()
        .collect()
}

/// PQ/HLG samples → the HDR working space: the signal decoded to nits (HLG's
/// OOTF evaluated for `peak_nits`), moved into linear PixlRGB, and divided by
/// `white_nits`, so 1.0 is that luminance and highlights sit above it,
/// unclipped. The one way an HDR source enters linear light as HDR — the
/// colour stage and `analyze` both come through here.
pub(crate) fn hdr_signal_to_working(
    colour: &[u8],
    colour_ch: u8,
    depth: Depth,
    cicp: Cicp,
    peak_nits: f32,
    white_nits: f32,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let mut lin = samples_to_f32(colour, depth, threads);
    hdr_float_to_working(&mut lin, colour_ch, cicp, peak_nits, white_nits, threads)?;
    Ok(lin)
}

/// [`hdr_signal_to_working`] on samples already in `f32`, in place.
fn hdr_float_to_working(
    lin: &mut [f32],
    colour_ch: u8,
    cicp: Cicp,
    peak_nits: f32,
    white_nits: f32,
    threads: usize,
) -> Result<(), PixlError> {
    let grey = colour_ch == 1;
    in_runs(lin, colour_ch, threads, |run| {
        hdr::signal_to_nits(run, colour_ch, cicp.transfer, peak_nits)?;
        if !grey {
            hdr::to_working(run, cicp.primaries)?;
        }
        for v in run.iter_mut() {
            *v /= white_nits;
        }
        Ok(())
    })
}

/// Linear working values (1.0 = SDR white) into integer samples of an SDR
/// space: the one way into one, shared by every SDR egress (a conversion, a
/// tone map and the rendition of an HDR master).
///
/// The gamut-compressing case goes via the target's own linear primaries so
/// the compression knows where the boundary is; everything else is one move
/// from the working space into the destination profile.
///
/// With `Dither::None` this is exactly the transform every float path has always
/// used, lcms2 rounding included. Only when dither is asked for does it stop one
/// step short — a float-to-float transform into the destination — and round in
/// `dither::quantise`, so a ±1 disagreement between the two roundings can never
/// move an existing output.
pub(crate) fn encode_sdr(
    mut lin: std::borrow::Cow<'_, [f32]>,
    colour_ch: u8,
    out_depth: Depth,
    t: &SdrTarget,
    dither: Dither,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    if let Some((to, gamut)) = t.compress {
        let luma = hdr::luma_weights(to).ok_or_else(|| {
            PixlError::color(
                "gamut map",
                format!("{} has no luminance weights", to.name()),
            )
        })?;
        in_runs(lin.to_mut(), colour_ch, threads, |run| {
            hdr::working_to(run, to)?;
            hdr::compress_gamut(run, luma, gamut);
            Ok(())
        })?;
        let linear_target = cms::linear_profile_of(to)?;
        return Ok(match dither {
            Dither::None => cms::f32_to_int(
                &lin,
                colour_ch,
                out_depth,
                &linear_target,
                t.dst,
                t.intent,
                t.black_point_compensation,
                threads,
            )?,
            _ => {
                let encoded = cms::f32_to_f32(
                    &lin,
                    colour_ch,
                    &linear_target,
                    t.dst,
                    t.intent,
                    t.black_point_compensation,
                    threads,
                )?;
                dither::quantise(&encoded, out_depth, dither, threads)
            }
        });
    }
    Ok(match dither {
        Dither::None => cms::from_linear_f32(
            &lin,
            colour_ch,
            out_depth,
            t.dst,
            t.dst_space,
            t.intent,
            t.black_point_compensation,
            threads,
        )?,
        _ => {
            // The same float move a grade stage makes into this space.
            cms::SpaceMove::into_space(
                t.dst_space,
                t.dst,
                colour_ch,
                t.intent,
                t.black_point_compensation,
            )?
            .apply(lin.to_mut(), threads)?;
            dither::quantise(&lin, out_depth, dither, threads)
        }
    })
}

/// The colour space PIXL assumes for a format that carries no description.
pub fn fallback_for(format: crate::request::InputFormat) -> ColorSpaceRef {
    use crate::request::InputFormat as F;
    match format {
        // Every one of these is sRGB by documented convention when untagged.
        F::Jpeg | F::Png | F::Heif | F::Jxl | F::Tiff | F::WebP | F::Psd | F::Gif => {
            ColorSpaceRef::Srgb
        }
        // `RawMode::Develop` places a frame in sRGB (and says so); a Scene
        // frame states linear PixlRGB itself, by PIXL's profile.
        F::Raw => ColorSpaceRef::Srgb,
        // Never asked: a render from a cache plans with its original's
        // format, which the cache records.
        F::MasterCache => ColorSpaceRef::Srgb,
    }
}

/// Where an SDR egress lands, and how: the destination, and a gamut
/// compression into a target's own primaries when one was asked for.
pub(crate) struct SdrTarget<'a> {
    pub compress: Option<(&'a ColorSpaceRef, GamutMap)>,
    pub dst: &'a Profile,
    pub dst_space: Option<&'a ColorSpaceRef>,
    pub intent: RenderingIntent,
    pub black_point_compensation: bool,
}
