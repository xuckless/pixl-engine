//! The `convert` pipeline as node kinds: sources (decode, RAW, preview,
//! reconstruction, the master cache), colour (tone map, expand, the
//! master's look, hold, display tone map and gamut compression), geometry
//! (lens, framing, resample, output sharpening), retouch, the model steps,
//! analysis, and the sinks (encode, pixels, gain maps, linear DNG, the
//! master cache). Any order the types allow is a valid pipeline; the old
//! order is what `crate::graph::lower::convert` builds.
//!
//! Shared here: where a source's bytes come from ([`FileSource`]), how a
//! source's pixels are described ([`SourceColour`]), the one way into the
//! graph's linear PixlRGB ([`ingest`]), and the whole-frame helpers the
//! nodes that read their input whole use.

pub mod channels;
pub mod decode_file;
pub mod display_tone_map;
pub mod encode_file;
pub mod encode_gain_map_file;
pub mod enhance;
pub mod expand;
pub mod framing;
pub mod gamut_compression;
pub mod grade_probe;
pub mod headroom_ceiling;
pub mod image_analysis;
pub mod inspect_plane;
pub mod jpeg_reconstruct;
pub mod lens_correction;
pub mod mask_measure;
pub mod master_cache_sink;
pub mod master_cache_source;
pub mod master_guard;
pub mod master_look;
pub mod measure;
pub mod mosaic_denoise;
pub mod peak_limit;
pub mod plane_image;
pub mod prompt_segment;
pub mod raw_decode;
pub mod raw_develop;
pub mod raw_embedded_preview;
pub mod raw_noise;
pub mod resample;
pub mod retouch;
pub mod source_metadata;
pub mod tone_map;

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::color::apply::FloatFrame;
use crate::color::hdr::primaries_of_space;
use crate::color::master::WHITE_NITS;
use crate::color::{Cicp, ColourSource, ColourSpaceRef, Resolved, cms, pixlrgb};
use crate::error::PixlError;
use crate::graph::{
    ColourState, EvalCx, ImagePlanes, ImageValue, Inputs, Pixels, PlanCx, Rect, Referred,
    Resources, Value,
};
use crate::image::Image;
use crate::request::Depth;
use crate::resize;

/// Where a source node's encoded bytes come from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FileSource {
    /// `Resources::files[key]`.
    Key(String),
    /// A file on disk, read whole at each evaluation.
    Path(String),
}

impl FileSource {
    /// The bytes, refused by `field` when the key names no file.
    pub(crate) fn bytes(&self, res: &Resources, field: &str) -> Result<Arc<Vec<u8>>, PixlError> {
        match self {
            FileSource::Key(k) => res.files.get(k).cloned().ok_or_else(|| {
                PixlError::invalid(field, format!("no file {k:?} in the request's resources"))
            }),
            FileSource::Path(p) => std::fs::read(p)
                .map(Arc::new)
                .map_err(|e| PixlError::io(p, e)),
        }
    }
}

/// The size a source is decoded at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DecodeScale {
    /// Every sample.
    Full,
    /// A JPEG decoded at 1/2, 1/4 or 1/8 by libjpeg-turbo's scaled IDCT,
    /// each side rounded up.
    Reduced {
        /// Which of 1/2, 1/4 or 1/8.
        reduce: crate::request::DecodeReduce,
    },
}

impl DecodeScale {
    /// The divisor of each side: 1, 2, 4 or 8.
    pub fn denominator(self) -> u32 {
        match self {
            DecodeScale::Full => 1,
            DecodeScale::Reduced { reduce } => reduce.denominator(),
        }
    }

    /// As the old decoders take it.
    pub(crate) fn reduce(self) -> Option<crate::request::DecodeReduce> {
        match self {
            DecodeScale::Full => None,
            DecodeScale::Reduced { reduce } => Some(reduce),
        }
    }
}

/// What a source's pixels are, as the caller states it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum SourceColour {
    /// The file's own description (its ICC profile, else its CICP). A file
    /// that states none is refused: PIXL assumes no colour.
    Embedded,
    /// The pixels are in `space`, whatever the file says (a file that lies,
    /// or says nothing). A profile that is not of the pixels' colour model
    /// is refused, and so is `Rec2100Hlg` (state `Hlg`).
    Stated {
        /// The space the pixels are taken to be in.
        space: ColourSpaceRef,
    },
    /// The pixels are HLG (Rec.2100), whatever the file says, and its OOTF
    /// is evaluated for a display of `display_peak_nits` (1000 per BT.2100;
    /// above 0, at most 10 000). An HLG file read as `Embedded` is refused:
    /// the OOTF needs this peak.
    Hlg {
        /// The display's peak in cd/m², above 0 and at most 10 000.
        display_peak_nits: f32,
    },
}

impl SourceColour {
    /// The description these pixels enter under.
    pub(crate) fn resolve(
        &self,
        meta: &crate::metadata::Meta,
        field: &str,
    ) -> Result<Resolved, PixlError> {
        match self {
            SourceColour::Embedded => {
                if meta.icc.as_deref().is_none_or(<[u8]>::is_empty) && meta.cicp.is_none() {
                    return Err(PixlError::invalid(
                        field,
                        "the file states no colour (no ICC profile, no CICP) — state it with SourceColour::Stated; PIXL does not assume one",
                    ));
                }
                // The fallback is never read: the file describes itself.
                Ok(crate::color::resolve(
                    meta.icc.as_deref(),
                    meta.cicp,
                    ColourSpaceRef::Srgb,
                ))
            }
            SourceColour::Stated {
                space: ColourSpaceRef::Icc(icc),
            } => Ok(Resolved {
                icc: Some(icc.clone()),
                cicp: None,
                space: None,
                source: ColourSource::IccProfile,
            }),
            SourceColour::Stated {
                space: ColourSpaceRef::Rec2100Hlg,
            } => Err(PixlError::invalid(
                field,
                "HLG's OOTF needs a display peak — state SourceColour::Hlg",
            )),
            SourceColour::Stated { space } => Ok(Resolved::known(space.clone())),
            SourceColour::Hlg { display_peak_nits } => {
                if !(*display_peak_nits > 0.0
                    && *display_peak_nits <= crate::color::master::MAX_NITS)
                {
                    return Err(PixlError::invalid(
                        &format!("{field}.display_peak_nits"),
                        "above 0 and at most 10 000 cd/m²",
                    ));
                }
                Ok(Resolved::known(ColourSpaceRef::Rec2100Hlg))
            }
        }
    }
}

/// Decoded samples on their way into the graph.
pub(crate) enum Decoded {
    /// As the decoder made them (integer or `f32`), with their metadata.
    Image(Image),
    /// Floats in the source's own encoding (a reconstructed JPEG), or —
    /// with `meta.linear_hdr` — already linear PixlRGB (an applied gain map).
    Float(FloatFrame),
}

/// The chromaticities of what enters: the named space's, else its CICP
/// code's.
pub(crate) fn source_primaries(
    known: Option<&ColourSpaceRef>,
    resolved: &Resolved,
) -> Option<[[f64; 2]; 3]> {
    known.and_then(primaries_of_space).or_else(|| {
        resolved
            .cicp
            .and_then(|c| crate::color::hdr::primaries_of_code(c.primaries))
    })
}

/// The built-in space `resolved`'s pixels are, when PIXL can name one: a
/// stated space, or an embedded PixlRGB profile byte for byte (a Scene
/// frame's), as in `color::apply`'s egress. A CICP description names primaries
/// too.
pub(crate) fn known_space(resolved: &Resolved) -> Option<ColourSpaceRef> {
    match resolved.icc.as_deref() {
        Some(icc) if cms::is_linear_pixlrgb(icc) => Some(ColourSpaceRef::LinearPixlRgb),
        Some(icc) if cms::is_pixlrgb(icc) => Some(ColourSpaceRef::PixlRgb),
        Some(_) => None,
        None => resolved.space.clone(),
    }
}

/// A frame's own primaries `p` into the working space, as the image carries
/// them for a per-channel stage (pitfall 32).
pub(crate) fn carried(p: [[f64; 2]; 3]) -> [[f32; 3]; 3] {
    pixlrgb::from_primaries(p).map(|r| r.map(|v| v as f32))
}

/// A developed RAW's camera → frame matrix, moved on to PixlRGB through the
/// frame's primaries `p`; a frame whose space names none keeps no planes.
pub(crate) fn entered_planes(
    meta: &crate::metadata::Meta,
    p: Option<[[f64; 2]; 3]>,
) -> ImagePlanes {
    match (meta.camera_planes, p) {
        (Some(c), Some(p)) => ImagePlanes::Camera(crate::metadata::CameraPlanes {
            to_frame: c
                .to_working(pixlrgb::from_primaries(p))
                .map(|r| r.map(|v| v as f32)),
            clipped_pixels: c.clipped_pixels,
        }),
        (Some(_), None) | (None, _) => ImagePlanes::Frame,
    }
}

/// The colour state [`ingest`] gives a signal described by `resolved` and
/// entered as `colour` says, `float` when its samples are `f32`, `peak_nits`
/// the file's own MaxCLL; of an HDR signal, also its CICP and the peak it is
/// decoded at. An HLG signal with no display peak is refused by `field`.
pub(crate) fn entered(
    resolved: &Resolved,
    colour: &SourceColour,
    peak_nits: Option<f32>,
    float: bool,
    field: &str,
) -> Result<(ColourState, Option<(Cicp, f32)>), PixlError> {
    let display = |headroom_nits, unbounded| ColourState {
        headroom_nits,
        referred: Referred::Display,
        unbounded,
    };
    // A camera's log records the scene's light, as far past SDR white as its
    // curve reaches.
    if let Some(ColourSpaceRef::Camera(camera)) = &resolved.space {
        let white = crate::color::log::LogCurve::camera(*camera).decode(1.0) as f32;
        let state = ColourState {
            headroom_nits: Some((white * WHITE_NITS).min(crate::color::master::MAX_NITS)),
            referred: Referred::Scene,
            unbounded: true,
        };
        return Ok((state, None));
    }
    if !resolved.is_hdr() {
        return Ok((display(None, float), None));
    }
    let cicp = resolved
        .cicp
        .ok_or_else(|| PixlError::invariant(field, "an HDR description without CICP"))?;
    let hlg = cicp.transfer == 18;
    let peak = match (hlg, colour) {
        (true, SourceColour::Hlg { display_peak_nits }) => *display_peak_nits,
        (true, SourceColour::Embedded | SourceColour::Stated { .. }) => {
            return Err(PixlError::invalid(
                field,
                "the source is HLG, whose OOTF is evaluated for a display peak — state SourceColour::Hlg",
            ));
        }
        // PQ's range: 10 000 cd/m².
        (
            false,
            SourceColour::Embedded | SourceColour::Stated { .. } | SourceColour::Hlg { .. },
        ) => crate::color::master::MAX_NITS,
    };
    let headroom = if hlg { peak } else { peak_nits.unwrap_or(peak) };
    Ok((display(Some(headroom), true), Some((cicp, peak))))
}

/// [`entered`]'s state, from a picture's description alone: what a source of
/// `channels` (1 or 3) states of it before making it. `None` when ingest would
/// refuse the description, and for an applied gain map, which is not stated.
pub(crate) fn stated_colour(
    colour: &SourceColour,
    meta: &crate::metadata::Meta,
    channels: u8,
    float: bool,
) -> Option<ColourState> {
    if meta.linear_hdr {
        return None;
    }
    let resolved = colour.resolve(meta, "colour").ok()?;
    if !resolved.is_hdr() {
        cms::check_embedded(&resolved, channels, "colour", "").ok()?;
    }
    let (state, _) = entered(&resolved, colour, meta.peak_nits, float, "colour").ok()?;
    Some(state)
}

/// The one way into the graph: decoded samples → linear PixlRGB with
/// 1.0 = SDR white (203 cd/m²), alpha split into its own plane.
///
/// A PQ or HLG source is decoded to cd/m² by its transfer and divided by
/// 203; HLG's OOTF needs `SourceColour::Hlg`'s display peak. Its headroom is the file's stated
/// MaxCLL (PQ, 10 000 when it states none) or the display peak (HLG).
/// Everything else enters through its profile (`colour`, refused by
/// `field` when it does not describe the pixels' colour model).
///
/// The decoded frame is held to the extent the plan stated, then cut to
/// the plan's rectangle within it ([`asked`]) before any sample moves: every
/// step here is per pixel, so a region's pixels are the whole frame's, and
/// only they are converted.
pub(crate) fn ingest(
    decoded: Decoded,
    colour: &SourceColour,
    field: &str,
    cx: &EvalCx,
) -> Result<ImageValue, PixlError> {
    let (width, height) = match &decoded {
        Decoded::Image(img) => (img.width, img.height),
        Decoded::Float(f) => (f.width, f.height),
    };
    let window = asked((width, height), cx)?;
    let decoded = match decoded {
        Decoded::Image(img) => Decoded::Image(crate::framing::crop_image(img, window)),
        Decoded::Float(f) => Decoded::Float(f.crop(window)),
    };
    ingest_window(decoded, window, colour, field, cx)
}

/// The pixels of a `width × height` source this node is to make: the plan's
/// rectangle within it, all of it when that is empty. A source that is not
/// the size the plan stated is refused as an invariant.
pub(crate) fn asked(
    (width, height): (u32, u32),
    cx: &EvalCx,
) -> Result<crate::color::mask::MaskBounds, PixlError> {
    let made = Rect::new(0, 0, width, height);
    if Some(made) != cx.plan.extent {
        return Err(PixlError::invariant(
            &cx.field,
            format!(
                "the decoder made {made:?} where its header stated {:?}",
                cx.plan.extent
            ),
        ));
    }
    let rect = match cx.rect.map(|r| r.intersect(made)) {
        Some(r) if !r.is_empty() => r,
        Some(_) | None => made,
    };
    Ok(crate::color::mask::MaskBounds {
        x: rect.x as u32,
        y: rect.y as u32,
        width: rect.width,
        height: rect.height,
    })
}

/// [`ingest`] of samples already cut: `decoded` holds `window` ([`asked`]) of
/// the source, and no other.
pub(crate) fn ingest_window(
    decoded: Decoded,
    window: crate::color::mask::MaskBounds,
    colour: &SourceColour,
    field: &str,
    cx: &EvalCx,
) -> Result<ImageValue, PixlError> {
    let threads = cx.threads.workers();
    let (meta, colour_ch) = match &decoded {
        Decoded::Image(img) => (img.meta.clone(), resize::colour_channels(img.channels)),
        Decoded::Float(f) => (f.meta.clone(), f.colour_ch),
    };
    let rect = Rect::new(
        i64::from(window.x),
        i64::from(window.y),
        window.width,
        window.height,
    );
    let display = |headroom_nits, unbounded| ColourState {
        headroom_nits,
        referred: Referred::Display,
        unbounded,
    };
    // An applied gain map is the working space already, 1.0 = the base's
    // white.
    if meta.linear_hdr {
        let Decoded::Float(f) = decoded else {
            return Err(PixlError::invariant(
                field,
                "a linear HDR frame arrived as integers",
            ));
        };
        let peak = meta.peak_nits;
        return Ok(ImageValue::new(
            rect,
            f.colour_ch,
            Pixels::Cpu(f.colour),
            f.alpha.map(Pixels::Cpu),
            display(Some(peak.unwrap_or(crate::color::master::MAX_NITS)), true),
        ));
    }
    let float = match &decoded {
        Decoded::Image(img) => img.depth == Depth::F32,
        Decoded::Float(f) => f.source_depth == Depth::F32,
    };
    // A float file is unbounded; a reconstructed JPEG is 8-bit picture data
    // made in float, and any step takes it.
    let e = entering(&meta, colour, float, field)?;
    let (state, planes, primaries) = (e.state, e.planes, e.primaries);
    if let Some((cicp, peak)) = e.hdr {
        let Decoded::Image(img) = decoded else {
            return Err(PixlError::unsupported(
                "a float frame from an hdr source",
                "a PQ/HLG source enters from its decoded signal",
            ));
        };
        let (samples, alpha) = resize::split_alpha(&img.data, img.channels, img.depth, threads);
        let lin = crate::color::apply::hdr_signal_to_working(
            &samples, colour_ch, img.depth, cicp, peak, WHITE_NITS, threads,
        )?;
        return Ok(ImageValue::new(
            rect,
            colour_ch,
            Pixels::Cpu(lin),
            alpha.map(|a| Pixels::Cpu(resize::alpha_to_f32(&a, img.depth, threads))),
            state,
        )
        .on_primaries(primaries));
    }
    let entry = e.entry(colour_ch, field)?;
    let frame = match decoded {
        Decoded::Image(img) if img.depth == Depth::F32 => FloatFrame::from_f32_image(img, threads),
        Decoded::Image(img) => {
            let (samples, alpha) = if resize::has_alpha(img.channels) {
                let (samples, alpha) =
                    resize::split_alpha(&img.data, img.channels, img.depth, threads);
                (samples.into_owned(), alpha)
            } else {
                (img.data, None)
            };
            let kept = cx.cache.zip(e.resolved.icc.as_deref());
            let linearise = entry.in_pieces(colour_ch, img.depth, threads, kept)?;
            let lin = resize::floats_of(samples, usize::from(colour_ch), img.depth, linearise)?;
            return Ok(ImageValue::new(
                rect,
                colour_ch,
                Pixels::Cpu(lin),
                alpha.map(|a| Pixels::Cpu(resize::alpha_to_f32(&a, img.depth, threads))),
                state,
            )
            .on_planes(planes)
            .on_primaries(primaries));
        }
        Decoded::Float(f) => f,
    };
    let mut lin = frame.colour;
    entry.float_move(colour_ch)?.apply(&mut lin, threads)?;
    Ok(ImageValue::new(
        rect,
        colour_ch,
        Pixels::Cpu(lin),
        frame.alpha.map(Pixels::Cpu),
        state,
    )
    .on_planes(planes)
    .on_primaries(primaries))
}

/// What a picture's description says of it as it enters, before any sample
/// moves.
pub(crate) struct Entering {
    pub resolved: Resolved,
    known: Option<ColourSpaceRef>,
    pub state: ColourState,
    /// Of an HDR signal, its CICP and the peak it is decoded at.
    pub hdr: Option<(Cicp, f32)>,
    pub planes: ImagePlanes,
    /// The source's own primaries in the working space, the identity where it
    /// names none.
    pub primaries: [[f32; 3]; 3],
}

impl Entering {
    /// The way in of an SDR signal of `channels` colour channels, refused by
    /// `field` where its profile is not of that colour model. A stated space
    /// PIXL defines builds no profile: this runs each frame.
    pub(crate) fn entry(&self, channels: u8, field: &str) -> Result<cms::Entry, PixlError> {
        cms::check_embedded(
            &self.resolved,
            channels,
            field,
            "state what the pixels are with SourceColour::Stated",
        )?;
        cms::Entry::of(&self.resolved, self.known.as_ref(), channels)
    }
}

/// [`Entering`] of a picture with `meta`, taken as `colour` says, `float` when
/// its samples are `f32`.
pub(crate) fn entering(
    meta: &crate::metadata::Meta,
    colour: &SourceColour,
    float: bool,
    field: &str,
) -> Result<Entering, PixlError> {
    let resolved = colour.resolve(meta, field)?;
    let known = known_space(&resolved);
    let primaries = source_primaries(known.as_ref(), &resolved);
    let planes = entered_planes(meta, primaries);
    let (state, hdr) = entered(&resolved, colour, meta.peak_nits, float, field)?;
    Ok(Entering {
        resolved,
        known,
        state,
        hdr,
        planes,
        primaries: primaries.map(carried).unwrap_or([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]),
    })
}

/// An `InvalidRequest` an old path names under `from` (`raw.demosaic`),
/// renamed under the payload's `to` (`mode.demosaic`); other errors as
/// they are.
pub(crate) fn renamed(mut e: PixlError, from: &str, to: &str) -> PixlError {
    if let PixlError::InvalidRequest { field, .. } = &mut e
        && let Some(rest) = field.strip_prefix(from)
    {
        *field = format!("{to}{rest}");
    }
    e
}

/// The image on input `port`, or an invariant naming the node.
pub(crate) fn image_in<'a>(
    inputs: &Inputs<'a>,
    port: usize,
    cx: &EvalCx,
) -> Result<&'a Arc<ImageValue>, PixlError> {
    inputs
        .image(port)
        .ok_or_else(|| PixlError::invariant(&cx.field, "an image input is missing"))
}

/// `img` on the rectangle this node was asked to make.
pub(crate) fn cut_to(img: &Arc<ImageValue>, cx: &EvalCx) -> Result<Arc<ImageValue>, PixlError> {
    match cx.rect {
        Some(rect) => ImageValue::cut(img, rect),
        None => Ok(img.clone()),
    }
}

/// `img` with its colour samples replaced by `rgb` (same rectangle and
/// channels) and its colour state by `colour`, cut to the plan's
/// rectangle: the output of a colour node.
pub(crate) fn recoloured(
    img: &ImageValue,
    rgb: Vec<f32>,
    colour: ColourState,
    cx: &EvalCx,
) -> Result<Value, PixlError> {
    let whole = Arc::new(ImageValue::new(
        img.rect,
        img.channels,
        Pixels::Cpu(rgb),
        img.alpha.clone(),
        colour,
    ));
    let rect = cx.rect.unwrap_or(whole.rect);
    Ok(Value::Image(ImageValue::cut(&whole, rect)?))
}

/// A node's corrected samples `(colour, alpha, width, height)`, placed at
/// `at`, as its output: held to cover the plan's rectangle (the extent
/// without one), cut to it, stating `planes` (the input's for an op that
/// only moves pixels).
pub(crate) fn reframed(
    img: &ImageValue,
    (rgb, alpha, w, h): crate::lens::Corrected,
    at: (i64, i64),
    planes: ImagePlanes,
    cx: &EvalCx,
) -> Result<Value, PixlError> {
    let rect = Rect::new(at.0, at.1, w, h);
    let want = cx.rect.or(cx.plan.extent).unwrap_or(rect);
    if rect.intersect(want) != want && !want.is_empty() {
        return Err(PixlError::invariant(
            &cx.field,
            format!("made {rect:?} where the plan asked for {want:?}"),
        ));
    }
    let whole = Arc::new(
        ImageValue::new(
            rect,
            img.channels,
            Pixels::Cpu(rgb),
            alpha.map(Pixels::Cpu),
            img.colour,
        )
        .on_planes(planes)
        .on_primaries(img.primaries),
    );
    Ok(Value::Image(ImageValue::cut(&whole, want)?))
}

/// `img`'s colour and alpha samples on `rect` (zeros outside it) as owned
/// buffers, for a kernel that reads that window of its input. Alpha only
/// when `img` has one: zeros past its edge are read only by samples the
/// node's reach leaves out.
pub(crate) fn samples_on(
    img: &Arc<ImageValue>,
    rect: Rect,
) -> Result<(Vec<f32>, Option<Vec<f32>>), PixlError> {
    let cut = ImageValue::cut(img, rect)?;
    let alpha = match (&img.alpha, &cut.alpha) {
        (Some(_), Some(a)) => Some(a.cpu()?.to_vec()),
        (None, _) | (Some(_), None) => None,
    };
    Ok((cut.rgb.cpu()?.to_vec(), alpha))
}

/// A whole-canvas node's input canvas: its planned extent, refused unless
/// it starts at the canvas origin.
pub(crate) fn canvas_at_origin(cx: &PlanCx) -> Result<Rect, PixlError> {
    let canvas = cx
        .input_extent(0)
        .ok_or_else(|| PixlError::invariant("inputs", "the input has no extent"))?;
    if (canvas.x, canvas.y) != (0, 0) {
        return Err(PixlError::invalid(
            "inputs",
            "this node works on an image whose frame starts at the canvas origin — Place it first",
        ));
    }
    Ok(canvas)
}

/// The luminance a master step rolls off from: `MasterPeak::Nits` as
/// stated, `Measured` on `img` (the 99.9th percentile, transparent pixels
/// left out; white when every pixel is), in cd/m².
pub(crate) fn peak_nits(
    peak: crate::color::master::MasterPeak,
    img: &ImageValue,
    threads: usize,
) -> Result<f32, PixlError> {
    use crate::color::master::{MAX_NITS, MasterPeak, WHITE_NITS, measure_peak};
    Ok(match peak {
        MasterPeak::Nits(n) => n,
        MasterPeak::Measured => {
            let alpha = match &img.alpha {
                Some(a) => Some(a.cpu()?),
                None => None,
            };
            measure_peak(img.rgb.cpu()?, img.channels as usize, alpha, threads)
                .map_or(WHITE_NITS, |p| (p * WHITE_NITS).min(MAX_NITS))
        }
    })
}

/// A source's ingested window ([`ingest`]) as the node's output, cut to
/// the plan's rectangle.
pub(crate) fn source_value(img: ImageValue, cx: &EvalCx) -> Result<Value, PixlError> {
    let whole = Arc::new(img);
    let rect = cx.rect.unwrap_or(whole.rect);
    Ok(Value::Image(ImageValue::cut(&whole, rect)?))
}

/// A whole-frame image (at the origin) as an `Image` at `Depth::F32` in
/// linear PixlRGB, tagged with its linear profile: how the old whole-frame
/// functions that take an `Image` are fed.
pub(crate) fn linear_f32_image(img: &ImageValue, threads: usize) -> Result<Image, PixlError> {
    let colour = resize::f32_bytes(img.rgb.cpu()?);
    let alpha = match &img.alpha {
        Some(a) => Some(resize::f32_bytes(a.cpu()?)),
        None => None,
    };
    let channels = img.channels + u8::from(alpha.is_some());
    Ok(Image {
        width: img.rect.width,
        height: img.rect.height,
        channels,
        depth: Depth::F32,
        data: resize::merge_alpha(&colour, alpha.as_deref(), img.channels, Depth::F32, threads),
        meta: crate::metadata::Meta {
            icc: Some(cms::pixlrgb_icc(true)?),
            ..crate::metadata::Meta::default()
        },
    })
}
