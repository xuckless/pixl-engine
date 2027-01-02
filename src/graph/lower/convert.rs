//! A [`ConvertRequest`] as a [`Graph`], and [`render_convert_request`],
//! the call that renders it and writes the file.
//!
//! The lowering reads the request and the source's [`SourceInfo`] (what
//! `probe` says the file is: its size, channels, depth, whether it is HDR,
//! its stated peak) and builds `convert`'s pipeline (item 1) as nodes: the
//! source (a decoder, a RAW decode and develop, a RAW's preview, a master
//! cache, a JPEG reconstruction), the enhance chain's models, the lens,
//! the retouch, the colour policy's operator, the master's look, the grade
//! (each stage a `GradeOps`, each layer composited by its blend, opacity
//! and mask), the framing, the resize, the output sharpening, the
//! measurement and inspection planes, the master's way out (ceiling,
//! display tone map, gamut step), an SDR rendition, and the sink. Node ids
//! are `Uid::derive(namespace, field path)`.
//!
//! Overlays are Stills (their rasters decoded into
//! [`LoweredConvert::stills`]) placed by a `Transform3` in output pixels and
//! composited after the output sharpening; the output's size is planned on
//! the graph built so far. A master's SDR companion is a second sink
//! ([`COMPANION_OUTPUT`]); a group's mask and a qualifier's key are
//! `GradeProbe` planes; `Inspect::Beside`'s plane goes through the
//! picture's framing and resize ([`BESIDE_OUTPUT`]).
//!
//! A region is not a node: it is the render's region of interest,
//! returned beside the graph ([`RenderArea`]). Refused by field: an
//! `HdrWorking` whose white is not 203 cd/m² (the graph's 1.0), a
//! region's `margin` (the graph reads each node's context by its reach),
//! `upscaler` and `Resampler::Ai` (an `Upscale` step in `enhance`), a
//! companion with a region (the region is of the output, not of the
//! companion), and a `Beside` plane at any depth but F32 (the graph hands
//! planes back as floats). The byte-exact transcodes are
//! `crate::transcode`.

use std::collections::HashMap;
use std::sync::Arc;

use super::LowerBuilder;
use super::masks::mask_to_nodes;
use crate::analyze::MeasureAt;
use crate::cancel::Cancel;
use crate::color::SignalTransfer;
use crate::color::grade::GradeStage;
use crate::color::grade::{Blend, Grade, GradeLayer, GradeOp, GradeSpace, Primary};
use crate::color::master::SdrCompanion;
use crate::color::master::{self, Ceiling, MasterFloat, MasterPeak, MasterReach};
use crate::color::overlay::Overlay;
use crate::color::{
    ColourPolicy, ColourSpaceRef, ConvertGamut, GamutMap, HdrLimit, Peak, RenderingIntent,
};
use crate::error::PixlError;
use crate::graph::nodes::comp::luma_to_plane::LumaToPlane;
use crate::graph::nodes::composite::{Composite, LayerMix};
use crate::graph::nodes::grade_ops::GradeOps;
use crate::graph::nodes::pipeline::channels::Channels;
use crate::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use crate::graph::nodes::pipeline::display_tone_map::DisplayToneMap;
use crate::graph::nodes::pipeline::encode_file::{
    DirectSource, EncodeFile, HdrTransfer, LinearSpace, OutputSignal, SdrSignal, SdrSpace,
    write_encoded_file,
};
use crate::graph::nodes::pipeline::encode_gain_map_file::{EncodeGainMapFile, GainMapSpec};
use crate::graph::nodes::pipeline::enhance::Enhance;
use crate::graph::nodes::pipeline::expand::Expand;
use crate::graph::nodes::pipeline::framing::Framing;
use crate::graph::nodes::pipeline::gamut_compression::{GamutCompression, GamutCompressionTarget};
use crate::graph::nodes::pipeline::grade_probe::{GradeProbe, LayerPlane};
use crate::graph::nodes::pipeline::headroom_ceiling::HeadroomCeiling;
use crate::graph::nodes::pipeline::inspect_plane::{InspectKind, InspectPlane};
use crate::graph::nodes::pipeline::jpeg_reconstruct::JpegReconstruct;
use crate::graph::nodes::pipeline::lens_correction::LensCorrection;
use crate::graph::nodes::pipeline::master_cache_sink::MasterCacheSink;
use crate::graph::nodes::pipeline::master_cache_source::MasterCacheSource;
use crate::graph::nodes::pipeline::master_guard::MasterGuard;
use crate::graph::nodes::pipeline::master_look::{MasterLook, MasterLookKind};
use crate::graph::nodes::pipeline::measure::Measure;
use crate::graph::nodes::pipeline::mosaic_denoise::MosaicDenoise;
use crate::graph::nodes::pipeline::peak_limit::PeakLimit;
use crate::graph::nodes::pipeline::plane_image::PlaneImage;
use crate::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use crate::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use crate::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use crate::graph::nodes::pipeline::resample::Resample;
use crate::graph::nodes::pipeline::retouch::Retouch;
use crate::graph::nodes::pipeline::source_metadata::SourceMetadata;
use crate::graph::nodes::pipeline::tone_map::ToneMap;
use crate::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use crate::graph::nodes::place::Place;
use crate::graph::nodes::still::Still;
use crate::graph::nodes::transform3::Transform3;
use crate::graph::render::{Placement, RenderReport, RenderRequest, RenderSpan, Resources, render};
use crate::graph::{Graph, NodeKind, Rect, Uid, Value};
use crate::image::Image;
use crate::limits::Cap;
use crate::raw::dcp::DcpProfile;
use crate::raw::look::RawLook;
use crate::request::{
    CameraColour, ConvertRequest, Depth, Dither, Encode, EnhanceStep, InputFormat, Inspect,
    MaskProbe, PixelSample, RawMode, Resampler, Resize, Sink, Source, SourceInfo,
};
use crate::time::{Rational, Time};

/// The output holding the encoded file.
pub const FILE_OUTPUT: &str = "file";
/// The output holding an inspection (`ConvertRequest::inspect`): a plane,
/// or for `GradeInput` the image the grade reads.
pub const INSPECT_OUTPUT: &str = "inspect";
/// The output holding `ConvertRequest::measure`'s `ImageStats`.
pub const MEASURE_OUTPUT: &str = "measure";
/// The key a `Source::Bytes` is filed under in [`LoweredConvert::files`].
pub const SOURCE_KEY: &str = "source";
/// The output holding a master's SDR companion (`Encode::Pixels`, 8-bit
/// Display P3).
pub const COMPANION_OUTPUT: &str = "companion";
/// The output holding `Inspect::Beside`'s plane, framed and resized as the
/// picture is, as a one-channel image of floats.
pub const BESIDE_OUTPUT: &str = "beside";

/// What part of the outputs a render makes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RenderArea {
    /// Every output's whole extent.
    Whole,
    /// `ConvertRequest::region`: this rectangle of the output frame; each
    /// node reads what its reach needs for it.
    Region(Rect),
}

/// A lowered request: the graph, the encoded files its sources read
/// (`Resources::files`), the overlays' pictures (`Resources::stills`), the
/// outputs to make, the area to make and where the caller writes the
/// file's bytes.
pub struct LoweredConvert {
    /// The graph to render.
    pub graph: Graph,
    /// Encoded files, for `Resources::files`.
    pub files: HashMap<String, Arc<Vec<u8>>>,
    /// Overlay pictures, for `Resources::stills`.
    pub stills: HashMap<String, Arc<Image>>,
    /// The names of the outputs to render.
    pub outputs: Vec<String>,
    /// The part of the outputs to make.
    pub area: RenderArea,
    /// Where the caller writes the encoded file.
    pub sink: Sink,
    /// The node whose picture is the grade's result, before the framing and
    /// the resize: where a caller puts nodes of its own (its layers read this
    /// one, and what read this one reads them).
    pub graded: Uid,
}

/// A field the lowering does not carry, refused by name.
fn not_lowered(field: &str, why: &str) -> PixlError {
    PixlError::invalid(field, why.to_string())
}

/// The SDR file space `space` names, or the refusal of one that is not.
pub fn sdr_space(space: &ColourSpaceRef, field: &str) -> Result<SdrSpace, PixlError> {
    match space {
        ColourSpaceRef::Srgb => Ok(SdrSpace::Srgb),
        ColourSpaceRef::LinearSrgb => Ok(SdrSpace::LinearSrgb),
        ColourSpaceRef::DisplayP3 => Ok(SdrSpace::DisplayP3),
        ColourSpaceRef::AdobeRgb => Ok(SdrSpace::AdobeRgb),
        ColourSpaceRef::Rec2020 => Ok(SdrSpace::Rec2020),
        ColourSpaceRef::Rec709 => Ok(SdrSpace::Rec709),
        ColourSpaceRef::PixlRgb => Ok(SdrSpace::PixlRgb),
        ColourSpaceRef::GenericGray22 => Ok(SdrSpace::GenericGray22),
        ColourSpaceRef::Icc(bytes) => Ok(SdrSpace::Icc(bytes.clone())),
        ColourSpaceRef::LinearPixlRgb
        | ColourSpaceRef::LinearDisplayP3
        | ColourSpaceRef::Rec2100Pq
        | ColourSpaceRef::Rec2100Hlg
        | ColourSpaceRef::AcesCct
        | ColourSpaceRef::DavinciIntermediate
        | ColourSpaceRef::PixlLog
        | ColourSpaceRef::Camera(_) => Err(PixlError::invalid(
            field,
            format!("{} is not an SDR file space", space.name()),
        )),
    }
}

/// The HDR numbers a PQ or HLG output needs when the caller states them:
/// the request's `hdr`, its white held to the graph's 203 cd/m².
fn hdr_numbers(request: &ConvertRequest) -> Result<(f32, HdrLimit), PixlError> {
    let h = request.hdr.as_ref().ok_or_else(|| {
        PixlError::invalid(
            "hdr",
            "a PQ or HLG source or output needs its peak and limit — state hdr",
        )
    })?;
    if h.reference_white_nits != master::WHITE_NITS {
        return Err(PixlError::invalid(
            "hdr.reference_white_nits",
            "the graph's 1.0 is 203 cd/m² (BT.2408) — state 203",
        ));
    }
    Ok((h.peak_nits, h.limit))
}

/// Whether the request does float work on the picture in the working space:
/// the `hdr` block's users (`validate_hdr`'s list), less a resize alone —
/// a copy resampled on its way out needs no working numbers, only the
/// grade, optics, retouching, sharpening, overlays, a rotation, an
/// inspection, an SDR rendition or a model's steps do.
fn hdr_float_work(request: &ConvertRequest) -> bool {
    // A grade with no layer on is no grade.
    let graded = |g: &Grade| g.layers.iter().any(|l| l.enabled);
    request.grade.as_ref().is_some_and(graded)
        || request.lens.is_some()
        || request.retouch.is_some()
        || request.output_sharpen.is_some()
        || request.overlays.is_some()
        || request.framing.as_ref().is_some_and(|f| f.moves())
        || matches!(request.inspect, Some(Inspect::Headroom { .. }))
        || request.sdr.is_some()
        || request.applies_gain_map()
        || request
            .enhance
            .as_deref()
            .is_some_and(|steps| !crate::enhance::model_steps(steps).0.is_empty())
}

/// The peak and limit a source or output that stays HDR (`Preserve`, or an
/// HDR `Assign`) is worked and written at. The caller's `hdr` when stated;
/// demanded (`hdr`) where float work would use it and none is stated; and,
/// where nothing works on the pixels, PQ's whole range (a file's stated light
/// level is a rounded figure, not a limit) or the HLG file's own display (the
/// nominal 1000 cd/m² when it states none) with a clip there — numbers under
/// which the decode and the encode are the identity, so a copy, a resize or a
/// retag needs no `hdr` block.
fn hdr_stay(
    request: &ConvertRequest,
    info: &SourceInfo,
    transfer: HdrTransfer,
    float_work: bool,
) -> Result<(f32, HdrLimit), PixlError> {
    if let Some(h) = &request.hdr {
        if h.reference_white_nits != master::WHITE_NITS {
            return Err(PixlError::invalid(
                "hdr.reference_white_nits",
                "the graph's 1.0 is 203 cd/m² (BT.2408) — state 203",
            ));
        }
        return Ok((h.peak_nits, h.limit));
    }
    if float_work {
        let name = match transfer {
            HdrTransfer::Pq => "PQ",
            HdrTransfer::Hlg => "HLG",
        };
        return Err(PixlError::invalid(
            "hdr",
            format!(
                "the source uses {name}; a grade, a linear resample, a rotation, a lens correction, a retouch, output sharpening or a headroom inspection on it needs the working space's white and peak in cd/m² and what happens above the peak — set hdr to HdrWorking {{ reference_white_nits, peak_nits, limit }} (203 and 1000 are the BT.2408 numbers), or use ColourPolicy::ToneMap to bring it down to SDR first"
            ),
        ));
    }
    let peak = match transfer {
        HdrTransfer::Pq => crate::color::hdr::PQ_PEAK_NITS,
        HdrTransfer::Hlg => info.peak_nits.unwrap_or(1000.0),
    };
    Ok((peak, HdrLimit::Clip))
}

/// Refuse an HDR picture written to a sink that cannot signal it, where no
/// SDR rendition stands between: `hdr → sdr`, as the explicit policies have
/// always been refused. Under a plane inspection the sink is still given the
/// picture (the plane is the `inspect` output), and it is the sink node that
/// refuses it, by `signal`.
fn reject_hdr_sink(request: &ConvertRequest, what: &str) -> Result<(), PixlError> {
    if request.encode.caps().hdr_capable || request.sdr.is_some() || request.outputs_plane() {
        return Ok(());
    }
    Err(PixlError::unsupported(
        "hdr → sdr",
        format!(
            "{what} produces PQ/HLG pixels, and {} has no way to say so — use ColourPolicy::ToneMap, which names the operator and both peaks, or request an HDR-capable sink (JXL, AVIF, PNG)",
            request.encode.caps().name
        ),
    ))
}

/// The output signal `space` names: SDR through its profile, PQ or HLG at
/// the request's `hdr` numbers (or `expand`'s), or a linear space.
fn signal_of(
    space: &ColourSpaceRef,
    intent: RenderingIntent,
    black_point_compensation: bool,
    gamut: GamutMap,
    hdr: impl Fn() -> Result<(f32, HdrLimit), PixlError>,
    field: &str,
) -> Result<OutputSignal, PixlError> {
    let hdr_signal = |transfer| {
        let (peak_nits, limit) = hdr()?;
        Ok(OutputSignal::Hdr {
            transfer,
            peak_nits,
            limit,
        })
    };
    match space {
        ColourSpaceRef::Rec2100Pq => hdr_signal(HdrTransfer::Pq),
        ColourSpaceRef::Rec2100Hlg => hdr_signal(HdrTransfer::Hlg),
        ColourSpaceRef::LinearPixlRgb => Ok(OutputSignal::Linear {
            space: LinearSpace::PixlRgb,
        }),
        ColourSpaceRef::LinearDisplayP3 => Ok(OutputSignal::Linear {
            space: LinearSpace::DisplayP3,
        }),
        ColourSpaceRef::Srgb
        | ColourSpaceRef::LinearSrgb
        | ColourSpaceRef::DisplayP3
        | ColourSpaceRef::AdobeRgb
        | ColourSpaceRef::Rec2020
        | ColourSpaceRef::Rec709
        | ColourSpaceRef::PixlRgb
        | ColourSpaceRef::GenericGray22
        | ColourSpaceRef::Icc(_)
        | ColourSpaceRef::AcesCct
        | ColourSpaceRef::DavinciIntermediate
        | ColourSpaceRef::PixlLog
        | ColourSpaceRef::Camera(_) => Ok(OutputSignal::Sdr(SdrSignal {
            space: sdr_space(space, field)?,
            intent,
            black_point_compensation,
            gamut,
        })),
    }
}

/// The source's pixels as the file describes them; an HLG file is read for
/// a display of `hlg_peak_nits` — the peak its policy states (the working
/// numbers, a tone map's source peak, or the file's own), never invented
/// here.
fn embedded(info: &SourceInfo, hlg_peak_nits: f32) -> SourceColour {
    match info.transfer {
        SignalTransfer::Hlg => SourceColour::Hlg {
            display_peak_nits: hlg_peak_nits,
        },
        SignalTransfer::Sdr | SignalTransfer::Pq => SourceColour::Embedded,
    }
}

/// The rectangle `node` of the graph built so far makes, planned as a
/// render would plan it: the frame an overlay is placed on, and the size a
/// companion is made from.
fn extent_so_far(
    b: &mut LowerBuilder,
    node: Uid,
    files: &HashMap<String, Arc<Vec<u8>>>,
    stills: &HashMap<String, Arc<Image>>,
    field: &str,
) -> Result<Rect, PixlError> {
    let request = RenderRequest {
        graph: Graph {
            nodes: b.nodes_mut().clone(),
            outputs: Vec::new(),
        },
        outputs: Vec::new(),
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: crate::par::Threads::Scoped(1),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(files.clone(), stills.clone(), Vec::new()),
    };
    crate::graph::plan::plan_only(&request, (node, Time::ZERO), None)?
        .extent
        .ok_or_else(|| PixlError::invariant(field, "the picture has no extent"))
}

/// The resources a lowered request renders with.
fn resources(
    files: HashMap<String, Arc<Vec<u8>>>,
    stills: HashMap<String, Arc<Image>>,
    model_sessions: Vec<Arc<crate::ai::session::ModelSession>>,
) -> Resources {
    Resources {
        stills,
        plugins: HashMap::new(),
        frame_sources: HashMap::new(),
        audio_sources: HashMap::new(),
        files,
        model_sessions,
        fonts: HashMap::new(),
        gpu_frames: HashMap::new(),
        meshes: HashMap::new(),
        pixels: HashMap::new(),
    }
}

/// `overlays[i]` on `under`, a `frame`-sized output at the origin: its
/// picture a Still (an untagged one is sRGB, as [`Overlay`] states),
/// scaled and moved to its rectangle in output pixels, composited by its
/// blend and opacity.
#[allow(clippy::too_many_arguments)]
fn overlay(
    b: &mut LowerBuilder,
    o: &Overlay,
    i: usize,
    frame: Rect,
    under: Uid,
    stills: &mut HashMap<String, Arc<Image>>,
    cap: Cap<'_>,
) -> Result<Uid, PixlError> {
    let field = format!("overlays[{i}]");
    if !(0.0..=1.0).contains(&o.opacity) {
        return Err(PixlError::invalid(&format!("{field}.opacity"), "0 to 1"));
    }
    if o.resampler == Resampler::Ai {
        return Err(PixlError::invalid(
            &format!("{field}.resampler"),
            "an overlay is placed by a kernel — pick one",
        ));
    }
    let (mut img, _) =
        crate::color::mask_run::read_raster_image(&o.source, &format!("{field}.source"), cap)?;
    if img.meta.cicp.is_some_and(crate::color::Cicp::is_hdr) {
        return Err(PixlError::invalid(
            &format!("{field}.source"),
            "a PQ or HLG picture is not laid over — an overlay's 1.0 is the working white; give an SDR one",
        ));
    }
    if img.meta.icc.is_none() && img.meta.cicp.is_none() {
        img.meta.icc = Some(crate::color::cms::icc_bytes(
            &crate::color::cms::profile_for(&ColourSpaceRef::Srgb)?,
        )?);
    }
    let px = |f: f32, side: u32| (f64::from(f) * f64::from(side)).round() as u32;
    let (x0, y0) = (px(o.rect.x, frame.width), px(o.rect.y, frame.height));
    let pw = px(o.rect.width, frame.width).max(1);
    let ph = ((f64::from(pw) * f64::from(img.height) / f64::from(img.width)).round() as u32).max(1);
    // In u64: `ph` saturates at `u32::MAX` for a needle of a picture.
    let past = |at: u32, side: u32, of: u32| u64::from(at) + u64::from(side) > u64::from(of);
    if past(x0, pw, frame.width) || past(y0, ph, frame.height) {
        return Err(PixlError::invalid(
            &format!("{field}.rect"),
            format!(
                "places a {pw}×{ph} picture at {x0},{y0} on a {}×{} output, past its edge — move or shrink it",
                frame.width, frame.height
            ),
        ));
    }
    let key = field.clone();
    stills.insert(key.clone(), Arc::new(img));
    let still = b.add(
        &format!("{field}/still"),
        NodeKind::Still(Still { key }),
        &[],
        Vec::new(),
    );
    // The picture reaches its rectangle as a resize (edges clamped, as a
    // resample's are), then is placed at 1:1 — not warped through a
    // transparent border, whose Lanczos lobes would ring the alpha at the
    // picture's edges.
    let resized = b.add(
        &format!("{field}/resize"),
        NodeKind::Resample(Resample {
            width: pw,
            height: ph,
            resampler: o.resampler,
        }),
        &[("image", still)],
        Vec::new(),
    );
    let at = b.add(
        &format!("{field}/transform"),
        NodeKind::Transform3(Transform3 {
            translate: [f64::from(x0), f64::from(y0), 0.0],
            rotate: [0.0; 3],
            scale: [1.0, 1.0, 1.0],
            anchor: [0.0; 3],
        }),
        &[],
        Vec::new(),
    );
    let placed = b.add(
        &format!("{field}/place"),
        NodeKind::Place(Place {
            resampler: o.resampler,
        }),
        &[("image", resized), ("transform", at)],
        Vec::new(),
    );
    Ok(b.add(
        &format!("{field}/composite"),
        NodeKind::Composite(Composite {
            blend: o.blend.clone(),
            opacity: o.opacity,
        }),
        &[("under", under), ("over", placed)],
        Vec::new(),
    ))
}

/// The plane `probe` names, from the grade as lowered: a layer's mask
/// node, or a `GradeProbe` on the layer's input.
fn layer_plane(
    b: &mut LowerBuilder,
    probe: MaskProbe,
    layers: &[(Uid, Vec<GradeStage>)],
    layer_masks: &[Option<Uid>],
    path: &str,
) -> Result<Uid, PixlError> {
    let missing = || PixlError::invalid("inspect.layer", "the grade has no such layer");
    let (layer, plane) = match probe {
        MaskProbe::LayerMask { layer } => {
            return layer_masks
                .get(layer as usize)
                .ok_or_else(missing)?
                .ok_or_else(|| {
                    PixlError::invalid("inspect.layer", "that layer has no mask (or is off)")
                });
        }
        MaskProbe::GroupMask { layer, group } => (layer, LayerPlane::Group { group }),
        MaskProbe::QualifierKey { layer, qualifier } => {
            (layer, LayerPlane::Qualifier { qualifier })
        }
    };
    let (input, stages) = layers.get(layer as usize).ok_or_else(missing)?;
    Ok(step(
        b,
        path,
        NodeKind::GradeProbe(GradeProbe {
            stages: stages.clone(),
            plane,
        }),
        *input,
    ))
}

/// A geometry step on the picture, and on a plane travelling beside it
/// (`Inspect::Beside`'s, or an inspection plane's as an image) when there
/// is one: the plane is framed and resized exactly like the picture.
fn geometry(
    b: &mut LowerBuilder,
    path: &str,
    kind: NodeKind,
    cur: &mut Uid,
    planes: &mut [&mut Option<Uid>],
) {
    for p in planes.iter_mut() {
        if let Some(u) = **p {
            **p = Some(step(b, &format!("beside/{path}"), kind.clone(), u));
        }
    }
    *cur = step(b, path, kind, *cur);
}

/// Scale `region` (a rectangle of the frame `from`) into the resized
/// output by `(sx, sy)`, edges rounded as a size is.
fn scaled_region(region: Rect, from: Rect, sx: f64, sy: f64, (w, h): (u32, u32)) -> Rect {
    let edge = |v: i64, s: f64, to: u32| ((v as f64 * s).round() as i64).clamp(0, i64::from(to));
    // A region at the far edge keeps at least the output's last pixel.
    let x0 = edge(region.x - from.x, sx, w.saturating_sub(1));
    let y0 = edge(region.y - from.y, sy, h.saturating_sub(1));
    let x1 = edge(region.x - from.x + i64::from(region.width), sx, w);
    let y1 = edge(region.y - from.y + i64::from(region.height), sy, h);
    Rect::new(x0, y0, (x1 - x0).max(1) as u32, (y1 - y0).max(1) as u32)
}

/// The master's way out, as `master::output_for` picks it from the sink.
#[derive(Clone, Copy)]
enum MasterOut {
    /// Display tone map, gamut step into Display P3, SDR Display P3.
    Sdr,
    /// The SDR base beside the held master, in a gain map.
    BaseAndMap,
    /// Gamut step into Rec.2020, PQ.
    Pq,
    /// The held master, linear PixlRGB, floats.
    Linear,
    /// Extended linear Display P3, floats; with headroom to the ceiling.
    LinearP3 { headroom: bool },
}

/// What the colour policy adds after the source and before the sink.
enum PolicyOut {
    Signal(OutputSignal),
    ToneMap(ToneMap, OutputSignal),
    Expand(Expand, PeakLimit, OutputSignal),
    Master {
        peak: MasterPeak,
        ceiling: Option<Ceiling>,
        reach: MasterReach,
        look: RawLook,
        out: MasterOut,
        companion: Option<SdrCompanion>,
        /// The fitted map `EncodeGainMapFile` writes when `out` is
        /// `BaseAndMap`: the master's own map (full size, the encode's
        /// quality), its ceiling stated when the policy states it.
        map: Option<GainMapSpec>,
    },
}

/// A one-input node at `path` reading the image `from`.
fn step(b: &mut LowerBuilder, path: &str, kind: NodeKind, from: Uid) -> Uid {
    b.add(path, kind, &[("image", from)], Vec::new())
}

/// The master's guard over the step that made `image` from `before`.
fn guard_node(b: &mut LowerBuilder, path: &str, before: Uid, image: Uid) -> Uid {
    b.add(
        &format!("{path}/guard"),
        NodeKind::MasterGuard(MasterGuard {}),
        &[("before", before), ("image", image)],
        Vec::new(),
    )
}

/// Whether `op` is a masked group whose mask refines: its refine is a
/// `PlaneRefine` node when the group is lowered apart (below), so it can
/// be pinned and a region of it is the full render cut.
fn refines(op: &GradeOp) -> bool {
    matches!(op, GradeOp::Masked { mask, .. }
        if mask.components.iter().any(|c| c.refine.is_some())
            || mask.edge.as_ref().is_some_and(|e| e.refine.is_some()))
}

/// One grade stage on `cur`. A stage with no refining group is one
/// `GradeOps` node, as before. A refining `Masked` group is lowered
/// apart — its mask as plane nodes (the refine a `PlaneRefine`), its ops
/// as a `GradeOps`, composited over the group's input through the mask
/// at the group's opacity — between plain runs of the stage's other ops. Only
/// in the working space, where that composite is: a group in another space
/// mixes in its own, so it stays inside its stage's node.
fn stage_nodes(
    b: &mut LowerBuilder,
    namespace: Uid,
    layer_path: &str,
    layer: usize,
    stage_index: usize,
    stage: &GradeStage,
    cur: Uid,
) -> Result<Uid, PixlError> {
    let at = format!("{layer_path}/stages/{stage_index}");
    if stage.space != GradeSpace::LinearWorking || !stage.ops.iter().any(refines) {
        return Ok(step(
            b,
            &at,
            NodeKind::GradeOps(GradeOps {
                space: stage.space.clone(),
                ops: stage.ops.clone(),
            }),
            cur,
        ));
    }
    let mut now = cur;
    let mut plain: Vec<GradeOp> = Vec::new();
    let mut segment = 0usize;
    let mut flush = |b: &mut LowerBuilder, now: Uid, plain: &mut Vec<GradeOp>| {
        if plain.is_empty() {
            return now;
        }
        let node = step(
            b,
            &format!("{at}/seg{segment}"),
            NodeKind::GradeOps(GradeOps {
                space: stage.space.clone(),
                ops: std::mem::take(plain),
            }),
            now,
        );
        segment += 1;
        node
    };
    for (i, op) in stage.ops.iter().enumerate() {
        let GradeOp::Masked {
            mask,
            opacity,
            ops: inner,
        } = op
        else {
            plain.push(op.clone());
            continue;
        };
        if !refines(op) {
            plain.push(op.clone());
            continue;
        }
        now = flush(b, now, &mut plain);
        // The group's mask reads the values as the group begins.
        let group = format!("{at}/ops[{i}]");
        let plane = mask_to_nodes(mask, Uid::derive(namespace, &group), now, b.nodes_mut())
            .map_err(|e| {
                crate::graph::nodes::pipeline::renamed(
                    e,
                    "mask",
                    &format!("grade.layers[{layer}].stages[{stage_index}].ops[{i}].mask"),
                )
            })?;
        let ran = step(
            b,
            &group,
            NodeKind::GradeOps(GradeOps {
                space: stage.space.clone(),
                ops: inner.clone(),
            }),
            now,
        );
        now = b.add(
            &format!("{group}/composite"),
            NodeKind::LayerMix(LayerMix {
                blend: Blend::NORMAL,
                opacity: *opacity,
            }),
            &[("under", now), ("over", ran), ("mask", plane)],
            Vec::new(),
        );
    }
    Ok(flush(b, now, &mut plain))
}

/// `request` as a graph over the source `info` describes.
pub fn graph_from_convert_request(
    request: &ConvertRequest,
    info: &SourceInfo,
    namespace: Uid,
) -> Result<LoweredConvert, PixlError> {
    if request.upscaler.is_some() || request.resampler == Resampler::Ai {
        return Err(not_lowered(
            "upscaler",
            "a model upscale is an Upscale step in enhance",
        ));
    }
    // F7 (decision 46): a PQ/HLG source stays HDR through a PixlRgb chain
    // under Preserve or an HDR Assign, with `hdr`. A policy that leaves
    // HDR (ToneMap, Expand, ConvertTo) beside the chain is refused, as it
    // always was: tone map in one conversion, enhance the SDR picture in
    // a second.
    if info.transfer.is_hdr()
        && matches!(
            request.colour,
            ColourPolicy::ToneMap { .. }
                | ColourPolicy::Expand { .. }
                | ColourPolicy::ConvertTo { .. }
        )
        && request
            .enhance
            .as_deref()
            .is_some_and(|steps| !crate::enhance::model_steps(steps).0.is_empty())
    {
        return Err(PixlError::unsupported(
            "enhance of an hdr source",
            "a model step reads the picture in the working space at its stated white; tone map in one conversion and enhance the SDR picture in a second",
        ));
    }
    // The region is a rectangle of the framed output (before any resize);
    // its rectangle in the final output is settled once framing and the
    // resize are lowered (`roi` below), and it must fit the framed extent.
    if let Some(r) = &request.region
        && r.margin != 0
    {
        return Err(not_lowered(
            "region.margin",
            "the graph reads each node's context by its reach — set margin to 0",
        ));
    }
    let region_rect: Option<Rect> = request
        .region
        .as_ref()
        .map(|r| Rect::new(i64::from(r.x), i64::from(r.y), r.width, r.height));
    let mut roi = region_rect;
    // Whether the sink rewrites an EXIF orientation tag the source states
    // (the `reset_exif_orientation` the sink is lowered with, below).
    // A cache's record states what its original's decoder did.
    let decoded_upright = match &info.master_cache {
        Some(made) => made.decoded_upright,
        None => info.orientation == Some(1) && info.exif_orientation.is_some_and(|o| o != 1),
    };
    let sink_resets_exif = request.framing.is_some() || request.raw.is_some() || decoded_upright;
    let exif_tagged = info.exif_orientation.is_some_and(|o| o != 1);
    let mut b = LowerBuilder::new(namespace);
    let mut files = HashMap::new();
    let mut stills = HashMap::new();
    let file = match &request.source {
        Source::Path(p) => FileSource::Path(p.clone()),
        Source::Bytes(bytes) => {
            files.insert(SOURCE_KEY.to_string(), Arc::new(bytes.clone()));
            FileSource::Key(SOURCE_KEY.to_string())
        }
    };
    let caps = request.encode.caps();
    let depth = request.pixel.depth.unwrap_or_else(|| {
        if matches!(request.encode, Encode::MasterCache { .. }) {
            // The cache sink holds the seam frame as 32-bit floats (its
            // caps' only depth): an unstated depth is that, never the
            // source's — the source's 8 bits are no egress depth here.
            Depth::F32
        } else if matches!(request.raw, Some(RawMode::Scene { .. }))
            && caps.depths.contains(&Depth::F32)
        {
            Depth::F32
        } else if matches!(request.raw, Some(RawMode::EmbeddedPreview)) {
            // Every preview PIXL decodes is 8-bit (a JPEG or an 8-bit
            // bitmap): the depth the preview's own pixels keep, not the
            // RAW container's.
            Depth::Eight
        } else if matches!(request.raw, Some(RawMode::Develop { .. })) {
            // The clamped develop's frame is 16-bit.
            Depth::Sixteen
        } else {
            info.depth
        }
    });
    // The colour channels the source node outputs. A RAW's probe states the
    // stored photosite channels (one for a mosaic); the develop makes its
    // frame: Scene always RGB, Develop RGB when calibrated or demosaiced,
    // and an embedded preview RGB.
    let default_channels = match (&request.raw, request.input) {
        (Some(RawMode::Scene { .. }), InputFormat::Raw) => 3,
        (Some(RawMode::EmbeddedPreview), InputFormat::Raw) => 3,
        (
            Some(RawMode::Develop {
                calibrate: true, ..
            }),
            InputFormat::Raw,
        ) => 3,
        (
            Some(RawMode::Develop {
                demosaic: true,
                resolution: crate::request::RawResolution::Full,
                ..
            }),
            InputFormat::Raw,
        ) if info.raw_cfa.is_some() => 3,
        (
            Some(RawMode::Develop {
                resolution:
                    crate::request::RawResolution::Cell | crate::request::RawResolution::Binned { .. },
                ..
            }),
            InputFormat::Raw,
        ) if info.raw_cfa.is_some() => 3,
        _ => info.channels,
    };
    // Under a plane inspection `pixel.channels` describes the plane.
    let channels = request.picture_channels().unwrap_or(default_channels);
    let colour_channels = crate::resize::colour_channels(channels);
    // A grey source expanded to colour (`Some(3)`/`Some(4)`) is three equal
    // channels, taken by the `Channels` step after the decode; a colour
    // source reduced to grey would need a luma choice, and is refused.
    let expand_grey = crate::resize::colour_channels(default_channels) == 1 && colour_channels == 3;
    if colour_channels != crate::resize::colour_channels(default_channels) && !expand_grey {
        return Err(not_lowered(
            "pixel.channels",
            "the graph keeps the source's colour channels — state as many (with or without alpha)",
        ));
    }
    let alpha = matches!(channels, 2 | 4);
    // Outside::Transparent makes the pixels with no picture transparent:
    // refused by the field that would add the alpha it needs.
    if !alpha
        && request.framing.as_ref().is_some_and(|f| {
            f.outside == Some(crate::framing::Outside::Transparent)
                && (f.rotate_degrees != 0.0
                    || f.transform.as_ref().is_some_and(|t| !t.is_identity()))
        })
    {
        return Err(not_lowered(
            "pixel.channels",
            "Outside::Transparent leaves canvas pixels with no picture transparent, which needs an alpha channel — state channels 2 or 4",
        ));
    }
    let hdr = || hdr_numbers(request);
    let work = hdr_float_work(request);

    // What the source's pixels are, and what the output is.
    let (colour, policy_out) = match &request.colour {
        ColourPolicy::Preserve => {
            // An applied gain map is HDR light (1.0 = the base's white):
            // the output signal is the applied rendition's HDR transfer at
            // `hdr`'s numbers, never the base file's SDR space.
            let applied = match &request.gain_map {
                Some(crate::gainmap::GainMapMode::Apply { signal, .. }) => Some(signal),
                _ => None,
            };
            let signal = match applied {
                Some(signal @ (ColourSpaceRef::Rec2100Pq | ColourSpaceRef::Rec2100Hlg)) => {
                    signal_of(
                        signal,
                        RenderingIntent::RelativeColorimetric,
                        false,
                        GamutMap::Clip,
                        hdr,
                        "gain_map.signal",
                    )?
                }
                Some(signal) => {
                    return Err(PixlError::invalid(
                        "gain_map.signal",
                        format!(
                            "the applied rendition is HDR and is described as Rec2100Pq or Rec2100Hlg, not {}",
                            signal.name()
                        ),
                    ));
                }
                None => match info.transfer {
                    SignalTransfer::Hlg | SignalTransfer::Pq => {
                        let transfer = if info.transfer == SignalTransfer::Hlg {
                            HdrTransfer::Hlg
                        } else {
                            HdrTransfer::Pq
                        };
                        reject_hdr_sink(request, "the source")?;
                        let (peak_nits, limit) = hdr_stay(request, info, transfer, work)?;
                        OutputSignal::Hdr {
                            transfer,
                            peak_nits,
                            limit,
                        }
                    }
                    SignalTransfer::Sdr => {
                        if request.hdr.is_some() {
                            return Err(PixlError::invalid(
                                "hdr",
                                format!(
                                    "HdrWorking only applies to a PQ or HLG source, and this one is {} — set hdr to None",
                                    info.colour
                                ),
                            ));
                        }
                        // A Scene develop's frame is linear PixlRGB itself
                        // (the RAW container states no colour, and the
                        // frame's samples are the working space's), so
                        // Preserve writes it as it stands — the same target
                        // `validate` refuses at 8 bits by `pixel.depth`.
                        if matches!(request.raw, Some(RawMode::Scene { .. }))
                            && matches!(request.input, InputFormat::Raw)
                        {
                            OutputSignal::Linear {
                                space: LinearSpace::PixlRgb,
                            }
                        } else {
                            OutputSignal::Sdr(SdrSignal {
                                space: SdrSpace::Source,
                                intent: RenderingIntent::RelativeColorimetric,
                                black_point_compensation: false,
                                gamut: GamutMap::Clip,
                            })
                        }
                    }
                },
            };
            let hlg_peak = request
                .hdr
                .as_ref()
                .map_or_else(|| info.peak_nits.unwrap_or(1000.0), |h| h.peak_nits);
            (embedded(info, hlg_peak), PolicyOut::Signal(signal))
        }
        ColourPolicy::Assign { to } => {
            // An HDR assignment stays HDR through the same numbers (and the
            // same sink refusal) as a preserved HDR source; a retag with no
            // float work is a copy and needs no `hdr` block.
            let stay = match to {
                ColourSpaceRef::Rec2100Pq => {
                    reject_hdr_sink(request, "assigning an HDR space")?;
                    Some(hdr_stay(request, info, HdrTransfer::Pq, work)?)
                }
                ColourSpaceRef::Rec2100Hlg => {
                    reject_hdr_sink(request, "assigning an HDR space")?;
                    Some(hdr_stay(request, info, HdrTransfer::Hlg, work)?)
                }
                _ => None,
            };
            let colour = match to {
                ColourSpaceRef::Rec2100Hlg => SourceColour::Hlg {
                    display_peak_nits: stay.map_or(1000.0, |(peak, _)| peak),
                },
                other => SourceColour::Stated {
                    space: other.clone(),
                },
            };
            (
                colour,
                PolicyOut::Signal(signal_of(
                    to,
                    RenderingIntent::RelativeColorimetric,
                    false,
                    GamutMap::Clip,
                    || {
                        stay.ok_or_else(|| {
                            PixlError::invariant(
                                "colour.to",
                                "an HDR assignment states its numbers",
                            )
                        })
                    },
                    "colour.to",
                )?),
            )
        }
        ColourPolicy::ConvertTo {
            to,
            intent,
            black_point_compensation,
            gamut,
        } => {
            // Converting *out* of PQ/HLG is tone mapping by another name:
            // refused, as it always was, rather than approximated.
            if info.transfer.is_hdr() {
                let name = if info.transfer == SignalTransfer::Hlg {
                    "HLG"
                } else {
                    "PQ"
                };
                return Err(PixlError::unsupported(
                    "hdr → sdr",
                    format!(
                        "the source uses {name}; a standard-dynamic-range output needs ColourPolicy::ToneMap, which names the operator and both peaks. Otherwise request an HDR-capable sink (JXL, AVIF, PNG), or assign an SDR colour space with ColourPolicy::Assign if the pixels are not really HDR."
                    ),
                ));
            }
            // The master's compression toward `to`'s primaries (the
            // `color/gamut` node below): it needs a colour picture and a
            // target with primaries, and measures the whole picture, which
            // a region does not show.
            if let ConvertGamut::Compress { reach } = gamut {
                if colour_channels != 3 || crate::color::hdr::primaries_of_space(to).is_none() {
                    return Err(PixlError::invalid(
                        "colour.gamut",
                        format!(
                            "{} {} has no primaries to compress towards — set colour.gamut to ConvertGamut::Clip",
                            if colour_channels == 3 {
                                "the target"
                            } else {
                                "a grey output in"
                            },
                            to.name()
                        ),
                    ));
                }
                if request.region.is_some()
                    && *reach == MasterReach::Measured
                    && !request.replaces_picture()
                {
                    return Err(PixlError::invalid(
                        "colour.gamut",
                        "a region shows part of the picture, so it cannot measure the picture's gamut reach — state it (MasterReach::Stated, the figure the full render's color/gamut node reported)",
                    ));
                }
            }
            (
                embedded(info, info.peak_nits.unwrap_or(1000.0)),
                PolicyOut::Signal(signal_of(
                    to,
                    *intent,
                    *black_point_compensation,
                    GamutMap::Clip,
                    hdr,
                    "colour.to",
                )?),
            )
        }
        ColourPolicy::ToneMap {
            to,
            operator,
            mode,
            source_peak,
            target_peak_nits,
            gamut,
            intent,
            black_point_compensation,
        } => {
            let source_peak_nits = match source_peak {
                Peak::Nits(n) => *n,
                Peak::FromFile => info.peak_nits.ok_or_else(|| {
                    PixlError::invalid(
                        "colour.source_peak",
                        "the file states no peak — state it in cd/m²",
                    )
                })?,
            };
            // A tone map needs an HDR source (or an applied gain map, whose
            // light is already linear HDR): an SDR source has nothing to
            // bring down.
            if info.transfer == SignalTransfer::Sdr && !request.applies_gain_map() {
                return Err(PixlError::invalid(
                    "colour",
                    format!(
                        "ToneMap needs a PQ or HLG source; this one is {} — use ConvertTo for an SDR source",
                        info.colour
                    ),
                ));
            }
            // An applied gain map already is the HDR rendition at the
            // caller's headroom (docs/engine/gain-maps.md): tone mapping it
            // into another HDR space would remaster it to a second peak —
            // Preserve writes it at its stated signal, ToneMap into SDR
            // takes it down. Refused by the target that names the clash.
            if request.applies_gain_map() && to.is_hdr() {
                return Err(PixlError::invalid(
                    "colour.to",
                    format!(
                        "ToneMap into {} beside an applied gain map remasters the rendition gain_map already made — use Preserve to write it at gain_map.signal, or ToneMap into an SDR space",
                        to.name()
                    ),
                ));
            }
            if *gamut == GamutMap::Compress
                && colour_channels == 3
                && crate::color::hdr::primaries_of_space(to).is_none()
            {
                return Err(PixlError::unsupported(
                    "gamut compression into this target",
                    format!(
                        "{} has no RGB primaries to compress towards — set colour.gamut to GamutMap::Clip",
                        to.name()
                    ),
                ));
            }
            // Into an HDR space this is a remaster: the operator brings the
            // source peak to the target peak, encoded at that peak with a
            // clip (the scaling from the target's white to the graph's 203
            // is the lowering's, at the node below).
            let signal = match to {
                ColourSpaceRef::Rec2100Pq => OutputSignal::Hdr {
                    transfer: HdrTransfer::Pq,
                    peak_nits: *target_peak_nits,
                    limit: HdrLimit::Clip,
                },
                ColourSpaceRef::Rec2100Hlg => OutputSignal::Hdr {
                    transfer: HdrTransfer::Hlg,
                    peak_nits: *target_peak_nits,
                    limit: HdrLimit::Clip,
                },
                _ => OutputSignal::Sdr(SdrSignal {
                    space: sdr_space(to, "colour.to")?,
                    intent: *intent,
                    black_point_compensation: *black_point_compensation,
                    gamut: *gamut,
                }),
            };
            (
                embedded(info, source_peak_nits),
                PolicyOut::ToneMap(
                    ToneMap {
                        operator: *operator,
                        mode: *mode,
                        source_peak_nits,
                        target_peak_nits: *target_peak_nits,
                    },
                    signal,
                ),
            )
        }
        ColourPolicy::Expand {
            to,
            operator,
            peak_nits,
            limit,
        } => (
            embedded(info, info.peak_nits.unwrap_or(1000.0)),
            PolicyOut::Expand(
                Expand {
                    operator: *operator,
                    peak_nits: *peak_nits,
                },
                PeakLimit {
                    peak_nits: *peak_nits,
                    limit: *limit,
                },
                // The limit is the node's above; what the encoder holds is
                // already held.
                signal_of(
                    to,
                    RenderingIntent::RelativeColorimetric,
                    false,
                    GamutMap::Clip,
                    || Ok((*peak_nits, HdrLimit::Clip)),
                    "colour.to",
                )?,
            ),
        ),
        ColourPolicy::Master {
            headroom,
            peak,
            ceiling,
            reach,
            look,
            float,
            companion,
        } => {
            if companion.is_some() {
                let refused = [
                    (
                        colour_channels == 1,
                        "a companion is a colour picture; the output is grey",
                    ),
                    (
                        request.inspect.is_some(),
                        "a companion is made beside a picture, not beside an inspection",
                    ),
                    (
                        matches!(request.encode, Encode::MasterCache { .. }),
                        "a master cache has no SDR rendition",
                    ),
                    (
                        request.region.is_some(),
                        "a region is a rectangle of the output, not of the companion — make the companion without a region",
                    ),
                ];
                if let Some((_, why)) = refused.iter().find(|(set, _)| *set) {
                    return Err(not_lowered("colour.companion", why));
                }
            }
            let float_sink = depth == Depth::F32;
            // The sink decides, as `master::output_for` did: a JPEG or AVIF
            // with headroom on is written as its SDR base beside the
            // master's own fitted gain map (`encode.gain_map` beside the
            // master is refused by `validate_master` — the map is the
            // master's, not the caller's); another HDR-capable sink takes
            // PQ; an SDR-only sink takes the base.
            let out = match (*headroom, float_sink, float) {
                (h, true, MasterFloat::ExtendedLinearDisplayP3) => {
                    MasterOut::LinearP3 { headroom: h }
                }
                (
                    false,
                    true | false,
                    MasterFloat::LinearPixlRgb | MasterFloat::ExtendedLinearDisplayP3,
                ) => MasterOut::Sdr,
                (true, true, MasterFloat::LinearPixlRgb) => MasterOut::Linear,
                (
                    true,
                    false,
                    MasterFloat::LinearPixlRgb | MasterFloat::ExtendedLinearDisplayP3,
                ) => match (&request.encode, caps.hdr_capable) {
                    (Encode::Jpeg { .. } | Encode::Avif { .. }, _) => MasterOut::BaseAndMap,
                    (_, true) => MasterOut::Pq,
                    (_, false) => MasterOut::Sdr,
                },
            };
            // A region shows part of the picture, so a measured reach is
            // refused where the gamut step runs on it (every way out but
            // the float PixlRGB one, on a colour picture that is not an
            // inspection plane): state the preview's reach, as its peak.
            let gamut_runs = !matches!(out, MasterOut::Linear)
                && colour_channels == 3
                && !request.replaces_picture();
            if request.region.is_some() && *reach == MasterReach::Measured && gamut_runs {
                return Err(PixlError::invalid(
                    "colour.reach",
                    "a region shows part of the picture, so it cannot measure the picture's gamut reach — state it (MasterReach::Stated, the preview's figure)",
                ));
            }
            // The master's fitted map (Pass 90): full size, three channels
            // (one for grey), gamma 1, offsets 1/64, the encode's quality.
            // Its ceiling is stated when the policy states it; under
            // `Ceiling::Peak` it is the alternate's own headroom, which
            // `EncodeGainMapFile` reads from the image.
            let map = match out {
                MasterOut::BaseAndMap => {
                    let quality = match &request.encode {
                        Encode::Jpeg { quality, .. } | Encode::Avif { quality, .. } => *quality,
                        encode => {
                            return Err(PixlError::invariant(
                                "encode",
                                format!("{encode:?} is not a gain-map sink"),
                            ));
                        }
                    };
                    let ceiling_nits = match (ceiling, peak) {
                        (Some(Ceiling::Nits(n)), _) => Some(*n),
                        (Some(c @ Ceiling::Display { .. }), _) => {
                            Some(master::ceiling_nits(*c, master::WHITE_NITS))
                        }
                        (Some(Ceiling::Peak), MasterPeak::Nits(n)) => {
                            Some(master::ceiling_nits(Ceiling::Peak, *n))
                        }
                        _ => None,
                    };
                    Some(GainMapSpec {
                        scale: 1,
                        channels: if colour_channels == 1 { 1 } else { 3 },
                        quality,
                        gamma: 1.0,
                        offset_sdr: 1.0 / 64.0,
                        offset_hdr: 1.0 / 64.0,
                        range:
                            crate::graph::nodes::pipeline::encode_gain_map_file::MapRange::Fitted {
                                ceiling_nits,
                            },
                        hdr_capacity_min: 0.0,
                    })
                }
                _ => None,
            };
            (
                // The master reads an HLG source for the nominal 1000 cd/m²
                // display, as its ingest always did. An untagged SDR source
                // enters by the documented resolution order (docs/engine/
                // colour.md: ICC → CICP → the format's default, reported
                // Assumed): a master cache can only be made under this
                // policy, which refuses Assign, so the stated default is
                // the only way an untagged source can be cached at all.
                if !info.has_icc
                    && !info.has_cicp
                    && info.transfer == SignalTransfer::Sdr
                    && info.input != InputFormat::Raw
                {
                    SourceColour::Stated {
                        space: crate::color::apply::fallback_for(info.input),
                    }
                } else {
                    embedded(info, 1000.0)
                },
                PolicyOut::Master {
                    peak: *peak,
                    ceiling: ceiling.filter(|_| *headroom),
                    reach: *reach,
                    look: *look,
                    out,
                    companion: *companion,
                    map,
                },
            )
        }
    };

    // What the policy's picture is, for the checks that need the source:
    // whether it is an HDR picture at all (an SDR rendition or a headroom
    // inspection needs one), and whether this conversion computes its HDR
    // samples (an `hdr` block on a staying-HDR policy, an expansion, a
    // remaster, a master's PQ way out) or narrows a deeper source — the
    // two that are never written at 8 bits.
    let applied_gain_map = matches!(
        request.gain_map,
        Some(crate::gainmap::GainMapMode::Apply { .. })
    );
    let (hdr_picture, hdr_computed) = match &policy_out {
        PolicyOut::Signal(s) => (
            matches!(s, OutputSignal::Hdr { .. }),
            matches!(s, OutputSignal::Hdr { .. }) && request.hdr.is_some(),
        ),
        PolicyOut::ToneMap(_, s) => (
            matches!(s, OutputSignal::Hdr { .. }),
            matches!(s, OutputSignal::Hdr { .. }),
        ),
        PolicyOut::Expand(..) => (true, true),
        PolicyOut::Master { out, .. } => {
            (matches!(out, MasterOut::Pq), matches!(out, MasterOut::Pq))
        }
    };
    let hdr_master = hdr_picture
        || (applied_gain_map && matches!(request.colour, ColourPolicy::Preserve))
        || matches!(
            request.colour,
            ColourPolicy::Expand { .. } | ColourPolicy::Master { .. }
        );
    if depth == Depth::Eight
        && hdr_picture
        && request.sdr.is_none()
        && !request.replaces_picture()
        && (hdr_computed || info.depth != Depth::Eight)
    {
        return Err(PixlError::invalid(
            "depth",
            "8 bits band visibly across a PQ or HLG range — set Depth::Sixteen",
        ));
    }
    if request.sdr.is_some() && !hdr_master {
        return Err(PixlError::invalid(
            "sdr",
            "sdr renders an HDR master, and this conversion has none: the source is not PQ/HLG kept HDR, expanded or remastered — use ColourPolicy::Expand to make one from an SDR source, or hdr with Preserve on a PQ/HLG one",
        ));
    }
    if matches!(request.inspect, Some(Inspect::Headroom { .. })) && !hdr_master {
        return Err(PixlError::invalid(
            "inspect",
            "Inspect::Headroom measures PQ/HLG pixels, and this conversion has none: the source is not PQ/HLG kept HDR, expanded or remastered — use Preserve or an HDR Assign of a PQ/HLG source with hdr, Expand, or a ToneMap into Rec2100Pq/Rec2100Hlg",
        ));
    }

    // The source.
    let (reconstruct, models): (_, &[EnhanceStep]) = match request.enhance.as_deref() {
        None => (None, &[]),
        Some([EnhanceStep::JpegReconstruct(step), rest @ ..]) => (Some(*step), rest),
        Some(all) => (None, all),
    };
    let scale = match request.decode_reduce {
        Some(reduce) => DecodeScale::Reduced { reduce },
        None => DecodeScale::Full,
    };
    // The master reads a gain-map file itself, applied at its own
    // alternate headroom (`validate_master` refuses `gain_map` beside
    // it): a map stating none is refused, never guessed at.
    let master_gain_map = match (&request.colour, &info.gain_map) {
        (ColourPolicy::Master { .. }, Some(gm)) => Some(SourceGainMap::Apply {
            headroom_stops: gm.alternate_headroom_stops.ok_or_else(|| {
                PixlError::unsupported(
                    "master of a gain-map file",
                    "the file's gain map states no alternate headroom to apply it at — read it with GainMapMode::Apply stating a display headroom",
                )
            })?,
        }),
        _ => None,
    };
    // The plain decode's uid and description, for the sink's direct
    // integer move: usable only while `cur` is still that node, which
    // every step below replaces — so at the sink, `cur` being this uid
    // is exactly "no node changed a sample".
    let mut direct_candidate: Option<(Uid, DirectSource)> = None;
    let mut cur = match (&request.raw, request.input, reconstruct) {
        (None, InputFormat::Jpeg, Some(step)) => {
            // The coefficients rebuild the base alone, so the request is
            // held to the file's gain map here as `gain_map_of` holds a
            // decode to it (`Apply` beside `enhance` is already refused).
            match (&info.gain_map, &request.gain_map) {
                (Some(_), _) if matches!(request.colour, ColourPolicy::Master { .. }) => {
                    return Err(PixlError::invalid(
                        "enhance[0]",
                        "this file carries a gain map, which the master applies, and JpegReconstruct rebuilds the base alone — drop the step",
                    ));
                }
                (Some(_), None) => {
                    return Err(PixlError::invalid(
                        "gain_map",
                        "this file carries a gain map, so it has two renditions, and JpegReconstruct rebuilds the base alone — set gain_map to GainMapMode::Base",
                    ));
                }
                (None, Some(_)) => {
                    return Err(PixlError::invalid(
                        "gain_map",
                        "this file carries no gain map — set gain_map to None",
                    ));
                }
                (Some(_), Some(_)) | (None, None) => {}
            }
            b.add(
                "source",
                NodeKind::JpegReconstruct(JpegReconstruct {
                    source: file.clone(),
                    colour: colour.clone(),
                    step,
                }),
                &[],
                Vec::new(),
            )
        }
        // A render from a master cache states the original's raw mode and
        // JPEG reconstruction (`validate` admits both there) but runs
        // neither: the cache holds the frame, so they are dropped here,
        // with orientation, the models and the lens below. The source
        // holds each to what made the cache.
        (_, InputFormat::MasterCache, _) => b.add(
            "source",
            NodeKind::MasterCacheSource(MasterCacheSource {
                source: file.clone(),
                key: format!("{namespace:?}"),
                settings: crate::master_cache::settings(request),
            }),
            &[],
            Vec::new(),
        ),
        (_, _, Some(_)) => {
            return Err(PixlError::invalid(
                "enhance[0]",
                "JpegReconstruct reads a JPEG",
            ));
        }
        (Some(RawMode::EmbeddedPreview), InputFormat::Raw, None) => b.add(
            "source",
            NodeKind::RawEmbeddedPreview(RawEmbeddedPreview {
                source: file.clone(),
                colour: colour.clone(),
                scale,
            }),
            &[],
            Vec::new(),
        ),
        (
            Some(RawMode::Develop {
                scaling,
                demosaic,
                white_balance,
                calibrate,
                srgb_gamma,
                crop,
                resolution,
                colour: camera,
                dng_opcodes,
            }),
            InputFormat::Raw,
            None,
        ) => {
            let mosaic = b.add(
                "raw/decode",
                NodeKind::RawDecode(RawDecode {
                    source: file.clone(),
                    dng_opcodes: *dng_opcodes,
                    frame: RawFrame {
                        crop: *crop,
                        resolution: *resolution,
                        upright: true,
                    },
                }),
                &[],
                Vec::new(),
            );
            b.add(
                "raw/develop",
                NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Clamped {
                        scaling: *scaling,
                        demosaic: *demosaic,
                        white_balance: *white_balance,
                        calibrate: *calibrate,
                        srgb_gamma: *srgb_gamma,
                        colour: camera.clone(),
                    },
                    colour: colour.clone(),
                }),
                &[("mosaic", mosaic)],
                Vec::new(),
            )
        }
        (
            Some(RawMode::Scene {
                white_balance,
                highlights,
                crop,
                denoise,
                resolution,
                colour: camera,
                dng_opcodes,
                mosaic_denoise,
                demosaic,
            }),
            InputFormat::Raw,
            None,
        ) => {
            let mosaic = b.add(
                "raw/decode",
                NodeKind::RawDecode(RawDecode {
                    source: file.clone(),
                    dng_opcodes: *dng_opcodes,
                    frame: RawFrame {
                        crop: *crop,
                        resolution: *resolution,
                        upright: true,
                    },
                }),
                &[],
                Vec::new(),
            );
            let mosaic = match mosaic_denoise {
                Some(md) => b.add(
                    "raw/mosaic_denoise",
                    NodeKind::MosaicDenoise(MosaicDenoise {
                        denoise: md.clone(),
                    }),
                    &[("mosaic", mosaic)],
                    Vec::new(),
                ),
                None => mosaic,
            };
            b.add(
                "raw/develop",
                NodeKind::RawDevelop(RawDevelop {
                    mode: RawDevelopMode::Scene {
                        white_balance: *white_balance,
                        highlights: *highlights,
                        denoise: *denoise,
                        colour: match camera {
                            // The tone curve is a node of its own, on the
                            // master.
                            CameraColour::Dcp(d) => CameraColour::Dcp(Box::new(DcpProfile {
                                tone_curve: None,
                                ..DcpProfile::clone(d)
                            })),
                            CameraColour::Container
                            | CameraColour::Stated(_)
                            | CameraColour::Pixl { .. } => camera.clone(),
                        },
                        demosaic: demosaic.clone(),
                    },
                    colour: colour.clone(),
                }),
                &[("mosaic", mosaic)],
                Vec::new(),
            )
        }
        (Some(_), _, None) => {
            return Err(PixlError::invalid(
                "raw",
                "a RAW mode reads InputFormat::Raw",
            ));
        }
        (None, InputFormat::Raw, None) => {
            return Err(PixlError::invalid("raw", "a RAW source needs its mode"));
        }
        (None, input, None) => {
            let u = b.add(
                "source",
                NodeKind::DecodeFile(DecodeFile {
                    source: file.clone(),
                    input,
                    colour: colour.clone(),
                    gain_map: request
                        .gain_map
                        .as_ref()
                        .map(|m| match m {
                            crate::gainmap::GainMapMode::Base => SourceGainMap::Base,
                            crate::gainmap::GainMapMode::Apply { headroom_stops, .. } => {
                                SourceGainMap::Apply {
                                    headroom_stops: *headroom_stops,
                                }
                            }
                        })
                        .or(master_gain_map),
                    scale,
                }),
                &[],
                Vec::new(),
            );
            // The move's intent and black-point setting, from the one
            // policy: an SDR signal carries the pair, a linear signal
            // does not, so a `ConvertTo`'s pair is carried here for it
            // (Pass 110's direct transform runs at the caller's intent
            // and black-point setting into a linear destination too).
            let (intent, black_point_compensation) = match &policy_out {
                PolicyOut::Signal(OutputSignal::Sdr(s)) => (s.intent, s.black_point_compensation),
                _ => match &request.colour {
                    ColourPolicy::ConvertTo {
                        intent,
                        black_point_compensation,
                        ..
                    } => (*intent, *black_point_compensation),
                    _ => (RenderingIntent::RelativeColorimetric, false),
                },
            };
            direct_candidate = Some((
                u,
                DirectSource {
                    source: file.clone(),
                    input,
                    colour: colour.clone(),
                    intent,
                    black_point_compensation,
                },
            ));
            u
        }
    };
    let metadata = b.add(
        "metadata",
        NodeKind::SourceMetadata(SourceMetadata {
            source: file.clone(),
            input: request.input,
        }),
        &[],
        Vec::new(),
    );

    // A grey source asked for in colour: three equal channels from here on
    // (the channel step of the old float pass, where `pixel.channels`
    // expands a grey frame as it enters).
    if expand_grey {
        cur = step(
            &mut b,
            "channels",
            NodeKind::Channels(Channels {
                channels: colour_channels,
            }),
            cur,
        );
    }

    // Orientation is exact and happens straight after decode, before the
    // enhance chain, lens, retouch and grade; framing's straighten and crop
    // happen after the grade. A render from a master cache resumes past
    // all three (they are in the cached frame), so they are not run again.
    let from_cache = request.input == InputFormat::MasterCache;
    let mut oriented_early = false;
    if let Some(framing) = request.framing.as_ref().filter(|_| !from_cache)
        && framing.orientation != crate::framing::Orientation::Normal
    {
        oriented_early = true;
        cur = step(
            &mut b,
            "orientation",
            NodeKind::Framing(Framing {
                framing: crate::framing::Framing {
                    orientation: framing.orientation,
                    rotate_degrees: 0.0,
                    rotate_resampler: framing.rotate_resampler,
                    crop: None,
                    transform: None,
                    outside: None,
                },
                exif_orientation_reset: sink_resets_exif && exif_tagged,
            }),
            cur,
        );
    }

    // The enhance chain's models, then optics, then retouching.
    if !from_cache && !models.is_empty() {
        cur = step(
            &mut b,
            "enhance",
            NodeKind::Enhance(Enhance {
                steps: models.to_vec(),
            }),
            cur,
        );
    }
    if let Some(lens) = request.lens.as_ref().filter(|_| !from_cache) {
        cur = step(
            &mut b,
            "lens",
            NodeKind::LensCorrection(LensCorrection {
                lens: lens.clone(),
                channels: colour_channels,
            }),
            cur,
        );
    }
    // The master cache's seam: after the decode (a gain map applied), the
    // orientation, the enhance chain and the lens; before retouching and
    // everything else the render adds. `Encode::MasterCache` taps the
    // picture here.
    let seam = cur;
    if let Some(retouch) = &request.retouch {
        cur = step(
            &mut b,
            "retouch",
            NodeKind::Retouch(Retouch {
                retouch: retouch.clone(),
                channels: colour_channels,
            }),
            cur,
        );
    }
    // The policy's operator, and the master's look.
    let signal = match &policy_out {
        PolicyOut::Signal(s) => Some(s.clone()),
        PolicyOut::ToneMap(t, s) => {
            cur = step(&mut b, "color/tone_map", NodeKind::ToneMap(t.clone()), cur);
            // A remaster's white is its target peak; the HDR egress reads
            // 1.0 as the graph's 203 cd/m², so scale the remastered picture
            // between the two whites (a no-op at 203, the usual target).
            if matches!(s, OutputSignal::Hdr { .. }) && t.target_peak_nits != master::WHITE_NITS {
                cur = step(
                    &mut b,
                    "color/tone_map/white",
                    NodeKind::GradeOps(GradeOps {
                        space: GradeSpace::LinearWorking,
                        ops: vec![GradeOp::Primary(Primary {
                            exposure: (t.target_peak_nits / master::WHITE_NITS).log2(),
                            ..Primary::IDENTITY
                        })],
                    }),
                    cur,
                );
                // Above 203 the remaster is an HDR picture: its headroom is
                // stated for every node after it (a blend, a measurement).
                if t.target_peak_nits > master::WHITE_NITS {
                    cur = step(
                        &mut b,
                        "color/tone_map/headroom",
                        NodeKind::PeakLimit(PeakLimit {
                            peak_nits: t.target_peak_nits,
                            limit: HdrLimit::Clip,
                        }),
                        cur,
                    );
                }
            }
            Some(s.clone())
        }
        PolicyOut::Expand(e, _, s) => {
            cur = step(&mut b, "color/expand", NodeKind::Expand(e.clone()), cur);
            Some(s.clone())
        }
        PolicyOut::Master { look, .. } => {
            match look {
                RawLook::Pixl { version } => {
                    cur = step(
                        &mut b,
                        "color/look",
                        NodeKind::MasterLook(MasterLook {
                            look: MasterLookKind::Pixl { version: *version },
                        }),
                        cur,
                    );
                }
                RawLook::Colorimetric => {}
            }
            // The profile's curve runs after the seam, so a render from a
            // cache runs it too.
            if let Some(RawMode::Scene {
                colour: CameraColour::Dcp(d),
                ..
            }) = request.raw.as_ref()
                && let Some(points) = &d.tone_curve
            {
                cur = step(
                    &mut b,
                    "color/profile_tone",
                    NodeKind::MasterLook(MasterLook {
                        look: MasterLookKind::ProfileTone {
                            points: points.clone(),
                        },
                    }),
                    cur,
                );
            }
            None
        }
    };

    // The grade, with each layer's mask kept for an inspection.
    let mut outputs = vec![FILE_OUTPUT.to_string()];
    let mut extra: Vec<(&str, Uid)> = Vec::new();
    if let Some(Inspect::GradeInput) = &request.inspect {
        extra.push((INSPECT_OUTPUT, cur));
    }
    // The master's guard runs after every grade stage and every layer's
    // composite (grey has no chromaticity to guard).
    let guarded = matches!(policy_out, PolicyOut::Master { .. }) && colour_channels == 3;
    let mut layer_masks: Vec<Option<Uid>> = Vec::new();
    let mut layers: Vec<(Uid, Vec<GradeStage>)> = Vec::new();
    if let Some(grade) = &request.grade {
        for (l, layer) in grade.layers.iter().enumerate() {
            layers.push((cur, layer.stages.clone()));
            let path = format!("grade/layers/{l}");
            // A layer's mask is lowered even when the layer is off: an
            // inspection of it evaluates the mask for the plane alone,
            // and an uninspected off layer's plane is never reached.
            let plane = match &layer.mask {
                Some(mask) => Some(
                    mask_to_nodes(mask, Uid::derive(namespace, &path), cur, b.nodes_mut())
                        .map_err(|e| {
                            crate::graph::nodes::pipeline::renamed(
                                e,
                                "mask",
                                &format!("grade.layers[{l}].mask"),
                            )
                        })?,
                ),
                None => None,
            };
            layer_masks.push(plane);
            if !layer.enabled {
                continue;
            }
            let mut staged = cur;
            for (s, stage) in layer.stages.iter().enumerate() {
                let given = staged;
                staged = stage_nodes(&mut b, namespace, &path, l, s, stage, staged)?;
                if guarded {
                    staged = guard_node(&mut b, &format!("{path}/stages/{s}"), given, staged);
                }
            }
            let plain = layer.opacity == 1.0 && layer.blend == Blend::NORMAL;
            let mix = LayerMix {
                blend: layer.blend.clone(),
                opacity: layer.opacity,
            };
            let under = cur;
            cur = match (plane, plain) {
                (None, true) => staged,
                (None, false) => b.add(
                    &format!("{path}/composite"),
                    NodeKind::LayerMix(mix),
                    &[("under", cur), ("over", staged)],
                    Vec::new(),
                ),
                (Some(plane), true | false) => b.add(
                    &format!("{path}/composite"),
                    NodeKind::LayerMix(mix),
                    &[("under", cur), ("over", staged), ("mask", plane)],
                    Vec::new(),
                ),
            };
            // A composite pushes out of what the layer was given.
            if guarded && !(plane.is_none() && plain) {
                cur = guard_node(&mut b, &path, under, cur);
            }
        }
    }

    let graded = cur;

    // `Inspect::Beside`'s plane, as an image to frame and resize.
    let mut beside = match &request.inspect {
        Some(Inspect::Beside { mask, depth }) => {
            if *depth != Depth::F32 {
                return Err(not_lowered(
                    "inspect.depth",
                    "the graph hands the plane back as floats — state Depth::F32",
                ));
            }
            let plane = layer_plane(&mut b, *mask, &layers, &layer_masks, "beside/plane")?;
            Some(b.add(
                "beside/image",
                NodeKind::PlaneImage(PlaneImage {}),
                &[("plane", plane)],
                Vec::new(),
            ))
        }
        None
        | Some(
            Inspect::LayerMask { .. }
            | Inspect::GroupMask { .. }
            | Inspect::QualifierKey { .. }
            | Inspect::Headroom { .. }
            | Inspect::GradeInput
            | Inspect::GamutWarning { .. },
        ) => None,
    };

    // A mask inspection's plane, as an image whenever the picture is
    // framed (past its orientation, already applied above) or resized:
    // it then travels through the same geometry and comes back as a
    // plane, framed, resized and cut like the picture.
    let late_framing_moves = request
        .framing
        .as_ref()
        .is_some_and(|f| f.rotate_degrees != 0.0 || f.transform.is_some() || f.crop.is_some());
    let has_geometry = late_framing_moves || !matches!(request.resize, Resize::None);
    let mut inspect_img: Option<Uid> = None;
    if has_geometry
        && let Some((probe, false)) = request.inspect.as_ref().and_then(|i| i.mask_probe())
    {
        let plane = layer_plane(&mut b, probe, &layers, &layer_masks, "inspect/plane")?;
        inspect_img = Some(b.add(
            "inspect/image",
            NodeKind::PlaneImage(PlaneImage {}),
            &[("plane", plane)],
            Vec::new(),
        ));
    }

    // Framing, size, output sharpening.
    if let Some(framing) = &request.framing {
        let mut late = *framing;
        late.orientation = crate::framing::Orientation::Normal;
        // Said whenever the sink rewrites the tag, moved pixels or not
        // (the turn's own node says it when there is one).
        let reset = sink_resets_exif && exif_tagged && !oriented_early;
        geometry(
            &mut b,
            "framing",
            NodeKind::Framing(Framing {
                framing: late,
                exif_orientation_reset: reset,
            }),
            &mut cur,
            &mut [&mut beside, &mut inspect_img],
        );
    }
    // The framed extent a region is of, planned on the graph built so
    // far: the region must fit it, and a resize scales it (and the
    // region with it) into the final output.
    // A `Scale` resize is of this framed extent too, always planned: a
    // reduced or cropped decode, a preview or a model step all make a frame
    // the source's header does not state.
    let framed_extent: Option<Rect> =
        if region_rect.is_some() || matches!(request.resize, Resize::Scale { .. }) {
            let field = if region_rect.is_some() {
                "region"
            } else {
                "resize"
            };
            Some(extent_so_far(&mut b, cur, &files, &stills, field)?)
        } else {
            None
        };
    if let (Some(region), Some(extent)) = (region_rect, framed_extent)
        && (region.x < extent.x
            || region.y < extent.y
            || region.right() > extent.right()
            || region.bottom() > extent.bottom())
    {
        return Err(not_lowered(
            "region",
            &format!(
                "the region {region:?} is of the framed output, {extent:?} — move or shrink it inside the frame"
            ),
        ));
    }
    match request.resize {
        Resize::None => {}
        Resize::Exact { width, height } => {
            geometry(
                &mut b,
                "resize",
                NodeKind::Resample(Resample {
                    width,
                    height,
                    resampler: request.resampler,
                }),
                &mut cur,
                &mut [&mut beside, &mut inspect_img],
            );
            if let (Some(region), Some(extent)) = (region_rect, framed_extent) {
                roi = Some(scaled_region(
                    region,
                    extent,
                    f64::from(width) / f64::from(extent.width.max(1)),
                    f64::from(height) / f64::from(extent.height.max(1)),
                    (width, height),
                ));
            }
        }
        Resize::Scale { factor } => {
            // The factor is of the framed extent planned above, after
            // framing, a lens or an upscale alike.
            let Some(frame) = framed_extent else {
                return Err(PixlError::invariant("resize", "a factor has no frame"));
            };
            let (w, h) =
                crate::resize::target_size_for(frame.width, frame.height, Resize::Scale { factor })
                    .ok_or_else(|| PixlError::invariant("resize", "a factor makes a size"))?;
            geometry(
                &mut b,
                "resize",
                NodeKind::Resample(Resample {
                    width: w,
                    height: h,
                    resampler: request.resampler,
                }),
                &mut cur,
                &mut [&mut beside, &mut inspect_img],
            );
            if let (Some(region), Some(extent)) = (region_rect, framed_extent) {
                roi = Some(scaled_region(
                    region,
                    extent,
                    f64::from(factor),
                    f64::from(factor),
                    (w, h),
                ));
            }
        }
    }
    if let Some(p) = beside {
        // The beside plane is the inspection's plane as an image: back
        // through `LumaToPlane` it is clamped to 0..=1 like every plane,
        // so a resample's ringing overshoot (a Lanczos lobe past the
        // range) does not leave the beside plane outside the range the
        // matching inspection stays in.
        let plane = step(
            &mut b,
            "beside/luma",
            NodeKind::LumaToPlane(LumaToPlane {}),
            p,
        );
        let img = b.add(
            "beside/plane-image",
            NodeKind::PlaneImage(PlaneImage {}),
            &[("plane", plane)],
            Vec::new(),
        );
        extra.push((BESIDE_OUTPUT, img));
    }
    if let Some(os) = &request.output_sharpen {
        cur = step(
            &mut b,
            "output_sharpen",
            NodeKind::GradeOps(GradeOps {
                space: os.space.clone(),
                ops: vec![GradeOp::Sharpen(os.sharpen)],
            }),
            cur,
        );
    }
    if let Some(overlays) = &request.overlays {
        let frame = extent_so_far(&mut b, cur, &files, &stills, "overlays")?;
        for (i, o) in overlays.iter().enumerate() {
            let cap = Cap::new(request.limits.as_ref(), "overlays");
            cur = overlay(&mut b, o, i, frame, cur, &mut stills, cap)?;
        }
    }
    // The peak limit of an expansion, on the final pixels.
    if let PolicyOut::Expand(_, limit, _) = &policy_out {
        cur = step(
            &mut b,
            "color/peak_limit",
            NodeKind::PeakLimit(limit.clone()),
            cur,
        );
    }
    if let Some(m) = request
        .measure
        .as_ref()
        .filter(|m| m.at == MeasureAt::Working)
    {
        let node = Measure {
            measure: m.clone(),
            signal: None,
        };
        let measured = step(&mut b, "measure", NodeKind::Measure(node), cur);
        extra.push((MEASURE_OUTPUT, measured));
    }

    // ConvertTo's compression: the master's, toward the target's primaries
    // (checked at the policy). An inspection plane is not the picture.
    if let ColourPolicy::ConvertTo {
        to,
        gamut: ConvertGamut::Compress { reach },
        ..
    } = &request.colour
        && !request.replaces_picture()
    {
        let primaries = crate::color::hdr::primaries_of_space(to).ok_or_else(|| {
            PixlError::invariant("colour.gamut", "the policy checked the target's primaries")
        })?;
        cur = step(
            &mut b,
            "color/gamut",
            NodeKind::GamutCompression(GamutCompression {
                target: GamutCompressionTarget::Stated { primaries },
                reach: *reach,
            }),
            cur,
        );
    }

    // The master's way out: the ceiling, then by the sink.
    let mut alternate = None;
    let signal = match (signal, &policy_out) {
        (Some(s), _) => s,
        (
            None,
            PolicyOut::Master {
                peak,
                ceiling,
                reach,
                out,
                companion,
                ..
            },
        ) => {
            let rolled_from = match (peak, ceiling) {
                (MasterPeak::Nits(n), Some(c)) => {
                    MasterPeak::Nits(n.min(master::ceiling_nits(*c, *n)))
                }
                (MasterPeak::Nits(_) | MasterPeak::Measured, None)
                | (MasterPeak::Measured, Some(_)) => *peak,
            };
            if let Some(c) = ceiling {
                cur = step(
                    &mut b,
                    "color/ceiling",
                    NodeKind::HeadroomCeiling(HeadroomCeiling {
                        peak: *peak,
                        ceiling: *c,
                    }),
                    cur,
                );
            }
            let to_white = |b: &mut LowerBuilder, cur: Uid| {
                step(
                    b,
                    "color/display_tone_map",
                    NodeKind::DisplayToneMap(DisplayToneMap { peak: rolled_from }),
                    cur,
                )
            };
            let gamut = |b: &mut LowerBuilder, target, cur: Uid| {
                b.add(
                    "color/gamut",
                    NodeKind::GamutCompression(GamutCompression {
                        target,
                        reach: *reach,
                    }),
                    &[("image", cur)],
                    Vec::new(),
                )
            };
            let p3 = OutputSignal::Sdr(SdrSignal {
                space: SdrSpace::DisplayP3,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
                gamut: GamutMap::Clip,
            });
            // The SDR companion: the held master at its own size, then to
            // white and into Display P3, 8 bits.
            if let Some(c) = companion {
                let frame = extent_so_far(&mut b, cur, &files, &stills, "colour.companion")?;
                let long = frame.width.max(frame.height);
                let side = |n: u32| {
                    let s = f64::from(c.longest_side) / f64::from(long);
                    ((f64::from(n) * s).round().max(1.0)) as u32
                };
                let mut small = cur;
                if c.longest_side < long {
                    small = step(
                        &mut b,
                        "companion/resize",
                        NodeKind::Resample(Resample {
                            width: side(frame.width),
                            height: side(frame.height),
                            resampler: c.resampler,
                        }),
                        small,
                    );
                }
                small = step(
                    &mut b,
                    "companion/display_tone_map",
                    NodeKind::DisplayToneMap(DisplayToneMap { peak: rolled_from }),
                    small,
                );
                small = step(
                    &mut b,
                    "companion/gamut",
                    NodeKind::GamutCompression(GamutCompression {
                        target: GamutCompressionTarget::DisplayP3,
                        reach: *reach,
                    }),
                    small,
                );
                let sink = b.add(
                    "companion/sink",
                    NodeKind::EncodeFile(EncodeFile {
                        encode: Encode::Pixels {
                            sample: PixelSample::U8,
                        },
                        direct: None,
                        signal: p3.clone(),
                        depth: Depth::Eight,
                        dither: request.dither,
                        alpha,
                        metadata: request.metadata,
                        reset_exif_orientation: sink_resets_exif,
                    }),
                    &[("image", small), ("metadata", metadata)],
                    Vec::new(),
                );
                extra.push((COMPANION_OUTPUT, sink));
            }
            match out {
                MasterOut::Sdr => {
                    cur = to_white(&mut b, cur);
                    cur = gamut(&mut b, GamutCompressionTarget::DisplayP3, cur);
                    p3
                }
                MasterOut::BaseAndMap => {
                    alternate = Some(cur);
                    cur = to_white(&mut b, cur);
                    cur = gamut(&mut b, GamutCompressionTarget::DisplayP3, cur);
                    p3
                }
                MasterOut::Pq => {
                    cur = gamut(&mut b, GamutCompressionTarget::Rec2020, cur);
                    OutputSignal::Hdr {
                        transfer: HdrTransfer::Pq,
                        peak_nits: master::MAX_NITS,
                        limit: HdrLimit::Clip,
                    }
                }
                MasterOut::Linear => OutputSignal::Linear {
                    space: LinearSpace::PixlRgb,
                },
                MasterOut::LinearP3 { headroom } => {
                    if !headroom {
                        cur = to_white(&mut b, cur);
                    }
                    cur = gamut(&mut b, GamutCompressionTarget::DisplayP3, cur);
                    OutputSignal::Linear {
                        space: LinearSpace::DisplayP3,
                    }
                }
            }
        }
        (None, PolicyOut::Signal(_) | PolicyOut::ToneMap(..) | PolicyOut::Expand(..)) => {
            return Err(PixlError::invariant(
                "colour",
                "every policy but Master states its signal",
            ));
        }
    };

    // An SDR rendition of the HDR picture: the file is the rendition, and
    // a gain map's alternate the HDR picture.
    let signal = match &request.sdr {
        None => signal,
        Some(sdr) => {
            alternate = Some(cur);
            cur = step(
                &mut b,
                "sdr/tone_map",
                NodeKind::ToneMap(ToneMap {
                    operator: sdr.operator,
                    mode: sdr.mode,
                    source_peak_nits: sdr.source_peak_nits,
                    target_peak_nits: sdr.target_peak_nits,
                }),
                cur,
            );
            if let Some(grade) = &sdr.grade {
                // A layer that is off, or at opacity 0, does not run, as in
                // the grade itself.
                let runs = |l: &GradeLayer| l.enabled && l.opacity > 0.0;
                for (l, layer) in grade.layers.iter().enumerate().filter(|(_, l)| runs(l)) {
                    for (s, stage) in layer.stages.iter().enumerate() {
                        if layer.mask.is_some()
                            || layer.opacity != 1.0
                            || layer.blend != Blend::NORMAL
                        {
                            return Err(not_lowered(
                                &format!("sdr.grade.layers[{l}]"),
                                "an SDR rendition's look is lowered as plain stages — no mask, opacity 1, Normal",
                            ));
                        }
                        cur = step(
                            &mut b,
                            &format!("sdr/grade/layers/{l}/stages/{s}"),
                            NodeKind::GradeOps(GradeOps {
                                space: stage.space.clone(),
                                ops: stage.ops.clone(),
                            }),
                            cur,
                        );
                    }
                }
            }
            OutputSignal::Sdr(SdrSignal {
                space: sdr_space(&sdr.to, "sdr.to")?,
                intent: sdr.intent,
                black_point_compensation: sdr.black_point_compensation,
                gamut: sdr.gamut,
            })
        }
    };

    // Inspection planes, on the picture the sink receives.
    match &request.inspect {
        None | Some(Inspect::GradeInput) => {}
        Some(Inspect::Headroom { stops }) => {
            let at = alternate.unwrap_or(cur);
            let plane = step(
                &mut b,
                "inspect",
                NodeKind::InspectPlane(InspectPlane {
                    inspect: InspectKind::Headroom { stops: *stops },
                }),
                at,
            );
            extra.push((INSPECT_OUTPUT, plane));
        }
        Some(Inspect::GamutWarning {
            to,
            intent,
            black_point_compensation,
            scale,
        }) => {
            let plane = step(
                &mut b,
                "inspect",
                NodeKind::InspectPlane(InspectPlane {
                    inspect: InspectKind::GamutWarning {
                        to: to.clone(),
                        intent: *intent,
                        black_point_compensation: *black_point_compensation,
                        scale: *scale,
                    },
                }),
                cur,
            );
            extra.push((INSPECT_OUTPUT, plane));
        }
        Some(Inspect::Beside { .. }) => {}
        Some(
            i @ (Inspect::LayerMask { .. }
            | Inspect::GroupMask { .. }
            | Inspect::QualifierKey { .. }),
        ) => {
            // Framed or resized with the picture (`inspect_img` above):
            // back to a plane from its grey image.
            if let Some(img) = inspect_img {
                let plane = step(
                    &mut b,
                    "inspect",
                    NodeKind::LumaToPlane(LumaToPlane {}),
                    img,
                );
                extra.push((INSPECT_OUTPUT, plane));
            } else {
                let (probe, _) = i.mask_probe().ok_or_else(|| {
                    PixlError::invariant("inspect", "a mask inspection names its plane")
                })?;
                let plane = layer_plane(&mut b, probe, &layers, &layer_masks, "inspect")?;
                extra.push((INSPECT_OUTPUT, plane));
            }
        }
    }

    if let Some(m) = request
        .measure
        .as_ref()
        .filter(|m| m.at == MeasureAt::Output)
    {
        let measured = b.add(
            "measure",
            NodeKind::Measure(Measure {
                measure: m.clone(),
                signal: Some(signal.clone()),
            }),
            &[("image", cur), ("metadata", metadata)],
            Vec::new(),
        );
        extra.push((MEASURE_OUTPUT, measured));
    }

    // The sink.
    let master_map = match &policy_out {
        PolicyOut::Master { map, .. } => *map,
        _ => None,
    };
    let sink = match (&request.encode, alternate) {
        (
            encode @ (Encode::Jpeg {
                gain_map: Some(map),
                ..
            }
            | Encode::Avif {
                gain_map: Some(map),
                ..
            }),
            Some(hdr_picture),
        ) => {
            let OutputSignal::Sdr(base) = signal else {
                return Err(PixlError::invalid(
                    "encode.gain_map",
                    "a gain map's base is SDR",
                ));
            };
            let mut bare = encode.clone();
            if let Encode::Jpeg { gain_map, .. } | Encode::Avif { gain_map, .. } = &mut bare {
                *gain_map = None;
            }
            b.add(
                "sink",
                NodeKind::EncodeGainMapFile(EncodeGainMapFile {
                    encode: bare,
                    base,
                    depth,
                    dither: request.dither,
                    alpha,
                    metadata: request.metadata,
                    reset_exif_orientation: sink_resets_exif,
                    map: GainMapSpec::stated(map),
                    base_white_nits: master::WHITE_NITS,
                    alternate: HdrTransfer::Pq,
                }),
                &[
                    ("base", cur),
                    ("alternate", hdr_picture),
                    ("metadata", metadata),
                ],
                Vec::new(),
            )
        }
        (
            encode @ (Encode::Jpeg { gain_map: None, .. } | Encode::Avif { gain_map: None, .. }),
            Some(hdr_picture),
        ) if master_map.is_some() => {
            let OutputSignal::Sdr(base) = signal else {
                return Err(PixlError::invalid(
                    "encode.gain_map",
                    "a gain map's base is SDR",
                ));
            };
            let Some(map) = master_map else {
                return Err(PixlError::invariant(
                    "encode.gain_map",
                    "the master's fitted map is missing",
                ));
            };
            b.add(
                "sink",
                NodeKind::EncodeGainMapFile(EncodeGainMapFile {
                    encode: encode.clone(),
                    base,
                    depth,
                    dither: request.dither,
                    alpha,
                    metadata: request.metadata,
                    reset_exif_orientation: sink_resets_exif,
                    map,
                    base_white_nits: master::WHITE_NITS,
                    alternate: HdrTransfer::Pq,
                }),
                &[
                    ("base", cur),
                    ("alternate", hdr_picture),
                    ("metadata", metadata),
                ],
                Vec::new(),
            )
        }
        (Encode::MasterCache { effort, threads }, _) => b.add(
            "sink",
            NodeKind::MasterCacheSink(MasterCacheSink {
                key: format!("{namespace:?}"),
                original: request.input,
                effort: *effort,
                threads: *threads,
                source: file.clone(),
                settings: crate::master_cache::settings(request),
                decoded_upright,
                warped: request
                    .lens
                    .as_ref()
                    .is_some_and(|l| l.distortion.is_some() || l.lateral_ca.is_some()),
                synthesised: !models.is_empty() || reconstruct.is_some_and(|r| r.iterations > 0),
            }),
            &[("image", seam), ("metadata", metadata)],
            Vec::new(),
        ),
        (
            Encode::Jpeg {
                gain_map: Some(_), ..
            }
            | Encode::Avif {
                gain_map: Some(_), ..
            },
            None,
        ) => {
            return Err(PixlError::invalid(
                "encode.gain_map",
                "a gain map needs an HDR picture beside the SDR base: a master with headroom, or an sdr rendition",
            ));
        }
        (
            encode @ (Encode::Jpeg { gain_map: None, .. }
            | Encode::Avif { gain_map: None, .. }
            | Encode::JxlLossy { .. }
            | Encode::JxlLossless { .. }
            | Encode::JxlJpegRepack { .. }
            | Encode::JpegFromJxl
            | Encode::Png { .. }
            | Encode::Tiff { .. }
            | Encode::WebP { .. }
            | Encode::Dng { .. }
            | Encode::LinearDng { .. }
            | Encode::Pixels { .. }),
            Some(_) | None,
        ) => b.add(
            "sink",
            NodeKind::EncodeFile(EncodeFile {
                encode: encode.clone(),
                // The direct move, a copy where nothing changes: the
                // sink's image is still the plain decode's output (no
                // step intervened), no region cut or reduced decode
                // intervened, and no dither or applied gain map is in
                // play. The sink stages what it cannot move in one step.
                direct: match (&direct_candidate, &policy_out) {
                    (Some((u, d)), PolicyOut::Signal(_))
                        if *u == cur
                            && roi.is_none()
                            && matches!(scale, DecodeScale::Full)
                            && matches!(request.dither, Dither::None)
                            && !request.applies_gain_map() =>
                    {
                        Some(d.clone())
                    }
                    _ => None,
                },
                signal,
                depth,
                dither: request.dither,
                alpha,
                metadata: request.metadata,
                reset_exif_orientation: sink_resets_exif,
            }),
            &[("image", cur), ("metadata", metadata)],
            Vec::new(),
        ),
    };
    let mut named = vec![(FILE_OUTPUT, sink)];
    for (name, uid) in extra {
        outputs.push(name.to_string());
        named.push((name, uid));
    }
    Ok(LoweredConvert {
        graph: b.finish(&named),
        files,
        stills,
        outputs,
        area: match roi {
            Some(r) => RenderArea::Region(r),
            None => RenderArea::Whole,
        },
        sink: request.sink.clone(),
        graded,
    })
}

/// Where the file went.
#[derive(Debug)]
pub enum Written {
    /// `Sink::Path`: written whole (a temporary file renamed into place).
    File {
        /// The path written.
        path: String,
        /// The file's size in bytes.
        bytes: u64,
    },
    /// `Sink::Bytes`: the file's bytes.
    Bytes(Vec<u8>),
}

/// What [`render_convert_request`] did: the file, and the render's own
/// report (every node, every check, the other outputs: an inspection, a
/// measurement).
#[derive(Debug)]
pub struct ConvertGraphReport {
    /// The file written, or its bytes.
    pub written: Written,
    /// The render's report.
    pub render: RenderReport,
}

/// `request` checked and lowered over what `probe` says of its source: what
/// [`render_convert_request`] renders, for a caller that adds nodes of its
/// own or renders it itself. The byte-exact transcodes are refused by
/// `encode` (`crate::transcode`).
pub fn lower_convert_request(
    request: &ConvertRequest,
    namespace: Uid,
) -> Result<LoweredConvert, PixlError> {
    // Output sharpening is pixel work on a bitstream copy: refused by its
    // own name before the routing refusal below.
    request.validate_output_sharpen()?;
    match &request.encode {
        Encode::Dng { .. } | Encode::JxlJpegRepack { .. } | Encode::JpegFromJxl => {
            return Err(PixlError::invalid(
                "encode",
                "a byte-exact transcode never decodes pixels — call transcode",
            ));
        }
        Encode::JxlLossy { .. }
        | Encode::JxlLossless { .. }
        | Encode::Jpeg { .. }
        | Encode::Png { .. }
        | Encode::Avif { .. }
        | Encode::Tiff { .. }
        | Encode::WebP { .. }
        | Encode::LinearDng { .. }
        | Encode::Pixels { .. }
        | Encode::MasterCache { .. } => {}
    }
    // Limits before allocation, before validation: a forged header
    // claiming a vast frame is refused by the cap on the source node
    // even when another knob would also refuse (a Scene sink's depth,
    // say) — the probe reads claimed dims only, and a failed probe
    // falls through to the usual validate-then-probe order.
    // The declared format is held to the bytes before anything reads them as
    // whatever they look like: a wrong one is `FormatMismatch`.
    let probe = || {
        let (data, _) = crate::read_source(request.source.clone())?;
        crate::decode::check_declared(request.input, &data)?;
        crate::probe(Source::Bytes(data))
    };
    let probed = if request
        .limits
        .as_ref()
        .is_some_and(|l| l.validate("limits").is_ok())
    {
        match probe() {
            Ok(info) => {
                // The node the planner caps first for this source kind:
                // a developed/scene RAW's RawDecode, else the file source.
                let path = match &request.raw {
                    Some(crate::request::RawMode::EmbeddedPreview) | None => "source",
                    Some(_) => "raw/decode",
                };
                let field = format!("nodes[{}]", Uid::derive(namespace, path));
                // A reduced decode's planned rect is the reduced frame,
                // which is what the planner caps.
                let (w, h) = match request.decode_reduce {
                    Some(r) => (r.side(info.width), r.side(info.height)),
                    None => (info.width, info.height),
                };
                crate::limits::Cap::new(request.limits.as_ref(), &field)
                    .check(u64::from(w), u64::from(h))?;
                Some(info)
            }
            Err(_) => None,
        }
    } else {
        None
    };
    request.validate()?;
    let info = match probed {
        Some(info) => info,
        None => probe()?,
    };
    graph_from_convert_request(request, &info, namespace)
}

/// `request` rendered on the graph and written to its sink: `probe` the
/// source, lower the request over what it found, render the file (and any
/// inspection or measurement) at `request.threads`, under its limits and
/// cancel token, with its sessions, and write the bytes. The byte-exact
/// transcodes are refused by `encode` (`crate::transcode`).
pub fn render_convert_request(request: ConvertRequest) -> Result<ConvertGraphReport, PixlError> {
    let lowered = lower_convert_request(&request, Uid::derive(Uid(0), "convert"))?;
    let report = render(RenderRequest {
        graph: lowered.graph,
        outputs: lowered.outputs,
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: match lowered.area {
            RenderArea::Whole => None,
            RenderArea::Region(r) => Some(r),
        },
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: crate::par::Threads::Scoped(request.threads),
        limits: request.limits,
        cancel: request.cancel.clone(),
        cache: None,
        resources: resources(lowered.files, lowered.stills, request.sessions.clone()),
    })?;
    let bytes = match report.outputs.iter().find(|(n, _)| n == FILE_OUTPUT) {
        Some((_, Value::Encoded(b))) => b.clone(),
        Some(_) | None => return Err(PixlError::invariant("encode", "the render made no file")),
    };
    // The last check before the sink: a cancel raised during the final
    // node (the encode, which no codec checks inside) writes nothing.
    Cancel::of(request.cancel.as_ref()).check("encode")?;
    let written = match lowered.sink {
        Sink::Path(path) => {
            let n = write_encoded_file(&path, bytes.as_slice())?;
            Written::File { path, bytes: n }
        }
        Sink::Bytes => Written::Bytes(bytes.as_ref().clone()),
    };
    Ok(ConvertGraphReport {
        written,
        render: report,
    })
}
