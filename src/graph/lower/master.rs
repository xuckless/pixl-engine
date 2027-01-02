//! The master's way out as graph nodes: the look, the ceiling, the display
//! tone map and the gamut step. `convert`'s `ColourPolicy::Master` lowers
//! through these, and [`graph_with_master`] puts them on any graph's output
//! (a timeline, a comp, a scene). There the peak and the reach are stated,
//! one each for a whole clip, so every frame gets the same curve;
//! [`measure_light`] is the pass that finds the peak first.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::LowerBuilder;
use super::convert::step;
use crate::cancel::CancelToken;
use crate::color::master::{self, Ceiling, MasterPeak, MasterReach, WHITE_NITS};
use crate::color::{GamutMap, HdrLimit, RenderingIntent, hdr, pixlrgb};
use crate::error::PixlError;
use crate::graph::nodes::pipeline::display_tone_map::DisplayToneMap;
use crate::graph::nodes::pipeline::encode_file::{
    HdrTransfer, LinearSpace, OutputSignal, SdrSignal, SdrSpace,
};
use crate::graph::nodes::pipeline::gamut_compression::{GamutCompression, GamutCompressionTarget};
use crate::graph::nodes::pipeline::headroom_ceiling::HeadroomCeiling;
use crate::graph::nodes::pipeline::master_look::{MasterLook, MasterLookKind};
use crate::graph::nodes::pipeline::renamed;
use crate::graph::render::{Placement, RenderRequest, RenderSpan, Resources, render};
use crate::graph::{Graph, NodeKind, Op, RenderCache, Uid, Value};
use crate::limits::Limits;
use crate::raw::look::{Look, RawLook};
use crate::request::LightLevel;
use crate::time::{Rational, Time};

/// Where a master goes, as `master::output_for` picks it from `convert`'s
/// sink.
#[derive(Clone, Copy)]
pub(super) enum MasterOut {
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

/// The look, where it is one.
pub(super) fn look_step(b: &mut LowerBuilder, look: RawLook, from: Uid) -> Uid {
    match look {
        RawLook::Pixl { version } => step(
            b,
            "color/look",
            NodeKind::MasterLook(MasterLook {
                look: MasterLookKind::Pixl { version },
            }),
            from,
        ),
        RawLook::Colorimetric => from,
    }
}

/// The ceiling's hold, where one is stated: the held picture, and the peak
/// a display tone map after it rolls off from.
pub(super) fn hold(
    b: &mut LowerBuilder,
    peak: MasterPeak,
    ceiling: Option<Ceiling>,
    from: Uid,
) -> (Uid, MasterPeak) {
    let Some(c) = ceiling else {
        return (from, peak);
    };
    let held = step(
        b,
        "color/ceiling",
        NodeKind::HeadroomCeiling(HeadroomCeiling { peak, ceiling: c }),
        from,
    );
    let rolled_from = match peak {
        MasterPeak::Nits(n) => MasterPeak::Nits(n.min(master::ceiling_nits(c, n))),
        MasterPeak::Measured => MasterPeak::Measured,
    };
    (held, rolled_from)
}

/// The display tone map at `path`: light above white rolled off from `peak`.
pub(super) fn to_white(b: &mut LowerBuilder, path: &str, peak: MasterPeak, from: Uid) -> Uid {
    step(
        b,
        path,
        NodeKind::DisplayToneMap(DisplayToneMap { peak }),
        from,
    )
}

/// The gamut step at `path`, into `target`.
pub(super) fn ease(
    b: &mut LowerBuilder,
    path: &str,
    target: GamutCompressionTarget,
    reach: MasterReach,
    from: Uid,
) -> Uid {
    step(
        b,
        path,
        NodeKind::GamutCompression(GamutCompression { target, reach }),
        from,
    )
}

/// The SDR file signal of a master: Display P3, relative, clipped.
pub(super) fn display_p3_sdr() -> OutputSignal {
    OutputSignal::Sdr(SdrSignal {
        space: SdrSpace::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
        gamut: GamutMap::Clip,
    })
}

/// The held master `held` to where it goes: the picture, and the signal it
/// is written as.
pub(super) fn way_out(
    b: &mut LowerBuilder,
    out: MasterOut,
    rolled_from: MasterPeak,
    reach: MasterReach,
    held: Uid,
) -> (Uid, OutputSignal) {
    const TONE: &str = "color/display_tone_map";
    const GAMUT: &str = "color/gamut";
    match out {
        MasterOut::Sdr | MasterOut::BaseAndMap => {
            let white = to_white(b, TONE, rolled_from, held);
            let cur = ease(b, GAMUT, GamutCompressionTarget::DisplayP3, reach, white);
            (cur, display_p3_sdr())
        }
        MasterOut::Pq => (
            ease(b, GAMUT, GamutCompressionTarget::Rec2020, reach, held),
            OutputSignal::Hdr {
                transfer: HdrTransfer::Pq,
                peak_nits: master::MAX_NITS,
                limit: HdrLimit::Clip,
            },
        ),
        MasterOut::Linear => (
            held,
            OutputSignal::Linear {
                space: LinearSpace::PixlRgb,
            },
        ),
        MasterOut::LinearP3 { headroom } => {
            let cur = if headroom {
                held
            } else {
                to_white(b, TONE, rolled_from, held)
            };
            (
                ease(b, GAMUT, GamutCompressionTarget::DisplayP3, reach, cur),
                OutputSignal::Linear {
                    space: LinearSpace::DisplayP3,
                },
            )
        }
    }
}

/// The master a graph's output goes through ([`graph_with_master`]). The
/// output stays linear PixlRGB: the caller encodes it, with the signal each
/// [`GraphMasterOut`] names.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GraphMaster {
    /// The look before the ceiling. Its tone curve runs on a
    /// scene-referred picture only; refused by `master.look`.
    pub look: RawLook,
    /// The clip's or scene's highlight peak in cd/m² (above 0, at most
    /// 10 000), one for every frame: [`measure_light`]'s MaxCLL, or the
    /// caller's own figure. Refused by `master.peak_nits`.
    pub peak_nits: f32,
    /// How far past the target gamut the picture reaches (1–64; 1 moves
    /// nothing), one for every frame. `Linear` has no gamut step. Refused by
    /// `master.reach`.
    pub reach: f32,
    /// Where the master goes.
    pub out: GraphMasterOut,
}

/// Where a graph's master goes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum GraphMasterOut {
    /// SDR: rolled off to white and eased into Display P3. Encode as
    /// Display P3 (or any SDR space).
    Sdr,
    /// Held to `ceiling` and eased into Rec.2020: encode as PQ or HLG.
    Pq {
        /// The light level held to; refused by `master.out.ceiling`.
        ceiling: Ceiling,
    },
    /// Held to `ceiling`, no gamut step: linear floats.
    Linear {
        /// The light level held to; refused by `master.out.ceiling`.
        ceiling: Ceiling,
    },
    /// For extended linear Display P3: eased into its primaries, held to
    /// `ceiling`, or rolled off to white where none is stated.
    LinearP3 {
        /// The light level held to; refused by `master.out.ceiling`.
        ceiling: Option<Ceiling>,
    },
}

/// `graph` with the nodes `add` puts after the output `output`, which then
/// names the last of them.
fn after(
    mut graph: Graph,
    output: &str,
    namespace: Uid,
    add: impl FnOnce(&mut LowerBuilder, Uid) -> Uid,
) -> Result<Graph, PixlError> {
    let Some(o) = graph.outputs.iter_mut().find(|o| o.name == output) else {
        return Err(PixlError::invalid(
            "output",
            format!("the graph has no output {output:?}"),
        ));
    };
    let mut b = LowerBuilder::new(namespace);
    o.from = add(&mut b, o.from);
    graph.nodes.extend(b.finish(&[]).nodes);
    Ok(graph)
}

/// `graph` with its image output `output` taken through `master`: the
/// look, the ceiling, the display tone map and the gamut step, as `convert`
/// runs them. Node ids derive from `namespace` (`color/…`), so a graph takes
/// one master a namespace. Every figure is stated, so a region is the full
/// render cut and frames of different content get one curve. Refused by
/// `output` where the graph has none of that name, and by the field of
/// `master` that is out of range.
pub fn graph_with_master(
    graph: Graph,
    output: &str,
    namespace: Uid,
    master: &GraphMaster,
) -> Result<Graph, PixlError> {
    let peak = MasterPeak::Nits(master.peak_nits);
    let reach = MasterReach::Stated(master.reach);
    let (ceiling, out) = match master.out {
        GraphMasterOut::Sdr => (None, MasterOut::Sdr),
        GraphMasterOut::Pq { ceiling } => (Some(ceiling), MasterOut::Pq),
        GraphMasterOut::Linear { ceiling } => (Some(ceiling), MasterOut::Linear),
        GraphMasterOut::LinearP3 { ceiling } => (
            ceiling,
            MasterOut::LinearP3 {
                headroom: ceiling.is_some(),
            },
        ),
    };
    if let RawLook::Pixl { version } = master.look {
        Look::version(version).map_err(|e| renamed(e, "colour.look", "master.look"))?;
    }
    DisplayToneMap { peak }
        .validate()
        .map_err(|e| renamed(e, "peak", "master.peak_nits"))?;
    GamutCompression {
        target: GamutCompressionTarget::DisplayP3,
        reach,
    }
    .validate()
    .map_err(|e| renamed(e, "reach", "master.reach"))?;
    if let Some(ceiling) = ceiling {
        HeadroomCeiling { peak, ceiling }
            .validate()
            .map_err(|e| renamed(e, "ceiling", "master.out.ceiling"))?;
    }
    after(graph, output, namespace, |b, from| {
        let looked = look_step(b, master.look, from);
        let (held, rolled_from) = hold(b, peak, ceiling, looked);
        way_out(b, out, rolled_from, reach, held).0
    })
}

/// What [`measure_light`] renders: a graph's output at stated times.
pub struct LightPass {
    /// The graph, without a master on the output measured.
    pub graph: Graph,
    /// The name of the image output measured.
    pub output: String,
    /// The look the master will run, so the light measured is the light it
    /// rolls off.
    pub look: RawLook,
    /// The frames' times, at least one.
    pub times: Vec<Time>,
    /// The render's scale; 1/1 is exact, a smaller one measures a proxy,
    /// whose smoothed highlights may read lower.
    pub scale: Rational,
    /// Which nodes run on the CPU and which on a GPU.
    pub placement: Placement,
    /// How each frame's render is threaded; never changes a figure.
    pub threads: crate::par::Threads,
    /// The size cap of each render; `None` states none.
    pub limits: Option<Limits>,
    /// A token that stops the pass; `None` for none.
    pub cancel: Option<Arc<CancelToken>>,
    /// Node results kept between frames; `None` keeps none.
    pub cache: Option<Arc<RenderCache>>,
    /// What the nodes name by key.
    pub resources: Resources,
}

/// The light level of a clip or scene as CTA-861.3 defines MaxCLL and
/// MaxFALL, in cd/m² (working 1.0 = 203), in Rec.2020's primaries (a PQ
/// output's): a pixel's light is its largest of R, G and B, as it shows
/// over black (times its alpha); MaxCLL is the largest over every pixel of
/// every frame, MaxFALL the largest frame average. One frame is rendered at
/// a time. Refused by `times` when there are none and by `output` when it is
/// no image output of the graph.
pub fn measure_light(pass: LightPass) -> Result<LightLevel, PixlError> {
    if pass.times.is_empty() {
        return Err(PixlError::invalid("times", "state at least one time"));
    }
    let graph = after(
        pass.graph,
        &pass.output,
        Uid::derive(Uid(0), "measure_light"),
        |b, from| look_step(b, pass.look, from),
    )?;
    let to_2020 = pixlrgb::to_rec2020();
    let (mut max_cll, mut max_fall) = (0f32, 0f32);
    for at in pass.times {
        let report = render(RenderRequest {
            graph: graph.clone().into(),
            outputs: vec![pass.output.clone()],
            at,
            span: RenderSpan::Instant,
            roi: None,
            scale: pass.scale,
            placement: pass.placement.clone(),
            threads: pass.threads.clone(),
            limits: pass.limits,
            cancel: pass.cancel.clone(),
            cache: pass.cache.clone(),
            resources: pass.resources.clone(),
        })?;
        let Some((_, Value::Image(image))) = report.outputs.first() else {
            return Err(PixlError::invalid(
                "output",
                "light is measured on an image output",
            ));
        };
        let mut shown = image.rgb.cpu()?.to_vec();
        if let Some(alpha) = &image.alpha {
            let pixels = shown.chunks_exact_mut(usize::from(image.channels));
            for (px, &a) in pixels.zip(alpha.cpu()?) {
                px.iter_mut().for_each(|v| *v *= a);
            }
        }
        let (cll, fall) = hdr::light_level_in(&shown, image.channels, Some(&to_2020));
        max_cll = max_cll.max(cll * WHITE_NITS);
        max_fall = max_fall.max(fall * WHITE_NITS);
    }
    Ok(LightLevel::measured(max_cll, max_fall, WHITE_NITS))
}
