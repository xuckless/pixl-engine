//! The calls, one row each in [`CALLS`].

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Value as Json, json};

use pixl_engine::frame::FrameLayout;
use pixl_engine::graph::audio::{compile, read_flac, write_flac};
use pixl_engine::graph::live::{LiveBrush, LiveDevice, LiveStroke};
use pixl_engine::graph::lower::comp::{CompOptions, graph_from_comp_with};
use pixl_engine::graph::lower::convert::{RenderArea, lower_convert_request};
use pixl_engine::graph::lower::document::graph_from_document;
use pixl_engine::graph::lower::eps::graph_from_eps;
use pixl_engine::graph::lower::gltf::{GltfAnimation, GltfFile, graph_from_gltf};
use pixl_engine::graph::lower::layered_files::{
    LayeredGraph, graph_from_gif, graph_from_psd, graph_from_tiff,
};
use pixl_engine::graph::lower::lottie::{LottieImportRequest, graph_from_lottie};
use pixl_engine::graph::lower::master::GraphMaster;
use pixl_engine::graph::lower::pdf::{
    PdfImportReport, PdfImportRequest, graph_from_ai, graph_from_pdf,
};
use pixl_engine::graph::lower::timeline::{
    TimelineAudio, export_manifest, graph_from_timeline_with,
};
use pixl_engine::graph::nodes::document::{
    erase_strokes::EraseStrokes, mixer::Mixer, paint_strokes::PaintStrokes, smudge::Smudge,
};
use pixl_engine::graph::nodes::pipeline::SourceColour;
use pixl_engine::graph::nodes::pixel_source::{CallerPixels, PixelSamples};
use pixl_engine::graph::query::{
    GraphView, HitRender, SnapLine, hit_test_bounds, hit_test_exact, snap_candidates, snap_point,
};
use pixl_engine::graph::{
    AudioValue, Curve, CurveEdit, Edit, FastPath, GpuTarget, Graph, ImageValue, NodeKind,
    Placement, Rect, RenderCache, RenderRequest, RenderSpan, Resources, Uid, Value, apply_edits,
    render,
};
use pixl_engine::pcm::PcmFormat;
use pixl_engine::pixl_audio::flac::FlacEncode;
use pixl_engine::pixl_audio::{AudioError, Config, Runtime, TempoMap};
use pixl_engine::{
    BenchmarkRequest, CancelToken, CanvasAlign, Cicp, ColourSpaceRef, Comp, CompLibrary,
    ConceptSegmentRequest, ConvertRequest, Dab, Depth, Dither, Document, FontData, FontFormat,
    FrameRate, Framing, GpuFrame, GpuFrameSpec, GpuSession, GpuSpec, GpuTexture, GradeSpace,
    GraphBinding, GuideLine, Image, LayoutNode, LayoutRun, LayoutScene, LensCorrection, Limits,
    LottieExportRequest, Margins, Meta, ModelRef, ModelSession, NetworkChange, PenState, PixlError,
    Pool, PromptEmbedding, PromptSegmentRequest, Rational, RawMode, ResetScope, Rgb, Source,
    SourceInfo, SvgImportRequest, Threads, Time, Timeline, TokenSet, Written, aspect_margins,
    benchmark, convert, detach_instance, dng_lens_correction, expand_canvas_edits, export_lottie,
    framing_crop, import_svg, instantiate_component, layout, layout_edits, lens_frame,
    network_edits, parity, probe, push_overrides_to_main, read_camera_profile, read_timecode,
    reset_overrides, segment_concept, segment_prompt, suggest_encode, timecode, token_edits,
    token_usage, transcode, upright_from_lines, white_balance_from_pixel,
};

use crate::Reply;
use crate::objects::{Object, Objects, Taken, gone};
use crate::values::to_json;

type Answer = Result<Reply, PixlError>;

/// One call: its name, the objects it takes and makes, and what it runs.
pub struct Call {
    pub name: &'static str,
    /// Names, in groups; one that ends in `/` stands for every name under it.
    pub takes: &'static [&'static [&'static str]],
    /// The names of the objects its reply may hold, a `/` as in `takes`.
    pub makes: &'static [&'static str],
    pub(crate) run: fn(Json, &Objects) -> Answer,
}

const NONE: &[&[&str]] = &[];
const GRAPH: &[&str] = &["graph"];
/// What a graph's nodes read by key.
const RESOURCES: &[&str] = &[
    "stills/",
    "pixels/",
    "files/",
    "frame_sources/",
    "audio_sources/",
    "fonts/",
    "meshes/",
    "models/",
    "gpu_frames/",
];

macro_rules! calls {
    ($($name:literal, $takes:expr_2021, $makes:expr_2021, $run:expr_2021;)+) => {
        /// Every call.
        pub const CALLS: &[Call] = &[$(Call {
            name: $name,
            takes: $takes,
            makes: &$makes,
            run: $run,
        },)+];
    };
}

calls! {
    // Files.
    "probe", &[&["source"]], [], probe_call;
    "convert", &[&["source", "models/", "cancel"]], ["file", "outputs/"], convert_call;
    "transcode", &[&["source", "cancel"]], ["file"], transcode_call;
    "suggest_encode", NONE, [], suggest_encode_call;
    "read_camera_profile", &[&["bytes"]], [], read_camera_profile_call;
    "dng_lens_correction", NONE, [], dng_lens_correction_call;
    "lens_frame", NONE, [], lens_frame_call;
    "framing_crop", NONE, [], framing_crop_call;
    "upright_from_lines", NONE, [], upright_from_lines_call;
    "white_balance_from_pixel", NONE, [], white_balance_call;

    // Time and curves.
    "timecode", NONE, [], timecode_call;
    "read_timecode", NONE, [], read_timecode_call;
    "edit_curve", NONE, [], edit_curve_call;

    // Graphs.
    "graph", NONE, ["graph"], graph_call;
    "graph_json", &[GRAPH], [], graph_json_call;
    "node_ports", NONE, [], node_ports_call;
    "apply_edits", &[GRAPH], ["graph"], apply_edits_call;
    "render", &[GRAPH, RESOURCES, &["textures/", "gpu", "pool", "cache", "cancel"]], ["outputs/"], render_call;
    "parity", &[GRAPH, RESOURCES, &["gpu", "pool", "cancel"]], [], parity_call;
    "extent", &[GRAPH, RESOURCES], [], extent_call;
    "hit_test_bounds", &[GRAPH, RESOURCES], [], hit_test_bounds_call;
    "hit_test_exact", &[GRAPH, RESOURCES, &["cancel"]], [], hit_test_exact_call;
    "snap_candidates", &[GRAPH, RESOURCES], [], snap_candidates_call;
    "snap_point", NONE, [], snap_point_call;
    "layout", &[GRAPH, RESOURCES], [], layout_call;
    "layout_edits", &[GRAPH, RESOURCES], [], layout_edits_call;
    "expand_canvas_edits", &[GRAPH], [], expand_canvas_call;
    "token_edits", &[GRAPH], [], token_edits_call;
    "token_usage", &[GRAPH], [], token_usage_call;
    "aspect_margins", NONE, [], aspect_margins_call;
    "network_edits", &[GRAPH], [], network_edits_call;
    "instantiate_component", &[GRAPH], [], instantiate_call;
    "reset_overrides", NONE, [], reset_overrides_call;
    "push_overrides_to_main", &[GRAPH], ["graph"], push_overrides_call;
    "detach_instance", &[GRAPH], [], detach_instance_call;

    // What makes a graph.
    "graph_from_convert", &[&["source", "models/"]], ["graph", "files/", "stills/"], from_convert_call;
    "graph_from_document", NONE, ["graph"], from_document_call;
    "graph_from_comp", NONE, ["graph"], from_comp_call;
    "graph_from_timeline", NONE, ["graph"], from_timeline_call;
    "export_manifest", NONE, [], export_manifest_call;
    "graph_from_psd", &[&["file"]], ["graph", "stills/"], from_psd_call;
    "graph_from_gif", &[&["file"]], ["graph", "stills/"], from_gif_call;
    "graph_from_tiff", &[&["file"]], ["graph", "stills/"], from_tiff_call;
    "graph_from_eps", &[&["file"]], ["graph", "stills/"], from_eps_call;
    "graph_from_pdf", &[&["source", "cancel"]], ["pages/", "stills/", "fonts/"], from_pdf_call;
    "graph_from_ai", &[&["source", "cancel"]], ["pages/", "stills/", "fonts/"], from_ai_call;
    "graph_from_svg", &[&["source", "cancel"]], ["graph"], from_svg_call;
    "graph_from_lottie", &[&["source", "cancel"]], ["graph", "stills/"], from_lottie_call;
    "graph_from_gltf", &[&["file", "external/"]], ["graph", "stills/", "meshes/"], from_gltf_call;
    "export_lottie", &[&["cancel"]], [], export_lottie_call;

    // Objects.
    "still", &[&["samples", "icc"]], ["still"], still_call;
    "pixels", &[&["samples"]], ["pixels"], pixels_call;
    "font", &[&["file"]], ["font"], font_call;
    "cancel", NONE, ["cancel"], cancel_call;
    "pool", NONE, ["pool"], pool_call;
    "cache", NONE, ["cache"], cache_call;
    "cache_used", &[&["cache"]], [], cache_used_call;
    "cache_clear", &[&["cache"]], [], cache_clear_call;
    "cache_pin", &[&["cache", "value"]], [], cache_pin_call;
    "cache_unpin", &[&["cache"]], [], cache_unpin_call;
    "gpu", &[&["compiled"]], ["gpu"], gpu_call;
    "gpu_compiled", &[&["gpu"]], ["compiled"], gpu_compiled_call;
    "gpu_prepare", &[&["gpu", "pool"]], [], gpu_prepare_call;
    "gpu_frame", &[&["gpu", "samples"]], ["frame"], gpu_frame_call;
    "texture_frame", &[&["texture"]], ["frame"], texture_frame_call;

    // Models.
    "model", &[&["cancel"]], ["model"], model_call;
    "embedding", &[&["bytes"]], ["embedding"], embedding_call;
    "embedding_bytes", &[&["embedding"]], ["bytes"], embedding_bytes_call;
    "segment_prompt", &[&["embedding", "mask_input", "models/", "cancel"]], ["planes/"], prompt_call;
    "segment_concept", &[&["embedding", "models/", "cancel"]], ["instances/"], concept_call;
    "benchmark", &[&["cancel"]], [], benchmark_call;

    // Live strokes.
    "stroke_begin", &[&["backdrop", "mask", "pool", "gpu"]], ["stroke"], stroke_begin_call;
    "stroke_stamp", &[&["stroke", "pool", "cancel"]], ["image/"], stroke_stamp_call;
    "stroke_image", &[&["stroke", "pool"]], ["image/"], stroke_image_call;
    "stroke_finish", &[&["stroke"]], [], stroke_finish_call;

    // Sound.
    "sound", &[&["samples"]], ["sound"], sound_call;
    "sound_samples", &[&["sound"]], ["samples"], sound_samples_call;
    "sound_from_pcm", &[&["samples"]], ["sound"], sound_from_pcm_call;
    "pcm_from_sound", &[&["sound"]], ["samples"], pcm_from_sound_call;
    "frame_planes", NONE, [], frame_planes_call;
    "read_flac", &[&["file"]], ["sound"], read_flac_call;
    "write_flac", &[&["sound"]], ["file"], write_flac_call;
    "compile_audio", &[GRAPH, &["audio_sources/"], &["cancel"]], ["program"], compile_audio_call;
    "bounce", &[&["program", "cancel"]], ["sound"], bounce_call;
}

/// Declares a request: every field is stated, none unknown.
macro_rules! asks {
    ($($name:ident { $($(#[$doc:meta])* $field:ident: $type:ty),* $(,)? })+) => {
        $(#[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct $name { $($(#[$doc])* $field: $type,)* })+
    };
}

fn read<T: DeserializeOwned>(request: Json) -> Result<T, PixlError> {
    serde_json::from_value(request)
        .map_err(|e| PixlError::invalid("request", format!("not this call's: {e}")))
}

/// A request with a `source`, in the object at JSON pointer `at`: the JSON's,
/// or the bytes attached as `source`, which the JSON then leaves out.
fn read_sourced<T: DeserializeOwned>(
    mut request: Json,
    objects: &Objects,
    at: &str,
    source: fn(&mut T) -> &mut Source,
) -> Result<T, PixlError> {
    let Some(bytes) = objects.given::<Arc<Vec<u8>>>("source")? else {
        return read(request);
    };
    if let Some(fields) = request.pointer_mut(at).and_then(Json::as_object_mut) {
        let stated = fields.insert("source".to_string(), json!({ "Bytes": [] }));
        if stated.is_some() {
            return Err(PixlError::invalid(
                "source",
                "is both in the request and attached; give one",
            ));
        }
    }
    let mut request: T = read(request)?;
    *source(&mut request) = Source::Bytes((*bytes).clone());
    Ok(request)
}

fn cancel_of(objects: &Objects) -> Result<Option<Arc<CancelToken>>, PixlError> {
    objects.given("cancel")
}

fn models_of(objects: &Objects) -> Result<Vec<Arc<ModelSession>>, PixlError> {
    let named: Vec<(String, _)> = objects.group("models/")?;
    Ok(named.into_iter().map(|(_, m)| m).collect())
}

fn graph_of(objects: &Objects) -> Result<Arc<Graph>, PixlError> {
    objects.needed("graph")
}

fn resources_of(objects: &Objects) -> Result<Resources, PixlError> {
    Ok(Resources {
        stills: objects.group("stills/")?,
        // Called from the render's threads: a binding for a language that
        // allows it gives them to the engine itself.
        plugins: HashMap::new(),
        frame_sources: objects.group("frame_sources/")?,
        audio_sources: objects.group("audio_sources/")?,
        files: objects.group("files/")?,
        model_sessions: models_of(objects)?,
        fonts: objects.group("fonts/")?,
        gpu_frames: objects.group("gpu_frames/")?,
        meshes: objects.group("meshes/")?,
        pixels: objects.group("pixels/")?,
    })
}

fn view_of(objects: &Objects) -> Result<GraphView, PixlError> {
    Ok(GraphView::new(
        &*graph_of(objects)?,
        &resources_of(objects)?,
    ))
}

/// How a call is threaded.
#[derive(Deserialize)]
enum Workers {
    /// So many threads for this call, `1..=1024`.
    Scoped(u32),
    /// The attached `pool`.
    Pool,
}

impl Workers {
    fn threads(&self, objects: &Objects) -> Result<Threads, PixlError> {
        match self {
            Workers::Pool => Ok(Threads::Pool(objects.needed("pool")?)),
            Workers::Scoped(n) => {
                if objects.given::<Arc<Pool>>("pool")?.is_some() {
                    return Err(PixlError::invalid(
                        "pool",
                        "is attached, but `threads` is not Pool",
                    ));
                }
                Ok(Threads::Scoped(*n))
            }
        }
    }
}

/// A reply that is one report and nothing beside it.
fn report<T: serde::Serialize>(value: &T) -> Answer {
    Ok(Reply::json(to_json(value)?))
}

/// A reply that is one object, under `name`.
fn made(name: &str, object: Object) -> Answer {
    Ok(Reply {
        json: json!({}),
        objects: vec![(name.to_string(), object)],
    })
}

// ── Files ──────────────────────────────────────────────────────────────────

asks! {
    ProbeAsk { source: Source }
    SuggestEncodeAsk { info: SourceInfo, threads: u32 }
    DngLensAsk { info: SourceInfo, raw: RawMode }
    LensFrameAsk {
        lens: LensCorrection,
        width: u32,
        height: u32,
        threads: u32,
        limits: Option<Limits>,
    }
    FramingCropAsk { framing: Framing, width: u32, height: u32 }
    UprightLinesAsk { lines: Vec<GuideLine>, width: u32, height: u32, focal: f32 }
    WhiteBalanceAsk { rgb: Rgb, space: GradeSpace }
    Nothing {}
}

fn probe_call(request: Json, o: &Objects) -> Answer {
    let r: ProbeAsk = read_sourced(request, o, "", |r: &mut ProbeAsk| &mut r.source)?;
    report(&probe(r.source)?)
}

fn convert_call(request: Json, o: &Objects) -> Answer {
    let mut r: ConvertRequest =
        read_sourced(request, o, "", |r: &mut ConvertRequest| &mut r.source)?;
    r.sessions = models_of(o)?;
    r.cancel = cancel_of(o)?;
    let done = convert(r)?;
    let mut reply = Reply::json(Json::Null);
    let written = match done.written {
        Written::File { path, bytes } => json!({ "File": { "path": path, "bytes": bytes } }),
        Written::Bytes(b) => {
            json!({ "Bytes": reply.hold("file".into(), Object::Bytes(Arc::new(b))) })
        }
    };
    let render = reply.render(done.render, &[])?;
    reply.json = json!({ "written": written, "render": render });
    Ok(reply)
}

fn transcode_call(request: Json, o: &Objects) -> Answer {
    let mut r: ConvertRequest =
        read_sourced(request, o, "", |r: &mut ConvertRequest| &mut r.source)?;
    r.cancel = cancel_of(o)?;
    let mut done = transcode(r)?;
    let file = done.output.take();
    let mut reply = Reply::json(to_json(&done)?);
    if let Some(b) = file {
        reply.hold("file".into(), Object::Bytes(Arc::new(b)));
    }
    Ok(reply)
}

fn suggest_encode_call(request: Json, _: &Objects) -> Answer {
    let r: SuggestEncodeAsk = read(request)?;
    report(&suggest_encode(r.info, r.threads)?)
}

fn read_camera_profile_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    let bytes: Arc<Vec<u8>> = o.needed("bytes")?;
    report(&read_camera_profile((*bytes).clone())?)
}

fn dng_lens_correction_call(request: Json, _: &Objects) -> Answer {
    let r: DngLensAsk = read(request)?;
    report(&dng_lens_correction(r.info, r.raw)?)
}

fn lens_frame_call(request: Json, _: &Objects) -> Answer {
    let r: LensFrameAsk = read(request)?;
    report(&lens_frame(r.lens, r.width, r.height, r.threads, r.limits)?)
}

fn framing_crop_call(request: Json, _: &Objects) -> Answer {
    let r: FramingCropAsk = read(request)?;
    report(&framing_crop(r.framing, r.width, r.height)?)
}

fn upright_from_lines_call(request: Json, _: &Objects) -> Answer {
    let r: UprightLinesAsk = read(request)?;
    report(&upright_from_lines(r.lines, r.width, r.height, r.focal)?)
}

fn white_balance_call(request: Json, _: &Objects) -> Answer {
    let r: WhiteBalanceAsk = read(request)?;
    report(&white_balance_from_pixel(r.rgb, r.space)?)
}

// ── Time and curves ────────────────────────────────────────────────────────

fn timecode_call(request: Json, _: &Objects) -> Answer {
    let r: TimecodeAsk = read(request)?;
    // A stated `den` of 0 would divide by it.
    let rate = FrameRate::new(r.rate.fps.num, r.rate.fps.den)
        .ok_or_else(|| PixlError::invalid("rate.fps", "must be above 0"))?;
    report(&timecode(r.at, rate, r.drop))
}

fn read_timecode_call(request: Json, _: &Objects) -> Answer {
    let r: ReadTimecodeAsk = read(request)?;
    report(&read_timecode(&r.text, r.rate)?)
}

fn edit_curve_call(request: Json, _: &Objects) -> Answer {
    let r: EditCurveAsk = read(request)?;
    report(&r.curve.edited(&r.edit)?)
}

// ── Graphs ─────────────────────────────────────────────────────────────────

/// Where a render runs.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
enum Place {
    Cpu,
    /// On the attached `gpu`.
    Gpu {
        /// The fast paths its nodes may take; none for the exact picture.
        fast: Vec<FastPath>,
        /// Those of `keep` whose picture stays on the `gpu`.
        device_outputs: Vec<String>,
    },
    /// On the attached `gpu` but for these nodes.
    PerNode {
        fast: Vec<FastPath>,
        device_outputs: Vec<String>,
        cpu_nodes: Vec<Uid>,
    },
}

asks! {
    TimecodeAsk { at: Time, rate: FrameRate, drop: bool }
    ReadTimecodeAsk { text: String, rate: FrameRate }
    EditCurveAsk { curve: Curve, edit: CurveEdit }
    GraphAsk { graph: Graph }
    KindAsk { kind: NodeKind }
    EditsAsk { edits: Vec<Edit> }
    RenderAsk {
        outputs: Vec<String>,
        /// Outputs handed back as they are, for `cache_pin` or a stroke's
        /// backdrop, rather than as samples.
        keep: Vec<String>,
        at: Time,
        span: RenderSpan,
        roi: Option<Rect>,
        scale: Rational,
        placement: Place,
        threads: Workers,
        limits: Option<Limits>,
    }
    NodeAsk { node: Uid, at: Time }
    HitAsk { layers: Vec<Uid>, at: Time, x: f32, y: f32 }
    ExactHitAsk {
        layers: Vec<Uid>,
        at: Time,
        x: f32,
        y: f32,
        threads: u32,
        limits: Option<Limits>,
    }
    SnapAsk { layers: Vec<Uid>, at: Time, canvas: Rect }
    SnapPointAsk { lines: Vec<SnapLine>, point: [f32; 2], tolerance_px: f32 }
    LayoutAsk { root: LayoutNode, canvas: Rect, at: Time, run: LayoutRun }
    ExpandAsk { canvas: [u32; 2], margins: Margins }
    TokensAsk {
        tokens: TokenSet,
        mode: std::collections::BTreeMap<String, String>,
        bindings: Vec<GraphBinding>,
    }
    UsageAsk {
        tokens: TokenSet,
        modes: Vec<std::collections::BTreeMap<String, String>>,
        bindings: Vec<GraphBinding>,
        token: String,
    }
    AspectAsk { canvas: [u32; 2], ratio: [u32; 2], align: [CanvasAlign; 2] }
    NetworkAsk { nodes: Vec<Uid>, change: NetworkChange }
    InstantiateAsk { output: String, overrides: Vec<Edit> }
    ResetAsk { overrides: Vec<Edit>, scope: ResetScope }
    OverridesAsk { overrides: Vec<Edit> }
    DetachAsk { instance: Uid }
}

fn graph_call(request: Json, _: &Objects) -> Answer {
    let r: GraphAsk = read(request)?;
    made("graph", Object::Graph(Arc::new(r.graph)))
}

fn graph_json_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    report(&*graph_of(o)?)
}

fn node_ports_call(request: Json, _: &Objects) -> Answer {
    let r: KindAsk = read(request)?;
    let (ports, output) = r.kind.signature()?;
    let ports: Vec<Json> = ports
        .iter()
        .map(|p| json!({ "name": p.name, "type": p.ty, "arity": p.arity }))
        .collect();
    Ok(Reply::json(json!({ "ports": ports, "output": output })))
}

fn apply_edits_call(request: Json, o: &Objects) -> Answer {
    let r: EditsAsk = read(request)?;
    let (graph, undo) = apply_edits(&*graph_of(o)?, &r.edits)?;
    let mut reply = Reply::json(json!({ "undo": to_json(&undo)? }));
    reply.hold("graph".into(), Object::Graph(Arc::new(graph)));
    Ok(reply)
}

/// The engine's request, with the textures it draws into. On the CPU a `gpu`
/// or a texture is refused by its name; without a texture an output is read
/// back.
fn render_request(
    r: RenderAsk,
    o: &Objects,
) -> Result<(RenderRequest, HashMap<String, Arc<GpuTexture>>), PixlError> {
    let textures: HashMap<String, Arc<GpuTexture>> = o.group("textures/")?;
    if let Some(name) = textures.keys().find(|n| !r.outputs.contains(n)) {
        return Err(PixlError::invalid(
            &format!("textures/{name}"),
            "is no output this render makes",
        ));
    }
    let target = |fast: Vec<FastPath>, mut stay: Vec<String>| -> Result<GpuTarget, PixlError> {
        if let Some(i) = stay.iter().position(|n| !r.keep.contains(n)) {
            return Err(PixlError::invalid(
                &format!("placement.device_outputs[{i}]"),
                "is not in keep: its samples could not be handed back",
            ));
        }
        stay.extend(textures.keys().cloned());
        Ok(GpuTarget {
            session: o.needed("gpu")?,
            device_outputs: stay,
            fast,
        })
    };
    let placement = match r.placement {
        Place::Cpu => {
            if o.given::<Arc<GpuSession>>("gpu")?.is_some() || !textures.is_empty() {
                return Err(PixlError::invalid(
                    "placement",
                    "is Cpu, but a gpu or a texture is attached",
                ));
            }
            Placement::Cpu
        }
        Place::Gpu {
            fast,
            device_outputs,
        } => Placement::Gpu(target(fast, device_outputs)?),
        Place::PerNode {
            fast,
            device_outputs,
            cpu_nodes,
        } => Placement::PerNode {
            gpu: target(fast, device_outputs)?,
            cpu_nodes,
        },
    };
    let request = RenderRequest {
        graph: graph_of(o)?,
        outputs: r.outputs,
        at: r.at,
        span: r.span,
        roi: r.roi,
        scale: r.scale,
        placement,
        threads: r.threads.threads(o)?,
        limits: r.limits,
        cancel: cancel_of(o)?,
        cache: o.given("cache")?,
        resources: resources_of(o)?,
    };
    Ok((request, textures))
}

fn render_call(request: Json, o: &Objects) -> Answer {
    let r: RenderAsk = read(request)?;
    let keep = r.keep.clone();
    if let Some(name) = keep.iter().find(|n| !r.outputs.contains(n)) {
        return Err(PixlError::invalid(
            "keep",
            format!("{name:?} is no output this render makes"),
        ));
    }
    let (request, textures) = render_request(r, o)?;
    let mut done = render(request)?;
    let mut drawn = Vec::new();
    for (name, texture) in &textures {
        let Some(i) = done.outputs.iter().position(|(n, _)| n == name) else {
            continue;
        };
        let Value::Image(image) = &done.outputs[i].1 else {
            return Err(PixlError::invalid(
                &format!("textures/{name}"),
                "this output is not a picture",
            ));
        };
        texture.write(image)?;
        drawn.push((name.clone(), to_json(&image.rect)?));
        if !keep.contains(name) {
            done.outputs.remove(i);
        }
    }
    let mut reply = Reply::json(Json::Null);
    let mut json = reply.render(done, &keep)?;
    for (name, rect) in drawn {
        json["textures"][name] = rect;
    }
    reply.json = json;
    Ok(reply)
}

fn parity_call(request: Json, o: &Objects) -> Answer {
    let r: RenderAsk = read(request)?;
    if !r.keep.is_empty() {
        return Err(PixlError::invalid(
            "keep",
            "must be empty: parity hands no output back",
        ));
    }
    let (request, _) = render_request(r, o)?;
    let gpu = request.placement.clone();
    report(&parity(request, gpu)?)
}

fn extent_call(request: Json, o: &Objects) -> Answer {
    let r: NodeAsk = read(request)?;
    report(&view_of(o)?.extent(r.node, r.at)?)
}

fn hit_test_bounds_call(request: Json, o: &Objects) -> Answer {
    let r: HitAsk = read(request)?;
    report(&hit_test_bounds(&view_of(o)?, &r.layers, r.at, r.x, r.y)?)
}

fn hit_test_exact_call(request: Json, o: &Objects) -> Answer {
    let r: ExactHitAsk = read(request)?;
    let with = HitRender {
        threads: r.threads,
        limits: r.limits,
        cancel: cancel_of(o)?,
    };
    report(&hit_test_exact(
        &view_of(o)?,
        &r.layers,
        r.at,
        r.x,
        r.y,
        &with,
    )?)
}

fn snap_candidates_call(request: Json, o: &Objects) -> Answer {
    let r: SnapAsk = read(request)?;
    report(&snap_candidates(&view_of(o)?, &r.layers, r.at, r.canvas)?)
}

fn snap_point_call(request: Json, _: &Objects) -> Answer {
    let r: SnapPointAsk = read(request)?;
    report(&snap_point(&r.lines, r.point, r.tolerance_px)?)
}

fn layout_call(request: Json, o: &Objects) -> Answer {
    let r: LayoutAsk = read(request)?;
    let view = view_of(o)?;
    let scene = LayoutScene {
        view: &view,
        at: r.at,
        canvas: r.canvas,
    };
    report(&layout(&scene, &r.root, &r.run)?)
}

fn layout_edits_call(request: Json, o: &Objects) -> Answer {
    let r: LayoutAsk = read(request)?;
    let resources = resources_of(o)?;
    let graph = graph_of(o)?;
    report(&layout_edits(
        &graph, &resources, &r.root, r.canvas, r.at, &r.run,
    )?)
}

fn expand_canvas_call(request: Json, o: &Objects) -> Answer {
    let r: ExpandAsk = read(request)?;
    report(&expand_canvas_edits(&*graph_of(o)?, r.canvas, r.margins)?)
}

fn token_edits_call(request: Json, o: &Objects) -> Answer {
    let r: TokensAsk = read(request)?;
    report(&token_edits(
        &*graph_of(o)?,
        &r.tokens,
        &r.mode,
        &r.bindings,
    )?)
}

fn token_usage_call(request: Json, o: &Objects) -> Answer {
    let r: UsageAsk = read(request)?;
    report(&token_usage(
        &*graph_of(o)?,
        &r.tokens,
        &r.modes,
        &r.bindings,
        &r.token,
    )?)
}

fn aspect_margins_call(request: Json, _: &Objects) -> Answer {
    let r: AspectAsk = read(request)?;
    report(&aspect_margins(r.canvas, r.ratio, r.align)?)
}

fn network_edits_call(request: Json, o: &Objects) -> Answer {
    let r: NetworkAsk = read(request)?;
    report(&network_edits(&*graph_of(o)?, &r.nodes, &r.change)?)
}

fn instantiate_call(request: Json, o: &Objects) -> Answer {
    let r: InstantiateAsk = read(request)?;
    let (subgraph, overrides) = instantiate_component(&*graph_of(o)?, &r.output, &r.overrides)?;
    Ok(Reply::json(json!({
        "subgraph": to_json(&subgraph)?,
        "report": to_json(&overrides)?,
    })))
}

fn reset_overrides_call(request: Json, _: &Objects) -> Answer {
    let r: ResetAsk = read(request)?;
    report(&reset_overrides(&r.overrides, &r.scope))
}

fn push_overrides_call(request: Json, o: &Objects) -> Answer {
    let r: OverridesAsk = read(request)?;
    let (graph, overrides) = push_overrides_to_main(&*graph_of(o)?, &r.overrides);
    let mut reply = Reply::json(to_json(&overrides)?);
    reply.hold("graph".into(), Object::Graph(Arc::new(graph)));
    Ok(reply)
}

fn detach_instance_call(request: Json, o: &Objects) -> Answer {
    let r: DetachAsk = read(request)?;
    report(&detach_instance(&*graph_of(o)?, r.instance)?)
}

// ── What makes a graph ─────────────────────────────────────────────────────

asks! {
    DocumentAsk { document: Document, namespace: Uid, limits: Option<Limits> }
    CompAsk { comp: Comp, library: CompLibrary, namespace: Uid, options: CompOptions }
    TimelineAsk {
        timeline: Timeline,
        namespace: Uid,
        audio: Option<TimelineAudio>,
        master: Option<GraphMaster>,
    }
    ManifestAsk { timeline: Timeline, from: Time, to: Time, bytes_per_frame: u64 }
    PsdAsk {
        colour: SourceColour,
        blend_space: ColourSpaceRef,
        namespace: Uid,
        limits: Option<Limits>,
    }
    GifAsk { colour: SourceColour, zero_delay: Time, namespace: Uid, limits: Option<Limits> }
    ImageFileAsk { colour: SourceColour, namespace: Uid, limits: Option<Limits> }
    PdfAsk { import: PdfImportRequest, namespace: Uid }
    FromConvertAsk { request: ConvertRequest, namespace: Uid }
    SvgAsk { import: SvgImportRequest, namespace: Uid }
    LottieAsk { import: LottieImportRequest, namespace: Uid }
    GltfAsk {
        container: GltfContainer,
        canvas: Rect,
        animation: GltfAnimation,
        namespace: Uid,
        limits: Option<Limits>,
    }
}

/// How the attached glTF `file` is packed.
#[derive(Deserialize)]
enum GltfContainer {
    /// A `.gltf`; its buffers and images are attached as `external/<uri>`.
    Json,
    /// A `.glb`.
    Binary,
}

fn from_document_call(request: Json, _: &Objects) -> Answer {
    let r: DocumentAsk = read(request)?;
    let graph = graph_from_document(&r.document, r.namespace, r.limits.as_ref())?;
    made("graph", Object::Graph(Arc::new(graph)))
}

fn from_comp_call(request: Json, _: &Objects) -> Answer {
    let r: CompAsk = read(request)?;
    let graph = graph_from_comp_with(&r.comp, &r.library, r.namespace, &r.options)?;
    made("graph", Object::Graph(Arc::new(graph)))
}

fn from_timeline_call(request: Json, _: &Objects) -> Answer {
    let r: TimelineAsk = read(request)?;
    let graph = graph_from_timeline_with(&r.timeline, r.namespace, r.audio, r.master.as_ref())?;
    made("graph", Object::Graph(Arc::new(graph)))
}

fn export_manifest_call(request: Json, _: &Objects) -> Answer {
    let r: ManifestAsk = read(request)?;
    report(&export_manifest(
        &r.timeline,
        r.from,
        r.to,
        r.bytes_per_frame,
    )?)
}

/// An import's graph and pictures, under the names a render takes.
fn layered(l: LayeredGraph, mut json: Json) -> Answer {
    json["notes"] = json!(l.notes);
    let mut reply = Reply::json(json);
    reply.hold("graph".into(), Object::Graph(Arc::new(l.graph)));
    hold_stills(&mut reply, l.stills);
    Ok(reply)
}

fn hold_stills(reply: &mut Reply, stills: impl IntoIterator<Item = (String, Arc<Image>)>) {
    for (key, still) in stills {
        reply.hold(format!("stills/{key}"), Object::Still(still));
    }
}

fn from_psd_call(request: Json, o: &Objects) -> Answer {
    let r: PsdAsk = read(request)?;
    let file: Arc<Vec<u8>> = o.needed("file")?;
    let graph = graph_from_psd(
        &file,
        &r.colour,
        &r.blend_space,
        r.limits.as_ref(),
        r.namespace,
    )?;
    layered(graph, json!({}))
}

fn from_gif_call(request: Json, o: &Objects) -> Answer {
    let r: GifAsk = read(request)?;
    let file: Arc<Vec<u8>> = o.needed("file")?;
    let made = graph_from_gif(
        &file,
        &r.colour,
        r.zero_delay,
        r.limits.as_ref(),
        r.namespace,
    )?;
    let duration = to_json(&made.duration)?;
    layered(made.content, json!({ "duration": duration }))
}

fn from_tiff_call(request: Json, o: &Objects) -> Answer {
    let r: ImageFileAsk = read(request)?;
    let file: Arc<Vec<u8>> = o.needed("file")?;
    layered(
        graph_from_tiff(&file, &r.colour, r.limits.as_ref(), r.namespace)?,
        json!({}),
    )
}

fn from_eps_call(request: Json, o: &Objects) -> Answer {
    let r: ImageFileAsk = read(request)?;
    let file: Arc<Vec<u8>> = o.needed("file")?;
    layered(
        graph_from_eps(&file, &r.colour, r.limits.as_ref(), r.namespace)?,
        json!({}),
    )
}

fn pdf_reply(done: PdfImportReport) -> Answer {
    let mut reply = Reply::json(Json::Null);
    let mut pages = Vec::new();
    for (i, page) in done.pages.into_iter().enumerate() {
        let name = format!("pages/{i}/graph");
        pages.push(json!({
            "page": page.page,
            "width": page.width,
            "height": page.height,
            "graph": reply.hold(name, Object::Graph(Arc::new(page.graph))),
            "skipped": page.skipped,
        }));
    }
    hold_stills(&mut reply, done.stills);
    for (key, font) in done.fonts {
        reply.hold(format!("fonts/{key}"), Object::Font(font));
    }
    reply.json = json!({
        "pages": pages,
        "skipped": done.skipped,
        "layers": to_json(&done.layers)?,
        "encryption": to_json(&done.encryption)?,
        "fields": to_json(&done.fields)?,
        "fonts_asked": to_json(&done.fonts_asked)?,
        "line": done.line,
    });
    Ok(reply)
}

fn from_pdf_call(request: Json, o: &Objects) -> Answer {
    let mut r: PdfAsk = read_sourced(request, o, "/import", |r: &mut PdfAsk| &mut r.import.source)?;
    r.import.cancel = cancel_of(o)?;
    pdf_reply(graph_from_pdf(r.import, r.namespace)?)
}

fn from_ai_call(request: Json, o: &Objects) -> Answer {
    let mut r: PdfAsk = read_sourced(request, o, "/import", |r: &mut PdfAsk| &mut r.import.source)?;
    r.import.cancel = cancel_of(o)?;
    pdf_reply(graph_from_ai(r.import, r.namespace)?)
}

fn from_convert_call(request: Json, o: &Objects) -> Answer {
    let mut r: FromConvertAsk = read_sourced(request, o, "/request", |r: &mut FromConvertAsk| {
        &mut r.request.source
    })?;
    r.request.sessions = models_of(o)?;
    let lowered = lower_convert_request(&r.request, r.namespace)?;
    let roi = match lowered.area {
        RenderArea::Whole => None,
        RenderArea::Region(rect) => Some(rect),
    };
    let mut reply = Reply::json(json!({
        "outputs": lowered.outputs,
        "roi": to_json(&roi)?,
        "graded": to_json(&lowered.graded)?,
    }));
    reply.hold("graph".into(), Object::Graph(Arc::new(lowered.graph)));
    for (key, bytes) in lowered.files {
        reply.hold(format!("files/{key}"), Object::Bytes(bytes));
    }
    for (key, still) in lowered.stills {
        reply.hold(format!("stills/{key}"), Object::Still(still));
    }
    Ok(reply)
}

fn from_svg_call(request: Json, o: &Objects) -> Answer {
    let mut r: SvgAsk = read_sourced(request, o, "/import", |r: &mut SvgAsk| &mut r.import.source)?;
    r.import.cancel = cancel_of(o)?;
    let done = import_svg(r.import, r.namespace)?;
    let mut reply = Reply::json(json!({
        "width": done.width,
        "height": done.height,
        "skipped": done.skipped,
        "line": done.line,
    }));
    reply.hold("graph".into(), Object::Graph(Arc::new(done.graph)));
    Ok(reply)
}

fn from_lottie_call(request: Json, o: &Objects) -> Answer {
    let mut r: LottieAsk = read_sourced(request, o, "/import", |r: &mut LottieAsk| {
        &mut r.import.source
    })?;
    r.import.cancel = cancel_of(o)?;
    let done = graph_from_lottie(r.import, r.namespace)?;
    let mut reply = Reply::json(json!({
        "width": done.width,
        "height": done.height,
        "rate": to_json(&done.rate)?,
        "start": to_json(&done.start)?,
        "end": to_json(&done.end)?,
        "skipped": done.skipped,
    }));
    reply.hold("graph".into(), Object::Graph(Arc::new(done.graph)));
    hold_stills(&mut reply, done.stills);
    Ok(reply)
}

fn from_gltf_call(request: Json, o: &Objects) -> Answer {
    let r: GltfAsk = read(request)?;
    let file: Arc<Vec<u8>> = o.needed("file")?;
    let attached: Vec<(String, Arc<Vec<u8>>)> = o.group("external/")?;
    let external: HashMap<String, Vec<u8>> = attached
        .into_iter()
        .map(|(uri, bytes)| (uri, (*bytes).clone()))
        .collect();
    let packed = match r.container {
        GltfContainer::Json => GltfFile::Json {
            json: &file,
            external: &external,
        },
        GltfContainer::Binary => {
            if let Some(uri) = external.keys().next() {
                return Err(PixlError::invalid(
                    &format!("external/{uri}"),
                    "a Binary file holds its own buffers",
                ));
            }
            GltfFile::Binary(&file)
        }
    };
    let done = graph_from_gltf(
        packed,
        r.canvas,
        r.animation,
        r.namespace,
        r.limits.as_ref(),
    )?;
    let mut reply = Reply::json(json!({ "skipped": done.skipped }));
    reply.hold("graph".into(), Object::Graph(Arc::new(done.graph)));
    hold_stills(&mut reply, done.stills);
    for (key, mesh) in done.meshes {
        reply.hold(format!("meshes/{key}"), Object::Mesh(mesh));
    }
    Ok(reply)
}

fn export_lottie_call(request: Json, o: &Objects) -> Answer {
    let mut r: LottieExportRequest = read(request)?;
    r.cancel = cancel_of(o)?;
    report(&export_lottie(r)?)
}

// ── Objects ────────────────────────────────────────────────────────────────

/// How the attached `samples` are stored: little-endian, a pixel's channels
/// together, no padding.
#[derive(Clone, Copy, Deserialize)]
enum SampleKind {
    U8,
    U16,
    F16,
    F32,
}

asks! {
    StillAsk { width: u32, height: u32, channels: u8, depth: Depth, cicp: Option<Cicp> }
    PixelsAsk { width: u32, height: u32, channels: u8, samples: SampleKind }
    FontAsk { format: FontFormat, index: u32 }
    PoolAsk { workers: u32 }
    CacheAsk { budget_bytes: usize }
    PinAsk { node: Uid }
    GpuAsk { spec: GpuSpec }
    GpuPrepareAsk { threads: Workers }
    GpuFrameAsk { spec: GpuFrameSpec }
}

/// The attached `samples`, refused by it when they are not exactly this
/// many bytes.
fn samples_of(
    o: &Objects,
    [width, height]: [u32; 2],
    channels: u8,
    bytes_each: usize,
) -> Result<Arc<Vec<u8>>, PixlError> {
    let samples: Arc<Vec<u8>> = o.needed("samples")?;
    let needed = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|n| n.checked_mul(u64::from(channels)))
        .and_then(|n| n.checked_mul(bytes_each as u64));
    if needed != Some(samples.len() as u64) || samples.is_empty() {
        return Err(PixlError::invalid(
            "samples",
            format!(
                "holds {} bytes, not {width} x {height} x {channels} samples of {bytes_each}",
                samples.len()
            ),
        ));
    }
    Ok(samples)
}

/// Its colour is `cicp` or the attached `icc`, one of them. The samples are in
/// this machine's byte order, as an `Image`'s are.
fn still_call(request: Json, o: &Objects) -> Answer {
    let r: StillAsk = read(request)?;
    let icc: Option<Arc<Vec<u8>>> = o.given("icc")?;
    if icc.is_some() == r.cicp.is_some() {
        return Err(PixlError::invalid(
            "cicp",
            "state the still's colour once: cicp, or an attached icc",
        ));
    }
    if !(1..=4).contains(&r.channels) {
        return Err(PixlError::invalid("channels", "must be 1-4"));
    }
    let bytes_each = match r.depth {
        Depth::Eight => 1,
        Depth::Sixteen => 2,
        Depth::F32 => 4,
    };
    let samples = samples_of(o, [r.width, r.height], r.channels, bytes_each)?;
    made(
        "still",
        Object::Still(Arc::new(Image {
            width: r.width,
            height: r.height,
            channels: r.channels,
            depth: r.depth,
            data: (*samples).clone(),
            meta: Meta {
                icc: icc.map(|b| (*b).clone()),
                cicp: r.cicp,
                ..Meta::default()
            },
        })),
    )
}

fn pixels_call(request: Json, o: &Objects) -> Answer {
    let r: PixelsAsk = read(request)?;
    let bytes_each = match r.samples {
        SampleKind::U8 => 1,
        SampleKind::U16 | SampleKind::F16 => 2,
        SampleKind::F32 => 4,
    };
    let bytes = samples_of(o, [r.width, r.height], r.channels, bytes_each)?;
    let halves = || {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect()
    };
    let samples = match r.samples {
        SampleKind::U8 => PixelSamples::U8((*bytes).clone()),
        SampleKind::U16 => PixelSamples::U16(halves()),
        SampleKind::F16 => PixelSamples::F16(halves()),
        SampleKind::F32 => PixelSamples::F32(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ),
    };
    made(
        "pixels",
        Object::Pixels(Arc::new(CallerPixels {
            width: r.width,
            height: r.height,
            channels: r.channels,
            samples,
        })),
    )
}

fn font_call(request: Json, o: &Objects) -> Answer {
    let r: FontAsk = read(request)?;
    let file: Arc<Vec<u8>> = o.needed("file")?;
    let font = FontData::parse((*file).clone(), r.format, r.index)?;
    made("font", Object::Font(Arc::new(font)))
}

fn cancel_call(request: Json, _: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    made("cancel", Object::Cancel(CancelToken::new()))
}

fn pool_call(request: Json, _: &Objects) -> Answer {
    let r: PoolAsk = read(request)?;
    made("pool", Object::Pool(Pool::new(r.workers)?))
}

fn cache_call(request: Json, _: &Objects) -> Answer {
    let r: CacheAsk = read(request)?;
    made("cache", Object::Cache(RenderCache::new(r.budget_bytes)))
}

fn cache_of(o: &Objects) -> Result<Arc<RenderCache>, PixlError> {
    o.needed("cache")
}

fn cache_used_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    report(&cache_of(o)?.used())
}

fn cache_clear_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    cache_of(o)?.clear();
    Ok(Reply::json(json!({})))
}

fn cache_pin_call(request: Json, o: &Objects) -> Answer {
    let r: PinAsk = read(request)?;
    cache_of(o)?.pin(r.node, o.needed("value")?);
    Ok(Reply::json(json!({})))
}

fn cache_unpin_call(request: Json, o: &Objects) -> Answer {
    let r: PinAsk = read(request)?;
    cache_of(o)?.unpin(r.node);
    Ok(Reply::json(json!({})))
}

fn gpu_call(request: Json, o: &Objects) -> Answer {
    let r: GpuAsk = read(request)?;
    let session = match o.given::<Arc<Vec<u8>>>("compiled")? {
        None => GpuSession::open(r.spec)?,
        // SAFETY: the call's contract (docs/engine/bindings.md, pixl.h): the
        // caller's `compiled` is what `gpu_compiled` answered, unchanged.
        Some(compiled) => unsafe { GpuSession::open_compiled(r.spec, &compiled)? },
    };
    let mut reply = Reply::json(json!({
        "adapter": session.adapter(),
        "backend": to_json(&session.backend())?,
        "open_ms": session.open_ms(),
        "compiled_used": session.compiled_used(),
    }));
    reply.hold("gpu".into(), Object::Gpu(session));
    Ok(reply)
}

/// The session's compiled kernels as the object `compiled`; no object where its
/// backend has none to give.
fn gpu_compiled_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    let session: Arc<GpuSession> = o.needed("gpu")?;
    let mut reply = Reply::json(json!({}));
    if let Some(compiled) = session.compiled() {
        reply.hold("compiled".into(), Object::Bytes(Arc::new(compiled)));
    }
    Ok(reply)
}

fn gpu_prepare_call(request: Json, o: &Objects) -> Answer {
    let r: GpuPrepareAsk = read(request)?;
    let session: Arc<GpuSession> = o.needed("gpu")?;
    session.prepare(&r.threads.threads(o)?)?;
    Ok(Reply::json(json!({})))
}

fn gpu_frame_call(request: Json, o: &Objects) -> Answer {
    let r: GpuFrameAsk = read(request)?;
    let samples: Arc<Vec<u8>> = o.needed("samples")?;
    let frame = GpuFrame::upload(o.needed("gpu")?, r.spec, &samples)?;
    let mut reply = Reply::json(json!({ "upload_ms": frame.upload_ms() }));
    reply.hold("frame".into(), Object::Frame(frame));
    Ok(reply)
}

fn texture_frame_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    let texture: Arc<GpuTexture> = o.needed("texture")?;
    made("frame", Object::Frame(texture.frame()?))
}

// ── Models ─────────────────────────────────────────────────────────────────

asks! {
    ModelAsk { model: ModelRef }
}

fn model_call(request: Json, o: &Objects) -> Answer {
    let r: ModelAsk = read(request)?;
    let model = ModelSession::load(r.model, cancel_of(o)?)?;
    let mut reply = Reply::json(json!({
        "load_ms": model.load_ms(),
        "coreml_cache": to_json(&model.coreml_cache())?,
    }));
    reply.hold("model".into(), Object::Model(model));
    Ok(reply)
}

fn embedding_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    let bytes: Arc<Vec<u8>> = o.needed("bytes")?;
    let embedding = PromptEmbedding::from_bytes((*bytes).clone())?;
    let mut reply = Reply::json(Json::Null);
    reply.json = reply.embedding("embedding".into(), embedding)?;
    Ok(reply)
}

fn embedding_bytes_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    let embedding: Arc<PromptEmbedding> = o.needed("embedding")?;
    made("bytes", Object::Bytes(Arc::new(embedding.to_bytes())))
}

fn prompt_call(request: Json, o: &Objects) -> Answer {
    let mut r: PromptSegmentRequest = read(request)?;
    r.embedding = o.given("embedding")?;
    let mask: Option<Arc<Vec<f32>>> = o.given("mask_input")?;
    r.prompt.mask_input = mask.map(|m| (*m).clone());
    r.sessions = models_of(o)?;
    r.cancel = cancel_of(o)?;
    let mut reply = Reply::json(Json::Null);
    reply.json = reply.prompt("planes", segment_prompt(r)?)?;
    Ok(reply)
}

fn concept_call(request: Json, o: &Objects) -> Answer {
    let mut r: ConceptSegmentRequest = read(request)?;
    r.embedding = o.given("embedding")?;
    r.sessions = models_of(o)?;
    r.cancel = cancel_of(o)?;
    let mut reply = Reply::json(Json::Null);
    reply.json = reply.concept(segment_concept(r)?)?;
    Ok(reply)
}

fn benchmark_call(request: Json, o: &Objects) -> Answer {
    let mut r: BenchmarkRequest = read(request)?;
    r.cancel = cancel_of(o)?;
    report(&benchmark(r)?)
}

// ── Live strokes ───────────────────────────────────────────────────────────

/// The node the stroke becomes. All but `Paint` draw on the attached
/// `backdrop`, and `Erase` may take a `mask`: outputs a render kept.
#[derive(Deserialize)]
enum StrokeBrush {
    Paint(PaintStrokes),
    Erase(EraseStrokes),
    Smudge(Smudge),
    Mixer(Mixer),
}

/// Where the stroke's state is held; `Gpu` is the attached `gpu`.
#[derive(Deserialize)]
enum StrokeDevice {
    Cpu,
    Gpu,
}

asks! {
    StrokeBeginAsk {
        brush: StrokeBrush,
        softness: f32,
        flow: f32,
        device: StrokeDevice,
        threads: Workers,
        limits: Option<Limits>,
    }
    StrokeStampAsk { dabs: Vec<Dab>, pens: Vec<PenState>, threads: Workers }
    StrokeImageAsk { rect: Rect, threads: Workers }
}

fn backdrop_of(o: &Objects) -> Result<Arc<ImageValue>, PixlError> {
    match o.needed::<Value>("backdrop")? {
        Value::Image(image) => Ok(image),
        other => Err(PixlError::invalid(
            "backdrop",
            format!("must be a kept picture, got {:?}", other.ty()),
        )),
    }
}

fn stroke_begin_call(request: Json, o: &Objects) -> Answer {
    let r: StrokeBeginAsk = read(request)?;
    let mask = match o.given::<Value>("mask")? {
        None => None,
        Some(Value::Plane(plane)) => Some(plane),
        Some(other) => {
            return Err(PixlError::invalid(
                "mask",
                format!("must be a kept plane, got {:?}", other.ty()),
            ));
        }
    };
    let unread =
        |name: &str| PixlError::invalid(name, "is attached, but this brush does not read it");
    if mask.is_some() && !matches!(r.brush, StrokeBrush::Erase(_)) {
        return Err(unread("mask"));
    }
    let brush = match r.brush {
        StrokeBrush::Paint(node) => {
            if o.given::<Value>("backdrop")?.is_some() {
                return Err(unread("backdrop"));
            }
            LiveBrush::Paint(node)
        }
        StrokeBrush::Erase(node) => LiveBrush::Erase {
            node,
            backdrop: backdrop_of(o)?,
            mask,
        },
        StrokeBrush::Smudge(node) => LiveBrush::Smudge {
            node,
            backdrop: backdrop_of(o)?,
        },
        StrokeBrush::Mixer(node) => LiveBrush::Mixer {
            node,
            backdrop: backdrop_of(o)?,
        },
    };
    let threads = r.threads.threads(o)?;
    let on = match (r.device, o.given::<Arc<GpuSession>>("gpu")?) {
        (StrokeDevice::Cpu, None) => LiveDevice::Cpu,
        (StrokeDevice::Cpu, Some(_)) => {
            return Err(PixlError::invalid(
                "device",
                "is Cpu, but a gpu is attached",
            ));
        }
        (StrokeDevice::Gpu, _) => LiveDevice::Gpu(o.needed("gpu")?),
    };
    let stroke = LiveStroke::begin(brush, r.softness, r.flow, &on, r.limits.as_ref(), &threads)?;
    made("stroke", Object::Stroke(Taken::new(stroke)))
}

fn stroke_of(o: &Objects) -> Result<Arc<Taken<LiveStroke>>, PixlError> {
    o.needed("stroke")
}

fn stroke_stamp_call(request: Json, o: &Objects) -> Answer {
    let r: StrokeStampAsk = read(request)?;
    let (threads, cancel) = (r.threads.threads(o)?, cancel_of(o)?);
    let update = stroke_of(o)?.with("stroke", |held| {
        held.as_mut().ok_or_else(|| gone("stroke"))?.stamp(
            &r.dabs,
            &r.pens,
            &threads,
            cancel.as_ref(),
        )
    })?;
    let mut reply = Reply::json(Json::Null);
    let image = reply.picture("image", update.image)?;
    reply.json = json!({ "dirty": to_json(&update.dirty)?, "image": image });
    Ok(reply)
}

fn stroke_image_call(request: Json, o: &Objects) -> Answer {
    let r: StrokeImageAsk = read(request)?;
    let threads = r.threads.threads(o)?;
    let image = stroke_of(o)?.with("stroke", |held| {
        held.as_mut()
            .ok_or_else(|| gone("stroke"))?
            .image(r.rect, &threads)
    })?;
    let mut reply = Reply::json(Json::Null);
    reply.json = reply.picture("image", image)?;
    Ok(reply)
}

/// The finished node, for an edit; the stroke is used up.
fn stroke_finish_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    let stroke = stroke_of(o)?.take("stroke")?;
    Ok(Reply::json(json!({ "kind": to_json(&stroke.finish())? })))
}

// ── Sound ──────────────────────────────────────────────────────────────────

asks! {
    SoundAsk { rate: u32, channels: u16, start: Time }
    FromPcmAsk { format: PcmFormat, rate: u32, channels: u16, start: Time }
    ToPcmAsk { format: PcmFormat, dither: Dither }
    FramePlanesAsk { layout: FrameLayout, width: u32, height: u32 }
    ReadFlacAsk { range: Option<Range<u64>>, max_samples: u64 }
    WriteFlacAsk { settings: FlacEncode }
    CompileAsk { output: String, tempo: TempoMap, config: Config }
    BounceAsk { from: i64, frames: u64 }
}

fn sound_call(request: Json, o: &Objects) -> Answer {
    let r: SoundAsk = read(request)?;
    let samples: Arc<Vec<f32>> = o.needed("samples")?;
    if r.rate == 0 || r.channels == 0 {
        return Err(PixlError::invalid(
            if r.rate == 0 { "rate" } else { "channels" },
            "must be at least 1",
        ));
    }
    if Time::new(r.start.ticks, r.start.timescale).is_none() {
        return Err(PixlError::invalid("start", "timescale must be at least 1"));
    }
    if !samples.len().is_multiple_of(usize::from(r.channels)) {
        return Err(PixlError::invalid(
            "samples",
            "is not a whole number of frames",
        ));
    }
    made(
        "sound",
        Object::Sound(Arc::new(AudioValue {
            samples: (*samples).clone(),
            rate: r.rate,
            channels: r.channels,
            start: r.start,
        })),
    )
}

fn sound_from_pcm_call(request: Json, o: &Objects) -> Answer {
    let r: FromPcmAsk = read(request)?;
    let samples: Arc<Vec<u8>> = o.needed("samples")?;
    let sound = r.format.read(&samples, r.rate, r.channels, r.start)?;
    made("sound", Object::Sound(Arc::new(sound)))
}

fn pcm_from_sound_call(request: Json, o: &Objects) -> Answer {
    let r: ToPcmAsk = read(request)?;
    let sound: Arc<AudioValue> = o.needed("sound")?;
    let samples = r.format.write(&sound, r.dither)?;
    let mut reply = Reply::json(json!({
        "rate": sound.rate,
        "channels": sound.channels,
        "start": to_json(&sound.start)?,
    }));
    reply.hold("samples".into(), Object::Bytes(Arc::new(samples)));
    Ok(reply)
}

/// Where `EncodeFrame` puts each plane, and what a row of it holds.
fn frame_planes_call(request: Json, _: &Objects) -> Answer {
    let r: FramePlanesAsk = read(request)?;
    let (planes, bytes) = r.layout.packed(r.width, r.height);
    report(&json!({
        "planes": to_json(&planes)?,
        "sizes": to_json(&r.layout.plane_sizes(r.width, r.height))?,
        "bytes": bytes,
    }))
}

fn sound_samples_call(request: Json, o: &Objects) -> Answer {
    let Nothing {} = read(request)?;
    let sound: Arc<AudioValue> = o.needed("sound")?;
    let mut reply = Reply::json(json!({
        "rate": sound.rate,
        "channels": sound.channels,
        "start": to_json(&sound.start)?,
    }));
    reply.hold(
        "samples".into(),
        Object::Floats(Arc::new(sound.samples.clone())),
    );
    Ok(reply)
}

fn read_flac_call(request: Json, o: &Objects) -> Answer {
    let r: ReadFlacAsk = read(request)?;
    let file: Arc<Vec<u8>> = o.needed("file")?;
    let (sound, info, tags) = read_flac(&file, r.range, r.max_samples)?;
    let mut reply = Reply::json(json!({ "info": to_json(&info)?, "tags": tags }));
    reply.hold("sound".into(), Object::Sound(Arc::new(sound)));
    Ok(reply)
}

fn write_flac_call(request: Json, o: &Objects) -> Answer {
    let r: WriteFlacAsk = read(request)?;
    let sound: Arc<AudioValue> = o.needed("sound")?;
    let done = write_flac(&sound, &r.settings)?;
    let mut reply = Reply::json(json!({ "clipped": done.clipped }));
    reply.hold("file".into(), Object::Bytes(Arc::new(done.bytes)));
    Ok(reply)
}

/// No plug-in crosses here: a graph that names one is refused.
fn compile_audio_call(request: Json, o: &Objects) -> Answer {
    let r: CompileAsk = read(request)?;
    let program = compile(
        &*graph_of(o)?,
        &r.output,
        r.tempo,
        r.config,
        &o.group("audio_sources/")?,
        &mut |_| None,
        cancel_of(o)?.as_ref(),
    )?;
    made("program", Object::Program(Taken::new(Box::new(program))))
}

fn audio_error(e: AudioError) -> PixlError {
    match e {
        AudioError::Invalid { field, detail } => PixlError::invalid(&field, detail),
        AudioError::Format { format, detail } => PixlError::Unsupported {
            operation: format.to_string(),
            detail,
        },
        AudioError::Stopped => PixlError::Cancelled {
            stage: "audio".to_string(),
        },
    }
}

/// The program is used up, as its units' state is.
fn bounce_call(request: Json, o: &Objects) -> Answer {
    let r: BounceAsk = read(request)?;
    let cancel = cancel_of(o)?;
    let program = o
        .needed::<Arc<Taken<Box<pixl_engine::pixl_audio::Program>>>>("program")?
        .take("program")?;
    let pcm = Runtime::bounce(program, r.from, r.frames, || {
        cancel.as_ref().is_some_and(|c| c.is_cancelled())
    })
    .map_err(audio_error)?
    .ok_or_else(|| PixlError::Cancelled {
        stage: "bounce".to_string(),
    })?;
    let start = Time::new(r.from, pcm.rate)
        .ok_or_else(|| PixlError::invalid("from", "is past what a Time holds"))?;
    made(
        "sound",
        Object::Sound(Arc::new(AudioValue {
            samples: pcm.samples,
            rate: pcm.rate,
            channels: pcm.channels,
            start,
        })),
    )
}
