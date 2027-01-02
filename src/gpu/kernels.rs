//! What each node runs on the GPU, as data: a node kind's line in
//! `node_kinds!` names its packer (`Solid(..) => crate::gpu::kernels::solid`),
//! and the packer turns its payload into a [`GpuWork`]: the [`OpSpec`]s it
//! dispatches, on which buffers, with which field words. A kind with no
//! packer is [`GpuKernel::None`], and under `Placement::Gpu` the render
//! refuses it by the node's field ([`refusal`], the one text).
//!
//! The packers are plain data transforms (no device), compiled in every
//! build; the executor (`exec.rs`) runs them.

use std::any::Any;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use sha2::{Digest, Sha256};

use super::exec::Resident;
use super::spec::{
    BACKDROP_MIX, BOXES, Build, COMPOSITE, CORNER_PIN, CUT, DISPLACEMENT, FEATHER, FRAME_INGEST,
    FRAME_PACK, FRAME_UNPACK, FRAMING, GAUSSIAN, LIQUIFY, MASK_GRADIENT, MESH_WARP, OpSpec,
    PATH_SHAPE_WORDS, PLACE, PLANE_ALGEBRA, PLANE_OFFSET, POLYGON, Pack, ParityClass, RAMP,
    RESAMPLE, RUN_GROUND, SET_ALPHA, SOLID, STAMPS, Sampler, TILE_IMAGE, TO_PLANE, TURN, VECTOR,
    WARP_GRID, WEIGHTED_SUM, WIPE, kernel_word, lies_plain,
};
use super::{GpuBuffer, GpuFrame, GpuSample, Program, WORKGROUP, Way, mask, paint};
use crate::cancel::Cancel;
use crate::color::cms::{self, AnalyticParts};
use crate::color::grade::{BLEND_MODES, BlendMode, GradeReport};
use crate::color::grade_run::{self};
use crate::color::mask::{MaskMode, MaskShape};
use crate::color::mask_run::{self, Gradient};
use crate::color::master::WHITE_NITS;
use crate::document::layer_picture;
use crate::error::PixlError;
use crate::frame::FrameLayout;
use crate::frame::{FrameSample, Packing, Unpacking};
use crate::graph::nodes::document::DOCUMENT_COLOUR;
use crate::graph::nodes::document::liquify::warp_box;
use crate::graph::nodes::document::raster_image::RasterImage;
use crate::graph::nodes::pipeline::encode_file::{OutputSignal, way_out};
use crate::graph::nodes::pipeline::{
    SourceColour, carried, entered, entered_planes, known_space, source_primaries,
};
use crate::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelSamples, PixelSource, SignalRange, raise,
};
use crate::graph::nodes::place::PlaneMap;
use crate::graph::nodes::planes::{Generator, one_shape};
use crate::graph::nodes::shapes::{self, ShapeLayer, Shapes};
use crate::graph::nodes::still::Still;
use crate::graph::nodes::time::sequence::Motion;
use crate::graph::{
    ColourState, Frame, Geometry, ImagePlanes, ImageValue, NodeKey, NodeKind, PlanCx, PlaneRole,
    PlaneValue, Rect, RenderCache, Uid,
};
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::par;
use crate::request::Depth;
use crate::request::Dither;
use crate::time::Rational;
use crate::vector_tiles::{Grid, TILE_WORDS};

/// The fewest knots of leaves' paths worth a thread of their own.
pub(crate) const LEAF_KNOTS: usize = 64;

/// Whether a node runs on the GPU, and how.
#[allow(clippy::large_enum_variant)]
pub enum GpuKernel {
    /// No kernel: under `Placement::Gpu` the node is refused by its field
    /// with this reason (place it on the CPU by `Placement::PerNode`).
    None(NoKernel),
    /// The node's dispatches.
    Work(GpuWork),
}

/// Why a node has no GPU kernel, in words.
pub struct NoKernel(pub(crate) String);

impl GpuKernel {
    pub(crate) fn none(why: impl Into<String>) -> GpuKernel {
        GpuKernel::None(NoKernel(why.into()))
    }
}

/// The reason a kind without a packer in `node_kinds!` gives.
pub(crate) const NO_PACKER: &str = "its work is the CPU's";

/// The kinds whose packer is [`GpuWork::graded`]: they work on their input's
/// own picture, so one feeding another alone is an intermediate state of a
/// pass, not a value worth keeping.
const GRADES: [&str; 8] = [
    "GradeOps",
    "ToneMap",
    "Expand",
    "PeakLimit",
    "HeadroomCeiling",
    "DisplayToneMap",
    "GamutCompression",
    "MasterLook",
];

/// Whether `kind` grades its input in place ([`GRADES`]).
pub(crate) fn grades(kind: &str) -> bool {
    GRADES.contains(&kind)
}

/// The refusal of a node the GPU can't run, by its field: the one text.
pub(crate) fn refusal(field: &str, kind: &str, why: &str) -> PixlError {
    PixlError::invalid(
        field,
        format!(
            "{kind} has no GPU kernel ({why}); name it in Placement::PerNode's cpu_nodes, or render on Placement::Cpu"
        ),
    )
}

/// What an image's channels are (`ImageValue`'s `planes` and `primaries`):
/// kept by a node that only moves or cuts pixels, [`Basis::WORKING`] where
/// colour is mixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Basis {
    pub planes: ImagePlanes,
    pub primaries: [[f32; 3]; 3],
}

impl Basis {
    pub(crate) const WORKING: Basis = Basis {
        planes: ImagePlanes::Frame,
        primaries: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };

    pub(crate) fn of(img: &crate::graph::ImageValue) -> Basis {
        Basis {
            planes: img.planes,
            primaries: img.primaries,
        }
    }
}

/// What a raster value on the device holds, beside its rectangle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Layout {
    /// Colour (`channels` samples a pixel, interleaved), then the alpha
    /// plane when `alpha`.
    Image {
        channels: u8,
        alpha: bool,
        colour: ColourState,
        basis: Basis,
    },
    /// One sample a pixel.
    Plane { role: PlaneRole },
    /// `len` bytes made of the picture in the rectangle, four to a word: an
    /// encoder's frame. No kernel reads one.
    Bytes { len: u64 },
}

impl Layout {
    /// Colour samples a pixel (0 for a plane, whose one sample is counted
    /// as the "colour" of [`Layout::samples`]).
    pub(crate) fn channels(self) -> u32 {
        match self {
            Layout::Image { channels, .. } => u32::from(channels),
            Layout::Plane { .. } | Layout::Bytes { .. } => 0,
        }
    }

    pub(crate) fn has_alpha(self) -> bool {
        match self {
            Layout::Image { alpha, .. } => alpha,
            Layout::Plane { .. } | Layout::Bytes { .. } => false,
        }
    }

    /// Floats over `pixels` pixels.
    pub(crate) fn samples(self, pixels: u64) -> u64 {
        match self {
            Layout::Image {
                channels, alpha, ..
            } => pixels * (u64::from(channels) + u64::from(alpha)),
            Layout::Plane { .. } => pixels,
            Layout::Bytes { len } => len.div_ceil(4),
        }
    }

    /// The first sample held to `0..=1` by the check: the alpha plane, a
    /// coverage plane's every sample, or none (`samples`).
    pub(crate) fn bounded_from(self, pixels: u64) -> u64 {
        match self {
            Layout::Image { channels, .. } => pixels * u64::from(channels),
            Layout::Plane {
                role: PlaneRole::Coverage,
            } => 0,
            Layout::Plane {
                role: PlaneRole::Key | PlaneRole::Depth | PlaneRole::Flow | PlaneRole::Weight,
            } => pixels,
            Layout::Bytes { len } => len.div_ceil(4),
        }
    }
}

/// A raster value's rectangle and layout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    pub rect: Rect,
    pub layout: Layout,
}

/// A plane or a list of `w × h` words.
pub(super) fn words(w: usize, h: usize) -> Shape {
    Shape {
        rect: Rect::new(0, 0, w as u32, h as u32),
        layout: Layout::Plane {
            role: PlaneRole::Weight,
        },
    }
}

/// What a packer sees: the node's planning context (its inputs' extents,
/// its parameters' values), its field, the rectangle it makes, and each
/// raster input's shape as delivered (by its port, in input order).
pub struct GpuCx<'a> {
    pub plan: PlanCx<'a>,
    pub field: &'a str,
    pub out: Rect,
    pub inputs: crate::graph::Few<(usize, Shape)>,
    /// The caller's frames (`Resources::gpu_frames`).
    pub frames: &'a std::collections::HashMap<String, Arc<GpuFrame>>,
    /// The session the node runs on.
    pub session: &'a Arc<super::GpuSession>,
    /// The fast paths the caller states.
    pub fast: &'a [crate::graph::FastPath],
    /// The colour a scene's render lays its own picture on, in place of the
    /// composite that reads it.
    pub(crate) lay: Option<SceneGround>,
    /// The caller's CPU threads and cancel, for the part of a node that
    /// runs on the host (a learned demosaic).
    pub threads: usize,
    pub cancel: Cancel<'a>,
    /// The caller's cache and the key of the first input that is no
    /// parameter, or of a source with none its own key at its own size, for
    /// a node that keeps values of its own (a retouch, a scene's tables, a
    /// source's samples).
    pub(crate) kept: Option<(&'a RenderCache, NodeKey)>,
    /// The caller's cache itself, for a host step that outlives this.
    pub(crate) cache: Option<&'a Arc<RenderCache>>,
    /// A fill's or a stroke's own key at no scale or rectangle, which its
    /// path's words are filed under in the cache; of a `Shapes` node, its
    /// payload's digest, which its list is kept under.
    pub(crate) own: Option<NodeKey>,
    /// The node: a `Shapes` finds the list it last kept by it.
    pub(crate) uid: Uid,
    /// A grade node's measurements of its whole input, kept and made.
    pub(crate) measured: Option<&'a crate::held::Measured>,
    /// Each input's key with its port, in edge order ([`crate::graph::EvalCx`]'s).
    pub(crate) read: &'a [(usize, NodeKey)],
}

impl GpuCx<'_> {
    /// The first raster input on `port`: its index in [`GpuCx::inputs`]
    /// and its shape.
    pub(crate) fn input(&self, port: usize) -> Option<(usize, Shape)> {
        self.inputs
            .iter()
            .enumerate()
            .find(|(_, (p, _))| *p == port)
            .map(|(k, (_, s))| (k, *s))
    }

    pub(super) fn image(
        &self,
        port: usize,
    ) -> Result<(usize, Shape, u8, bool, ColourState), PixlError> {
        match self.input(port) {
            Some((
                k,
                s @ Shape {
                    layout:
                        Layout::Image {
                            channels,
                            alpha,
                            colour,
                            ..
                        },
                    ..
                },
            )) => Ok((k, s, channels, alpha, colour)),
            Some(_) | None => Err(PixlError::invariant(
                self.field,
                format!("no image on port {port}"),
            )),
        }
    }

    pub(super) fn plane(&self, port: usize) -> Result<(usize, Shape), PixlError> {
        match self.input(port) {
            Some((
                k,
                s @ Shape {
                    layout: Layout::Plane { .. },
                    ..
                },
            )) => Ok((k, s)),
            Some(_) | None => Err(PixlError::invariant(
                self.field,
                format!("no plane on port {port}"),
            )),
        }
    }
}

/// Words a packer hands the device: what they are, and themselves.
pub struct Upload {
    pub shape: Shape,
    pub words: Words,
}

/// An upload's words and their owner: a packer's own, or a caller's as they
/// stand, written to the device without a copy of the host's. Bytes and
/// floats go as they lie in memory, little-endian, as every platform PIXL
/// builds for is.
pub enum Words {
    /// Words a packer made.
    Made(Vec<u32>),
    /// Floats a packer made, as their bits.
    Floats(Vec<f32>),
    /// A caller's bytes, four to a word; a tail short of a word is padded
    /// with zeros.
    Bytes(Arc<Vec<u8>>),
    /// A picture's samples on the host: colour, then alpha.
    Image(Arc<ImageValue>),
    /// A caller's still, its samples as stored.
    Still(Arc<Image>),
    /// A caller's decoded samples as stored.
    Pixels(Arc<CallerPixels>),
    /// A plane's samples.
    Plane(Arc<PlaneValue>),
}

impl Words {
    /// The bytes to write, one run after the other (the second empty but for
    /// a picture with alpha); refused for a picture that is not on the host.
    pub(crate) fn runs(&self) -> Result<[&[u8]; 2], PixlError> {
        let none: &[u8] = &[];
        Ok(match self {
            Words::Made(w) => [bytemuck::cast_slice(w), none],
            Words::Floats(f) => [bytemuck::cast_slice(f), none],
            Words::Bytes(b) => [b.as_slice(), none],
            Words::Image(img) => [
                bytemuck::cast_slice(img.rgb.cpu()?),
                match &img.alpha {
                    Some(a) => bytemuck::cast_slice(a.cpu()?),
                    None => none,
                },
            ],
            Words::Plane(p) => [bytemuck::cast_slice(&p.data), none],
            Words::Still(img) => [img.data.as_slice(), none],
            Words::Pixels(p) => [
                match &p.samples {
                    PixelSamples::U8(v) => v.as_slice(),
                    PixelSamples::U16(v) | PixelSamples::F16(v) => bytemuck::cast_slice(v),
                    PixelSamples::F32(v) => bytemuck::cast_slice(v),
                },
                none,
            ],
        })
    }
}

/// What a node's kernels count (`flags` holds `len` zeroed words for them
/// alone), and the report's line (or the refusal) those make, read with whatever the render
/// reads back.
pub struct Count {
    pub len: u64,
    #[allow(clippy::type_complexity)]
    pub line: Box<dyn FnOnce(&[u32]) -> Result<String, PixlError> + Send>,
}

/// A buffer a dispatch binds.
#[derive(Clone)]
pub enum Buf {
    /// The node's output.
    Output,
    /// One of [`GpuWork::buffers`].
    Work(usize),
    /// Raster input `k` of [`GpuCx::inputs`].
    Input(usize),
    /// One of [`GpuWork::uploads`].
    Upload(usize),
    /// A caller's frame, read as its raw words.
    Frame(Arc<GpuFrame>),
    /// A value the caller's cache holds for the node.
    Held(Arc<Resident>),
}

/// How many threads a dispatch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Threads {
    /// One a pixel of its destination.
    Destination,
    /// This many (a pass over another grid than the destination's, as the
    /// resize's across pass over the source's rows).
    Count(u32),
}

/// One dispatch of a spec's entry point.
pub struct KernelStep {
    pub spec: &'static OpSpec,
    pub entry: &'static str,
    pub threads: Threads,
    pub dst: Buf,
    /// Up to three; `None` binds nothing in that place.
    pub sources: [Option<Buf>; 3],
    pub fields: Vec<u32>,
}

/// What a composite draws as it lays it, its inputs not made by themselves
/// (`plan.rs`).
pub(crate) enum Drawn {
    /// A `Place` as `over`.
    Stamp(Stamp),
    /// `over` as document paths, bottom first, each laid Normal at opacity 1
    /// on the one before, seen where every path of `clips` covers (as its
    /// mask does; none for no mask).
    Paths {
        paints: Vec<Inked>,
        clips: Vec<Inked>,
    },
}

/// A `Place` not made: the placement, and the rectangle it would have made.
pub(crate) struct Stamp {
    pub map: PlaneMap,
    pub resampler: crate::request::Resampler,
    pub rect: Rect,
}

/// A document path's words ([`InkJob::ink`]) and the rectangle its picture would
/// have been made on, which its tiles count in.
#[derive(Clone)]
pub(crate) struct Inked {
    pub ink: Arc<PathInk>,
    pub rect: Rect,
}

/// What a document path's coverage and paint are read from
/// (`ops/vector_parts.wgsl`).
#[derive(Clone)]
pub(crate) struct PathInk {
    /// The header (`load_ink`, or `load_ramp` for a ramp fill).
    pub(super) shape: [u32; PATH_SHAPE_WORDS as usize],
    pub(super) words: Arc<PathWords>,
}

/// The words of a path the device reads from a buffer.
pub(crate) struct PathWords {
    /// The paint's stops, then a stroke's width profile.
    pub(super) data: Vec<u32>,
    /// `vector_tiles`' upload; none without a path.
    pub(super) lists: Vec<u32>,
}

impl PathWords {
    pub(super) fn len(&self) -> usize {
        self.data.len() + self.lists.len()
    }
}

impl PathInk {
    /// This header over `of`'s words, which are its own filed once before.
    pub(crate) fn sharing(self, of: &Filed) -> PathInk {
        PathInk {
            words: of.words.clone(),
            ..self
        }
    }
}

/// A path's words and the header's words of the tiles they are filed by
/// ([`InkJob::file`]): what a zoom inside one octave and a pan keep.
pub(crate) struct Filed {
    tiles: [u32; TILE_WORDS],
    words: Arc<PathWords>,
}

impl Filed {
    /// What the caller's cache is charged for it.
    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of::<Filed>() + std::mem::size_of::<PathWords>() + 4 * self.words.len()
    }
}

/// The widest words of a path a cache was last asked for on tiles of one size,
/// and their key ([`held_words`]).
struct Widest(Grid, NodeKey);

/// The words of `path` (its node's key at no scale or rectangle) that serve
/// `grid`, and their key: those filed by it, else by a wider one, so a part of a
/// picture files nothing the whole has. Where there are none, the key to keep
/// them under.
pub(crate) fn held_words(
    cache: &RenderCache,
    path: NodeKey,
    grid: Option<Grid>,
) -> (NodeKey, Option<Arc<Filed>>) {
    let of = |key: &NodeKey| cache.state(key)?.downcast::<Filed>().ok();
    let key = Grid::key(path, grid);
    if let Some(filed) = of(&key) {
        return (key, Some(filed));
    }
    let Some(grid) = grid else {
        return (key, None);
    };
    let note = grid.widest_key(path);
    let widest = cache.state(&note).and_then(|s| s.downcast::<Widest>().ok());
    if let Some(w) = &widest {
        if w.0.holds(grid)
            && let Some(filed) = of(&w.1)
        {
            return (w.1, Some(filed));
        }
        if w.0.tiles() > grid.tiles() && of(&w.1).is_some() {
            return (key, None);
        }
    }
    cache.put_state(
        note,
        Arc::new(Widest(grid, key)),
        std::mem::size_of::<Widest>(),
    );
    (key, None)
}

/// Layers of document paths laid on the output by the `paths` kernel, in
/// order; a run of these on one picture is one dispatch
/// (`device::Recorder::path`).
pub struct PathStep {
    /// Each layer's record (`tpl_paths.wgsl`), end to end and of one length,
    /// but for its last three words (where its entries lie and how many paint
    /// and clip), which the recorder states.
    pub records: Vec<u32>,
    /// What each record is of.
    pub layers: Vec<PathLayer>,
    /// The layers' entries end to end, each layer's paints then its clips:
    /// each one's picture (x, y, width, height) and words.
    pub(crate) entries: Vec<([u32; 4], PathInk)>,
}

/// One layer of a [`PathStep`].
pub struct PathLayer {
    /// How many entries are its own.
    pub entries: u32,
    /// How many of those paint.
    pub paints: u32,
    /// What it may touch, on the canvas: inside the output.
    pub area: Rect,
}

/// `area` as an entry states its picture: x, y, width, height.
fn entry_corner(area: Rect) -> Result<[u32; 4], PixlError> {
    let [x, y] = [i32_of(area.x)? as u32, i32_of(area.y)? as u32];
    Ok([x, y, area.width, area.height])
}

/// A layer's record (`tpl_paths.wgsl`) but for its last three words, added to
/// `records`: it may touch `area` and is laid at `opacity` with `blend`;
/// `frame` is what `Dissolve` counts in.
fn path_record(
    records: &mut Vec<u32>,
    area: Rect,
    opacity: f32,
    frame: Rect,
    blend: &[u32],
) -> Result<(), PixlError> {
    for v in [area.x, area.y, area.right(), area.bottom()] {
        records.push(i32_of(v)? as u32);
    }
    records.push(opacity.to_bits());
    for v in [frame.x, frame.y] {
        records.push(i32_of(v)? as u32);
    }
    records.push(frame.width);
    records.extend_from_slice(blend);
    Ok(())
}

/// One layer laid on the output by the `stamps` kernel: a picture through a
/// plane's map, or read at the pixel as `Composite` reads it; a run of these on
/// one picture is one dispatch (`device::Recorder::stamp`). Where the picture
/// it lies on is not taken over (`GpuWork::onto`), the run starts from it; a
/// flat colour there is stated to the run ([`GpuWork::ground`]).
pub struct StampStep {
    /// The picture laid.
    pub from: Buf,
    /// Its coverage plane, read at the pixel.
    pub mask: Option<Buf>,
    /// This one's record (`tpl_stamps.wgsl`), its source slots 0: the
    /// recorder states them.
    pub record: Vec<u32>,
    /// What it may touch, on the canvas: inside the output.
    pub area: Rect,
    /// Whether it replaces all of `area`, whatever lies under: Normal at 1
    /// from a picture with no alpha, and no mask.
    pub hides: bool,
    pub parity: ParityClass,
}

/// A picture or a plane a run reads: its buffer and its descriptor.
pub(crate) type Source = (Arc<GpuBuffer>, [u32; 7]);

/// The opaque colour under a scene that a plain composite lays on it: the
/// scene's last dispatch writes the composite's picture, of `colour`'s state.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SceneGround {
    pub under: [f32; 3],
    pub opacity: f32,
    pub colour: ColourState,
}

/// What a run starts from.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // no recorder reads it
pub(crate) enum Base {
    /// None stated: it draws on what the picture drawn on holds.
    Nothing,
    /// An opaque colour (linear PixlRGB) at every pixel, no buffer bound.
    Colour([f32; 3]),
    /// This picture, at every pixel.
    Picture(Source),
}

impl Base {
    /// A colour written where a dispatch's header states it ([`RUN_GROUND`]).
    pub(crate) fn state(&self, header: &mut [u32]) {
        if let Base::Colour([r, g, b]) = *self {
            header[RUN_GROUND..RUN_GROUND + 4].copy_from_slice(&[
                r.to_bits(),
                g.to_bits(),
                b.to_bits(),
                1,
            ]);
        }
    }
}

/// One [`StampStep`] as the recorder takes it, its buffers found.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // no recorder reads it
pub(crate) struct Layer<'a> {
    /// The picture drawn on, and its descriptor.
    pub on: &'a Arc<GpuBuffer>,
    pub head: [u32; 7],
    /// What `on` starts from where it holds nothing yet.
    pub base: Base,
    pub from: Source,
    pub mask: Option<Source>,
    /// [`StampStep::record`].
    pub record: &'a [u32],
    /// [`StampStep::area`] in `on`'s own pixels: x0, y0, x1, y1, half open.
    pub area: [u32; 4],
    pub hides: bool,
}

/// A grade program (the grade family's kernels, `plan_grade_held`) run on
/// `from`'s picture into `on`, a buffer of its shape; the executor makes them
/// one buffer when nothing else reads `from`.
pub struct GradeStep {
    pub from: Buf,
    pub on: Buf,
    pub program: Program,
    pub report: GradeReport,
    pub parity: ParityClass,
}

/// One step of a node's work, in order.
pub enum Step {
    Kernel(KernelStep),
    Draw(DrawStep),
    Stamp(StampStep),
    Path(PathStep),
    Grade(GradeStep),
    Host(HostStep),
    /// A line of the node's report, known when planned.
    Line(String),
    /// These words written into the buffer from that word on (an upload into
    /// part of a buffer that steps fill the rest of).
    Write(Buf, u64, Vec<u32>),
    /// The buffer as it stands is checked, and kept in the caller's cache
    /// under the key once the render has passed. Nothing writes it after.
    Keep(Buf, NodeKey),
    /// A caller's samples as they stand, kept likewise but not checked: their
    /// words need not be numbers.
    Stow(Buf, NodeKey),
    /// This many words of a held value copied to the scratch's start, by the
    /// encoder: no kernel runs.
    Load(Arc<Resident>, u64),
    /// This many words of the scratch's start copied into the buffer,
    /// likewise.
    Save(Buf, u64),
}

/// Who decides what a triangle covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edges {
    /// The kernel's own test of each sample.
    Tested,
    /// The hardware (`FastPath::HardwareEdges`).
    Hardware,
}

/// A render pass over a scene's triangles (`card.rs`), its numbers copied into
/// the node's scratch.
pub struct DrawStep {
    /// The view's buffer, its records among its words.
    pub view: Buf,
    /// The pass's words (`ops/scene_card.wgsl`'s `p`).
    pub words: Vec<u32>,
    /// The targets' width and height.
    pub size: [u32; 2],
    pub edges: Edges,
    pub vertices: u32,
    /// The scratch word the numbers start at, and the words a row.
    pub at: u64,
    pub stride: u32,
    /// A pixel's in the targets (`device::Draw::samples`).
    pub samples: u32,
}

/// A part of a node's work that is serial by nature, run on the caller's
/// threads between dispatches: each of `from`'s samples read back, what `make`
/// makes of them written to `to`, and its line.
pub struct HostStep {
    pub from: Vec<Buf>,
    pub to: Buf,
    #[allow(clippy::type_complexity)]
    pub make:
        Box<dyn FnOnce(Vec<Vec<f32>>, Cancel) -> Result<(Vec<f32>, String), PixlError> + Send>,
}

/// A node's work on the device: its output's layout (on the node's
/// rectangle), what it uploads, intermediate buffers, the scratch's floats,
/// its steps, and what they count.
pub struct GpuWork {
    pub output: Layout,
    pub uploads: Vec<Upload>,
    pub buffers: Vec<Shape>,
    pub scratch: u64,
    pub steps: Vec<Step>,
    pub count: Option<Count>,
    /// The raster input the output starts as, before the steps: its own buffer
    /// when nothing else reads it, a copy otherwise.
    pub onto: Option<usize>,
    /// The raster input that is an opaque flat colour, not made (`plan.rs`),
    /// and that colour: what reads it starts from the colour.
    pub ground: Option<(usize, [f32; 3])>,
}

impl GpuWork {
    /// No step yet, into `output`.
    pub(crate) fn of(output: Layout) -> GpuWork {
        GpuWork {
            output,
            uploads: Vec::new(),
            buffers: Vec::new(),
            scratch: 0,
            steps: Vec::new(),
            count: None,
            onto: None,
            ground: None,
        }
    }

    /// Raster input `k`, of shape `s`, graded over its whole delivered
    /// rectangle (a measure sees what the CPU's does), then cut to `out`
    /// where that is another rectangle.
    pub(crate) fn graded(
        (k, s): (usize, Shape),
        out: Rect,
        output: Layout,
        program: Program,
        report: GradeReport,
        parity: ParityClass,
    ) -> Result<GpuKernel, PixlError> {
        let grade = |on: Buf| {
            Step::Grade(GradeStep {
                from: Buf::Input(k),
                on,
                program,
                report,
                parity,
            })
        };
        let (buffers, steps) = match s.rect == out {
            true => (Vec::new(), vec![grade(Buf::Output)]),
            false => (
                vec![s],
                vec![
                    grade(Buf::Work(0)),
                    Step::Kernel(cut(Buf::Work(0), Buf::Output)?),
                ],
            ),
        };
        Ok(GpuKernel::Work(GpuWork {
            buffers,
            steps,
            ..GpuWork::of(output)
        }))
    }

    /// The raster input this work grades straight into its output and reads
    /// nowhere else, if it is that work.
    pub(crate) fn grades_whole(&self) -> Option<usize> {
        match self.steps.as_slice() {
            [
                Step::Grade(GradeStep {
                    from: Buf::Input(k),
                    on: Buf::Output,
                    ..
                }),
            ] => Some(*k),
            _ => None,
        }
    }

    /// Whether this work is one pass over the picture and nothing else: no
    /// neighbour read, no pause.
    pub(crate) fn one_pass(&self) -> bool {
        self.steps.iter().all(|s| match s {
            Step::Grade(g) => {
                g.program.reads.is_empty()
                    && g.program
                        .steps
                        .iter()
                        .all(|s| matches!(s.kernel.way(), Way::Pixel(_)))
            }
            Step::Kernel(_)
            | Step::Draw(_)
            | Step::Stamp(_)
            | Step::Path(_)
            | Step::Host(_)
            | Step::Line(_)
            | Step::Write(..)
            | Step::Keep(..)
            | Step::Stow(..)
            | Step::Load(..)
            | Step::Save(..) => false,
        })
    }

    /// One step into the output, no scratch.
    pub(crate) fn one(output: Layout, step: KernelStep) -> GpuKernel {
        GpuKernel::Work(GpuWork {
            steps: vec![Step::Kernel(step)],
            ..GpuWork::of(output)
        })
    }
}

/// The build a run of stamps takes (`tpl_stamps.wgsl`, 70 words a record): the
/// lean one where each is read at the pixel, by a narrow kernel, or through a
/// flat placement that makes nothing smaller. The margin is a few roundings
/// inside the kernel's own test. The plain one where none blends either.
pub(super) fn stamps_build(records: &[u32]) -> Build {
    let at = |r: &[u32; 70], i: usize| f64::from(f32::from_bits(r[i]));
    let narrow = |r: &[u32; 70]| {
        let flat = at(r, 6) == 0.0 && at(r, 7) == 0.0;
        let step = |row: usize| at(r, row).hypot(at(r, row + 1)) / at(r, 8).abs();
        r[23] == 1 || r[27] < 2 || (flat && step(0) <= 1.0000005 && step(3) <= 1.0000005)
    };
    let records = records.as_chunks::<70>().0;
    match (
        records.iter().all(narrow),
        records.iter().all(|r| lies_plain(r[32])),
    ) {
        (true, true) => Build::Plain,
        (true, false) => Build::Lean,
        (false, true | false) => Build::Whole,
    }
}

/// The build a run of paths takes (`tpl_paths.wgsl`, 49 words a record and 32 an
/// entry): the plain one where none blends, and of those the one for fills alone.
pub(super) fn paths_build(records: &[u32], entries: &[u32]) -> Build {
    let records = || records.as_chunks::<49>().0.iter();
    // Normal, one paint and no clip; the coverage a fill's (2) and the paint one
    // colour (0), as `InkJob::ink` writes them.
    let fills = records().all(|r| r[8] == 0 && r[47..] == [1, 0])
        && entries.as_chunks::<32>().0.iter().all(|e| e[..2] == [2, 0]);
    match (fills, records().all(|r| lies_plain(r[8]))) {
        (true, _) => Build::Fills,
        (false, true) => Build::Plain,
        (false, false) => Build::Whole,
    }
}

pub(crate) fn step(
    spec: &'static OpSpec,
    dst: Buf,
    sources: [Option<Buf>; 3],
    fields: Pack,
) -> Result<KernelStep, PixlError> {
    Ok(KernelStep {
        spec,
        entry: "main",
        threads: Threads::Destination,
        dst,
        sources,
        fields: fields.done()?,
    })
}

/// A step of `spec` over `n` threads.
pub(super) fn over(
    n: usize,
    spec: &'static OpSpec,
    dst: Buf,
    sources: [Option<Buf>; 3],
    fields: Pack,
) -> Result<Step, PixlError> {
    let n = u32::try_from(n)
        .map_err(|_| PixlError::invalid("inputs", "more threads than a GPU dispatch counts"))?;
    Ok(Step::Kernel(KernelStep {
        threads: Threads::Count(n),
        ..step(spec, dst, sources, fields)?
    }))
}

/// A list of words as a source.
pub(super) fn table(list: Vec<u32>) -> Vec<Upload> {
    vec![Upload {
        shape: words(list.len(), 1),
        words: Words::Made(list),
    }]
}

/// Input `k` cut to `dst`'s rectangle (`ImageValue::cut`, `PlaneValue::cut`).
pub(crate) fn cut(src: Buf, dst: Buf) -> Result<KernelStep, PixlError> {
    step(
        &CUT,
        dst,
        [Some(src), None, None],
        CUT.pack().i("dx", 0).i("dy", 0),
    )
}

/// The layout of an image cut from `s` to `out`: an alpha plane when it had
/// one or `out` reaches past it.
pub(crate) fn cut_layout(s: Shape, out: Rect) -> Layout {
    match s.layout {
        Layout::Image {
            channels,
            alpha,
            colour,
            basis,
        } => Layout::Image {
            channels,
            alpha: alpha || out.intersect(s.rect) != out,
            colour,
            basis,
        },
        other @ (Layout::Plane { .. } | Layout::Bytes { .. }) => other,
    }
}

/// The node's one raster input on `port`, cut to its rectangle; where that is all
/// of it, the input as it lies, nothing copied (`Exec::run`).
pub(super) fn cut_of(cx: &GpuCx, port: usize) -> Result<GpuKernel, PixlError> {
    let Some((k, s)) = cx.input(port) else {
        return Err(PixlError::invalid(
            "inputs",
            format!("port {port} has no edge; connect it"),
        ));
    };
    if s.rect == cx.out {
        return Ok(GpuKernel::Work(GpuWork {
            onto: Some(k),
            ..GpuWork::of(s.layout)
        }));
    }
    Ok(GpuWork::one(
        cut_layout(s, cx.out),
        cut(Buf::Input(k), Buf::Output)?,
    ))
}

// ── Packers, one per kind (named in `node_kinds!`) ──────────────────────────

pub(crate) fn solid(
    s: &crate::graph::nodes::solid::Solid,
    _cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    Ok(GpuWork::one(solid_layout(s), solid_step(s.rgb, s.alpha)?))
}

/// A `Solid`'s picture on the device.
pub(crate) fn solid_layout(s: &crate::graph::nodes::solid::Solid) -> Layout {
    Layout::Image {
        channels: 3,
        alpha: s.alpha != 1.0,
        colour: s.colour,
        basis: Basis::WORKING,
    }
}

/// `rgb` at `alpha` over all of the output.
pub(super) fn solid_step(rgb: [f32; 3], alpha: f32) -> Result<KernelStep, PixlError> {
    let fields = SOLID.pack().v3("rgb", rgb).f("alpha", alpha);
    step(&SOLID, Buf::Output, [None, None, None], fields)
}

pub(crate) fn boxes(
    n: &crate::graph::nodes::boxes::Boxes,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let under = cx.input(0).map(|_| cx.image(0)).transpose()?;
    if under.is_some_and(|u| u.2 != 3) {
        return Err(PixlError::invalid(
            "inputs",
            "the picture under the boxes is grey; give an RGB one",
        ));
    }
    let colour = crate::graph::nodes::composite::joined_colour(
        under.map(|u| u.4),
        crate::graph::nodes::document::DOCUMENT_COLOUR,
    )?;
    let table = n.table(cx.out)?;
    // The table's second word counts the tiles, each 32 × 32 threads.
    let threads = table[1] as usize * 1024;
    let layout = Layout::Image {
        channels: 3,
        alpha: true,
        colour,
        basis: Basis::WORKING,
    };
    let lay = over(
        threads,
        &BOXES,
        Buf::Output,
        [under.map(|u| Buf::Input(u.0)), None, None],
        BOXES.pack().bits("table", &table),
    )?;
    Ok(GpuKernel::Work(GpuWork {
        steps: vec![lay],
        ..GpuWork::of(layout)
    }))
}

pub(crate) fn crop(
    _: &crate::graph::nodes::crop::Crop,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    cut_of(cx, 0)
}

pub(crate) fn retime(
    _: &crate::graph::nodes::retime::Retime,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    cut_of(cx, 0)
}

pub(crate) fn time_remap(
    _: &crate::graph::nodes::time::time_remap::TimeRemap,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    cut_of(cx, 0)
}

pub(crate) fn switch(
    s: &crate::graph::nodes::time::switch::Switch,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    match cx.input(s.chosen()) {
        Some(_) => cut_of(cx, s.chosen()),
        None => Err(PixlError::invalid(
            "selector",
            "the chosen port has no edge; connect it",
        )),
    }
}

/// The composite's blend as field words; a blend in a profile's space
/// (through Little CMS) has no kernel.
/// A blend as `ops/deep_flatten.wgsl` reads it from its words, or why it has no
/// kernel: its mode, whether its inputs are held to 0..=1, its moves in and
/// out.
pub(super) fn blend_words(
    blend: &crate::color::grade::Blend,
    field: &str,
    grey: bool,
    colour: &ColourState,
) -> Result<Result<Vec<u32>, String>, PixlError> {
    let hdr = crate::graph::nodes::grade_ops::hdr_scale(colour);
    let plan = grade_run::plan_blend(blend, field, grey, hdr)?;
    let mode = BLEND_MODES.iter().position(|m| *m == blend.mode);
    Ok(match plan.device_moves() {
        Some([enter, leave]) => {
            let mut words = vec![mode.unwrap_or(0) as u32, u32::from(plan.clamps_inputs())];
            words.extend(enter.words());
            words.extend(leave.words());
            Ok(words)
        }
        None => Err("a blend's space moves through Little CMS".to_string()),
    })
}

pub(super) fn blend_fields(
    pack: Pack,
    blend: &crate::color::grade::Blend,
    grey: bool,
    colour: ColourState,
    opacity: f32,
) -> Result<Result<Pack, String>, PixlError> {
    let plan = grade_run::plan_blend(
        blend,
        "blend",
        grey,
        crate::graph::nodes::grade_ops::hdr_scale(&colour),
    )?;
    let mode = BLEND_MODES
        .iter()
        .position(|m| *m == blend.mode)
        .unwrap_or(0) as u32;
    Ok(match plan.device_moves() {
        Some([enter, leave]) => Ok(pack
            .u("mode", mode)
            .f("opacity", opacity)
            .u("clamp_inputs", u32::from(plan.clamps_inputs()))
            .moved("enter", &enter)
            .moved("leave", &leave)),
        None => Err("the blend's space moves through Little CMS".to_string()),
    })
}

/// The mask bound to a composite's or a layer mix's port 2, refused unless it
/// is coverage, as on the CPU.
pub(super) fn coverage_buf(cx: &GpuCx) -> Result<Option<Buf>, PixlError> {
    match cx.input(2) {
        Some((
            k,
            Shape {
                layout:
                    Layout::Plane {
                        role: PlaneRole::Coverage,
                    },
                ..
            },
        )) => Ok(Some(Buf::Input(k))),
        Some((_, s)) => Err(PixlError::invalid(
            "inputs",
            format!(
                "the mask is a {:?}; a composite takes a Coverage plane",
                s.layout
            ),
        )),
        None => Ok(None),
    }
}

pub(crate) fn mix(m: &crate::graph::nodes::mix::Mix, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (under, _, ch, _, under_colour) = cx.image(0)?;
    let (over, _, over_ch, _, over_colour) = cx.image(1)?;
    if over_ch != ch && (over_ch, ch) != (1, 3) {
        return Err(PixlError::invalid(
            "inputs",
            "under and over have different channel counts; make both grey or both RGB",
        ));
    }
    let colour = crate::graph::nodes::composite::joined_colour(Some(under_colour), over_colour)?;
    let mask = coverage_buf(cx)?;
    Ok(GpuWork::one(
        Layout::Image {
            channels: ch,
            alpha: true,
            colour,
            basis: Basis::WORKING,
        },
        step(
            &BACKDROP_MIX,
            Buf::Output,
            [Some(Buf::Input(under)), Some(Buf::Input(over)), mask],
            BACKDROP_MIX.pack().f("opacity", m.opacity),
        )?,
    ))
}

pub(crate) fn composite(
    c: &crate::graph::nodes::composite::Composite,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    laid(c, cx, None)
}

/// [`composite`]'s work. On a picture it is a layer of a run (`StampStep`).
/// Where port 1 is a node not made by itself, the composite draws it as it lays
/// it: a stamp, whose source port 1 then holds, or paths, whose words replace
/// port 1 and the mask.
pub(crate) fn laid(
    c: &crate::graph::nodes::composite::Composite,
    cx: &GpuCx,
    drawn: Option<Drawn>,
) -> Result<GpuKernel, PixlError> {
    let (over, over_shape, ch, _, over_colour) = cx.image(1)?;
    let under = cx.image(0).ok();
    if under.is_some_and(|u| u.2 != ch) {
        // A grey `over` on a colour `under` is expanded on the CPU (the
        // CPU composite's three-equal-channels case); a colour `over` on
        // a grey `under` is refused by field, as on the CPU.
        if ch == 1 && under.is_some_and(|u| u.2 == 3) {
            return Ok(GpuKernel::none(
                "a grey over on a colour under is expanded on the CPU",
            ));
        }
        return Err(PixlError::invalid(
            "inputs",
            "under and over have different channel counts; make both grey or both RGB",
        ));
    }
    let colour = crate::graph::nodes::composite::joined_colour(under.map(|u| u.4), over_colour)?;
    // Past the picture laid on it, `under` is kept as it is.
    let over_rect = match &drawn {
        Some(Drawn::Stamp(s)) => s.rect,
        Some(Drawn::Paths { .. }) | None => over_shape.rect,
    };
    let area = match under {
        Some(_) => cx.out.intersect(over_rect),
        None => cx.out,
    };
    // Nothing shows past a clip's picture either: no pixel there is visited.
    let area = match &drawn {
        Some(Drawn::Paths { clips, .. }) => clips.iter().fold(area, |a, c| a.intersect(c.rect)),
        Some(Drawn::Stamp(_)) | None => area,
    };
    let Some(frame) = cx.plan.extent else {
        return Err(PixlError::invariant(cx.field, "no frame to composite in"));
    };
    let lay = match drawn {
        // With nothing under it, the picture is laid on nothing.
        None if under.is_none() => {
            let fields = match blend_fields(COMPOSITE.pack(), &c.blend, ch == 1, colour, c.opacity)?
            {
                Ok(p) => p,
                Err(why) => return Ok(GpuKernel::none(why)),
            };
            let fields = fields
                .u("under_in_place", 0)
                .u("over_solid", 0)
                .v3("over_rgb", [0.0; 3])
                .v3("area", corner(area))
                .u("dissolve", u32::from(c.blend.mode == BlendMode::Dissolve))
                .v3(
                    "frame",
                    [frame.x as f32, frame.y as f32, frame.width as f32],
                );
            Step::Kernel(KernelStep {
                threads: Threads::Count(area.pixels() as u32),
                ..step(
                    &COMPOSITE,
                    Buf::Output,
                    [None, Some(Buf::Input(over)), coverage_buf(cx)?],
                    fields,
                )?
            })
        }
        Some(Drawn::Paths { paints, clips }) => {
            let words = match blend_words(&c.blend, "blend", ch == 1, &colour)? {
                Ok(w) => w,
                Err(why) => return Ok(GpuKernel::none(why)),
            };
            let mut records = Vec::new();
            path_record(&mut records, area, c.opacity, frame, &words)?;
            let past = |_| PixlError::invariant(cx.field, "paints past a GPU word");
            let count = u32::try_from(paints.len()).map_err(past)?;
            let mut entries = Vec::with_capacity(paints.len() + clips.len());
            for Inked { ink, rect: r } in paints.into_iter().chain(clips) {
                entries.push((entry_corner(r)?, (*ink).clone()));
            }
            let layer = PathLayer {
                entries: u32::try_from(entries.len()).map_err(past)?,
                paints: count,
                area,
            };
            Step::Path(PathStep {
                records,
                layers: vec![layer],
                entries,
            })
        }
        read @ (None | Some(Drawn::Stamp(_))) => {
            let mask = coverage_buf(cx)?;
            let words = match blend_words(&c.blend, "blend", ch == 1, &colour)? {
                Ok(w) => w,
                Err(why) => return Ok(GpuKernel::none(why)),
            };
            // The placement and what its taps read (kernel, box); none for a
            // picture read at the pixel.
            let placed = match read {
                Some(Drawn::Stamp(Stamp { map, resampler, .. })) => Some((
                    map,
                    kernel_of(resampler, "resampler")?,
                    bordered(over_shape.rect),
                )),
                Some(Drawn::Paths { .. }) | None => None,
            };
            let direct = placed.is_none();
            let parity = match direct {
                true => COMPOSITE.parity,
                false => STAMPS.parity,
            };
            let record = stamp_record(placed, c.opacity, area, frame, mask.is_some(), &words)?;
            // A placed picture's gathered alpha is a sum of weights, which
            // need not come to 1: only a picture read as it lies hides.
            let hides = direct
                && c.opacity == 1.0
                && c.blend.mode == BlendMode::Normal
                && mask.is_none()
                && !over_shape.layout.has_alpha();
            Step::Stamp(StampStep {
                from: Buf::Input(over),
                mask,
                record,
                area,
                hides,
                parity,
            })
        }
    };
    Ok(GpuKernel::Work(GpuWork {
        onto: under.map(|u| u.0),
        steps: match area.is_empty() {
            true => Vec::new(),
            false => vec![lay],
        },
        ..GpuWork::of(Layout::Image {
            channels: ch,
            alpha: true,
            colour,
            basis: Basis::WORKING,
        })
    }))
}

/// A stamp's record (`tpl_stamps.wgsl`): its picture read at the pixel, or
/// through `placed`'s map, kernel and taps' box; `area` what it may touch,
/// `frame` what `Dissolve` counts in. Its source slots are 0.
fn stamp_record(
    placed: Option<(PlaneMap, u32, [i64; 4])>,
    opacity: f32,
    area: Rect,
    frame: Rect,
    masked: bool,
    blend: &[u32],
) -> Result<Vec<u32>, PixlError> {
    let direct = placed.is_none();
    let (mut record, gather) = match placed {
        Some((map, kernel, bounds)) => {
            let (inv, depth, clip_on, clip) = plane_words(&map)?;
            let mut placement: Vec<u32> = inv
                .iter()
                .flatten()
                .chain(&depth)
                .map(|v| v.to_bits())
                .collect();
            placement.push(u32::from(clip_on));
            placement.extend(clip.map(f32::to_bits));
            let mut gather = vec![kernel];
            for v in bounds {
                gather.push(i32_of(v)? as u32);
            }
            (placement, gather)
        }
        None => (vec![0; 15], vec![0; 5]),
    };
    record.push(opacity.to_bits());
    for v in [
        area.x,
        area.y,
        area.right(),
        area.bottom(),
        frame.x,
        frame.y,
    ] {
        record.push(i32_of(v)? as u32);
    }
    record.push(frame.width);
    // Read at the pixel; the source's slot; masked; the mask's slot.
    record.extend([u32::from(direct), 0, u32::from(masked), 0]);
    record.extend(gather);
    record.extend(blend);
    Ok(record)
}

/// `Sprites` as a run of stamps on its picture, in order: the recorder begins
/// another dispatch where the pictures of one pass its bindings.
pub(crate) fn sprites(
    n: &crate::graph::nodes::sprites::Sprites,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    use crate::graph::nodes::sprites::{PICTURES, UNDER};
    let under = cx.image(UNDER).ok();
    let mut pictures = Vec::new();
    for (k, (port, s)) in cx.inputs.iter().enumerate() {
        if *port != PICTURES {
            continue;
        }
        let Layout::Image {
            channels,
            alpha,
            colour,
            ..
        } = s.layout
        else {
            return Err(PixlError::invariant(cx.field, "a sprite that is no image"));
        };
        pictures.push((k, *s, channels, alpha, colour));
    }
    let states: Vec<_> = pictures.iter().map(|p| (p.2, p.4)).collect();
    let (channels, colour) = n.state(under.map(|u| (u.2, u.4)), &states)?;
    let rects: Vec<Rect> = pictures.iter().map(|p| p.1.rect).collect();
    let shown = n.shown(cx.plan.scale, cx.out, &rects)?;
    if shown.iter().any(|s| pictures[s.picture].2 != channels) {
        return Ok(GpuKernel::none(
            "a grey over on a colour under is expanded on the CPU",
        ));
    }
    let words = match blend_words(
        &crate::color::grade::Blend::NORMAL,
        "blend",
        channels == 1,
        &colour,
    )? {
        Ok(w) => w,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    let mut steps = Vec::with_capacity(shown.len() + 1);
    if under.is_none() {
        // Nothing to lie on: clear, as the CPU starts.
        let fields = SOLID.pack().v3("rgb", [0.0; 3]).f("alpha", 0.0);
        steps.push(Step::Kernel(step(
            &SOLID,
            Buf::Output,
            [None, None, None],
            fields,
        )?));
    }
    for s in shown {
        let (k, _, _, alpha, _) = pictures[s.picture];
        let identity = s.map.is_identity();
        let direct = identity && s.shift == (0, 0);
        let placed = match direct {
            true => None,
            false => {
                // The same map from the picture's own pixels, so that a part
                // is read where it lies and taps past it read clear.
                let mut map = s.map;
                let (x, y) = (s.shift.0 as f64, s.shift.1 as f64);
                map.h[2] -= map.h[0] * x + map.h[1] * y;
                map.h[5] -= map.h[3] * x + map.h[4] * y;
                let resampler = match identity {
                    true => crate::request::Resampler::Nearest,
                    false => n.resampler,
                };
                Some((map, kernel_of(resampler, "resampler")?, bordered(s.window)))
            }
        };
        let record = stamp_record(placed, s.opacity, s.area, cx.out, false, &words)?;
        steps.push(Step::Stamp(StampStep {
            from: Buf::Input(k),
            mask: None,
            record,
            area: s.area,
            hides: direct && s.opacity == 1.0 && !alpha,
            parity: match direct {
                true => COMPOSITE.parity,
                false => STAMPS.parity,
            },
        }));
    }
    Ok(GpuKernel::Work(GpuWork {
        onto: under.map(|u| u.0),
        steps,
        ..GpuWork::of(Layout::Image {
            channels,
            alpha: true,
            colour,
            basis: Basis::WORKING,
        })
    }))
}

/// What a `Shapes` node keeps of one shape.
struct ShapeMade {
    /// Its path, outlined.
    geometry: Geometry,
    /// Its fill's and its stroke's words as first filed, with their tiles. By
    /// other tiles, a layer's words are a cache entry of their own.
    first: [OnceLock<(Option<Grid>, Arc<Filed>)>; 2],
}

/// A `Shapes` node's shapes: one cache entry, under its payload's digest.
struct ShapesList {
    /// Each shape's digest (`Kept::name`); none without a cache.
    names: Vec<[u8; 32]>,
    /// Each shape, made when first seen.
    made: Vec<OnceLock<Arc<ShapeMade>>>,
}

impl ShapesList {
    /// What the caller's cache is charged for it.
    fn bytes(&self) -> usize {
        let made = self.made.iter().filter_map(OnceLock::get).map(|m| {
            let words = m.first.iter().filter_map(OnceLock::get);
            std::mem::size_of::<ShapeMade>()
                + m.geometry.bytes()
                + words.map(|(_, filed)| filed.bytes()).sum::<usize>()
        });
        std::mem::size_of_val(self.names.as_slice())
            + std::mem::size_of_val(self.made.as_slice())
            + made.sum::<usize>()
    }

    /// Whether over half of `earlier`'s shapes are this list's too, each at
    /// its place.
    fn holds_most_of(&self, earlier: &ShapesList) -> bool {
        let same = self.names.iter().zip(&earlier.names);
        2 * same.filter(|(a, b)| a == b).count() > earlier.names.len()
    }
}

/// The key of the list a node last kept, which its next one starts from.
struct Latest(NodeKey);

/// A `NodeKey` for `digest` put to one use.
fn key_for(of: &str, digest: &[u8; 32]) -> NodeKey {
    NodeKey(
        Sha256::new()
            .chain_update(of)
            .chain_update(digest)
            .finalize()
            .into(),
    )
}

/// What stands for a shape's fill (`layer` 0) or stroke (1) where its words
/// are keyed by their tiles ([`Grid::key`], which hashes it): its digest with
/// eight bytes changed, and so no digest more. Two of them meet only where two
/// digests of SHA-256 differ by nothing (one shape, one layer) or by exactly
/// the two tags' difference, which is no easier to find than a collision.
fn layer_path(digest: &[u8; 32], layer: usize) -> NodeKey {
    let mut path = *digest;
    for (byte, tag) in path.iter_mut().zip([*b"shapefil", *b"shapestk"][layer]) {
        *byte ^= tag;
    }
    NodeKey(path)
}

/// `node`'s list, kept under `key`: the cache's, else an empty one that takes
/// over, from the list the node last kept, each shape still in it.
fn shapes_list(
    node: &Shapes,
    cache: Option<(&RenderCache, NodeKey)>,
    cx: &GpuCx,
) -> Result<Arc<ShapesList>, PixlError> {
    let empty = || {
        node.shapes
            .iter()
            .map(|_| OnceLock::new())
            .collect::<Vec<_>>()
    };
    let Some((cache, key)) = cache else {
        return Ok(Arc::new(ShapesList {
            names: Vec::new(),
            made: empty(),
        }));
    };
    if let Some(held) = cache.state(&key).and_then(|s| s.downcast().ok()) {
        return Ok(held);
    }
    // Made already for the node's own digest, but for those a curve drives.
    let names = node
        .shapes
        .iter()
        .map(|s| s.name())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| PixlError::invalid(cx.field, e))?;
    let made: Vec<OnceLock<Arc<ShapeMade>>> = empty();
    let earlier = cache
        .state(&NodeKey::listed(cx.uid))
        .and_then(|s| s.downcast::<Latest>().ok())
        .and_then(|latest| cache.state(&latest.0))
        .and_then(|s| s.downcast::<ShapesList>().ok());
    if let Some(earlier) = earlier {
        // By its place, else (an insert or a removal moved it) by its digest.
        let moved: HashMap<_, _> = earlier
            .names
            .iter()
            .zip(&earlier.made)
            .enumerate()
            .filter(|(k, (name, _))| names.get(*k) != Some(*name))
            .filter_map(|(_, (name, made))| Some((name, made.get()?)))
            .collect();
        for (k, (name, slot)) in names.iter().zip(&made).enumerate() {
            let was = match earlier.names.get(k) == Some(name) {
                true => earlier.made[k].get(),
                false => moved.get(name).copied(),
            };
            if let Some(was) = was {
                slot.get_or_init(|| was.clone());
            }
        }
    }
    Ok(Arc::new(ShapesList { names, made }))
}

/// Keep `list` under `key` where it is not held or has `grown`, and note it as
/// node `uid`'s last: after its words, so a cancelled render notes nothing.
fn keep_list(cache: &RenderCache, uid: Uid, key: NodeKey, list: &Arc<ShapesList>, grown: bool) {
    if grown || cache.state(&key).is_none() {
        cache.put_state(key, list.clone(), list.bytes());
    }
    let note = NodeKey::listed(uid);
    let latest = cache.state(&note).and_then(|s| s.downcast::<Latest>().ok());
    if latest.as_ref().is_some_and(|l| l.0 == key) {
        return;
    }
    // One that is mostly this list is this list before an edit: a drag leaves
    // one behind a frame, each charged whole.
    if let Some(latest) = latest
        && let Some(earlier) = cache
            .state(&latest.0)
            .and_then(|s| s.downcast::<ShapesList>().ok())
        && list.holds_most_of(&earlier)
    {
        cache.remove(&latest.0);
    }
    cache.put_state(note, Arc::new(Latest(key)), std::mem::size_of::<Latest>());
}

/// Make each of `seen` that `list` lacks, outlined side by side. Whether any
/// was.
fn make_shapes(
    node: &Shapes,
    seen: &[usize],
    list: &ShapesList,
    cx: &GpuCx,
) -> Result<bool, PixlError> {
    let unmade: Vec<usize> = seen
        .iter()
        .copied()
        .filter(|&k| list.made[k].get().is_none())
        .collect();
    cx.cancel.check(cx.field)?;
    let threads = par::Threads::Scoped(cx.threads as u32);
    let work = unmade.iter().map(|&k| node.shapes[k].knots()).sum();
    let made = par::map_shared(&unmade, work, LEAF_KNOTS, &threads, |&k, _: &mut (), _| {
        let made = ShapeMade {
            geometry: Geometry::from(node.shapes[k].path.clone()),
            first: Default::default(),
        };
        made.geometry.outline();
        Arc::new(made)
    });
    for (&k, made) in unmade.iter().zip(made) {
        list.made[k].get_or_init(|| made);
    }
    Ok(!unmade.is_empty())
}

/// Where the words of one of a `Shapes` node's paths stand.
enum FiledAt<'a> {
    /// In the node's list.
    Held(Arc<Filed>),
    /// Nowhere yet: its shape keeps them in the list, by these tiles.
    First(&'a OnceLock<(Option<Grid>, Arc<Filed>)>, Option<Grid>),
    /// The list's are filed by other tiles: a cache entry of their own.
    Own(NodeKey),
}

/// The words of each of `jobs`: the list's, else under a key of their own the
/// cache's (found under one lock), else filed side by side and kept where they
/// stand.
fn filed_words(jobs: &[(InkJob, FiledAt)], cx: &GpuCx) -> Result<Vec<Arc<Filed>>, PixlError> {
    let keys: Vec<NodeKey> = jobs
        .iter()
        .filter_map(|(_, from)| match from {
            FiledAt::Own(key) => Some(*key),
            FiledAt::Held(_) | FiledAt::First(..) => None,
        })
        .collect();
    let mut held = cx
        .cache
        .filter(|_| !keys.is_empty())
        .map(|c| c.states(&keys))
        .unwrap_or_default()
        .into_iter();
    let mut words: Vec<Option<Arc<Filed>>> = jobs
        .iter()
        .map(|(_, from)| match from {
            FiledAt::Held(filed) => Some(filed.clone()),
            FiledAt::First(..) => None,
            FiledAt::Own(_) => held.next().flatten().and_then(|s| s.downcast().ok()),
        })
        .collect();
    let missing: Vec<usize> = (0..jobs.len()).filter(|&k| words[k].is_none()).collect();
    let threads = par::Threads::Scoped(cx.threads as u32);
    let work = missing.iter().map(|&k| jobs[k].0.knots()).sum();
    let cancel = cx.cancel;
    let made = par::map_shared(
        &missing,
        work,
        LEAF_KNOTS,
        &threads,
        |&k, scratch, within| jobs[k].0.file(within, cancel, scratch).map(Arc::new),
    );
    let made = made.into_iter().collect::<Result<Vec<_>, _>>()?;
    let mut own = Vec::new();
    for (&k, filed) in missing.iter().zip(made) {
        match &jobs[k].1 {
            FiledAt::First(slot, grid) => {
                slot.get_or_init(|| (*grid, filed.clone()));
            }
            FiledAt::Own(key) => {
                let state: Arc<dyn Any + Send + Sync> = filed.clone();
                own.push((*key, state, filed.bytes()));
            }
            FiledAt::Held(_) => {}
        }
        words[k] = Some(filed);
    }
    if let Some(cache) = cx.cache {
        cache.put_states(own);
    }
    words
        .into_iter()
        .map(|w| w.ok_or_else(|| PixlError::invariant(cx.field, "a path with no words")))
        .collect()
}

/// `Shapes` as one run of paths on its picture: each shape's fill and stroke
/// a layer, as a composite draws a fill's or a stroke's words.
pub(crate) fn shapes(n: &Shapes, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let under = cx.image(shapes::UNDER).ok();
    if under.is_some_and(|u| u.2 != 3) {
        return Err(PixlError::invalid(
            "inputs",
            "the picture under the shapes is grey; give an RGB one",
        ));
    }
    let colour =
        crate::graph::nodes::composite::joined_colour(under.map(|u| u.4), DOCUMENT_COLOUR)?;
    let words = match blend_words(&crate::color::grade::Blend::NORMAL, "blend", false, &colour)? {
        Ok(w) => w,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    let Some(frame) = cx.plan.extent else {
        return Err(PixlError::invariant(cx.field, "no frame to draw in"));
    };
    let canvas = [n.width, n.height];
    let scale = cx.plan.scale;
    let per_canvas = crate::graph::nodes::document::Proxy::of(canvas, scale).per_canvas;
    // Those in view, before anything is named or outlined.
    let seen: Vec<usize> = (0..n.shapes.len())
        .filter(|&k| n.shapes[k].in_view(canvas, scale, cx.out))
        .collect();
    let kept = cx
        .cache
        .map(|c| &**c)
        .zip(cx.own.map(|own| key_for("shapes", &own.0)));
    let list = shapes_list(n, kept, cx)?;
    let mut grown = make_shapes(n, &seen, &list, cx)?;

    let mut jobs = Vec::with_capacity(seen.len());
    let mut layers = Vec::with_capacity(seen.len());
    let mut records = Vec::new();
    for &k in &seen {
        let shape = &n.shapes[k];
        let Some(made) = list.made[k].get() else {
            return Err(PixlError::invariant(cx.field, "a shape not made"));
        };
        for layer in shape.layers() {
            let boxes = made.geometry.outline().iter().map(|f| f.bounds);
            let area = shape.mark(layer, boxes, canvas, scale).intersect(cx.out);
            if area.is_empty() {
                continue;
            }
            let (paint, cover, at) = match layer {
                ShapeLayer::Fill(paint) => (paint, Cover::Fill, 0),
                ShapeLayer::Stroke(s) => (&s.paint, Cover::Stroke(s), 1),
            };
            let job = InkJob {
                made: InkOf::Painted {
                    per_canvas,
                    paint: Cow::Borrowed(paint),
                    cover,
                    geometry: Some(&made.geometry),
                },
                out: area,
                field: Cow::Borrowed(cx.field),
            };
            let grid = job.grid()?;
            let from = match made.first[at].get() {
                Some((by, filed)) if *by == grid => FiledAt::Held(filed.clone()),
                // Without a cache a list is new, and this is never reached.
                Some(_) => {
                    let name = list
                        .names
                        .get(k)
                        .ok_or_else(|| PixlError::invariant(cx.field, "a shape with no digest"))?;
                    FiledAt::Own(Grid::key(layer_path(name, at), grid))
                }
                None => {
                    grown = true;
                    FiledAt::First(&made.first[at], grid)
                }
            };
            jobs.push((job, from));
            path_record(&mut records, area, shape.opacity, frame, &words)?;
            layers.push(PathLayer {
                entries: 1,
                paints: 1,
                area,
            });
        }
    }
    let filed = filed_words(&jobs, cx)?;
    let mut entries = Vec::with_capacity(jobs.len());
    for ((job, _), filed) in jobs.iter().zip(&filed) {
        entries.push((entry_corner(job.out)?, job.ink(filed)?));
    }
    if let Some((cache, key)) = kept {
        keep_list(cache, cx.uid, key, &list, grown);
    }

    let mut steps = Vec::with_capacity(2);
    if under.is_none() {
        // Nothing to lie on: clear, as the CPU starts.
        let fields = SOLID.pack().v3("rgb", [0.0; 3]).f("alpha", 0.0);
        steps.push(Step::Kernel(step(
            &SOLID,
            Buf::Output,
            [None, None, None],
            fields,
        )?));
    }
    if !layers.is_empty() {
        steps.push(Step::Path(PathStep {
            records,
            layers,
            entries,
        }));
    }
    Ok(GpuKernel::Work(GpuWork {
        onto: under.map(|u| u.0),
        steps,
        ..GpuWork::of(Layout::Image {
            channels: 3,
            alpha: true,
            colour,
            basis: Basis::WORKING,
        })
    }))
}

/// An area's corner and width, as `COMPOSITE` takes them.
fn corner(area: Rect) -> [f32; 3] {
    [area.x as f32, area.y as f32, area.width as f32]
}

/// `src` (of shape `s`) as `motion` stands it, in `dst`, and what that makes
/// (`Motion::moved`).
fn move_clip(
    motion: Motion,
    (src, s): (Buf, Shape),
    out: Rect,
    dst: Buf,
) -> Result<(KernelStep, Shape), PixlError> {
    let r = s.rect;
    Ok(match motion {
        Motion::Shift([dx, dy]) => {
            let fields = CUT.pack().i("dx", i32_of(-dx)?).i("dy", i32_of(-dy)?);
            let rect = Rect::new(r.x + dx, r.y + dy, r.width, r.height);
            (
                step(&CUT, dst, [Some(src), None, None], fields)?,
                Shape { rect, ..s },
            )
        }
        Motion::Wipe { way, edge, soft } => {
            let fields = WIPE
                .pack()
                .v2("way", way.map(|v| v as f32))
                .f("edge", edge as f32)
                .f("soft", soft as f32);
            (
                step(&WIPE, dst, [Some(src), None, None], fields)?,
                Shape {
                    rect: r,
                    layout: warped(s),
                },
            )
        }
        Motion::Zoom {
            scale,
            centre: [cx, cy],
            resampler,
        } => {
            let map = PlaneMap {
                h: [
                    scale,
                    0.0,
                    cx - scale * cx,
                    0.0,
                    scale,
                    cy - scale * cy,
                    0.0,
                    0.0,
                    1.0,
                ],
                depth: [0.0; 3],
                clip: (f64::NEG_INFINITY, f64::INFINITY),
            };
            let (step, layout) = placed(&map, (src, s), out, resampler, dst)?;
            (step, Shape { rect: out, layout })
        }
    })
}

pub(crate) fn sequence(
    s: &crate::graph::nodes::time::sequence::Sequence,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let normal = crate::color::grade::Blend::NORMAL;
    let layout = Layout::Image {
        channels: 3,
        alpha: true,
        colour: s.colour,
        basis: Basis::WORKING,
    };
    // The first layer is laid on nothing, over all of the output; each after it
    // on what is there.
    let over =
        |first: bool, opacity: f32, src: Option<Buf>, rgb: [f32; 3]| -> Result<Step, PixlError> {
            let fields = match blend_fields(COMPOSITE.pack(), &normal, false, s.colour, opacity)? {
                Ok(p) => p,
                Err(why) => return Err(PixlError::invariant(cx.field, why)),
            };
            let solid = src.is_none();
            let fields = fields
                .u("under_in_place", u32::from(!first))
                .u("over_solid", u32::from(solid))
                .v3("over_rgb", rgb)
                .v3("area", corner(cx.out))
                // `Sequence`'s layers are Normal.
                .u("dissolve", 0)
                .v3("frame", [0.0; 3]);
            Ok(Step::Kernel(step(
                &COMPOSITE,
                Buf::Output,
                [None, src, None],
                fields,
            )?))
        };
    let mut steps = Vec::new();
    let mut first = true;
    let mut buffers: Vec<Shape> = Vec::new();
    let mut ports: Vec<(usize, usize)> = cx
        .inputs
        .iter()
        .enumerate()
        .map(|(k, (p, _))| (*p, k))
        .collect();
    ports.sort_by_key(|(p, _)| *p);
    for (port, k) in ports {
        let Some(c) = s.clips.get(port) else {
            return Err(PixlError::invariant(cx.field, "a clip port holds no image"));
        };
        let (fade, dip) = c.at(cx.plan.at);
        if let Some((colour, weight)) = dip {
            steps.push(over(std::mem::take(&mut first), weight, None, colour)?);
        }
        let (mut from, mut shape) = (Buf::Input(k), cx.inputs[k].1);
        for motion in c.moves(cx.plan.at, s.canvas) {
            let to = Buf::Work(buffers.len());
            let (step, moved) = move_clip(motion, (from, shape), cx.out, to.clone())?;
            steps.push(Step::Kernel(step));
            buffers.push(moved);
            (from, shape) = (to, moved);
        }
        let opacity = c.opacity * fade;
        steps.push(over(
            std::mem::take(&mut first),
            opacity,
            Some(from),
            [0.0; 3],
        )?);
    }
    if first {
        steps.push(Step::Kernel(step(
            &SOLID,
            Buf::Output,
            [None, None, None],
            SOLID.pack().v3("rgb", [0.0; 3]).f("alpha", 0.0),
        )?));
    }
    Ok(GpuKernel::Work(GpuWork {
        buffers,
        steps,
        ..GpuWork::of(layout)
    }))
}

/// `frame_blend::blend_images` on the device: the inputs on port 0 with
/// `weights` (in order; extra inputs past the weights are left out, as
/// there), accumulated in the scratch, then divided out.
fn blend_images(cx: &GpuCx, weights: &[f64]) -> Result<GpuKernel, PixlError> {
    let images: Vec<(usize, Shape)> = cx
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| *p == 0)
        .map(|(k, (_, s))| (k, *s))
        .take(weights.len())
        .collect();
    let Some(&(_, first)) = images.first() else {
        return Err(PixlError::invalid("source", "no image to blend"));
    };
    let weights = &weights[..images.len()];
    let total: f64 = weights.iter().sum();
    if total.is_nan() || total <= 0.0 {
        return Err(PixlError::invalid("source", "the weights sum to 0"));
    }
    if images.iter().any(|(_, s)| {
        !matches!(
            (s.layout, first.layout),
            (Layout::Image { channels: a, colour: ca, .. }, Layout::Image { channels: b, colour: cb, .. })
                if a == b && ca == cb
        )
    }) {
        return Err(PixlError::invalid(
            "source",
            "the blended frames differ in channel count or colour state",
        ));
    }
    let any_alpha = images
        .iter()
        .any(|(_, s)| cut_layout(*s, cx.out).has_alpha());
    let output = match first.layout {
        Layout::Image {
            channels, colour, ..
        } => Layout::Image {
            channels,
            alpha: any_alpha,
            colour,
            basis: Basis::WORKING,
        },
        Layout::Plane { .. } | Layout::Bytes { .. } => {
            return Err(PixlError::invariant(cx.field, "no picture to blend"));
        }
    };
    let stage = |stage: u32, weight: f64, src: Option<Buf>| {
        step(
            &WEIGHTED_SUM,
            Buf::Output,
            [src, None, None],
            WEIGHTED_SUM
                .pack()
                .u("stage", stage)
                .f("weight", weight as f32)
                .f("weight_total", total as f32),
        )
        .map(Step::Kernel)
    };
    let mut steps = vec![stage(0, 0.0, None)?];
    for ((k, _), w) in images.iter().zip(weights) {
        steps.push(stage(1, *w, Some(Buf::Input(*k)))?);
    }
    steps.push(stage(2, 0.0, None)?);
    Ok(GpuKernel::Work(GpuWork {
        scratch: cx.out.pixels() as u64 * 4,
        steps,
        ..GpuWork::of(output)
    }))
}

pub(crate) fn frame_blend(
    f: &crate::graph::nodes::time::frame_blend::FrameBlend,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    blend_images(cx, &f.weights())
}

pub(crate) fn shutter_integrate(
    _: &crate::graph::nodes::time::shutter_integrate::ShutterIntegrate,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let n = cx.inputs.iter().filter(|(p, _)| *p == 0).count();
    blend_images(cx, &vec![1.0; n])
}

/// One per-sample plane operation (`PLANE_ALGEBRA`'s numbering) over the
/// plane on port 0 (and port 1 for the two-input ones), cut to the output.
pub(super) fn algebra(
    cx: &GpuCx,
    operation: u32,
    amount: f32,
    second: bool,
) -> Result<GpuKernel, PixlError> {
    let (a, _) = cx.plane(0)?;
    let b = if second {
        Some(Buf::Input(cx.plane(1)?.0))
    } else {
        None
    };
    Ok(GpuWork::one(
        Layout::Plane {
            role: PlaneRole::Coverage,
        },
        step(
            &PLANE_ALGEBRA,
            Buf::Output,
            [Some(Buf::Input(a)), b, None],
            PLANE_ALGEBRA
                .pack()
                .u("operation", operation)
                .f("amount", amount),
        )?,
    ))
}

pub(crate) fn plane_combine(
    c: &crate::graph::nodes::planes::plane_combine::PlaneCombine,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let operation = match c.mode {
        MaskMode::Add => 0,
        MaskMode::Subtract => 1,
        MaskMode::Intersect => 2,
    };
    algebra(cx, operation, 0.0, true)
}

pub(crate) fn plane_invert(
    _: &crate::graph::nodes::planes::plane_invert::PlaneInvert,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    algebra(cx, 3, 0.0, false)
}

pub(crate) fn plane_opacity(
    o: &crate::graph::nodes::planes::plane_opacity::PlaneOpacity,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    algebra(cx, 4, o.opacity, false)
}

pub(crate) fn plane_contrast(
    c: &crate::graph::nodes::planes::plane_contrast::PlaneContrast,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    algebra(cx, 5, c.contrast, false)
}

pub(crate) fn plane_curve(
    c: &crate::graph::nodes::planes::plane_curve::PlaneCurve,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (a, _) = cx.plane(0)?;
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(c.values.iter().map(|v| v.to_bits()).collect()),
        steps: vec![Step::Kernel(step(
            &PLANE_ALGEBRA,
            Buf::Output,
            [Some(Buf::Input(a)), Some(Buf::Upload(0)), None],
            PLANE_ALGEBRA
                .pack()
                .u("operation", 9)
                .f("amount", (c.values.len() - 1) as f32),
        )?)],
        ..GpuWork::of(Layout::Plane {
            role: PlaneRole::Coverage,
        })
    }))
}

/// The alpha, or the luma by these weights of the light after `encode`.
fn to_plane(
    cx: &GpuCx,
    luma: Option<[f32; 3]>,
    encode: &AnalyticParts,
) -> Result<GpuKernel, PixlError> {
    let (k, _, ch, _, _) = cx.image(0)?;
    let weights = match (luma, ch) {
        (Some(_), 1) => Some([1.0, 0.0, 0.0]),
        (w, _) => w,
    };
    Ok(GpuWork::one(
        Layout::Plane {
            role: PlaneRole::Coverage,
        },
        step(
            &TO_PLANE,
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            TO_PLANE
                .pack()
                .u("luma_on", u32::from(weights.is_some()))
                .v3("luma", weights.unwrap_or([0.0; 3]))
                .moved("encode", encode),
        )?,
    ))
}

pub(crate) fn set_alpha(
    _: &crate::graph::nodes::comp::set_alpha::SetAlpha,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, channels, colour, basis) = match cx.input(0) {
        Some((
            k,
            Shape {
                layout:
                    Layout::Image {
                        channels,
                        colour,
                        basis,
                        ..
                    },
                ..
            },
        )) => (k, channels, colour, basis),
        Some(_) | None => return Err(PixlError::invariant(cx.field, "no image")),
    };
    let plane = match cx.input(1) {
        Some(_) => Some(Buf::Input(cx.plane(1)?.0)),
        None => None,
    };
    Ok(GpuWork::one(
        Layout::Image {
            channels,
            alpha: plane.is_some(),
            colour,
            basis,
        },
        step(
            &SET_ALPHA,
            Buf::Output,
            [Some(Buf::Input(k)), plane, None],
            SET_ALPHA.pack(),
        )?,
    ))
}

pub(crate) fn alpha_to_plane(
    _: &crate::graph::nodes::comp::alpha_to_plane::AlphaToPlane,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    to_plane(cx, None, &AnalyticParts::SAME)
}

pub(crate) fn luma_to_plane(
    _: &crate::graph::nodes::comp::luma_to_plane::LumaToPlane,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let luma = crate::color::pixlrgb::luma();
    to_plane(cx, Some(luma), &AnalyticParts::SAME)
}

pub(crate) fn encoded_luma_to_plane(
    e: &crate::graph::nodes::comp::encoded_luma_to_plane::EncodedLumaToPlane,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (_, _, channels, _, _) = cx.image(0)?;
    if channels != 3 {
        return Err(PixlError::invalid("inputs", "the image must be RGB"));
    }
    match e.encode()?.analytic_parts() {
        Some(encode) => to_plane(cx, Some(e.weights), &encode),
        None => Err(PixlError::invariant(cx.field, "sRGB has no kernel words")),
    }
}

/// The most copies of a cell one pixel may read: past it a dispatch runs long
/// enough for a driver to stop it.
const PIXEL_COPIES: f64 = 1024.0;

pub(crate) fn tile_image(
    t: &crate::graph::nodes::document::tile_image::TileImage,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, channels, _, _) = cx.image(0)?;
    if channels != 3 {
        return Err(PixlError::invalid("inputs", "the cell must be RGB"));
    }
    t.copies(s.rect, cx.out)?;
    let (first, last) = t.copies(s.rect, Rect::new(cx.out.x, cx.out.y, 1, 1))?;
    let each = (last[0] - first[0] + 1.0) * (last[1] - first[1] + 1.0);
    if each > PIXEL_COPIES {
        return Ok(GpuKernel::none(format!(
            "up to {each} copies of the cell meet at a pixel; the kernel lays {PIXEL_COPIES}"
        )));
    }
    let back = t
        .inverse()
        .ok_or_else(|| PixlError::invalid("steps", "must span the plane"))?;
    let pair = |x: f64, y: f64| [x as f32, y as f32];
    let fields = TILE_IMAGE
        .pack()
        .u("kernel", kernel_of(t.resampler, "resampler")?)
        .f("margin", t.margin() as f32)
        .v2("origin", pair(t.origin[0], t.origin[1]))
        .v2("step_i", pair(t.steps[0][0], t.steps[0][1]))
        .v2("step_j", pair(t.steps[1][0], t.steps[1][1]))
        .v2("back_x", pair(back[0], back[1]))
        .v2("back_y", pair(back[3], back[4]));
    Ok(GpuWork::one(
        painted(crate::graph::nodes::document::DOCUMENT_COLOUR, true),
        step(
            &TILE_IMAGE,
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            fields,
        )?,
    ))
}

/// The most edge tests one sub-scanline of one pixel may cost at worst:
/// `polygon.wgsl` walks every edge once, and once more for each crossing
/// inside the pixel. Past it a dispatch can run long enough for a driver to
/// stop it.
const POLYGON_TESTS: u64 = 1 << 22;

/// That worst case for `edges` (`y_lo, y_hi, …` five words each): the edges,
/// times one more than the most a scanline crosses at once.
fn polygon_tests(edges: &[f32]) -> u64 {
    let mut ends: Vec<(f32, i32)> = edges
        .as_chunks::<5>()
        .0
        .iter()
        .flat_map(|e| [(e[0], 1), (e[1], -1)])
        .collect();
    // An edge is live on `y_lo <= y < y_hi`: at one `y`, ends before starts.
    ends.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let (mut live, mut most) = (0i64, 0i64);
    for (_, step) in ends {
        live += i64::from(step);
        most = most.max(live);
    }
    (edges.len() as u64 / 5).saturating_mul(most as u64 + 1)
}

/// A generator's shape, when it is a closed-form gradient or ellipse, on
/// its frame (the `frame` port's extent), over the output.
pub(crate) fn generator<G: Generator>(g: &G, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let Some(frame) = cx.plan.input_extent(crate::graph::nodes::planes::FRAME) else {
        return Err(PixlError::invariant(
            cx.field,
            "no frame to make a mask for",
        ));
    };
    let (w, h) = (frame.width, frame.height);
    let space = || {
        g.space()
            .ok_or_else(|| PixlError::invariant(cx.field, "a shape that reads names no space"))
    };
    let gradient = match &g.shape() {
        MaskShape::LinearGradient(l) => mask_run::plan_linear(l, w, h).0,
        MaskShape::RadialGradient(r) => mask_run::plan_radial(r, w, h).0,
        MaskShape::BidirectionalGradient(b) => mask_run::plan_bidirectional(b, "gradient", w, h)?.0,
        MaskShape::Polygon(p) => {
            let (fw, fh) = (w as f32, h as f32);
            let mut edges = Vec::new();
            for c in &p.contours {
                let pts: Vec<(f32, f32)> = c.points.iter().map(|q| (q.x * fw, q.y * fh)).collect();
                for (k, &(ax, ay)) in pts.iter().enumerate() {
                    let (bx, by) = pts[(k + 1) % pts.len()];
                    let (y_lo, y_hi, x_lo, dir) = match ay < by {
                        true => (ay, by, ax, 1.0),
                        false => (by, ay, bx, -1.0),
                    };
                    if ay != by {
                        edges.extend([y_lo, y_hi, x_lo, (bx - ax) / (by - ay), dir]);
                    }
                }
            }
            let tests = polygon_tests(&edges);
            if tests > POLYGON_TESTS {
                return Ok(GpuKernel::none(format!(
                    "a polygon of {} edges, so many across one line that a pixel may test {tests}; the kernel tests {POLYGON_TESTS}",
                    edges.len() / 5
                )));
            }
            let count = u32::try_from(edges.len() / 5)
                .map_err(|_| PixlError::invalid("shape", "more edges than a GPU word counts"))?;
            let fields = POLYGON
                .pack()
                .v2("frame_origin", [frame.x as f32, frame.y as f32])
                .f("frame_width", fw)
                .u(
                    "rule",
                    match p.fill_rule {
                        crate::color::mask::FillRule::NonZero => 0,
                        crate::color::mask::FillRule::EvenOdd => 1,
                    },
                )
                .u("count", count)
                .array("edges", &edges);
            return Ok(GpuWork::one(
                Layout::Plane {
                    role: PlaneRole::Coverage,
                },
                step(&POLYGON, Buf::Output, [None, None, None], fields)?,
            ));
        }
        MaskShape::Range(key) => return mask::range(key, space()?, cx),
        MaskShape::Edges(key) => return mask::edges(key, space()?, frame, cx),
        MaskShape::Strokes(s) => return paint::mask(s, frame, cx),
        MaskShape::Raster(_) | MaskShape::DepthRange(_) => {
            return mask::file(&one_shape(g), frame, cx);
        }
        MaskShape::Wand(_) => {
            return Ok(GpuKernel::none(
                "the wand floods from its seed in order, a serial walk",
            ));
        }
    };
    let f = |p: (f64, f64)| [p.0 as f32, p.1 as f32];
    let base = MASK_GRADIENT.pack();
    let fields = match gradient {
        Gradient::Linear { from, d, dd, ramp } => base
            .u("shape", 0)
            .v2("frame_origin", [frame.x as f32, frame.y as f32])
            .v2("from", f(from))
            .v2("d", f(d))
            .f("dd", dd as f32)
            .f("k", 0.0)
            .v2("centre", [0.0; 2])
            .v2("sin_cos", [0.0; 2])
            .v2("radii", [1.0; 2])
            .f("feather", 0.0)
            .u(
                "smoothstep",
                u32::from(ramp == crate::color::mask::Ramp::Smoothstep),
            ),
        Gradient::Bidirectional {
            from,
            d,
            dd,
            k,
            ramp,
        } => base
            .u("shape", 1)
            .v2("frame_origin", [frame.x as f32, frame.y as f32])
            .v2("from", f(from))
            .v2("d", f(d))
            .f("dd", dd as f32)
            .f("k", k as f32)
            .v2("centre", [0.0; 2])
            .v2("sin_cos", [0.0; 2])
            .v2("radii", [1.0; 2])
            .f("feather", 0.0)
            .u(
                "smoothstep",
                u32::from(ramp == crate::color::mask::Ramp::Smoothstep),
            ),
        Gradient::Radial {
            centre,
            sin,
            cos,
            a,
            b,
            feather,
            ramp,
        } => base
            .u("shape", 2)
            .v2("frame_origin", [frame.x as f32, frame.y as f32])
            .v2("from", [0.0; 2])
            .v2("d", [0.0; 2])
            .f("dd", 1.0)
            .f("k", 0.0)
            .v2("centre", f(centre))
            .v2("sin_cos", [sin as f32, cos as f32])
            .v2("radii", [a as f32, b as f32])
            .f("feather", feather as f32)
            .u(
                "smoothstep",
                u32::from(ramp == crate::color::mask::Ramp::Smoothstep),
            ),
    };
    Ok(GpuWork::one(
        Layout::Plane {
            role: PlaneRole::Coverage,
        },
        step(&MASK_GRADIENT, Buf::Output, [None, None, None], fields)?,
    ))
}

pub(crate) fn plane_blur(
    b: &crate::graph::nodes::document::plane_blur::PlaneBlur,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let weights = f32s(crate::graph::nodes::document::plane_blur::gaussian_kernel(
        b.sigma,
    ));
    let most = match cx.plane(0)?.1.layout.bounded_from(1) {
        0 => 1.0,
        _ => f32::MAX,
    };
    // Over the plane on port 0 as delivered (as the CPU's shapers filter the
    // input's rectangle): across into work buffer 0's scratch, down into it.
    let (k, s) = cx.plane(0)?;
    let mut steps = Vec::new();
    for entry in GAUSSIAN.template.entries() {
        let fields = GAUSSIAN
            .pack()
            .i("radius", (weights.len() / 2) as i32)
            .f("most", most)
            .u("from_output", 0)
            .u("last", 1)
            .array("weights", &weights);
        steps.push(Step::Kernel(KernelStep {
            spec: &GAUSSIAN,
            entry,
            threads: Threads::Destination,
            dst: Buf::Work(0),
            sources: [Some(Buf::Input(k)), None, None],
            fields: fields.done()?,
        }));
    }
    steps.push(Step::Kernel(cut(Buf::Work(0), Buf::Output)?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![s],
        scratch: s.rect.pixels() as u64,
        steps,
        ..GpuWork::of(s.layout)
    }))
}

pub(crate) fn plane_feather(
    f: &crate::graph::nodes::planes::plane_feather::PlaneFeather,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (Some(frame), Some((_, s))) = (cx.plan.input_extent(0), cx.input(0)) else {
        return Err(PixlError::invariant(cx.field, "no plane to shape"));
    };
    let px = f.feather.pixels(frame.width, frame.height);
    if px > frame.width.min(frame.height) as usize / 2 {
        return Err(PixlError::invalid(
            "feather.radius",
            format!("{px} px is more than half the frame's shorter side; lower it"),
        ));
    }
    if px == 0 {
        return cut_of(cx, 0);
    }
    let window = crate::graph::nodes::planes::window_of(frame, s.rect);
    let e = crate::color::mask_raster::Edges::of(&window, f.feather.edge);
    let extend = |x: crate::color::mask::FeatherEdge| match x {
        crate::color::mask::FeatherEdge::Extend => 1.0,
        crate::color::mask::FeatherEdge::Zero => 0.0,
    };
    let sides = [
        extend(e.left),
        extend(e.right),
        extend(e.top),
        extend(e.bottom),
    ];
    box_means(cx, px, sides, cut(Buf::Work(0), Buf::Output)?)
}

/// `mask_raster::feather`'s three box passes of radius `r` over the plane on
/// port 0, each side 1 where the taps past it are left out, into work buffer
/// 0; then `last`, which takes that buffer to the output.
pub(super) fn box_means(
    cx: &GpuCx,
    r: usize,
    extend: [f32; 4],
    last: KernelStep,
) -> Result<GpuKernel, PixlError> {
    let (k, s) = cx.plane(0)?;
    if r >= 1 << 15 {
        return Err(PixlError::invalid(
            cx.field,
            "past the window the GPU's box mean divides by (65535 samples a side); run this node on the CPU (Placement::PerNode)",
        ));
    }
    let window = 2 * r as u32 + 1;
    // Across, a group is a run of a row, so a run is whole stretches of 256;
    // down, a thread is a run of a column.
    let (across, down) = (window.next_multiple_of(WORKGROUP), window.max(64));
    let (w, h) = (s.rect.width, s.rect.height);
    let rows = h
        .checked_mul(w.div_ceil(across))
        .and_then(|groups| groups.checked_mul(WORKGROUP))
        .ok_or_else(|| {
            PixlError::invalid(
                cx.field,
                "more rows than a GPU dispatch counts; run this node on the CPU (Placement::PerNode)",
            )
        })?;
    let mut steps = Vec::new();
    for round in 0..3 {
        let passes = [
            ("pass_x", rows, across),
            ("pass_y", w * h.div_ceil(down), down),
        ];
        for (entry, threads, run) in passes {
            let fields = FEATHER
                .pack()
                .u("radius", r as u32)
                .array("extend", &extend)
                .u("from_output", u32::from(round > 0))
                .u("last", u32::from(round == 2))
                .u("run", run);
            steps.push(Step::Kernel(KernelStep {
                spec: &FEATHER,
                entry,
                threads: Threads::Count(threads),
                dst: Buf::Work(0),
                sources: [Some(Buf::Input(k)), None, None],
                fields: fields.done()?,
            }));
        }
    }
    steps.push(Step::Kernel(last));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![s],
        scratch: s.rect.pixels() as u64,
        steps,
        ..GpuWork::of(s.layout)
    }))
}

pub(crate) fn gpu_frame_read(
    r: &crate::graph::nodes::gpu_frame_read::GpuFrameRead,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let Some(frame) = cx.frames.get(&r.key) else {
        return Err(PixlError::invalid(
            "key",
            format!("no GPU frame {:?} on the render's GpuTarget", r.key),
        ));
    };
    if !Arc::ptr_eq(frame.session(), cx.session) {
        return Err(PixlError::invalid(
            "key",
            format!(
                "the GPU frame {:?} lives on another session than the render's",
                r.key
            ),
        ));
    }
    let spec = frame.spec();
    if Rect::new(0, 0, spec.width, spec.height) != cx.out {
        return Ok(GpuKernel::none(
            "a region of a GPU frame: render its whole extent",
        ));
    }
    let fields = FRAME_INGEST
        .pack()
        .u("channels", if spec.alpha { 4 } else { 3 })
        .u("f16", u32::from(spec.sample == GpuSample::F16))
        .u("row", frame.row);
    Ok(GpuWork::one(
        Layout::Image {
            channels: 3,
            alpha: spec.alpha,
            colour: r.colour,
            basis: Basis::WORKING,
        },
        step(
            &FRAME_INGEST,
            Buf::Output,
            [Some(Buf::Frame(frame.clone())), None, None],
            fields,
        )?,
    ))
}

pub(crate) fn frame_source_read(
    r: &crate::graph::nodes::time::frame_source_read::FrameSourceRead,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (frame, bytes) = match r.frame_at(&cx.plan)? {
        Frame::Picture(_) => {
            return Ok(GpuKernel::none(
                "a decoded picture enters through its own profile, on the CPU",
            ));
        }
        Frame::Memory { frame, bytes } => (frame, bytes),
    };
    frame.colour.validate("frame.colour")?;
    frame.validate("frame", Some(bytes.len() as u64))?;
    Cap::new(cx.plan.limits, cx.field).check(u64::from(frame.width), u64::from(frame.height))?;
    let u = frame.unpacking();
    let (source, headroom) = frame.colour.entry();
    let mut way = match way_in(
        &source,
        &Meta::default(),
        u.channels,
        !u.integers,
        "colour",
        None,
    )? {
        Ok(way) => way,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    raise(&mut way.colour, headroom);
    let read = Unpack::of(&u, u.channels, frame.layout.alpha(), way)?;
    Ok(GpuKernel::Work(GpuWork {
        // The provider's bytes as they stand.
        uploads: vec![Upload {
            shape: words(bytes.len().div_ceil(4), 1),
            words: Words::Bytes(bytes),
        }],
        steps: vec![unpack_step(Buf::Upload(0), read.fields)],
        ..GpuWork::of(read.output)
    }))
}

// ── Picture sources ─────────────────────────────────────────────────────────

const ICC_MOVE: &str = "an ICC profile's move is Little CMS's";
const LCMS_MOVE: &str = "a Little CMS move runs on the CPU";

/// `pipeline::ingest`'s decisions for a source's pixels on the device, which
/// `frame_unpack` then runs per pixel: what their numbers mean in working
/// light, and the move there.
struct WayIn {
    colour: ColourState,
    basis: Basis,
    parts: AnalyticParts,
    /// A table a channel that 8-bit codes are read through first
    /// (`cms::Codes`); `parts` is then the matrix alone.
    tables: Option<Vec<f32>>,
}

/// The way in for `channels` (1 or 3) colour samples a pixel described by
/// `source` and `meta`, `float` when they enter as `f32`; refused by `field`
/// as the ingest refuses it. The inner `Err` says why the device has none.
/// `tabled`, for 8-bit samples a caller may take through a profile's tables,
/// is the threads and cache that make them.
fn way_in(
    source: &SourceColour,
    meta: &Meta,
    channels: u8,
    float: bool,
    field: &str,
    tabled: Option<(usize, Option<&RenderCache>)>,
) -> Result<Result<WayIn, &'static str>, PixlError> {
    let resolved = source.resolve(meta, field)?;
    if resolved.icc.is_some() && (tabled.is_none() || resolved.is_hdr()) {
        return Ok(Err(ICC_MOVE));
    }
    if meta.linear_hdr {
        return Ok(Err("an applied gain map enters on the CPU"));
    }
    let known = known_space(&resolved);
    let known = known.as_ref();
    let (colour, hdr) = entered(&resolved, source, meta.peak_nits, float, field)?;
    let primaries = source_primaries(known, &resolved);
    let mut tables = None;
    let (parts, planes) = match hdr {
        Some((cicp, peak)) => {
            let [_, leave] = AnalyticParts::signal(cicp.transfer, WHITE_NITS, peak)
                .ok_or_else(|| PixlError::invariant(field, "an HDR signal without a curve"))?;
            let matrix = leave.matrix.filter(|_| channels != 1);
            (AnalyticParts { matrix, ..leave }, ImagePlanes::Frame)
        }
        None => {
            cms::check_embedded(
                &resolved,
                channels,
                field,
                "state what the pixels are with SourceColour::Stated",
            )?;
            let parts = match resolved.icc.as_deref().zip(tabled) {
                Some((icc, (threads, cache))) => {
                    let entry = cms::Entry::of(&resolved, known, channels)?;
                    let kept = cache.map(|c| (c, icc));
                    let Some(codes) = entry.codes(channels, threads, kept)? else {
                        return Ok(Err(ICC_MOVE));
                    };
                    tables = Some(codes.tables);
                    AnalyticParts {
                        matrix: codes.matrix,
                        ..AnalyticParts::SAME
                    }
                }
                None => match cms::Entry::parts(&resolved, known, channels)? {
                    Some(parts) => parts,
                    None => return Ok(Err(LCMS_MOVE)),
                },
            };
            (parts, entered_planes(meta, primaries))
        }
    };
    Ok(Ok(WayIn {
        colour,
        basis: Basis {
            planes,
            primaries: primaries.map_or(Basis::WORKING.primaries, carried),
        },
        parts,
        tables,
    }))
}

/// What reads a source's stored samples: `frame_unpack`'s words, and the
/// picture they make.
struct Unpack {
    fields: Vec<u32>,
    output: Layout,
}

impl Unpack {
    /// Samples laid out as `u` into `channels` colour samples a pixel (a grey
    /// source's three times where `channels` is 3), with an alpha plane
    /// unless `alpha` is `None`.
    fn of(u: &Unpacking, channels: u8, alpha: PixelAlpha, way: WayIn) -> Result<Unpack, PixlError> {
        let [kind, shift, mask] = u.sample;
        let [chroma_w, chroma_h] = u.chroma_size;
        let [across, down] = u.sides;
        let fields = FRAME_UNPACK
            .pack()
            .u("kind", kind)
            .u("shift", shift)
            .u("mask", mask)
            .u("packed", u.packed)
            .u("height", u.height)
            .u("field", u.field)
            .u("channels", u32::from(u.channels))
            .u("alpha_mode", alpha_mode(alpha))
            .bits("planes", &u.planes)
            .u("yuv", u32::from(u.weights.is_some()))
            .v2("weights", u.weights.unwrap_or_default())
            .v2("luma", u.luma)
            .v2("chroma", u.chroma)
            .v2("alpha", u.alpha)
            .u("chroma_w", chroma_w)
            .u("chroma_h", chroma_h)
            .u("across", across)
            .u("down", down)
            .u("tabled", u32::from(way.tables.is_some()))
            .moved("move", &way.parts)
            .array("tables", way.tables.as_deref().unwrap_or_default())
            .done()?;
        Ok(Unpack {
            fields,
            output: Layout::Image {
                channels,
                alpha: alpha != PixelAlpha::None,
                colour: way.colour,
                basis: way.basis,
            },
        })
    }
}

/// `frame_unpack` of `from` into the output.
fn unpack_step(from: Buf, fields: Vec<u32>) -> Step {
    Step::Kernel(KernelStep {
        spec: &FRAME_UNPACK,
        entry: "main",
        threads: Threads::Destination,
        dst: Buf::Output,
        sources: [Some(from), None, None],
        fields,
    })
}

/// A picture source's node. Its samples go up once, as stored, and are held in
/// the caller's cache under the node's key and the session, with what reads
/// them; while both are held `read` is not called and nothing is uploaded.
/// `read` gives the samples and their reading, or why there is no kernel.
fn sourced(
    cx: &GpuCx,
    read: impl FnOnce() -> Result<Result<(Words, Unpack), &'static str>, PixlError>,
) -> Result<GpuKernel, PixlError> {
    let key = |kind: &str| {
        cx.kept.map(|(cache, node)| {
            let under = [(0, node)];
            let full = Rational::raw(1, 1);
            let (span, device) = (cx.plan.span, cx.session.id);
            let key = NodeKey::of(kind, &[], &[], &under, None, full, span, None, device, None);
            (cache, key)
        })
    };
    let (samples_key, reading_key) = (key("Source.samples"), key("Source.reading"));
    let samples =
        samples_key.and_then(|(cache, key)| cache.state(&key)?.downcast::<Resident>().ok());
    let reading = reading_key.and_then(|(cache, key)| cache.state(&key)?.downcast::<Unpack>().ok());
    if let (Some(samples), Some(reading)) = (samples, reading) {
        return Ok(GpuKernel::Work(GpuWork {
            steps: vec![unpack_step(Buf::Held(samples), reading.fields.clone())],
            ..GpuWork::of(reading.output)
        }));
    }
    let (source, reading) = match read()? {
        Ok(read) => read,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    let [first, second] = source.runs()?;
    let bytes = first.len() + second.len();
    let made = reading.output.samples(cx.out.pixels() as u64) * 4;
    if !cx.session.binds(made.max(bytes as u64)) {
        return Ok(GpuKernel::none(
            "the source is larger than the device's largest binding",
        ));
    }
    let mut work = GpuWork {
        uploads: vec![Upload {
            shape: words(bytes.div_ceil(4), 1),
            words: source,
        }],
        steps: vec![unpack_step(Buf::Upload(0), reading.fields.clone())],
        ..GpuWork::of(reading.output)
    };
    if let (Some((_, samples)), Some((cache, key))) = (samples_key, reading_key) {
        work.steps.push(Step::Stow(Buf::Upload(0), samples));
        let bytes = 4 * reading.fields.len();
        cache.put_state(key, Arc::new(reading), bytes);
    }
    Ok(GpuKernel::Work(work))
}

/// The picture as an encoder's frame, its bytes made on the device.
pub(crate) fn encode_frame(
    e: &crate::graph::nodes::memory_frame::EncodeFrame,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, _, channels, _, colour) = cx.image(0)?;
    if matches!(e.layout, FrameLayout::Grey { .. }) && channels != 1 {
        return Err(PixlError::invalid(
            "layout",
            "a grey frame cannot hold colour — make the image grey first",
        ));
    }
    let (width, height) = (cx.out.width, cx.out.height);
    let packing = e.layout.packing(width, height);
    if !cx.session.binds(packing.bytes) {
        return Ok(GpuKernel::none(
            "the frame is larger than the device's largest binding",
        ));
    }
    let fields = match frame_pack_fields(
        (&e.layout, &packing),
        (channels, &colour),
        &e.signal,
        e.dither,
    )? {
        Ok(fields) => fields.done()?,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    Ok(GpuKernel::Work(GpuWork {
        steps: vec![
            Step::Kernel(KernelStep {
                spec: &FRAME_PACK,
                entry: "main",
                threads: Threads::Count(packing.bytes.div_ceil(4) as u32),
                dst: Buf::Output,
                sources: [Some(Buf::Input(k)), None, None],
                fields,
            }),
            Step::Line(format!("a {width}×{height} frame, {} bytes", packing.bytes)),
        ],
        ..GpuWork::of(Layout::Bytes { len: packing.bytes })
    }))
}

/// `frame_pack`'s fields for a picture of `channels` in `colour` written by
/// `signal` into `layout` as `packing` places it; the inner `Err` says why the
/// device has no way out to `signal`.
pub(crate) fn frame_pack_fields(
    (layout, packing): (&FrameLayout, &Packing),
    (channels, colour): (u8, &ColourState),
    signal: &OutputSignal,
    dither: Dither,
) -> Result<Result<Pack, &'static str>, PixlError> {
    let way = match way_out(colour, channels, signal, ("signal", "layout"))? {
        Ok(way) => way,
        Err(why) => return Ok(Err(why)),
    };
    let to = &packing.to;
    let [kind, shift, _] = to.sample;
    let [chroma_w, chroma_h] = to.chroma_size;
    let [across, down] = to.sides;
    // An integer sample holds no colour past its ends.
    let [low, high] = match packing.top {
        Some(_) => [way.hold[0].max(0.0), way.hold[1].min(1.0)],
        None => way.hold,
    };
    let held = low.is_finite();
    let (dither, seed) = match dither {
        Dither::None => (0, 0),
        // A float sample is its own code: nothing rounds.
        Dither::TriangularNoise { .. } if packing.top.is_none() => (0, 0),
        Dither::TriangularNoise { seed } => (1, seed),
    };
    let matrix = AnalyticParts {
        matrix: way.parts.matrix,
        decode: way.parts.decode,
        ..AnalyticParts::SAME
    };
    Ok(Ok(FRAME_PACK
        .pack()
        .u("kind", kind)
        .u("shift", shift)
        .u("size", packing.sample_bytes)
        .u("packed", to.packed)
        .u("alpha_mode", alpha_mode(layout.alpha()))
        .bits("planes", &to.planes)
        .u("yuv", u32::from(to.weights.is_some()))
        .v2("weights", to.weights.unwrap_or_default())
        .v2("luma", to.luma)
        .v2("chroma", to.chroma)
        .v2("alpha", to.alpha)
        .f("top", packing.top.unwrap_or_default())
        .u("chroma_w", chroma_w)
        .u("chroma_h", chroma_h)
        .u("across", across)
        .u("down", down)
        .moved("matrix", &matrix)
        .bits("curve", &way.parts.encode)
        .u("compress", u32::from(way.compress.is_some()))
        .v3("about", way.compress.unwrap_or_default())
        .u("hold", u32::from(held))
        .v2("held", if held { [low, high] } else { [0.0; 2] })
        .u("dither", dither)
        .bits("seed", &[seed as u32, (seed >> 32) as u32])))
}

/// A frame's alpha as its kernels are told of it.
fn alpha_mode(alpha: PixelAlpha) -> u32 {
    match alpha {
        PixelAlpha::None => 0,
        PixelAlpha::Straight => 1,
        PixelAlpha::Premultiplied => 2,
    }
}

/// The sample type of a picture's `depth`.
fn sample_of(depth: Depth) -> FrameSample {
    match depth {
        Depth::Eight => FrameSample::U8,
        Depth::Sixteen => FrameSample::Low { bits: 16 },
        Depth::F32 => FrameSample::F32,
    }
}

pub(crate) fn pixel_source(s: &PixelSource, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    sourced(cx, || {
        let p = s.pixels(cx.plan.resources)?;
        s.shape(p)?;
        Cap::new(cx.plan.limits, cx.field).check(p.width.into(), p.height.into())?;
        let sample = match p.samples {
            PixelSamples::U8(_) => FrameSample::U8,
            PixelSamples::U16(_) => FrameSample::Low { bits: 16 },
            PixelSamples::F16(_) => FrameSample::F16,
            PixelSamples::F32(_) => FrameSample::F32,
        };
        let u = Unpacking::interleaved((p.width, p.height), p.channels, sample, s.range);
        // What `PixelSource` undoes, it hands the ingest in `f32`.
        let float = !u.integers || s.alpha == PixelAlpha::Premultiplied;
        let (source, headroom) = s.colour.entry();
        let mut way = match way_in(&source, &Meta::default(), u.channels, float, "colour", None)? {
            Ok(way) => way,
            Err(why) => return Ok(Err(why)),
        };
        raise(&mut way.colour, headroom);
        let read = Unpack::of(&u, u.channels, s.alpha, way)?;
        Ok(Ok((Words::Pixels(p.clone()), read)))
    })
}

pub(crate) fn still(s: &Still, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    sourced(cx, || {
        let img = s.image(cx.plan.resources)?;
        Cap::new(cx.plan.limits, cx.field).check(img.width.into(), img.height.into())?;
        if !(1..=4).contains(&img.channels) || img.data.len() != img.expected_len() {
            return Err(PixlError::invalid(
                "key",
                format!(
                    "the still holds {} bytes for {}×{} of {} channels",
                    img.data.len(),
                    img.width,
                    img.height,
                    img.channels
                ),
            ));
        }
        let u = Unpacking::interleaved(
            (img.width, img.height),
            img.channels,
            sample_of(img.depth),
            SignalRange::Full,
        );
        let alpha = match crate::resize::has_alpha(img.channels) {
            true => PixelAlpha::Straight,
            false => PixelAlpha::None,
        };
        let float = img.depth == Depth::F32;
        let tabled = (img.depth == Depth::Eight).then(|| (cx.threads, cx.cache.map(|c| &**c)));
        let embedded = SourceColour::Embedded;
        let way = match way_in(&embedded, &img.meta, u.channels, float, "key", tabled)? {
            Ok(way) => way,
            Err(why) => return Ok(Err(why)),
        };
        let read = Unpack::of(&u, u.channels, alpha, way)?;
        Ok(Ok((Words::Still(img.clone()), read)))
    })
}

pub(crate) fn raster_image(r: &RasterImage, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    sourced(cx, || {
        let cap = Cap::new(cx.plan.limits, cx.field);
        let bytes = mask_run::raster_bytes(&r.source)?;
        let (img, resolved) = layer_picture(&r.source, &bytes, "source", cap)?;
        r.check_size(img.width, img.height)?;
        if resolved.icc.is_some() {
            return Ok(Err(ICC_MOVE));
        }
        let u = Unpacking::interleaved(
            (img.width, img.height),
            img.channels,
            sample_of(img.depth),
            SignalRange::Full,
        );
        let known = resolved.space.as_ref();
        let Some(parts) = cms::Entry::parts(&resolved, known, u.channels)? else {
            return Ok(Err(LCMS_MOVE));
        };
        // A layer's picture keeps no alpha plane when every alpha is 1: the
        // last sample of each pixel, all its bits set.
        let pixel = usize::from(img.channels) * img.depth.bytes();
        let opaque = !crate::resize::has_alpha(img.channels)
            || img
                .data
                .chunks_exact(pixel)
                .all(|px| px[pixel - img.depth.bytes()..].iter().all(|&b| b == 0xff));
        let alpha = match opaque {
            true => PixelAlpha::None,
            false => PixelAlpha::Straight,
        };
        let way = WayIn {
            colour: DOCUMENT_COLOUR,
            basis: Basis::WORKING,
            parts,
            tables: None,
        };
        let read = Unpack::of(&u, 3, alpha, way)?;
        Ok(Ok((Words::Bytes(Arc::new(img.data)), read)))
    })
}

// ── The gather template's kinds (wave 2, item 1) ────────────────────────────

/// A canvas coordinate as the descriptors' i32, refused past it.
pub(super) fn i32_of(v: i64) -> Result<i32, PixlError> {
    i32::try_from(v).map_err(|_| {
        PixlError::invalid(
            "inputs",
            "a canvas coordinate past what the GPU's 32-bit descriptors hold",
        )
    })
}

/// The kernel word of a node's resampler, refused by its field for `Ai`.
pub(super) fn kernel_of(r: crate::request::Resampler, field: &str) -> Result<u32, PixlError> {
    kernel_word(r).ok_or_else(|| {
        PixlError::invalid(
            field,
            "Ai is a model; state Nearest, Bilinear, CatmullRom or Lanczos3",
        )
    })
}

/// What a gather reads: its sampler, kernel, the box (inclusive canvas
/// pixels) taps are held to, and whether the source's alpha is read.
pub(super) struct Reading {
    pub sampler: Sampler,
    pub kernel: u32,
    pub bounds: [i64; 4],
    pub alpha_in: bool,
}

/// One gather into `dst`: the template's words, then the spec's.
pub(super) fn gather(
    spec: &'static OpSpec,
    read: Reading,
    dst: Buf,
    sources: [Option<Buf>; 3],
    fields: impl FnOnce(Pack) -> Pack,
) -> Result<KernelStep, PixlError> {
    step(spec, dst, sources, fields(reading(spec, read)?))
}

/// `spec`'s fields, begun with the gather's own.
fn reading(spec: &'static OpSpec, read: Reading) -> Result<Pack, PixlError> {
    let [lx, ly, hx, hy] = read.bounds;
    Ok(spec
        .pack()
        .u("sampler", read.sampler.word())
        .u("kernel", read.kernel)
        .i("lo_x", i32_of(lx)?)
        .i("lo_y", i32_of(ly)?)
        .i("hi_x", i32_of(hx)?)
        .i("hi_y", i32_of(hy)?)
        .u("alpha_in", u32::from(read.alpha_in)))
}

/// `warp_image`'s source box: the delivered rectangle inside its
/// one-pixel transparent border.
fn bordered(r: Rect) -> [i64; 4] {
    [r.x - 1, r.y - 1, r.right(), r.bottom()]
}

/// A rectangle's own pixels as a box.
fn inner(r: Rect) -> [i64; 4] {
    [r.x, r.y, r.right() - 1, r.bottom() - 1]
}

/// `warp_image`'s output: the input's channels, colour and planes, with
/// alpha.
fn warped(s: Shape) -> Layout {
    match s.layout {
        Layout::Image {
            channels,
            colour,
            basis,
            ..
        } => Layout::Image {
            channels,
            alpha: true,
            colour,
            basis,
        },
        other @ (Layout::Plane { .. } | Layout::Bytes { .. }) => other,
    }
}

/// The effects' `render` output: RGB, alpha when the input has it, frame
/// planes.
pub(super) fn painted(colour: ColourState, alpha: bool) -> Layout {
    Layout::Image {
        channels: 3,
        alpha,
        colour,
        basis: Basis::WORKING,
    }
}

pub(super) fn f32s(v: impl IntoIterator<Item = f64>) -> Vec<f32> {
    v.into_iter().map(|x| x as f32).collect()
}

fn mat3(m: &[f64; 9]) -> [[f32; 3]; 3] {
    [
        [m[0] as f32, m[1] as f32, m[2] as f32],
        [m[3] as f32, m[4] as f32, m[5] as f32],
        [m[6] as f32, m[7] as f32, m[8] as f32],
    ]
}

/// An infinite clip plane as the largest finite f32 (the shader's
/// comparisons see no infinity).
fn finite(v: f64) -> f32 {
    (v as f32).clamp(f32::MIN, f32::MAX)
}

/// A map as the kernels read it: H⁻¹, the depth row, whether a clip plane
/// holds, and the two.
#[allow(clippy::type_complexity)]
fn plane_words(map: &PlaneMap) -> Result<([[f32; 3]; 3], [f32; 3], bool, [f32; 2]), PixlError> {
    let inv = crate::graph::nodes::transform3::inv3(&map.h)
        .ok_or_else(|| PixlError::invalid("inputs", "the placement is singular"))?;
    Ok((
        mat3(&inv),
        map.depth.map(|v| v as f32),
        map.clip.0.is_finite() || map.clip.1.is_finite(),
        [finite(map.clip.0), finite(map.clip.1)],
    ))
}

/// `src` (of shape `s`) through `map` into `dst`, and what that makes
/// (`PlaneMap::place`): at the identity, its own samples cut.
pub(super) fn placed(
    map: &PlaneMap,
    (src, s): (Buf, Shape),
    out: Rect,
    resampler: crate::request::Resampler,
    dst: Buf,
) -> Result<(KernelStep, Layout), PixlError> {
    if map.is_identity() {
        return Ok((cut(src, dst)?, cut_layout(s, out)));
    }
    let (inv, depth, clip_on, clip) = plane_words(map)?;
    let step = gather(
        &PLACE,
        Reading {
            sampler: Sampler::Kernel,
            kernel: kernel_of(resampler, "resampler")?,
            bounds: bordered(s.rect),
            alpha_in: true,
        },
        dst,
        [Some(src), None, None],
        |f| {
            f.m3("inv", inv)
                .v3("depth", depth)
                .u("clip_on", u32::from(clip_on))
                .v2("clip", clip)
        },
    )?;
    Ok((step, warped(s)))
}

pub(crate) fn place(
    p: &crate::graph::nodes::place::Place,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, _, _, _) = cx.image(0)?;
    let map = p.map(&cx.plan)?;
    let (step, layout) = placed(&map, (Buf::Input(k), s), cx.out, p.resampler, Buf::Output)?;
    Ok(GpuWork::one(layout, step))
}

pub(crate) fn liquify(
    l: &crate::graph::nodes::document::liquify::Liquify,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, _, _, _) = cx.image(0)?;
    let Some(content) = warp_box(&cx.plan) else {
        return Err(PixlError::invariant(cx.field, "no image to liquify"));
    };
    // `document::liquify_displacement`'s dabs, placed on the content box.
    let [x0, y0, x1, y1] = content.rect();
    let (bw, bh) = (x1 - x0, y1 - y0);
    let shorter = bw.min(bh);
    let dabs: Vec<f64> = if shorter <= 0.0 {
        Vec::new()
    } else {
        l.strokes
            .iter()
            .flat_map(|st| &st.dabs)
            .map(|d| (d, f64::from(d.radius) * shorter))
            .filter(|(_, r)| *r > 0.0)
            .flat_map(|(d, r)| {
                [
                    x0 + f64::from(d.x) * bw,
                    y0 + f64::from(d.y) * bh,
                    r,
                    f64::from(d.push[0]),
                    f64::from(d.push[1]),
                ]
            })
            .collect()
    };
    Ok(GpuWork::one(
        warped(s),
        gather(
            &LIQUIFY,
            Reading {
                sampler: Sampler::Kernel,
                kernel: kernel_of(l.resampler, "resampler")?,
                bounds: bordered(s.rect),
                alpha_in: true,
            },
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            |f| {
                f.f("diag", bw.hypot(bh) as f32)
                    .u("count", (dabs.len() / 5) as u32)
                    .array("dabs", &f32s(dabs))
            },
        )?,
    ))
}

pub(crate) fn warp_grid(
    g: &crate::graph::nodes::document::warp_grid::WarpGrid,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, _, _, _) = cx.image(0)?;
    let Some(content) = warp_box(&cx.plan) else {
        return Err(PixlError::invariant(cx.field, "no image to warp"));
    };
    let rect = content.rect();
    let offsets: Vec<f32> = g.grid.offsets.iter().flatten().copied().collect();
    Ok(GpuWork::one(
        warped(s),
        gather(
            &WARP_GRID,
            Reading {
                sampler: Sampler::Kernel,
                kernel: kernel_of(g.resampler, "resampler")?,
                bounds: bordered(s.rect),
                alpha_in: true,
            },
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            |f| {
                f.array("rect", &f32s(rect))
                    .u("cols", g.grid.cols)
                    .u("rows", g.grid.rows)
                    .array("offsets", &offsets)
            },
        )?,
    ))
}

pub(crate) fn mesh_warp(
    m: &crate::graph::nodes::effects::mesh_warp::MeshWarp,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, _, alpha, colour) = cx.image(0)?;
    let Some(frame) = cx.plan.input_extent(0) else {
        return Err(PixlError::invariant(cx.field, "no image"));
    };
    let (w, h) = (f64::from(frame.width), f64::from(frame.height));
    let offsets: Vec<f32> = m.offsets.iter().flatten().copied().collect();
    Ok(GpuWork::one(
        painted(colour, alpha),
        gather(
            &MESH_WARP,
            Reading {
                sampler: Sampler::BilinearClamp,
                kernel: 1,
                bounds: inner(s.rect),
                alpha_in: alpha,
            },
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            |f| {
                f.array("frame", &f32s([frame.x as f64, frame.y as f64, w, h]))
                    .v2("d", [(w - 1.0).max(1.0) as f32, (h - 1.0).max(1.0) as f32])
                    .u("cols", m.cols)
                    .u("rows", m.rows)
                    .array("offsets", &offsets)
            },
        )?,
    ))
}

pub(crate) fn displacement(
    d: &crate::graph::nodes::effects::displacement::Displacement,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, _, alpha, colour) = cx.image(0)?;
    let (m, _, _, _, _) = cx.image(1)?;
    let (Some(frame), Some(map)) = (cx.plan.input_extent(0), cx.plan.input_extent(1)) else {
        return Err(PixlError::invariant(cx.field, "image and map needed"));
    };
    let rect = |r: Rect| f32s([r.x as f64, r.y as f64, r.width.into(), r.height.into()]);
    Ok(GpuWork::one(
        painted(colour, alpha),
        gather(
            &DISPLACEMENT,
            Reading {
                sampler: Sampler::BilinearClamp,
                kernel: 1,
                bounds: inner(s.rect),
                alpha_in: alpha,
            },
            Buf::Output,
            [Some(Buf::Input(k)), Some(Buf::Input(m)), None],
            |f| {
                f.array("frame", &rect(frame))
                    .array("map", &rect(map))
                    .f("scale", d.scale)
            },
        )?,
    ))
}

pub(crate) fn corner_pin(
    c: &crate::graph::nodes::motion::corner_pin::CornerPin,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, _, _, _, colour) = cx.image(0)?;
    for (i, p) in c.src.iter().chain(&c.dst).enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            let side = if i < 4 { "src" } else { "dst" };
            return Err(PixlError::invalid(
                &format!("{side}_corners[{}]", i % 4),
                "must be finite",
            ));
        }
    }
    let h = crate::tracking::pin_homography(c.src, c.dst)?;
    // The corners are pixels of the extent; the input may be given on less,
    // which the reads see as clear.
    let Some(frame) = cx.plan.input_extent(0) else {
        return Err(PixlError::invariant(cx.field, "no image"));
    };
    let origin = (i32_of(frame.x)?, i32_of(frame.y)?);
    Ok(GpuWork::one(
        painted(colour, true),
        gather(
            &CORNER_PIN,
            Reading {
                sampler: Sampler::BilinearTransparent,
                kernel: 1,
                bounds: inner(frame),
                alpha_in: true,
            },
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            |f| f.m3("h", mat3(&h)).i("ox", origin.0).i("oy", origin.1),
        )?,
    ))
}

pub(crate) fn plane_offset(
    o: &crate::graph::nodes::document::plane_offset::PlaneOffset,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s) = cx.plane(0)?;
    let scale = cx.plan.scale.to_f64();
    let d = o.offset.map(|v| (f64::from(v) * scale) as f32);
    Ok(GpuWork::one(
        s.layout,
        gather(
            &PLANE_OFFSET,
            Reading {
                sampler: Sampler::BilinearZero,
                kernel: 1,
                bounds: inner(s.rect),
                alpha_in: false,
            },
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            |f| f.v2("d", d),
        )?,
    ))
}

pub(crate) fn framing(
    f: &crate::graph::nodes::pipeline::framing::Framing,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    use crate::framing::Orientation;
    use crate::graph::nodes::pipeline::framing::{rect_of, region};
    let (k, s, _, alpha, _) = cx.image(0)?;
    let plan = f.plan(&cx.plan, 1)?;
    let crop = plan.crop();
    let canvas = crate::graph::nodes::pipeline::canvas_at_origin(&cx.plan)?;
    let [o, a, d] = f.framing.orientation.affine((canvas.width, canvas.height));
    // The canvas pixel `(x, y)` past `from`, read where it was before the turn.
    let turn = |from: (u32, u32), dst: Buf| {
        let (x, y) = (i64::from(from.0), i64::from(from.1));
        step(
            &TURN,
            dst,
            [Some(Buf::Input(k)), None, None],
            TURN.pack()
                .i("ox", i32_of(o[0] + x * a[0] + y * d[0])?)
                .i("oy", i32_of(o[1] + x * a[1] + y * d[1])?)
                .i("ax", i32_of(a[0])?)
                .i("ay", i32_of(a[1])?)
                .i("dx", i32_of(d[0])?)
                .i("dy", i32_of(d[1])?),
        )
    };
    let Some(map) = &plan.map else {
        return Ok(GpuWork::one(s.layout, turn((crop.x, crop.y), Buf::Output)?));
    };
    if plan.needs_alpha() && !alpha {
        return Err(PixlError::grade(
            "framing",
            "Outside::Transparent reached the warp without an alpha channel",
        ));
    }
    let (cw, ch) = plan.canvas;
    let origin = (i32_of(crop.x.into())?, i32_of(crop.y.into())?);
    let rot = map
        .rotation
        .as_ref()
        .map_or([0.0; 4], |r| [r.cos, r.sin, r.cx, r.cy]);
    let inv = map.inverse.map_or([0.0; 9], |m| {
        [
            m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
        ]
    });
    // A turned frame is turned first, on what the warp reads of it.
    let (buffers, mut steps, from) = if f.framing.orientation == Orientation::Normal {
        (Vec::new(), Vec::new(), Buf::Input(k))
    } else {
        let read = rect_of(region(&plan, cx.out, 1).source);
        (
            vec![Shape { rect: read, ..s }],
            vec![Step::Kernel(turn((0, 0), Buf::Work(0))?)],
            Buf::Work(0),
        )
    };
    steps.push(Step::Kernel(gather(
        &FRAMING,
        Reading {
            sampler: Sampler::Kernel,
            kernel: kernel_of(plan.resampler, "framing.rotate_resampler")?,
            bounds: [0, 0, i64::from(cw) - 1, i64::from(ch) - 1],
            alpha_in: alpha,
        },
        Buf::Output,
        [Some(from), None, None],
        |p| {
            p.i("ox", origin.0)
                .i("oy", origin.1)
                .u("rot_on", u32::from(map.rotation.is_some()))
                .array("rot", &f32s(rot))
                .u("inv_on", u32::from(map.inverse.is_some()))
                .m3("inv", mat3(&inv))
                .v2("centre", [cw as f32 / 2.0, ch as f32 / 2.0])
                .u(
                    "transparent",
                    u32::from(plan.outside == Some(crate::framing::Outside::Transparent)),
                )
                .v2("canvas", [cw as f32, ch as f32])
        },
    )?));
    Ok(GpuKernel::Work(GpuWork {
        buffers,
        steps,
        ..GpuWork::of(s.layout)
    }))
}

pub(crate) fn resample(
    r: &crate::graph::nodes::pipeline::resample::Resample,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, _, _, _) = cx.image(0)?;
    let canvas = crate::graph::nodes::pipeline::canvas_at_origin(&cx.plan)?;
    Ok(GpuKernel::Work(resized(
        (k, s),
        (canvas.width, canvas.height),
        (r.width, r.height),
        cx.out,
        r.resampler,
        cx.field,
    )?))
}

/// Raster input `k`, of shape `s` over a `from` canvas at the origin, resampled
/// to `to` and made on `out` of it: `Resample`'s work, and what brings a
/// source's picture to a proxy's scale.
pub(crate) fn resized(
    (k, s): (usize, Shape),
    from: (u32, u32),
    to: (u32, u32),
    out: Rect,
    resampler: crate::request::Resampler,
    field: &str,
) -> Result<GpuWork, PixlError> {
    let Layout::Image {
        channels, alpha, ..
    } = s.layout
    else {
        return Err(PixlError::invariant(field, "a resize of no image"));
    };
    let units = u64::from(channels) + u64::from(alpha);
    let fields = || {
        RESAMPLE
            .pack()
            .u("kernel", kernel_word(resampler).unwrap_or(0))
            .u("src_w", from.0)
            .u("src_h", from.1)
            .u("dst_w", to.0)
            .u("dst_h", to.1)
            .u("alpha_in", u32::from(alpha))
            .done()
    };
    kernel_of(resampler, "resampler")?;
    let across = out.width.checked_mul(s.rect.height).ok_or_else(|| {
        PixlError::invalid(
            "width",
            "the resize's across pass has more threads than a dispatch counts",
        )
    })?;
    let pass = |entry: &'static str, threads: Threads| -> Result<Step, PixlError> {
        Ok(Step::Kernel(KernelStep {
            spec: &RESAMPLE,
            entry,
            threads,
            dst: Buf::Output,
            sources: [Some(Buf::Input(k)), None, None],
            fields: fields()?,
        }))
    };
    Ok(GpuWork {
        scratch: u64::from(across) * units,
        steps: vec![
            pass("pass_x", Threads::Count(across))?,
            pass("pass_y", Threads::Destination)?,
        ],
        ..GpuWork::of(s.layout)
    })
}

/// What a vector node's paint is multiplied by.
enum Cover<'a> {
    /// Nothing: every pixel the paint, the image opaque.
    Opaque,
    /// The coverage plane on port 0.
    Plane,
    /// The geometry on port 0, filled.
    Fill,
    /// The geometry on port 0, stroked.
    Stroke(&'a crate::document::VectorStroke),
}

impl Cover<'_> {
    /// A stroke's width profile; empty for the rest.
    fn profile(&self) -> &[(f32, f32)] {
        match self {
            Cover::Stroke(s) => s.width_profile.as_ref().map_or(&[][..], |p| &p.points),
            Cover::Opaque | Cover::Plane | Cover::Fill => &[],
        }
    }
}

/// A paint's kind (`paint_at`), its two points, radius and colour, and its
/// stops.
type PaintWords<'a> = (
    u32,
    [f32; 2],
    [f32; 2],
    f32,
    [f32; 3],
    &'a [crate::document::GradientStopPaint],
);

fn paint_words(paint: &crate::document::VectorPaint) -> PaintWords<'_> {
    use crate::document::VectorPaint;
    match paint {
        VectorPaint::Solid(c) => (0, [0.0; 2], [0.0; 2], 0.0, *c, &[]),
        VectorPaint::LinearGradient { stops, start, end } => {
            (1, *start, *end, 0.0, [0.0; 3], &stops[..])
        }
        VectorPaint::RadialGradient {
            stops,
            centre,
            radius,
        } => (2, *centre, [0.0; 2], *radius, [0.0; 3], &stops[..]),
        // Its tile is the node's own upload ([`vector`]).
        VectorPaint::Pattern { .. } => (3, [0.0; 2], [0.0; 2], 0.0, [0.0; 3], &[]),
    }
}

/// Flattened paths as `ops/flats.wgsl` reads them.
pub(super) fn flat_words(flats: &[crate::document::Flat]) -> Vec<f32> {
    flats
        .iter()
        .flat_map(|f| {
            let op = crate::vector_tiles::op_code(f.op) as f32;
            [f.pts.len() as f32, f32::from(u8::from(f.closed)), op]
                .into_iter()
                .chain(f.pts.iter().flat_map(|q| [q[0] as f32, q[1] as f32]))
        })
        .collect()
}

/// What a document path's words are made of ([`InkJob::ink`]): nothing of the
/// session or the caller's frames, so that many are made side by side.
pub(crate) struct InkJob<'a> {
    made: InkOf<'a>,
    /// The rectangle its picture is made on, which its tiles count in.
    out: Rect,
    field: Cow<'a, str>,
}

enum InkOf<'a> {
    /// A vector node: its paint over the canvas at the render's scale times
    /// its cover.
    Painted {
        per_canvas: [f64; 2],
        paint: Cow<'a, crate::document::VectorPaint>,
        cover: Cover<'a>,
        geometry: Option<&'a crate::graph::Geometry>,
    },
    /// A ramp fill, its numbers read already.
    Ramp(Ramp),
}

impl<'a> InkJob<'a> {
    /// The words of `kind` ([`draws_path`]) on `out`, under `plan`.
    pub(crate) fn of(
        kind: &'a NodeKind,
        plan: &PlanCx<'a>,
        out: Rect,
        field: String,
    ) -> Result<InkJob<'a>, PixlError> {
        let made = if let NodeKind::VectorFill(n) = kind {
            InkOf::painted(plan, n.canvas, Cow::Borrowed(&n.paint), Cover::Fill)
        } else if let NodeKind::VectorStroke(n) = kind {
            let cover = Cover::Stroke(&n.stroke);
            InkOf::painted(plan, n.canvas, Cow::Borrowed(&n.stroke.paint), cover)
        } else if let NodeKind::RampFill(n) = kind {
            InkOf::Ramp(Ramp::of(n, plan)?)
        } else if let NodeKind::LinearGradientFill(n) = kind {
            InkOf::painted(plan, n.canvas, Cow::Owned(n.vector_paint()), Cover::Opaque)
        } else if let NodeKind::RadialGradientFill(n) = kind {
            InkOf::painted(plan, n.canvas, Cow::Owned(n.vector_paint()), Cover::Opaque)
        } else {
            return Err(PixlError::invariant(&field, "no path to draw"));
        };
        Ok(InkJob {
            made,
            out,
            field: field.into(),
        })
    }

    /// The knots it walks: what its words take to make, about.
    pub(crate) fn knots(&self) -> usize {
        match &self.made {
            InkOf::Painted { geometry, .. } => {
                geometry.map_or(0, |path| path.subpaths.iter().map(|s| s.knots.len()).sum())
            }
            InkOf::Ramp(_) => 0,
        }
    }

    /// The path its cover draws, its stroke, and the canvas's scale; none
    /// where nothing is drawn from a path.
    #[allow(clippy::type_complexity)]
    fn path(
        &self,
    ) -> Result<
        Option<(
            &crate::graph::Geometry,
            Option<&crate::document::VectorStroke>,
            [f64; 2],
        )>,
        PixlError,
    > {
        match &self.made {
            InkOf::Painted {
                per_canvas,
                cover,
                geometry,
                ..
            } => match (cover, *geometry) {
                (Cover::Opaque | Cover::Plane, _) => Ok(None),
                (Cover::Fill, Some(p)) => Ok(Some((p, None, *per_canvas))),
                (Cover::Stroke(s), Some(p)) => Ok(Some((p, Some(*s), *per_canvas))),
                (Cover::Fill | Cover::Stroke(_), None) => {
                    Err(PixlError::invariant(&self.field, "no geometry to draw"))
                }
            },
            InkOf::Ramp(_) => Ok(None),
        }
    }

    /// The tiles its words are filed by; none without a path.
    pub(crate) fn grid(&self) -> Result<Option<Grid>, PixlError> {
        Ok(self.path()?.map(|(path, stroke, per_canvas)| {
            Grid::of(path.outline(), stroke, (self.out, per_canvas))
        }))
    }

    /// The words, the lists filed on `threads` threads and in `scratch`.
    pub(crate) fn file(
        &self,
        threads: usize,
        cancel: Cancel,
        scratch: &mut crate::vector_tiles::Scratch,
    ) -> Result<Filed, PixlError> {
        use crate::vector_tiles::{Fill, Stroke};
        let field: &str = &self.field;
        cancel.check(field)?;
        let data: Vec<f32> = match &self.made {
            InkOf::Painted { paint, cover, .. } => paint_words(paint)
                .5
                .iter()
                .flat_map(|s| [s.position, s.colour[0], s.colour[1], s.colour[2]])
                .chain(cover.profile().iter().flat_map(|&(t, times)| [t, times]))
                .collect(),
            InkOf::Ramp(ramp) => ramp.stops.clone(),
        };
        let lists = match self.path()? {
            Some((path, stroke, per_canvas)) => {
                let view = (self.out, per_canvas);
                let threads = crate::par::Threads::Scoped(threads as u32);
                let flats = path.outline();
                Some(match stroke {
                    Some(s) => Stroke::new(flats, s, view, &threads, cancel, field, scratch)?
                        .packed(field, scratch)?,
                    None => Fill::new(
                        flats,
                        path.fill_rule,
                        path.inverted,
                        view,
                        &threads,
                        cancel,
                        field,
                        scratch,
                    )?
                    .packed(field, scratch)?,
                })
            }
            None => None,
        };
        let (tiles, lists) = lists.map_or(([0; TILE_WORDS], Vec::new()), |l| (l.tiles, l.words));
        Ok(Filed {
            tiles,
            words: Arc::new(PathWords {
                data: data.into_iter().map(f32::to_bits).collect(),
                lists,
            }),
        })
    }

    /// The header over `filed`, its words.
    pub(crate) fn ink(&self, filed: &Filed) -> Result<PathInk, PixlError> {
        use crate::document::{FillRule, StrokeAlign};
        let words = filed.words.clone();
        let (per_canvas, paint, cover) = match &self.made {
            InkOf::Painted {
                per_canvas,
                paint,
                cover,
                ..
            } => (*per_canvas, &**paint, cover),
            InkOf::Ramp(ramp) => {
                let shape = ramp.shape();
                return Ok(PathInk { shape, words });
            }
        };
        let (kind, a, b, radius, solid, stops) = paint_words(paint);
        let (mode, width, opacity, align) = match *cover {
            Cover::Opaque => (0, 0.0, 1.0, 0),
            Cover::Plane => (1, 0.0, 1.0, 0),
            Cover::Fill => (2, 0.0, 1.0, 0),
            Cover::Stroke(s) => {
                let align = match s.align {
                    StrokeAlign::Inside => 0,
                    StrokeAlign::Centre => 1,
                    StrokeAlign::Outside => 2,
                };
                (3, s.width, s.opacity, align)
            }
        };
        let path = self.path()?.map(|(path, ..)| path);
        let count = |n: usize| {
            u32::try_from(n)
                .map_err(|_| PixlError::invalid(&self.field, "more entries than a GPU word counts"))
        };
        let [px, py] = per_canvas.map(|v| (v as f32).to_bits());
        let [ax, ay] = a.map(f32::to_bits);
        let [bx, by] = b.map(f32::to_bits);
        let [r, g, blue] = solid.map(f32::to_bits);
        let mut shape = [0; PATH_SHAPE_WORDS as usize];
        let (painted, tiles) = shape.split_at_mut(PATH_SHAPE_WORDS as usize - TILE_WORDS);
        painted.copy_from_slice(&[
            mode,
            kind,
            px,
            py,
            ax,
            ay,
            bx,
            by,
            radius.to_bits(),
            r,
            g,
            blue,
            count(stops.len())?,
            u32::from(path.is_some_and(|p| p.fill_rule == FillRule::EvenOdd)),
            u32::from(path.is_some_and(|p| p.inverted)),
            width.to_bits(),
            opacity.to_bits(),
            align,
            count(cover.profile().len())?,
        ]);
        tiles.copy_from_slice(&filed.tiles);
        Ok(PathInk { shape, words })
    }
}

impl<'a> InkOf<'a> {
    fn painted(
        plan: &PlanCx<'a>,
        canvas: [u32; 2],
        paint: Cow<'a, crate::document::VectorPaint>,
        cover: Cover<'a>,
    ) -> InkOf<'a> {
        let geometry = match plan.value(0) {
            Some(crate::graph::Value::Geometry(path)) => Some(&**path),
            Some(_) | None => None,
        };
        InkOf::Painted {
            per_canvas: crate::graph::nodes::document::Proxy::of(canvas, plan.scale).per_canvas,
            paint,
            cover,
            geometry,
        }
    }
}

/// A document vector node on the device (`vector.wgsl`).
fn vector(
    cx: &GpuCx,
    canvas: [u32; 2],
    paint: &crate::document::VectorPaint,
    paint_field: &str,
    cover: Cover,
) -> Result<GpuKernel, PixlError> {
    let source = match cover {
        Cover::Plane => Some(Buf::Input(cx.plane(0)?.0)),
        Cover::Opaque | Cover::Fill | Cover::Stroke(_) => None,
    };
    let alpha = !matches!(cover, Cover::Opaque);
    // A pattern's tile, on source 1.
    let mut uploads = match paint {
        crate::document::VectorPaint::Pattern { source, scale } => super::paint::tile_table(
            (source, paint_field),
            cx,
            canvas,
            crate::graph::nodes::document::Proxy::of(canvas, cx.plan.scale).per_canvas,
            scale.map(f64::from),
        )?,
        crate::document::VectorPaint::Solid(_)
        | crate::document::VectorPaint::LinearGradient { .. }
        | crate::document::VectorPaint::RadialGradient { .. } => Vec::new(),
    };
    let job = InkJob {
        made: InkOf::painted(&cx.plan, canvas, Cow::Borrowed(paint), cover),
        out: cx.out,
        field: cx.field.into(),
    };
    // Those the cache holds, filed by an earlier render or for a reader that
    // drew the path, else filed here and kept.
    let file = || job.file(cx.threads, cx.cancel, &mut Default::default());
    let filed = match cx.cache.zip(cx.own) {
        Some((cache, own)) => match held_words(cache, own, job.grid()?) {
            (_, Some(held)) => held,
            (key, None) => {
                let filed = Arc::new(file()?);
                let bytes = filed.bytes();
                cache.put_state(key, filed.clone(), bytes);
                filed
            }
        },
        None => Arc::new(file()?),
    };
    let ink = job.ink(&filed)?;
    let tile = (!uploads.is_empty()).then_some(Buf::Upload(0));
    // The lists, on source 2, after a pattern's tile.
    let lists = (!ink.words.lists.is_empty()).then(|| {
        let at = uploads.len();
        uploads.extend(table(ink.words.lists.clone()));
        Buf::Upload(at)
    });
    let fields = VECTOR
        .pack()
        .bits("shape", &ink.shape)
        .bits("data", &ink.words.data);
    Ok(GpuKernel::Work(GpuWork {
        uploads,
        steps: vec![Step::Kernel(step(
            &VECTOR,
            Buf::Output,
            [source, tile, lists],
            fields,
        )?)],
        ..GpuWork::of(Layout::Image {
            channels: 3,
            alpha,
            colour: crate::graph::nodes::document::DOCUMENT_COLOUR,
            basis: Basis::WORKING,
        })
    }))
}

/// Whether a composite can draw `kind` as it lays it: a fill or a stroke of a
/// solid or a ramp, or a gradient over the canvas. A pattern has a tile of its
/// own to read.
pub(crate) fn draws_path(kind: &NodeKind) -> bool {
    use crate::document::VectorPaint;
    if let NodeKind::RampFill(_)
    | NodeKind::LinearGradientFill(_)
    | NodeKind::RadialGradientFill(_) = kind
    {
        return true;
    }
    let paint = if let NodeKind::VectorFill(n) = kind {
        &n.paint
    } else if let NodeKind::VectorStroke(n) = kind {
        &n.stroke.paint
    } else {
        return false;
    };
    match paint {
        VectorPaint::Solid(_)
        | VectorPaint::LinearGradient { .. }
        | VectorPaint::RadialGradient { .. } => true,
        VectorPaint::Pattern { .. } => false,
    }
}

pub(crate) fn vector_fill(
    n: &crate::graph::nodes::document::vector_fill::VectorFill,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    vector(cx, n.canvas, &n.paint, "paint", Cover::Fill)
}

pub(crate) fn vector_stroke(
    n: &crate::graph::nodes::document::vector_stroke::VectorStroke,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    vector(
        cx,
        n.canvas,
        &n.stroke.paint,
        "stroke.paint",
        Cover::Stroke(&n.stroke),
    )
}

pub(crate) fn paint_fill(
    n: &crate::graph::nodes::document::paint_fill::PaintFill,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    vector(cx, n.canvas, &n.paint, "paint", Cover::Plane)
}

pub(crate) fn linear_gradient_fill(
    n: &crate::graph::nodes::document::linear_gradient_fill::LinearGradientFill,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    vector(cx, n.canvas, &n.vector_paint(), "paint", Cover::Opaque)
}

/// A `RampFill`'s numbers as the device reads them (`ops/ramp_parts.wgsl`).
struct Ramp {
    per_canvas: [f32; 2],
    rows: [[f32; 3]; 2],
    shape: u32,
    spread: u32,
    start: [f32; 2],
    axis: [f32; 2],
    lead: f32,
    focus_radius: f32,
    growth: f32,
    stop_count: u32,
    /// Five a stop: position, colour, alpha.
    stops: Vec<f32>,
    opaque: bool,
}

impl Ramp {
    fn of(
        n: &crate::graph::nodes::document::ramp_fill::RampFill,
        plan: &PlanCx,
    ) -> Result<Ramp, PixlError> {
        use crate::graph::nodes::document::ramp_fill::{Cone, RampShape, RampSpread};
        let per_canvas = crate::graph::nodes::document::Proxy::of(n.canvas, plan.scale).per_canvas;
        let narrow = |v: [f64; 2]| v.map(|v| v as f32);
        let rows = n.rows(plan)?.map(|r| r.map(|v| v as f32));
        let (shape, start, axis, lead, focus_radius, growth) = match n.shape {
            RampShape::Linear { from, to } => {
                let run = [0, 1].map(|i| f64::from(to[i]) - f64::from(from[i]));
                let whole = run[0] * run[0] + run[1] * run[1];
                (0, from, narrow(run), whole, 0.0, 0.0)
            }
            RampShape::Radial {
                centre,
                radius,
                focus,
                focus_radius,
            } => {
                let c = Cone::of(centre, radius, focus, focus_radius);
                (1, focus, narrow(c.axis), c.lead, focus_radius, c.growth)
            }
        };
        Ok(Ramp {
            per_canvas: narrow(per_canvas),
            rows,
            shape,
            spread: match n.spread {
                RampSpread::Pad => 0,
                RampSpread::Reflect => 1,
                RampSpread::Repeat => 2,
            },
            start,
            axis,
            lead: lead as f32,
            focus_radius,
            growth: growth as f32,
            stop_count: u32::try_from(n.stops.len())
                .map_err(|_| PixlError::invalid("stops", "more stops than a GPU word counts"))?,
            stops: n
                .stops
                .iter()
                .flat_map(|s| [s.position, s.colour[0], s.colour[1], s.colour[2], s.alpha])
                .collect(),
            opaque: n.stops.iter().all(|s| s.alpha >= 1.0),
        })
    }

    /// The same numbers as a run of paths reads them (`load_ramp`).
    fn shape(&self) -> [u32; PATH_SHAPE_WORDS as usize] {
        let mut shape = [0; PATH_SHAPE_WORDS as usize];
        // 4: `tpl_paths.wgsl`'s `RAMP_COVER`.
        shape[..2].copy_from_slice(&[4, u32::from(self.opaque)]);
        let numbers = self.per_canvas.iter().chain(self.rows.as_flattened());
        for (word, v) in shape[2..10].iter_mut().zip(numbers) {
            *word = v.to_bits();
        }
        shape[10..12].copy_from_slice(&[self.shape, self.spread]);
        let numbers = self.start.iter().chain(&self.axis).copied();
        let numbers = numbers.chain([self.lead, self.focus_radius, self.growth]);
        for (word, v) in shape[12..19].iter_mut().zip(numbers) {
            *word = v.to_bits();
        }
        shape[19] = self.stop_count;
        shape
    }
}

pub(crate) fn ramp_fill(
    n: &crate::graph::nodes::document::ramp_fill::RampFill,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let r = Ramp::of(n, &cx.plan)?;
    let fields = RAMP
        .pack()
        .v2("per_canvas", r.per_canvas)
        .v3("row_x", r.rows[0])
        .v3("row_y", r.rows[1])
        .u("shape", r.shape)
        .u("spread", r.spread)
        .v2("start", r.start)
        .v2("axis", r.axis)
        .f("lead", r.lead)
        .f("focus_radius", r.focus_radius)
        .f("growth", r.growth)
        .u("stop_count", r.stop_count)
        .array("stops", &r.stops);
    Ok(GpuKernel::Work(GpuWork {
        steps: vec![Step::Kernel(step(
            &RAMP,
            Buf::Output,
            [None, None, None],
            fields,
        )?)],
        ..GpuWork::of(Layout::Image {
            channels: 3,
            alpha: !r.opaque,
            colour: crate::graph::nodes::document::DOCUMENT_COLOUR,
            basis: Basis::WORKING,
        })
    }))
}

pub(crate) fn radial_gradient_fill(
    n: &crate::graph::nodes::document::radial_gradient_fill::RadialGradientFill,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    vector(cx, n.canvas, &n.vector_paint(), "paint", Cover::Opaque)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drawing of `paths` fills and dashed strokes, each on its own path.
    fn drawing(paths: usize) -> (Vec<NodeKind>, Vec<crate::graph::Value>) {
        use crate::document::{
            FillRule, Knot, LineCap, LineJoin, PathOp, StrokeAlign, Subpath, VectorPaint,
            VectorPath, VectorStroke as Stroke,
        };
        use crate::graph::nodes::document::{vector_fill::VectorFill, vector_stroke::VectorStroke};
        let knot = |x: f32, y: f32| Knot {
            anchor: [x, y],
            in_ctrl: [x - 9.0, y],
            out_ctrl: [x + 9.0, y],
        };
        (0..paths)
            .map(|i| {
                let (x, y) = ((i % 7) as f32 * 30.0, (i % 5) as f32 * 40.0);
                // Of uneven lengths, so the threads take them out of order.
                let knots = (0..3 + i % 11)
                    .map(|k| knot(x + 13.0 * k as f32, y + 31.0 * (k % 2) as f32))
                    .collect();
                let path = VectorPath {
                    subpaths: vec![Subpath {
                        closed: true,
                        knots,
                        op: PathOp::Combine,
                    }],
                    fill_rule: FillRule::NonZero,
                    inverted: false,
                };
                let paint = VectorPaint::Solid([0.5, 0.25, 0.75]);
                let canvas = [256, 256];
                let kind = match i % 2 {
                    0 => NodeKind::VectorFill(VectorFill { canvas, paint }),
                    _ => NodeKind::VectorStroke(VectorStroke {
                        canvas,
                        stroke: Stroke {
                            width: 3.0,
                            paint,
                            opacity: 1.0,
                            align: StrokeAlign::Centre,
                            cap: LineCap::Round,
                            join: LineJoin::Round,
                            miter_limit: 4.0,
                            dashes: vec![3.0, 2.0],
                            dash_offset: 0.0,
                            width_profile: None,
                        },
                    }),
                };
                (kind, crate::graph::Value::from(path))
            })
            .unzip()
    }

    #[test]
    fn words_made_side_by_side_are_those_made_alone() {
        let (kinds, paths) = drawing(120);
        let resources = crate::graph::Resources::empty();
        let read: Vec<[crate::graph::PlanIn; 1]> = paths
            .iter()
            .map(|path| {
                [crate::graph::PlanIn {
                    port: 0,
                    extent: None,
                    value: Some(path),
                }]
            })
            .collect();
        let jobs: Vec<InkJob> = kinds
            .iter()
            .zip(&read)
            .map(|(kind, read)| {
                let plan = PlanCx {
                    at: crate::time::Time::ZERO,
                    scale: Rational::raw(3, 2),
                    span: crate::graph::RenderSpan::Instant,
                    inputs: read,
                    extent: None,
                    resources: &resources,
                    limits: None,
                };
                InkJob::of(kind, &plan, Rect::new(0, 0, 384, 384), "ink".to_string())
                    .expect("a job")
            })
            .collect();
        let work = jobs.iter().map(InkJob::knots).sum();
        let made = |threads: u32| {
            let threads = crate::par::Threads::Scoped(threads);
            crate::par::map_shared(&jobs, work, 64, &threads, |job, scratch, within| {
                job.file(within, Cancel::NONE, scratch)
                    .and_then(|filed| job.ink(&filed))
            })
        };
        let words = |ink: &PathInk| (ink.shape, ink.words.data.clone(), ink.words.lists.clone());
        let alone: Vec<_> = jobs
            .iter()
            .map(|job| {
                let filed = job.file(1, Cancel::NONE, &mut Default::default());
                words(&job.ink(&filed.expect("words")).expect("a header"))
            })
            .collect();
        for threads in [1, 8] {
            let together: Vec<_> = made(threads)
                .into_iter()
                .map(|ink| words(&ink.expect("words")))
                .collect();
            assert!(together == alone, "{threads} threads");
        }
    }

    /// A zoom inside an octave and a pan file the same words by the same
    /// tiles: of the header only the canvas scale differs.
    #[test]
    fn a_zoom_inside_an_octave_keeps_the_words() {
        // A fill and a stroke, asked for parts that show canvas 0..32: at 3/2,
        // at 7/4 and panned, each with tiles of 8 canvas pixels.
        let (kinds, paths) = drawing(2);
        let resources = crate::graph::Resources::empty();
        for (kind, path) in kinds.iter().zip(&paths) {
            let made = |(num, den): (i64, i64), rect: Rect| {
                let plan = PlanCx {
                    at: crate::time::Time::ZERO,
                    scale: Rational::raw(num, den),
                    span: crate::graph::RenderSpan::Instant,
                    inputs: &[crate::graph::PlanIn {
                        port: 0,
                        extent: None,
                        value: Some(path),
                    }],
                    extent: None,
                    resources: &resources,
                    limits: None,
                };
                let job = InkJob::of(kind, &plan, rect, "ink".to_string()).expect("a job");
                let grid = job.grid().expect("a grid");
                let filed = job
                    .file(1, Cancel::NONE, &mut Default::default())
                    .expect("words");
                let mut shape = job.ink(&filed).expect("a header").shape;
                let scale = [shape[2], shape[3]];
                shape[2..4].fill(0);
                let words = (filed.words.data.clone(), filed.words.lists.clone());
                ((grid, shape, words), scale)
            };
            let (first, scale) = made((3, 2), Rect::new(0, 0, 48, 48));
            for (ratio, rect) in [
                ((7, 4), Rect::new(0, 0, 56, 56)),
                ((3, 2), Rect::new(10, 8, 20, 20)),
            ] {
                let (next, next_scale) = made(ratio, rect);
                assert!(next == first, "{ratio:?} {rect:?}");
                assert_eq!(next_scale == scale, ratio == (3, 2), "{ratio:?}");
            }
        }
    }

    /// `n` edges, each live on `[at(k), at(k) + 1)`.
    fn edges(n: usize, at: impl Fn(usize) -> f32) -> Vec<f32> {
        (0..n)
            .flat_map(|k| [at(k), at(k) + 1.0, 0.0, 0.0, 1.0])
            .collect()
    }

    #[test]
    fn a_polygons_worst_pixel_is_its_edges_times_its_crossings() {
        // Stacked end to end: one live at a time. All on one line: all live.
        assert_eq!(polygon_tests(&edges(100, |k| k as f32)), 100 * 2);
        assert_eq!(polygon_tests(&edges(100, |_| 0.0)), 100 * 101);
        assert!(polygon_tests(&edges(4096, |k| k as f32)) <= POLYGON_TESTS);
        assert!(polygon_tests(&edges(16384, |_| 0.0)) > POLYGON_TESTS);
    }

    // `ops/feather.wgsl` in Rust's u32 and u64, function for function.

    fn fixed_of(bits: u32) -> u32 {
        let size = bits & 0x7fff_ffff;
        if size > 0x7f80_0000 {
            return 0;
        }
        let neg = bits >> 31 == 1;
        if size >= 0x4100_0000 {
            return if neg { 0x8000_0000 } else { 0x7fff_ffff };
        }
        let e = size >> 23;
        let frac = bits & 0x7f_ffff;
        let m = if e != 0 { frac | 0x80_0000 } else { frac };
        let mag = if e >= 122 {
            m << (e - 122)
        } else if 122 - e < 32 {
            let k = 122 - e;
            (m + (1 << (k - 1))) >> k
        } else {
            0
        };
        if neg { mag.wrapping_neg() } else { mag }
    }

    fn float_of(v: u32) -> f32 {
        let neg = v >> 31 == 1;
        let mag = if neg { v.wrapping_neg() } else { v };
        if mag == 0 {
            return 0.0;
        }
        let mut lead = 31 - mag.leading_zeros();
        let mant = if lead <= 23 {
            mag << (23 - lead)
        } else {
            let k = lead - 23;
            let mut mant = mag >> k;
            let left = mag & ((1 << k) - 1);
            let tie = 1 << (k - 1);
            if left > tie || (left == tie && mant & 1 == 1) {
                mant += 1;
                if mant == 0x100_0000 {
                    mant = 0x80_0000;
                    lead += 1;
                }
            }
            mant
        };
        f32::from_bits(((lead + 99) << 23) | (mant & 0x7f_ffff) | (v & 0x8000_0000))
    }

    fn tie_falls(k: u32, n: u32) -> bool {
        if n & (n - 1) == 0 {
            return false;
        }
        let c = 32 - (n - 1).leading_zeros();
        let mut rem = 1u32;
        for _ in 0..52 + c {
            rem = (rem << 1) % n;
        }
        if 2 * rem > n {
            return false;
        }
        let odd = 2 * k + 1;
        u64::from(odd << odd.leading_zeros()) * u64::from(rem) > 1u64 << (c + 30)
    }

    fn mean_of(sum: i64, n: u32) -> u32 {
        let size = sum.unsigned_abs() + u64::from(n / 2);
        let upper = (size >> 16) as u32;
        let q1 = upper / n;
        let lower = ((upper - q1 * n) << 16) | (size as u32 & 0xffff);
        let mut q = (q1 << 16) | (lower / n);
        if n & 1 == 0 && lower.is_multiple_of(n) && q >= 2 && tie_falls(q - 1, n) {
            q -= 1;
        }
        if sum < 0 { q.wrapping_neg() } else { q }
    }

    /// The CPU's `divide`, as it is defined: the f64 product of the sum and
    /// `1 / n`, rounded half away from zero, saturated to i32.
    fn divided(sum: i64, n: u32) -> i32 {
        let q = sum as f64 * (1.0 / f64::from(n));
        (q + 0.5f64.copysign(q)) as i32
    }

    /// SplitMix64, for test data without a crate.
    fn next(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[test]
    fn the_feathers_integers_are_the_cpus_f64() {
        let mut s = 3u64;
        // Every bit pattern's neighbourhood: on and off the grid, huge, NaN.
        for k in 0..200_000u32 {
            let bits = match k % 2 {
                0 => next(&mut s) as u32,
                // Magnitudes a plane holds, 2^-34 to 16.
                _ => (next(&mut s) as u32 & 0x807f_ffff) | ((93 + k / 2 % 39) << 23),
            };
            let v = f32::from_bits(bits);
            let want = (f64::from(v) * f64::from(1u32 << 28)).round() as i32;
            assert_eq!(fixed_of(bits) as i32, want, "{v:e} ({bits:#x})");
            let word = next(&mut s) as u32 >> (k % 31);
            for word in [word, word.wrapping_neg()] {
                let want = (f64::from(word as i32) / f64::from(1u32 << 28)) as f32;
                assert_eq!(float_of(word).to_bits(), want.to_bits(), "{word:#x}");
            }
        }
        // The means: every tie and its neighbours, and sums at random.
        let mut fell = 0;
        for n in (1..=700u32).chain([4095, 4098, 40_001, 65_534, 65_535]) {
            let half = i64::from(n) / 2;
            for j in 0..200u32 {
                let k = match j {
                    0..=32 => i64::from(j),
                    _ => (next(&mut s) % (1 << (j % 31))) as i64,
                };
                let at = i64::from(n) * k + half;
                let any = (next(&mut s) % (u64::from(n) << 31)) as i64;
                for sum in [at - 1, at, at + 1, any] {
                    for sum in [sum, -sum] {
                        let want = divided(sum, n);
                        assert_eq!(mean_of(sum, n) as i32, want, "{sum} / {n}");
                    }
                }
                fell += u32::from(n & 1 == 0 && i64::from(divided(at, n)) == k);
            }
        }
        assert!(fell > 0, "no tie fell short: the cases miss what they test");
    }

    /// The device's passes against `mask_raster::feather`, `pass_x` group by
    /// group and `pass_y` thread by thread: radii of 1, past a stretch of 256
    /// and past the line, sides no multiple of a run, one-sample sides, both
    /// edge rules.
    #[test]
    fn the_runs_are_the_cpus_feather() {
        use crate::color::mask::FeatherEdge;
        use crate::color::mask_raster::{self, Edges};
        use crate::gpu::prefix_stretch;
        let mut s = 5u64;
        for (w, h, r) in [
            (97, 61, 1),
            (331, 203, 7),
            (331, 203, 100),
            (300, 5, 40),
            (700, 9, 1),
            (1100, 5, 200),
            (270, 4, 400),
            (1, 70, 7),
            (70, 1, 7),
            (1, 1, 1),
            (9, 130, 100),
        ] {
            let plane: Vec<f32> = (0..w * h)
                .map(|_| (next(&mut s) % 5) as f32 * (next(&mut s) % 1000) as f32 / 3000.0)
                .collect();
            for edge in [FeatherEdge::Zero, FeatherEdge::Extend] {
                let mut want = plane.clone();
                mask_raster::feather(&mut want, w, h, r, Edges::all(edge), 2);
                let mut words: Vec<u32> = plane.iter().map(|v| fixed_of(v.to_bits())).collect();
                let mut other = vec![0u32; w * h];
                let taps = |i: usize, len: usize| {
                    let mut n = 2 * r + 1;
                    if edge == FeatherEdge::Extend {
                        n -= r.saturating_sub(i);
                        n -= (i + r).saturating_sub(len - 1);
                    }
                    n as u32
                };
                for _ in 0..3 {
                    let run = (2 * r + 1).next_multiple_of(256);
                    for g in 0..h * w.div_ceil(run) {
                        let base = (g % h) * w;
                        let first = (g / h) * run;
                        let end = (first + run).min(w);
                        let at = |i: usize| i64::from(words[base + i] as i32);
                        let (lo, hi) = (first.saturating_sub(r), (first + r).min(w - 1));
                        let mut stretch: [i64; 256] =
                            std::array::from_fn(|j| (lo + j..=hi).step_by(256).map(at).sum());
                        prefix_stretch(&mut stretch, |a, b| a + b);
                        let mut sum = stretch[255];
                        for from in (first..end).step_by(256) {
                            let mut stretch: [i64; 256] = std::array::from_fn(|j| {
                                let i = from + j;
                                let mut delta = 0;
                                if i > first && i < end {
                                    if i + r < w {
                                        delta = at(i + r);
                                    }
                                    if i > r {
                                        delta -= at(i - r - 1);
                                    }
                                }
                                delta
                            });
                            prefix_stretch(&mut stretch, |a, b| a + b);
                            for i in from..(from + 256).min(end) {
                                other[base + i] = mean_of(sum + stretch[i - from], taps(i, w));
                            }
                            sum += stretch[255];
                        }
                    }
                    std::mem::swap(&mut words, &mut other);
                    let run = (2 * r + 1).max(64);
                    for t in 0..w * h.div_ceil(run) {
                        let base = t % w;
                        let first = (t / w) * run;
                        let at = |i: usize| i64::from(words[base + i * w] as i32);
                        let mut sum: i64 = (first.saturating_sub(r)..=(first + r).min(h - 1))
                            .map(at)
                            .sum();
                        for i in first..(first + run).min(h) {
                            if i > first {
                                if i + r < h {
                                    sum += at(i + r);
                                }
                                if i > r {
                                    sum -= at(i - r - 1);
                                }
                            }
                            other[base + i * w] = mean_of(sum, taps(i, h));
                        }
                    }
                    std::mem::swap(&mut words, &mut other);
                }
                let got = words.iter().map(|&v| {
                    let f = float_of(v);
                    if f < 1e-6 { 0.0 } else { f.min(1.0) }
                });
                let apart = got
                    .zip(&want)
                    .filter(|(g, c)| g.to_bits() != c.to_bits())
                    .count();
                assert_eq!(apart, 0, "{w}×{h} r {r} {edge:?}");
            }
        }
    }
}
