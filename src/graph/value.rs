//! What travels on an edge: one [`Value`] per node output, typed by
//! [`ValueType`], and the integer pixel [`Rect`] every raster value covers.
//!
//! An [`ImageValue`] is always **linear PixlRGB** (1.0 = SDR white,
//! `crate::color::pixlrgb`), grey or RGB, with alpha as a separate straight
//! plane that never enters colour maths (item 7). Only a node may work in
//! another space internally; nothing leaves a node in one.

use std::any::Any;
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

use crate::document::{Flat, VectorPath, flatten, outline_bytes};
use crate::error::PixlError;
use crate::par::{self, Threads};
use crate::time::{Rational, Time};

/// An integer pixel rectangle on the render's one canvas grid. It may lie
/// partly or wholly at negative coordinates or past any canvas; an empty
/// rectangle (`width == 0 || height == 0`) is valid and covers nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Rect {
    /// Left edge in canvas pixels; may be negative.
    pub x: i64,
    /// Top edge in canvas pixels, downwards; may be negative.
    pub y: i64,
    /// In pixels; 0 is an empty rectangle.
    pub width: u32,
    /// In pixels; 0 is an empty rectangle.
    pub height: u32,
}

impl Rect {
    /// The rectangle with its top-left corner at `(x, y)`, in pixels.
    pub fn new(x: i64, y: i64, width: u32, height: u32) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    /// Whether it covers no pixel (either side is 0).
    pub fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// The `x` just past the last column.
    pub fn right(self) -> i64 {
        self.x + i64::from(self.width)
    }

    /// The `y` just past the last row.
    pub fn bottom(self) -> i64 {
        self.y + i64::from(self.height)
    }

    /// How many pixels it covers.
    pub fn pixels(self) -> usize {
        self.width as usize * self.height as usize
    }

    /// The rectangle spanning `[x0, x1) × [y0, y1)`; empty when either span
    /// is not positive (its corner kept at `x0, y0`).
    pub fn span(x0: i64, y0: i64, x1: i64, y1: i64) -> Rect {
        let side = |a: i64, b: i64| (b - a).clamp(0, i64::from(u32::MAX)) as u32;
        Rect::new(x0, y0, side(x0, x1), side(y0, y1))
    }

    /// The smallest integer rectangle holding the real box
    /// `[x0, x1] × [y0, y1]` (rounded outward).
    pub fn around(x0: f64, y0: f64, x1: f64, y1: f64) -> Rect {
        Rect::span(
            x0.floor() as i64,
            y0.floor() as i64,
            x1.ceil() as i64,
            y1.ceil() as i64,
        )
    }

    /// Both rectangles' cover; an empty side adds nothing.
    pub fn union(self, o: Rect) -> Rect {
        match (self.is_empty(), o.is_empty()) {
            (true, _) => o,
            (_, true) => self,
            _ => Rect::span(
                self.x.min(o.x),
                self.y.min(o.y),
                self.right().max(o.right()),
                self.bottom().max(o.bottom()),
            ),
        }
    }

    /// What both cover (empty when they do not meet).
    pub fn intersect(self, o: Rect) -> Rect {
        Rect::span(
            self.x.max(o.x),
            self.y.max(o.y),
            self.right().min(o.right()),
            self.bottom().min(o.bottom()),
        )
    }

    /// At a proxy render's `scale`: both edges rounded, so abutting
    /// rectangles still abut, and a side with pixels keeps at least one.
    pub(crate) fn scaled(self, scale: Rational) -> Rect {
        let s = scale.to_f64();
        let edge = |v: i64| (v as f64 * s).round() as i64;
        let side = |start: i64, len: u32| {
            let end = edge(start + i64::from(len));
            (end - edge(start)).clamp(i64::from(len.min(1)), i64::from(u32::MAX)) as u32
        };
        Rect::new(
            edge(self.x),
            edge(self.y),
            side(self.x, self.width),
            side(self.y, self.height),
        )
    }

    /// Grown by `by` pixels on every side (a stencil's reach).
    pub fn grow(self, by: usize) -> Rect {
        let b = by.min(i64::MAX as usize / 4) as i64;
        Rect::span(self.x - b, self.y - b, self.right() + b, self.bottom() + b)
    }
}

/// Copy the overlap of `src` (covering `src_rect`, `ch` samples a pixel)
/// into `dst` (covering `dst_rect`); samples of `dst` outside `src_rect`
/// are left as they are. The one crop/paste every node uses.
pub fn copy_overlap(src: &[f32], src_rect: Rect, dst: &mut [f32], dst_rect: Rect, ch: usize) {
    copy_overlap_on(src, src_rect, dst, dst_rect, ch, &Threads::Scoped(1));
}

/// [`copy_overlap`] on the caller's threads.
pub(crate) fn copy_overlap_on(
    src: &[f32],
    src_rect: Rect,
    dst: &mut [f32],
    dst_rect: Rect,
    ch: usize,
    threads: &Threads,
) {
    overlap_rows(src_rect, dst, dst_rect, ch, threads, |row, at| {
        row.copy_from_slice(&src[at..at + row.len()]);
    });
}

/// `row` on the part of every row of `dst` (a buffer on `dst_rect`) that lies
/// in `src_rect`, with where that part starts in a buffer on `src_rect`.
fn overlap_rows(
    src_rect: Rect,
    dst: &mut [f32],
    dst_rect: Rect,
    ch: usize,
    threads: &Threads,
    row: impl Fn(&mut [f32], usize) + Sync,
) {
    let o = src_rect.intersect(dst_rect);
    if o.is_empty() {
        return;
    }
    let line = dst_rect.width as usize * ch;
    let len = o.width as usize * ch;
    let left = (o.x - dst_rect.x) as usize * ch;
    par::for_each_run_min(dst, line, par::min_rows(len), threads, |first, run| {
        for (k, whole) in run.chunks_exact_mut(line).enumerate() {
            let y = dst_rect.y + (first + k) as i64;
            if y >= o.y && y < o.bottom() {
                let at = (y - src_rect.y) as usize * src_rect.width as usize
                    + (o.x - src_rect.x) as usize;
                row(&mut whole[left..left + len], at * ch);
            }
        }
    });
}

/// `src` copied, on the caller's threads.
pub(crate) fn copy_on(src: &[f32], threads: &Threads) -> Vec<f32> {
    let mut out = vec![0f32; src.len()];
    par::for_each_run_min(
        &mut out,
        1,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| run.copy_from_slice(&src[first..first + run.len()]),
    );
    out
}

/// The type of a port and of the value on its edge. The plan checks every
/// edge's type before anything runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ValueType {
    /// A linear PixlRGB colour raster with optional alpha.
    Image,
    /// A one-channel raster with a stated role.
    Plane,
    /// A vector path with its fill rule.
    Geometry,
    /// A 4×4 matrix placing local points in the parent's space.
    Transform,
    /// One number.
    Scalar,
    /// A list of numbers.
    Vector,
    /// Interleaved PCM audio.
    Audio,
    /// A RAW file's undeveloped photosites.
    Mosaic,
    /// A typed result that a later node reads.
    Measurement,
    /// A 3D scene.
    Scene,
    /// A camera.
    Camera,
    /// A file's bytes, for a sink.
    Encoded,
    /// Named 8-bit ink plates at one rectangle (`CmykSeparations`, `PlateTrap`).
    Plates,
    /// Shaped or laid-out text: glyphs with clusters back to the text.
    Glyphs,
    /// A picture that keeps each pixel's fragments with their depths.
    Deep,
}

impl ValueType {
    /// A parameter value (Scalar, Vector, Transform, Camera): evaluated while the
    /// plan resolves its consumers, so it can steer their curves, extents,
    /// reach and identities.
    pub fn is_parameter(self) -> bool {
        matches!(
            self,
            ValueType::Scalar | ValueType::Vector | ValueType::Transform | ValueType::Camera
        )
    }
}

/// A path as it travels on an edge: the [`VectorPath`] it derefs to, and its
/// flattened outline, made the first time it is asked for. Neither can be
/// changed, so the outline is never stale.
#[derive(Debug, Clone)]
pub struct Geometry {
    path: VectorPath,
    outline: OnceLock<Vec<Flat>>,
}

impl Geometry {
    /// [`flatten`] of the path, made once.
    pub(crate) fn outline(&self) -> &[Flat] {
        self.outline.get_or_init(|| flatten(&self.path))
    }

    /// Whether [`Geometry::outline`] has been made.
    pub(crate) fn outlined(&self) -> bool {
        self.outline.get().is_some()
    }

    /// The knots, and the outline whether or not it has been made yet: the
    /// cache asks a value's size only once, when it is put in.
    pub(crate) fn bytes(&self) -> usize {
        let knots: usize = self.path.subpaths.iter().map(|s| s.knots.len()).sum();
        knots * std::mem::size_of::<crate::document::Knot>() + outline_bytes(&self.path)
    }
}

impl Deref for Geometry {
    type Target = VectorPath;

    fn deref(&self) -> &VectorPath {
        &self.path
    }
}

impl From<VectorPath> for Geometry {
    fn from(path: VectorPath) -> Geometry {
        Geometry {
            path,
            outline: OnceLock::new(),
        }
    }
}

impl From<VectorPath> for Value {
    /// A [`Value::Geometry`] of `path`.
    fn from(path: VectorPath) -> Value {
        Value::Geometry(Arc::new(path.into()))
    }
}

/// One node's output.
#[derive(Clone)]
pub enum Value {
    /// A colour raster.
    Image(Arc<ImageValue>),
    /// A one-channel raster.
    Plane(Arc<PlaneValue>),
    /// A path in the producing node's local coordinates (the document's
    /// [`VectorPath`], with its fill rule).
    Geometry(Arc<Geometry>),
    /// A 4×4 matrix, column-major (element `(row r, column c)` at
    /// `c * 4 + r`), mapping local points `(x, y, z, 1)` to its parent's
    /// space. A 2D transform is the `z = 0` case.
    Transform([f64; 16]),
    /// One number, in the unit of the parameter it feeds.
    Scalar(f64),
    /// A list of numbers, in the unit of the parameter it feeds.
    Vector(Vec<f64>),
    /// PCM audio.
    Audio(Arc<AudioValue>),
    /// RAW photosites.
    Mosaic(Arc<MosaicValue>),
    /// A typed measurement (Dehaze's light, noise curves, a histogram); the
    /// consumer downcasts it. Pinned by [`super::cache::RenderCache::pin`].
    Measurement(Arc<dyn Any + Send + Sync>),
    /// A 3D scene.
    Scene(Arc<SceneValue>),
    /// A camera (a parameter value: planned before its consumers).
    Camera(Arc<CameraValue>),
    /// Bytes for a sink.
    Encoded(Arc<Vec<u8>>),
    /// Ink plates (see `nodes::print::plates`).
    Plates(crate::graph::nodes::print::plates::Plates),
    /// Text as glyph runs (`crate::text::GlyphsValue`): shaped by
    /// `TextShape`, positioned by `TextLayout`.
    Glyphs(Arc<crate::text::GlyphsValue>),
    /// A picture that keeps each pixel's fragments with their depths.
    Deep(Arc<crate::graph::nodes::deep::DeepValue>),
}

impl Value {
    /// The type of port this value may travel to.
    pub fn ty(&self) -> ValueType {
        match self {
            Value::Image(_) => ValueType::Image,
            Value::Plane(_) => ValueType::Plane,
            Value::Geometry(_) => ValueType::Geometry,
            Value::Transform(_) => ValueType::Transform,
            Value::Scalar(_) => ValueType::Scalar,
            Value::Vector(_) => ValueType::Vector,
            Value::Audio(_) => ValueType::Audio,
            Value::Mosaic(_) => ValueType::Mosaic,
            Value::Measurement(_) => ValueType::Measurement,
            Value::Scene(_) => ValueType::Scene,
            Value::Camera(_) => ValueType::Camera,
            Value::Encoded(_) => ValueType::Encoded,
            Value::Plates(_) => ValueType::Plates,
            Value::Glyphs(_) => ValueType::Glyphs,
            Value::Deep(_) => ValueType::Deep,
        }
    }

    /// The pixel rectangle a raster value covers; `None` for the rest.
    pub fn rect(&self) -> Option<Rect> {
        match self {
            Value::Image(i) => Some(i.rect),
            Value::Plane(p) => Some(p.rect),
            Value::Mosaic(m) => Some(m.rect),
            Value::Deep(d) => Some(d.rect),
            _ => None,
        }
    }

    /// Bytes held, as the render cache counts them (a small constant for
    /// the values that hold no buffer). Buffers a value shares by `Arc` count
    /// in full each time, so a budget errs to evicting early.
    pub fn bytes(&self) -> usize {
        let f = std::mem::size_of::<f32>();
        match self {
            Value::Image(i) => i.bytes(),
            Value::Scene(s) => s.bytes(),
            Value::Geometry(g) => g.bytes(),
            Value::Measurement(m) => measurement_bytes(m.as_ref()),
            Value::Plane(p) => p.data.len() * f,
            Value::Audio(a) => a.samples.len() * f,
            Value::Mosaic(m) => m.sample_bytes(),
            Value::Deep(d) => d.bytes(),
            Value::Vector(v) => v.len() * 8,
            Value::Encoded(b) => b.len(),
            Value::Plates(p) => p.plates.iter().map(|q| q.samples.len()).sum(),
            Value::Glyphs(g) => {
                g.glyphs.len() * std::mem::size_of::<crate::text::Glyph>() + g.text.len()
            }
            Value::Transform(_) | Value::Scalar(_) | Value::Camera(_) => 128,
        }
    }
}

/// What a `Measurement` holds, for the kinds that hold buffers; the rest
/// (statistics, reports) count as the small constant.
fn measurement_bytes(m: &(dyn Any + Send + Sync)) -> usize {
    if let Some(h) = m.downcast_ref::<crate::held::HeldMeasurements>() {
        h.bytes()
    } else if let Some(e) = m.downcast_ref::<crate::ai::embedding::PromptEmbedding>() {
        e.bytes()
    } else if let Some(meta) = m.downcast_ref::<crate::metadata::Meta>() {
        [&meta.exif, &meta.icc, &meta.xmp, &meta.iptc]
            .iter()
            .map(|b| b.as_ref().map_or(0, Vec::len))
            .sum()
    } else if let Some(peaks) = m.downcast_ref::<Vec<(f32, f32)>>() {
        std::mem::size_of_val(peaks.as_slice())
    } else {
        128
    }
}

impl ImageValue {
    fn bytes(&self) -> usize {
        match &self.rgb {
            // The one device buffer holds the alpha too (`Resident::as_image`).
            Pixels::Gpu(g) => g.buffer().held_bytes() as usize,
            Pixels::Cpu(_) => {
                let samples = self.rgb.len() + self.alpha.as_ref().map_or(0, Pixels::len);
                samples * std::mem::size_of::<f32>()
            }
        }
    }
}

impl SceneValue {
    /// Meshes, pictures and environment maps.
    fn bytes(&self) -> usize {
        let texture = |t: &SceneTexture| match t {
            SceneTexture::Untextured => 0,
            SceneTexture::Image { image, .. } => image.bytes(),
        };
        let materials: usize = self
            .materials
            .iter()
            .map(|m| {
                let maps = &m.maps;
                texture(&m.base_colour_texture)
                    + texture(&maps.metallic_roughness)
                    + texture(&maps.normal.0)
                    + texture(&maps.occlusion.0)
                    + texture(&maps.emissive)
            })
            .sum();
        let nodes: usize = self
            .nodes
            .iter()
            .map(|n| match &n.content {
                SceneContent::Mesh { geometry, .. } => geometry.bytes(),
                SceneContent::ImagePlane(p) => p.image.bytes(),
                SceneContent::Environment { light, .. } => light.bytes(),
                SceneContent::Light(_) => 0,
            })
            .sum();
        materials + nodes
    }
}

impl MeshGeometry {
    pub(crate) fn bytes(&self) -> usize {
        use std::mem::size_of_val as size;
        let targets: usize = self
            .targets
            .iter()
            .map(|t| size(t.positions.as_slice()) + size(t.normals.as_slice()))
            .sum();
        size(self.positions.as_slice())
            + size(self.normals.as_slice())
            + size(self.uvs.as_slice())
            + size(self.second_uvs.as_slice())
            + size(self.indices.as_slice())
            + size(self.skin.as_slice())
            + targets
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Scalar(v) => write!(f, "Scalar({v})"),
            Value::Transform(m) => write!(f, "Transform({m:?})"),
            Value::Vector(v) => write!(f, "Vector({v:?})"),
            other => write!(f, "{:?}({:?})", other.ty(), other.rect()),
        }
    }
}

/// Where samples live. A CPU node reads `Cpu` only; the executor reads a
/// `Gpu` value back for one first, and reports the transfer. A `Gpu` value
/// reaching `cpu()` outside the executor is refused (never copied back
/// behind the caller's back).
#[derive(Debug, Clone)]
pub enum Pixels {
    /// Samples in host memory.
    Cpu(Vec<f32>),
    /// Samples resident on a GPU session's device (a render's output left
    /// there by `GpuTarget::device_outputs`). None exist without the `gpu`
    /// feature.
    Gpu(crate::gpu::exec::GpuPixels),
}

impl Pixels {
    /// How many `f32` samples there are (not pixels).
    pub fn len(&self) -> usize {
        match self {
            Pixels::Cpu(v) => v.len(),
            Pixels::Gpu(g) => g.len(),
        }
    }

    /// Whether there are no samples.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A copy of these samples, host memory copied on the caller's threads.
    pub(crate) fn copied(&self, threads: &Threads) -> Pixels {
        match self {
            Pixels::Cpu(v) => Pixels::Cpu(copy_on(v, threads)),
            Pixels::Gpu(g) => Pixels::Gpu(g.clone()),
        }
    }

    /// The samples, on the CPU.
    pub fn cpu(&self) -> Result<&[f32], PixlError> {
        match self {
            Pixels::Cpu(v) => Ok(v),
            Pixels::Gpu(_) => Err(PixlError::unsupported(
                "graph",
                "a GPU-resident buffer reached a CPU node outside the executor; read it back (GpuPixels::read_back) or pass it through a render",
            )),
        }
    }
}

/// What an image's numbers mean, beyond being linear PixlRGB with 1.0 at
/// SDR white.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ColourState {
    /// `None`: SDR, nothing meant above 1.0. `Some(p)`: values may reach
    /// `p` cd/m², with 1.0 at SDR white = 203 cd/m²
    /// (`crate::color::master::WHITE_NITS`).
    pub headroom_nits: Option<f32>,
    /// Whether the numbers stand for the scene's light or a finished picture.
    pub referred: Referred,
    /// The frame's samples may lie outside `0..=1` (a Scene develop, a
    /// float file, a PQ/HLG or gain-map rendition): a step that clips its
    /// input into an encoded space would throw that away, so the Enhance
    /// node refuses it there by its step's field.
    pub unbounded: bool,
}

/// Whether an image's numbers are the scene's light or a finished picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Referred {
    /// Scene-referred: proportional to the light of the scene.
    Scene,
    /// Display-referred: meant for showing as it stands.
    Display,
}

/// Colour samples on `rect`: `channels` (1 or 3) interleaved `f32` per
/// pixel in linear PixlRGB, and an optional straight alpha plane (one `f32`
/// per pixel, `0..=1`). No alpha means opaque.
#[derive(Debug, Clone)]
pub struct ImageValue {
    /// The canvas pixels the image covers.
    pub rect: Rect,
    /// Colour samples per pixel: 1 (grey) or 3 (RGB).
    pub channels: u8,
    /// `channels` samples per pixel, row by row; linear, 1.0 = SDR white.
    pub rgb: Pixels,
    /// Straight alpha, one sample per pixel, `0..=1`; `None` is opaque.
    pub alpha: Option<Pixels>,
    /// What the numbers mean beyond linear PixlRGB.
    pub colour: ColourState,
    /// How the colour relates to a camera's own planes: what a lens
    /// correction stated in `ChannelPlanes::Camera` acts on.
    pub planes: ImagePlanes,
    /// The frame's own primaries into the working space (`working = M ·
    /// frame`): a decoded file's (an sRGB JPEG's red, not PixlRGB's), the
    /// identity for an image made in the working space. What a lens
    /// correction stated in `ChannelPlanes::Frame` places channels apart
    /// in (pitfall 32), and what a lateral-CA measurement measures in.
    /// Kept by ops that only move or cut pixels; reset to the identity by
    /// ops that mix colour (`new`).
    pub primaries: [[f32; 3]; 3],
}

pub use crate::metadata::ImagePlanes;

impl ImageValue {
    /// The one constructor: frame colour (`ImagePlanes::Frame`). An op that
    /// only moves pixels keeps its input's planes with [`Self::on_planes`].
    pub fn new(
        rect: Rect,
        channels: u8,
        rgb: Pixels,
        alpha: Option<Pixels>,
        colour: ColourState,
    ) -> ImageValue {
        ImageValue {
            rect,
            channels,
            rgb,
            alpha,
            colour,
            planes: ImagePlanes::Frame,
            primaries: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// This image stating its frame primaries (`working = primaries ·
    /// frame`, in `f32`).
    pub(crate) fn on_primaries(self, primaries: [[f32; 3]; 3]) -> ImageValue {
        ImageValue { primaries, ..self }
    }

    /// This image stating `planes`.
    pub fn on_planes(self, planes: ImagePlanes) -> ImageValue {
        ImageValue { planes, ..self }
    }

    /// This image on `rect`: the overlap copied, colour 0 and alpha 0
    /// outside it. Alpha is kept absent only when the image had none and
    /// `rect` lies inside it. The same `Arc` when `rect` is its own.
    pub fn cut(this: &Arc<ImageValue>, rect: Rect) -> Result<Arc<ImageValue>, PixlError> {
        ImageValue::cut_on(this, rect, &Threads::Scoped(1))
    }

    /// [`Self::cut`] on the caller's threads.
    pub(crate) fn cut_on(
        this: &Arc<ImageValue>,
        rect: Rect,
        threads: &Threads,
    ) -> Result<Arc<ImageValue>, PixlError> {
        if rect == this.rect {
            return Ok(this.clone());
        }
        let ch = this.channels as usize;
        let mut rgb = vec![0f32; rect.pixels() * ch];
        copy_overlap_on(this.rgb.cpu()?, this.rect, &mut rgb, rect, ch, threads);
        let inside = rect.intersect(this.rect) == rect;
        let alpha = match (&this.alpha, inside) {
            (None, true) => None,
            (a, _) => {
                let mut out = vec![0f32; rect.pixels()];
                match a {
                    Some(a) => copy_overlap_on(a.cpu()?, this.rect, &mut out, rect, 1, threads),
                    None => overlap_rows(this.rect, &mut out, rect, 1, threads, |row, _| {
                        row.fill(1.0);
                    }),
                }
                Some(Pixels::Cpu(out))
            }
        };
        Ok(Arc::new(
            ImageValue::new(rect, this.channels, Pixels::Cpu(rgb), alpha, this.colour)
                .on_planes(this.planes)
                .on_primaries(this.primaries),
        ))
    }
}

/// One `f32` channel on `rect`, with a stated role.
#[derive(Debug, Clone)]
pub struct PlaneValue {
    /// The canvas pixels the plane covers.
    pub rect: Rect,
    /// One sample per pixel, row by row; its meaning follows `role`.
    pub data: Vec<f32>,
    /// What the samples are.
    pub role: PlaneRole,
}

/// What the samples of a one-channel plane are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PlaneRole {
    /// A mask or matte, `0..=1` (checked after the node).
    Coverage,
    /// A key: a value that a keyer or a selection reads.
    Key,
    /// A distance from the camera per pixel.
    Depth,
    /// One component of a flow field (two planes, two nodes).
    Flow,
    /// A weight per pixel for what reads it.
    Weight,
}

impl PlaneValue {
    /// The smallest rectangle outside which every sample is 0.
    pub(crate) fn marks(&self) -> Rect {
        let width = self.rect.width as usize;
        let mut marks = Rect::new(self.rect.x, self.rect.y, 0, 0);
        for (y, row) in self.data.chunks_exact(width.max(1)).enumerate() {
            let Some(first) = row.iter().position(|v| *v != 0.0) else {
                continue;
            };
            let past = row.iter().rposition(|v| *v != 0.0).map_or(first, |x| x + 1);
            marks = marks.union(Rect::new(
                self.rect.x + first as i64,
                self.rect.y + y as i64,
                (past - first) as u32,
                1,
            ));
        }
        marks
    }

    /// This plane on `rect`, 0 outside it; the same `Arc` when `rect` is
    /// its own.
    pub fn cut(this: &Arc<PlaneValue>, rect: Rect) -> Arc<PlaneValue> {
        if rect == this.rect {
            return this.clone();
        }
        let mut data = vec![0f32; rect.pixels()];
        copy_overlap(&this.data, this.rect, &mut data, rect, 1);
        Arc::new(PlaneValue {
            rect,
            data,
            role: this.role,
        })
    }
}

/// PCM audio: `samples` interleaved by `channels`, `rate` frames a
/// second, the first frame at `start`.
#[derive(Debug, Clone)]
pub struct AudioValue {
    /// Samples in `-1.0..=1.0` full scale, frame by frame, `channels` to a frame.
    pub samples: Vec<f32>,
    /// Frames per second (Hz).
    pub rate: u32,
    /// Channels in each frame.
    pub channels: u16,
    /// The time of the first frame.
    pub start: Time,
}

/// A RAW file's photosites as its reader decoded them (`RawDecode`):
/// unscaled, in the camera's own colours, with everything a develop reads
/// (the levels, the layout and colour filter array, the active area and
/// default crop, the camera's matrices and as-shot white, a DNG's noise
/// profile), the camera's EXIF, and a line per DNG opcode the reader ran.
/// `rect` is the frame these photosites develop into under `frame` (the
/// crop and resolution `RawDecode` states, turned upright when it says
/// so), from the canvas origin; a develop makes exactly that frame.
#[derive(Clone)]
pub struct MosaicValue {
    /// The frame a develop of these photosites covers, in pixels.
    pub rect: Rect,
    /// The develop geometry the frame was planned for.
    pub frame: crate::graph::nodes::pipeline::raw_decode::RawFrame,
    pub(crate) sensor: Arc<crate::raw::sensor::Sensor<'static>>,
    /// The camera's EXIF as a TIFF blob (no Orientation tag), or `None`.
    pub exif: Option<Vec<u8>>,
    /// The orientation the file states (EXIF 1..=8), whether or not the
    /// frame was turned by it.
    pub file_orientation: u16,
    /// What the DNG reader ran from OpcodeList1 and 2 (empty for a camera
    /// format).
    pub opcodes: Vec<crate::request::DngOpcodeLine>,
}

impl MosaicValue {
    /// Bytes the photosites hold.
    pub(crate) fn sample_bytes(&self) -> usize {
        match &self.sensor.samples.data {
            crate::raw::sensor::SampleData::U16(d) => d.len() * 2,
            crate::raw::sensor::SampleData::F32(d) => d.len() * 4,
        }
    }
}

/// A CFA's repeating tile: `colours[y * width + x]` is 0 (red), 1 (green)
/// or 2 (blue).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CfaPattern {
    /// The tile's width in photosites.
    pub width: u8,
    /// The tile's height in photosites.
    pub height: u8,
    /// `width × height` colours, row by row: 0 red, 1 green, 2 blue.
    pub colours: Vec<u8>,
}

/// A 3D scene in world space: right-handed, +Y up, the default camera
/// looking down −Z (glTF's frame; units are the caller's, metres from a
/// glTF file). The 2D canvas frame (x right, y down, z into the screen, in
/// pixels) is this world turned half a turn about X: a canvas point
/// `(x, y, z)` is the world point `(x, −y, −z)` ([`CANVAS_TO_WORLD`]).
/// Built by the `Scene*` nodes (`graph::nodes::scene`), drawn by
/// `SceneRender`.
#[derive(Debug, Clone)]
pub struct SceneValue {
    /// What `SceneContent::Mesh::material` indexes.
    pub materials: Vec<SceneMaterial>,
    /// Everything in the scene, each at its world transform; drawn in this
    /// order where order matters (equal depths, blended objects at equal
    /// distance).
    pub nodes: Vec<SceneNode>,
}

/// The canvas frame → the world: `diag(1, −1, −1, 1)` (column-major).
pub const CANVAS_TO_WORLD: [f64; 16] = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, -1.0, 0.0, 0.0, //
    0.0, 0.0, -1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

/// One thing in a scene and where it is.
#[derive(Debug, Clone)]
pub struct SceneNode {
    /// Local → world, column-major 4×4, affine.
    pub world: [f64; 16],
    /// What is there.
    pub content: SceneContent,
    /// What it throws on the shadow maps, and whether shadows fall on it.
    pub shadow: crate::graph::nodes::scene::scene_shadow::ShadowRole,
}

/// What a scene node holds.
#[derive(Debug, Clone)]
pub enum SceneContent {
    /// Triangles drawn with `materials[material]`.
    Mesh {
        /// The triangles.
        geometry: Arc<MeshGeometry>,
        /// An index into `SceneValue::materials`.
        material: usize,
    },
    /// A picture as a flat rectangle: its pixel `(u, v)` is the local
    /// canvas-frame point `(u, v, 0)` (so `world · CANVAS_TO_WORLD⁻¹` of a
    /// canvas point is where it lands: a 2D layer's pose). `SceneImagePlane`
    /// makes it.
    ImagePlane(ImagePlane),
    /// A light at the node's position, shining down its local −Z.
    Light(SceneLight),
    /// A picture of the surroundings, at infinity, that lights everything.
    Environment {
        /// The surroundings' light.
        light: Arc<crate::graph::nodes::scene::environment::Environment>,
        /// Whether the camera also sees the picture behind the scene.
        background: crate::graph::nodes::scene::scene_environment::EnvironmentBackground,
    },
}

/// A picture placed as a plane (see [`SceneContent::ImagePlane`]).
#[derive(Debug, Clone)]
pub struct ImagePlane {
    /// The picture, in linear PixlRGB.
    pub image: Arc<ImageValue>,
    /// The texture kernel (Nearest, Bilinear, CatmullRom, Lanczos3).
    pub resampler: crate::request::Resampler,
    /// Multiplies the picture's alpha, `0..=1`.
    pub opacity: f32,
    /// Whether and how lights act on it.
    pub shading: Shading,
}

/// Triangles: `positions`, `normals` and `uvs` are per vertex (equal
/// lengths, `second_uvs` too unless it is empty), `indices` three per
/// triangle, counter-clockwise seen from the front (glTF's winding). Checked
/// when made (`MeshGeometry::check`).
#[derive(Debug, Clone, PartialEq)]
pub struct MeshGeometry {
    /// Vertex positions in the mesh's local space, in scene units.
    pub positions: Vec<[f32; 3]>,
    /// Unit length.
    pub normals: Vec<[f32; 3]>,
    /// Texture coordinates, `(0, 0)` the top-left of a texture (glTF's).
    pub uvs: Vec<[f32; 2]>,
    /// A second set of them, one a vertex; empty for a mesh with one set.
    pub second_uvs: Vec<[f32; 2]>,
    /// Three vertex indices per triangle.
    pub indices: Vec<u32>,
    /// What each vertex follows, one entry a vertex; empty for a mesh with no
    /// skeleton. `SceneMesh::skin` poses it.
    pub skin: Vec<SkinVertex>,
    /// Other shapes of the same vertices, that `SceneMesh::morph` weighs in.
    pub targets: Vec<MorphTarget>,
}

/// The joints a vertex follows (indices into `SceneMesh`'s joints) and how
/// much; the weights add up to 1.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkinVertex {
    /// Indices of the four joints followed.
    pub joints: [u16; 4],
    /// The share of each joint, adding up to 1.
    pub weights: [f32; 4],
}

/// How far each vertex moves, and its normal turns, at weight 1.
#[derive(Debug, Clone, PartialEq)]
pub struct MorphTarget {
    /// Each vertex's offset at weight 1, in the mesh's local units.
    pub positions: Vec<[f32; 3]>,
    /// Each vertex normal's offset at weight 1.
    pub normals: Vec<[f32; 3]>,
}

/// A metallic-roughness material, glTF 2.0's core model and nothing more.
#[derive(Debug, Clone)]
pub struct SceneMaterial {
    /// Linear PixlRGB.
    pub base_colour: [f32; 3],
    /// `0..=1`, multiplied by the texture's alpha.
    pub alpha: f32,
    /// Multiplies the base colour (RGB) and the alpha.
    pub base_colour_texture: SceneTexture,
    /// The textures that steer roughness, metalness, normals, occlusion and emission.
    pub maps: SceneMaps,
    /// Unlit, or lit by the metallic-roughness model.
    pub shading: Shading,
    /// How alpha covers what is behind.
    pub alpha_mode: AlphaMode,
    /// Which sides of each triangle are drawn.
    pub faces: Faces,
}

/// The textures that steer a metallic-roughness surface, glTF's. All but
/// `emissive` hold numbers, not colours: their samples are read as they are.
#[derive(Debug, Clone)]
pub struct SceneMaps {
    /// Green multiplies the roughness, blue the metallic.
    pub metallic_roughness: SceneTexture,
    /// A tangent-space normal, `0..=1` for `−1..=1` on each axis, green up;
    /// its x and y times the factor.
    pub normal: (SceneTexture, f32),
    /// Red: the share of the light from all round that arrives, taken in
    /// to the factor (0 ignores it).
    pub occlusion: (SceneTexture, f32),
    /// Multiplies the emissive colour.
    pub emissive: SceneTexture,
}

/// One texture of a material.
#[derive(Debug, Clone)]
pub enum SceneTexture {
    /// No texture: the factor stands alone.
    Untextured,
    /// Multiplies what it is the texture of.
    Image {
        /// The texture's pixels.
        image: Arc<ImageValue>,
        /// How the texture is read.
        sampler: TextureSampler,
    },
}

/// How a texture is read: the engine's one sampler (`crate::warp`) with
/// `resampler`, the coordinate wrapped per axis first (taps then clamp at
/// the texture's edge, so a repeating texture's seam filters as clamped).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextureSampler {
    /// Nearest, Bilinear, CatmullRom or Lanczos3 (`Ai` is refused).
    pub resampler: crate::request::Resampler,
    /// `[u, v]`.
    pub wrap: [TextureWrap; 2],
    /// Which texture coordinates are read, and how they are moved.
    pub coordinates: TextureCoordinates,
}

/// Which of a mesh's texture coordinates a texture is read at, and how they
/// are moved first: scaled, turned about `(0, 0)`, then moved
/// (`KHR_texture_transform`'s order), and wrapped after.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextureCoordinates {
    /// `Second` is refused, by the texture's field, on a mesh without one.
    pub set: CoordinateSet,
    /// In textures: 1 is the whole width or height. Finite.
    pub offset: [f32; 2],
    /// Counter-clockwise as seen on the picture (`v` runs down). Finite.
    pub rotate_degrees: f32,
    /// Finite; negative mirrors.
    pub scale: [f32; 2],
}

impl TextureCoordinates {
    /// The rows that take `(u, v, 1)` to the coordinates read.
    pub(crate) fn rows(&self) -> [[f64; 3]; 2] {
        let (sin, cos) = f64::from(self.rotate_degrees).to_radians().sin_cos();
        let [su, sv] = self.scale.map(f64::from);
        let [u, v] = self.offset.map(f64::from);
        [[cos * su, sin * sv, u], [-sin * su, cos * sv, v]]
    }
}

/// A mesh's sets of texture coordinates: `uvs` and `second_uvs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CoordinateSet {
    /// `MeshGeometry::uvs`.
    First,
    /// `MeshGeometry::second_uvs`.
    Second,
}

/// What a texture reads past its edge, per axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TextureWrap {
    /// Coordinates outside `0..=1` read the edge.
    ClampToEdge,
    /// The texture tiles.
    Repeat,
    /// The texture tiles, every other copy mirrored.
    MirroredRepeat,
}

/// How a surface turns light into colour.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Shading {
    /// The base colour as it stands, lights ignored (a 2D layer, glTF's
    /// `KHR_materials_unlit`).
    Unlit,
    /// glTF's BRDF: Lambert diffuse and GGX specular (Smith
    /// height-correlated visibility, Schlick Fresnel, F0 0.04 for a
    /// dielectric), per light. `metallic` and `roughness` in `0..=1`;
    /// `emissive` linear PixlRGB in output units (1.0 = SDR white).
    MetallicRoughness {
        /// `0..=1`: 0 is a dielectric, 1 a metal.
        metallic: f32,
        /// Perceptual roughness, `0..=1`: 0 is a mirror.
        roughness: f32,
        /// Light the surface gives off, linear PixlRGB, 1.0 = SDR white.
        emissive: [f32; 3],
    },
}

/// glTF's alpha modes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum AlphaMode {
    /// Alpha ignored: fully covering.
    Opaque,
    /// Covering where alpha ≥ `cutoff`, else not there at all.
    Mask {
        /// Alpha, `0..=1`, at or above which the surface is there.
        cutoff: f32,
    },
    /// Composited over what is behind it (see `SceneRender`: objects
    /// sorted back to front, triangles in index order).
    Blend,
}

/// Which side of a triangle is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Faces {
    /// Only the side its winding says is the front.
    Front,
    /// Both; the back is lit with its normal turned round.
    Both,
}

/// A light: its colour (linear PixlRGB, a multiplier) and kind.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SceneLight {
    /// Linear PixlRGB multiplier, each finite and at least 0.
    pub colour: [f32; 3],
    /// What sort of light, and how strong.
    pub kind: LightKind,
}

/// glTF's `KHR_lights_punctual`, in its units, plus an ambient term. A
/// light's radiance in cd/m² is divided by 203 (1.0 = SDR white) and
/// scaled by `SceneRender`'s exposure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum LightKind {
    /// Parallel light down the node's −Z: `illuminance_lux` on a surface
    /// facing it.
    Directional {
        /// In lux; finite and at least 0.
        illuminance_lux: f32,
    },
    /// From the node's position: `intensity_candela` falling off with the
    /// square of distance (and `range`).
    Point {
        /// In candela; finite and at least 0.
        intensity_candela: f32,
        /// How far the light reaches.
        range: LightRange,
    },
    /// A point light in a cone down −Z: full inside `inner_cone_degrees`,
    /// glTF's smooth falloff to nothing at `outer_cone_degrees` (half
    /// angles, `0 ≤ inner < outer ≤ 90`).
    Spot {
        /// In candela; finite and at least 0.
        intensity_candela: f32,
        /// How far the light reaches.
        range: LightRange,
        /// Half angle of the full-strength cone, in degrees.
        inner_cone_degrees: f32,
        /// Half angle at which the light is gone, in degrees, at most 90.
        outer_cone_degrees: f32,
    },
    /// Uniform light from every direction, `luminance_nits` of radiance:
    /// lights the diffuse term only (no specular, no position).
    Ambient {
        /// In cd/m² (nits); finite and at least 0.
        luminance_nits: f32,
    },
}

/// How far a point or spot light reaches.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum LightRange {
    /// Inverse square for ever.
    Unbounded,
    /// glTF's window: the inverse square times `clamp(1 − (d/distance)⁴, 0, 1)`
    /// (`KHR_lights_punctual`).
    Window {
        /// In world units, finite and above 0: where the light ends.
        distance: f32,
    },
}

/// A camera: where it is and how it sees. The one camera type: `Place`
/// projects a 2D layer through it, `SceneRender` draws a scene through it.
/// Made by the `Camera` node.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraValue {
    /// Camera → world: the camera sits at its origin looking down its −Z
    /// with +Y up.
    pub world: [f64; 16],
    /// How view space lands on the frame.
    pub projection: Projection,
    /// A pinhole or a thin lens.
    pub depth_of_field: DepthOfField,
    /// The output pixels the view fills: the view's centre is the frame's
    /// centre, its height spans the frame's height.
    pub frame: Rect,
}

/// How view space lands on the frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Projection {
    /// Parallel: `height` world units span the frame's height.
    Orthographic {
        /// The view's height in world units, finite and above 0.
        height: f64,
        /// Which depths are drawn.
        depth: OrthographicDepth,
    },
    /// Through the eye: the field of view spans the frame's height. Only
    /// what lies between `near` (above 0) and `far` is drawn.
    Perspective {
        /// The vertical angle of view.
        field_of_view: FieldOfView,
        /// The closest depth drawn, in world units, finite and above 0.
        near: f64,
        /// The farthest depth drawn.
        far: FarPlane,
    },
}

/// The depths an orthographic view draws (distance along −Z, may be
/// negative: behind the camera's plane).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum OrthographicDepth {
    /// Every depth.
    Unclipped,
    /// `near ≤ depth ≤ far`.
    Clipped {
        /// The closest depth drawn, in world units along −Z; finite.
        near: f64,
        /// The farthest depth drawn, in world units, above `near`; finite.
        far: f64,
    },
}

/// A perspective view's vertical angle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FieldOfView {
    /// The whole vertical angle, `0 < degrees < 180`.
    VerticalDegrees {
        /// The whole vertical angle, in degrees.
        degrees: f64,
    },
    /// A lens on a sensor: `2·atan(sensor_height_mm / (2·focal_length_mm))`.
    Lens {
        /// The lens's focal length in millimetres, finite and above 0.
        focal_length_mm: f64,
        /// The sensor's height in millimetres, finite and above 0.
        sensor_height_mm: f64,
    },
}

/// How far a perspective view draws.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FarPlane {
    /// Every depth past `near`.
    Infinite,
    At {
        /// The farthest depth drawn, in world units, finite and beyond
        /// `near`.
        distance: f64,
    },
}

/// Defocus.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DepthOfField {
    /// A pinhole: everything sharp.
    Off,
    /// A thin lens of `aperture_diameter` (world units) focused at
    /// `focus_distance` (world units along −Z): `samples` views from points
    /// on the aperture (a golden-angle spiral, fixed), averaged. Perspective
    /// only.
    ThinLens {
        /// The aperture's diameter in world units, finite and above 0.
        aperture_diameter: f64,
        /// The depth that stays sharp, in world units, finite and above 0.
        focus_distance: f64,
        /// How many views are averaged, `1..=256`.
        samples: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{FillRule, Knot, PathOp, Subpath};

    /// A cut on several threads, over a rectangle partly outside an opaque
    /// picture: each pixel is the picture's where it lies and clear where not.
    #[test]
    fn a_cut_on_many_threads_is_the_overlap_and_zeros() {
        let have = Rect::new(-3, 2, 200, 150);
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        let rgb: Vec<f32> = (0..have.pixels() * 3).map(|i| i as f32).collect();
        let img = Arc::new(ImageValue::new(have, 3, Pixels::Cpu(rgb), None, colour));
        let want = Rect::new(5, -4, 220, 130);
        let cut = ImageValue::cut_on(&img, want, &Threads::Scoped(7)).unwrap();
        let (rgb, alpha) = (
            cut.rgb.cpu().unwrap(),
            cut.alpha.as_ref().unwrap().cpu().unwrap(),
        );
        for k in 0..want.pixels() {
            let x = want.x + (k % 220) as i64;
            let y = want.y + (k / 220) as i64;
            let inside = (-3..197).contains(&x) && (2..152).contains(&y);
            assert_eq!(alpha[k], if inside { 1.0 } else { 0.0 });
            for c in 0..3 {
                let at = match inside {
                    true => (((y - 2) * 200 + x + 3) * 3 + c as i64) as f32,
                    false => 0.0,
                };
                assert_eq!(rgb[k * 3 + c], at);
            }
        }
    }

    /// A square of 10 px sides: each side is flattened into 5 chords, and the
    /// value is charged for them before they are made.
    #[test]
    fn a_geometry_is_charged_for_its_outline_before_it_is_made() {
        let knots = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]].map(|p| Knot {
            anchor: p,
            in_ctrl: p,
            out_ctrl: p,
        });
        let value = Value::from(VectorPath {
            subpaths: vec![Subpath {
                closed: true,
                knots: knots.to_vec(),
                op: PathOp::Combine,
            }],
            fill_rule: FillRule::NonZero,
            inverted: false,
        });
        let charged = value.bytes();
        assert!(charged >= 4 * size_of::<Knot>() + 4 * 16, "{charged}");
        let Value::Geometry(g) = &value else {
            panic!("not geometry");
        };
        // A straight side is one piece, however long.
        assert_eq!(g.outline()[0].pts.len(), 4);
        let found = g.outline()[0].bounds.as_flattened();
        let near = |(a, b): (&f64, f64)| (a - b).abs() < 1e-9;
        assert!(
            found.iter().zip([0.0, 0.0, 10.0, 10.0]).all(near),
            "{found:?}"
        );
        assert!(std::ptr::eq(g.outline(), g.outline()));
    }
}
