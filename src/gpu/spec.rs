//! One [`OpSpec`] per GPU kernel, as data (the audit's §4.3): its WGSL
//! body, the template the body plugs into, its parameter field list (from
//! which both the WGSL accessors and the Rust packer come, so a word's
//! offset is written once) and the parity class it is
//! held to. The tables of every spec are [`GRADE_SPECS`] (kernels of the
//! grade family, bound as `grade.wgsl` binds) and [`GRAPH_SPECS`] (the
//! graph family, bound as `graph.wgsl` binds).
//!
//! Compiled in every build: the specs are plain data; only the device
//! (`device.rs`, `--features gpu`) compiles them.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))] // compiled by the device only

use super::{Kernel, Way};
use crate::error::PixlError;

/// The words before a graph kernel's fields: the dispatch's thread count,
/// the output's descriptor (7 words) and three sources' (7 each), then a
/// word that is always 0 (`opaque()`, item 83). See `graph.wgsl`.
pub(crate) const GRAPH_HEADER: u32 = 30;
/// The words before a grade kernel's fields: the pixel count.
pub(crate) const GRADE_HEADER: u32 = 1;

/// One parameter of a kernel, in packing order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Field {
    pub name: &'static str,
    pub kind: FieldKind,
}

const fn field(name: &'static str, kind: FieldKind) -> Field {
    Field { name, kind }
}

/// A field's words and what its WGSL accessor `<spec>_<name>` returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FieldKind {
    /// One f32 → `f32`.
    F32,
    /// One u32 → `u32`.
    U32,
    /// One i32 → `i32`.
    I32,
    /// Two f32 → `vec2<f32>`.
    Vec2,
    /// Three f32 → `vec3<f32>`.
    Vec3,
    /// Nine f32, a 3×3 matrix by rows → `<name>(r)` the row `r` as
    /// `vec3<f32>`, and `<name>_at()` its offset.
    Mat3,
    /// A space move ([`crate::color::cms::AnalyticParts`]) → the offset
    /// `common.wgsl`'s `move_through(v, at)` reads.
    Move,
    /// `n` f32 → `<name>(i)` the `i`-th, and `<name>_at()` its first
    /// word's offset (for a shared helper that reads a table at an offset).
    Array(u32),
    /// Any number of f32 words, last in the list → `<name>(i)` the `i`-th
    /// (the count is another field).
    Tail,
}

impl FieldKind {
    /// The words a field of this kind takes (the tail's are counted by
    /// whoever packs it).
    const fn words(self) -> u32 {
        match self {
            FieldKind::F32 | FieldKind::U32 | FieldKind::I32 => 1,
            FieldKind::Vec2 => 2,
            FieldKind::Vec3 => 3,
            FieldKind::Mat3 => 9,
            FieldKind::Move => 18,
            FieldKind::Array(n) => n,
            FieldKind::Tail => 0,
        }
    }
}

/// The WGSL frame a body plugs into (`src/gpu/tpl_*.wgsl`). Each states the
/// functions its body defines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Template {
    /// A kernel of the grade family: the body is the whole entry point, in
    /// the grade module beside `guard.wgsl`, `dehaze.wgsl` and
    /// `laplacian.wgsl`, working in place on the RGB buffer `px`.
    Grade,
    /// One thread per output pixel: `body(i, x, y)`.
    Pointwise,
    /// Straight-alpha source-over of `over` on `under` through a blend
    /// formula in the blend's space, weighted by opacity, over's alpha and
    /// an optional coverage mask: the body defines `blend_channel(mode, a,
    /// b)` and `blend_rgb(mode, a, b)` (the 27 modes).
    Composite,
    /// A separable filter, `pass_x` (source or output → scratch) then
    /// `pass_y` (scratch → output): the body defines `reach()`, `weight(j)`,
    /// `norm(i, len, axis)`, `from_output()` and `finish(v)`.
    Separable,
    /// The body is the whole of two entry points over the graph family's
    /// bindings, `pass_x` then `pass_y`, each step stating its thread count
    /// (runs of lines, not pixels).
    Runs,
    /// A reduction over the output's samples in a fixed tree per workgroup
    /// (stable per device), the groups' results joined by `atomicMin`: the
    /// body defines `element(k) -> u32`.
    Reduce,
    /// A resampling through an inverse map, one thread per output pixel:
    /// the body defines `map(x, y, c) -> vec4<f32>` (output canvas pixel
    /// `(x, y)`, colour channel `c` → the source point and the map's
    /// minification per source axis) and `post_alpha(x, y, a) -> f32`; the
    /// template's fields name the sampler ([`Sampler`]), its kernel, the
    /// box taps are clamped to and whether the source's alpha is read.
    Gather,
    /// A run of placed pictures laid on the output through one blend, one
    /// thread per pixel of each 32 × 32 tile a record touches
    /// (`device::Recorder::stamp` bins them). The body is the blend formulas;
    /// the template's fields are the gather's.
    Stamps,
    /// A run of document paths laid on one picture through each one's blend,
    /// dispatched as [`Template::Stamps`] is (`device::Recorder::path`). The
    /// body is the blend formulas and the path's coverage and paint.
    Paths,
    /// `Boxes`: its records laid on every tile of the output by
    /// `tpl_tiles.wgsl`, from one table the node packs, dispatched as a
    /// pointwise step. The body gives what that file asks.
    Boxes,
    /// A two-pass resize of a canvas at the origin (`fast_image_resize`'s
    /// convolution, alpha premultiplied): `pass_x` (source → scratch, the
    /// output's columns over the source's rows) then `pass_y` (scratch →
    /// output). The body is empty; the template's fields say it all.
    Resize,
    /// A RAW develop's kernel over a mosaic, its output, a tile or a list:
    /// the body defines `kernel(i)`, and each step states its thread count.
    /// The template's fields are the filter array, the area's size and the
    /// white balance (`raw.rs`).
    Mosaic,
}

/// The mosaic template's fields (`tpl_mosaic.wgsl`).
const MOSAIC_FIELDS: &[Field] = &[
    field("tile_w", FieldKind::U32),
    field("tile_h", FieldKind::U32),
    field("tile", FieldKind::Array(MOSAIC_TILE_WORDS)),
    field("w", FieldKind::U32),
    field("h", FieldKind::U32),
    field("gains", FieldKind::Vec3),
];
/// The words of a filter array's tile, two bits a photosite.
pub(crate) const MOSAIC_TILE_WORDS: u32 = 3;

/// The gather template's fields (`tpl_gather.wgsl`).
const GATHER_FIELDS: &[Field] = &[
    field("sampler", FieldKind::U32),
    field("kernel", FieldKind::U32),
    field("lo_x", FieldKind::I32),
    field("lo_y", FieldKind::I32),
    field("hi_x", FieldKind::I32),
    field("hi_y", FieldKind::I32),
    field("alpha_in", FieldKind::U32),
];

/// The resize template's fields (`tpl_resize.wgsl`).
const RESIZE_FIELDS: &[Field] = &[
    field("kernel", FieldKind::U32),
    field("src_w", FieldKind::U32),
    field("src_h", FieldKind::U32),
    field("dst_w", FieldKind::U32),
    field("dst_h", FieldKind::U32),
    field("alpha_in", FieldKind::U32),
];

/// How a [`Template::Gather`] reads its source at a point (the template's
/// `sampler` field): each is one CPU sampler, transcribed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sampler {
    /// `warp::PointSampler`: the kernel placed at the point, taps widened
    /// where the map minifies and clamped to the box, colour premultiplied
    /// by the alpha the source has (when `alpha_in`), each channel divided
    /// by the alpha it gathered. Points in canvas pixels, pixel `k`'s
    /// centre at `k + ½`.
    Kernel,
    /// The effects' `Rgba::bilinear`: straight RGBA, the point clamped to
    /// the box. Points in pixel indices (pixel `k` at `k`).
    BilinearClamp,
    /// `tracking::corner_pin`'s bilinear: straight RGBA, transparent where
    /// the point lies outside the box.
    BilinearTransparent,
    /// `PlaneOffset`'s bilinear: one plane, 0 outside the source.
    BilinearZero,
}

impl Sampler {
    /// The `sampler` field's word.
    pub(crate) fn word(self) -> u32 {
        match self {
            Sampler::Kernel => 0,
            Sampler::BilinearClamp => 1,
            Sampler::BilinearTransparent => 2,
            Sampler::BilinearZero => 3,
        }
    }
}

/// A `Resampler`'s word in the gather and resize templates' `kernel`
/// field: 0 Nearest, 1 Bilinear, 2 CatmullRom, 3 Lanczos3; `Ai` is no
/// kernel (every node refuses it first) and has none.
pub(crate) fn kernel_word(r: crate::request::Resampler) -> Option<u32> {
    use crate::request::Resampler;
    match r {
        Resampler::Nearest => Some(0),
        Resampler::Bilinear => Some(1),
        Resampler::CatmullRom => Some(2),
        Resampler::Lanczos3 => Some(3),
        Resampler::Ai => None,
    }
}

impl Template {
    /// The template's WGSL (empty for the grade family, whose bodies are
    /// whole entry points).
    pub(crate) fn source(self) -> &'static str {
        match self {
            Template::Grade | Template::Runs => "",
            Template::Pointwise => include_str!("tpl_pointwise.wgsl"),
            Template::Composite => {
                concat!(
                    include_str!("over.wgsl"),
                    include_str!("tpl_composite.wgsl")
                )
            }
            Template::Separable => include_str!("tpl_separable.wgsl"),
            Template::Reduce => include_str!("tpl_reduce.wgsl"),
            Template::Gather => concat!(
                include_str!("sampler.wgsl"),
                include_str!("gather.wgsl"),
                include_str!("tpl_gather.wgsl")
            ),
            Template::Stamps => concat!(
                include_str!("over.wgsl"),
                include_str!("sampler.wgsl"),
                include_str!("gather.wgsl"),
                include_str!("plane_map.wgsl"),
                include_str!("tpl_stamps.wgsl"),
                include_str!("tpl_tiles.wgsl")
            ),
            Template::Paths => concat!(
                include_str!("over.wgsl"),
                include_str!("tpl_paths.wgsl"),
                include_str!("tpl_tiles.wgsl")
            ),
            Template::Boxes => include_str!("tpl_tiles.wgsl"),
            Template::Resize => include_str!("tpl_resize.wgsl"),
            Template::Mosaic => include_str!("tpl_mosaic.wgsl"),
        }
    }

    /// The template's own fields, before every spec's: their accessors are
    /// `<template>_<field>` (`gather_kernel()`), so the template's WGSL
    /// reads them whatever the spec.
    pub(crate) fn fields(self) -> &'static [Field] {
        match self {
            Template::Grade
            | Template::Pointwise
            | Template::Composite
            | Template::Separable
            | Template::Runs
            | Template::Reduce
            | Template::Paths
            | Template::Boxes
            | Template::Stamps => &[],
            Template::Gather => GATHER_FIELDS,
            Template::Resize => RESIZE_FIELDS,
            Template::Mosaic => MOSAIC_FIELDS,
        }
    }

    /// The prefix of the template's field accessors.
    fn prefix(self) -> &'static str {
        match self {
            Template::Grade => "grade",
            Template::Pointwise => "pointwise",
            Template::Composite => "composite_tpl",
            Template::Separable => "separable",
            Template::Runs => "runs",
            Template::Reduce => "reduce",
            Template::Gather => "gather",
            Template::Stamps => "stamps_tpl",
            Template::Paths => "paths",
            Template::Boxes => "boxes_tpl",
            Template::Resize => "resize",
            Template::Mosaic => "mosaic",
        }
    }

    /// The template's entry points.
    pub(crate) fn entries(self) -> &'static [&'static str] {
        match self {
            Template::Grade => &[],
            Template::Pointwise
            | Template::Composite
            | Template::Reduce
            | Template::Gather
            | Template::Stamps
            | Template::Paths
            | Template::Boxes
            | Template::Mosaic => &["main"],
            Template::Separable | Template::Runs | Template::Resize => &["pass_x", "pass_y"],
        }
    }
}

impl Template {
    /// The sides of the blocks of pixels the entry point takes, a workgroup
    /// each; `None` for rows.
    pub(crate) fn block(self, entry: &str) -> Option<[u32; 2]> {
        match self {
            Template::Gather => Some(super::SQUARE),
            Template::Separable | Template::Resize => (entry == "pass_y").then_some(super::UPRIGHT),
            Template::Grade
            | Template::Pointwise
            | Template::Composite
            | Template::Reduce
            | Template::Stamps
            | Template::Paths
            | Template::Boxes
            | Template::Runs
            | Template::Mosaic => None,
        }
    }
}

/// The bar a kernel's output is held to against the CPU oracle; the
/// numbers are [`TOLERANCES`]'s row. Ordered from strict to loose: a
/// graph's budget is its loosest node's.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum ParityClass {
    /// Bit-identical to the CPU (copies, selections, integer arithmetic).
    Exact,
    /// A per-pixel f32 transcription (the design note's bar).
    Pointwise,
    /// A filter over neighbours summed in f32 where the CPU sums in f64 or
    /// fixed point.
    Spatial,
    /// A resampling map evaluated in f32 where the CPU maps in f64: sample
    /// positions move by about 1e-3 px on a 10 000 px canvas.
    Warp,
    /// A chain of f32 transcendentals whose exponents amplify rounding
    /// against the CPU's f64 oracle (the master's ICtCp hold: PQ's inverse
    /// EOTF raises a relative error to an exponent near 79).
    Transcendental,
    /// A demosaic's choice between candidates: every candidate is held as
    /// `Spatial`, but where two all but tie the device may keep the other
    /// one, so a lone pixel's error is as large as the picture's own detail.
    /// The mean and the share of samples that differ are its bars.
    Vote,
}

/// One row of [`TOLERANCES`]: the bar for each output depth (the design
/// note's §1, audit §4.4). F32 is absolute at or below 1.0 and relative to
/// the CPU's value above it (HDR).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Tolerance {
    /// The class this row is the bar for.
    pub class: ParityClass,
    /// 8-bit: the largest code difference, and the largest fraction of
    /// samples that may differ at all.
    pub codes_8: u32,
    /// The largest share of 8-bit samples that may differ, `0..=1`.
    pub differing_8: f64,
    /// 16-bit: the largest code difference and the largest mean difference.
    pub codes_16: u32,
    /// The largest mean difference, in 16-bit codes.
    pub mean_16: f64,
    /// F32: the largest error (absolute, relative above 1.0) and the
    /// largest mean error.
    pub max_f32: f64,
    /// The largest mean error of `f32` samples.
    pub mean_f32: f64,
}

/// The parity bars, one row per class: the one table every tolerance is
/// read from (tune here, not in a test).
pub const TOLERANCES: [Tolerance; 6] = [
    Tolerance {
        class: ParityClass::Exact,
        codes_8: 0,
        differing_8: 0.0,
        codes_16: 0,
        mean_16: 0.0,
        max_f32: 0.0,
        mean_f32: 0.0,
    },
    Tolerance {
        class: ParityClass::Pointwise,
        codes_8: 1,
        differing_8: 0.001,
        codes_16: 4,
        mean_16: 0.25,
        max_f32: 1e-4,
        mean_f32: 1e-5,
    },
    Tolerance {
        class: ParityClass::Spatial,
        codes_8: 1,
        differing_8: 0.001,
        codes_16: 4,
        mean_16: 0.25,
        max_f32: 1e-4,
        mean_f32: 1e-5,
    },
    Tolerance {
        class: ParityClass::Warp,
        codes_8: 1,
        differing_8: 0.01,
        codes_16: 8,
        mean_16: 0.5,
        max_f32: 1e-3,
        mean_f32: 1e-5,
    },
    Tolerance {
        class: ParityClass::Transcendental,
        codes_8: 1,
        differing_8: 0.01,
        codes_16: 4,
        mean_16: 0.5,
        max_f32: 5e-4,
        mean_f32: 5e-4,
    },
    // Measured on the RTX 5060 (2026-12-22) over three cameras' whole files:
    // at most 0.023 and a mean of 5e-7. The bars are four and ten times that.
    Tolerance {
        class: ParityClass::Vote,
        codes_8: 26,
        differing_8: 0.001,
        codes_16: 6554,
        mean_16: 0.33,
        max_f32: 0.1,
        mean_f32: 5e-6,
    },
];

impl ParityClass {
    /// This class's row of [`TOLERANCES`].
    pub fn tolerance(self) -> Tolerance {
        let at = match self {
            ParityClass::Exact => 0,
            ParityClass::Pointwise => 1,
            ParityClass::Spatial => 2,
            ParityClass::Warp => 3,
            ParityClass::Transcendental => 4,
            ParityClass::Vote => 5,
        };
        TOLERANCES[at]
    }
}

/// One kernel, as data.
#[derive(Debug)]
pub(crate) struct OpSpec {
    /// The WGSL accessor prefix (and, for the grade family, the entry point).
    pub name: &'static str,
    pub template: Template,
    /// The WGSL the template calls (`src/gpu/ops/*.wgsl`).
    pub body: &'static str,
    pub fields: &'static [Field],
    pub parity: ParityClass,
}

impl PartialEq for OpSpec {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

/// A kernel's builds from one source. Code a dispatch never reaches still
/// costs it: a table too large for the registers sends the rest to memory too.
/// So what is large and rarely needed is left out of the others, by the
/// constants `WHOLE`, `BLENDS`, `TEXTURES`, `EFFECTS`, `BLENDED`, `FAST` and `DEPTH_ONLY`, and the words say which
/// a dispatch takes, and never what happens to be compiled: two builds may differ in
/// a sample's last bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Build {
    Whole,
    /// Without the filters that are wider than bilinear and make a picture
    /// smaller, and in a scene without the rays.
    Lean,
    /// The lean one without the blend formulas: what lies Normal (or Dissolve).
    /// They take the driver most of a layer kernel's compiling.
    Plain,
    /// A scene's lean one without see-through surfaces: a sample is the nearest
    /// solid's fragment, or what lies behind.
    SolidLean,
    /// A scene's lean one without textures: what its materials state alone.
    Untextured,
    /// That one without see-through surfaces.
    SolidUntextured,
    /// That one without shadows and environments too: solid meshes and their
    /// lights.
    Bare,
    /// The six, with what a scene's stated fast paths shade by
    /// (`FastPath::ShadeOnce`, `MipTextures`), which the exact ones never reach.
    FastWhole,
    FastLean,
    FastSolidLean,
    FastUntextured,
    FastSolidUntextured,
    FastBare,
    /// A scene's where a sample is a depth and no colour (a shadow map,
    /// `SceneDepth`): the walk of the solid triangles, with a mask's textures,
    /// and nothing after it. Without the wide filters, so a scene read by one
    /// takes another.
    Depth,
    /// A run of paths each filled with one colour, laid Normal and under no clip:
    /// without the strokes, the ramps and the clips.
    Fills,
    /// A frame of one byte a sample and four a pixel, as a window takes: a
    /// thread makes one pixel, with no search for what its word holds.
    Bytes,
}

impl Build {
    /// Whether it holds what a stated fast path shades by.
    pub(crate) fn fast(self) -> bool {
        matches!(
            self,
            Build::FastWhole
                | Build::FastLean
                | Build::FastSolidLean
                | Build::FastUntextured
                | Build::FastSolidUntextured
                | Build::FastBare
        )
    }
}

/// Whether a layer of blend mode `mode` (its place in `BLEND_MODES`) is laid with
/// no formula: Normal and Dissolve (`over.wgsl`).
pub(crate) fn lies_plain(mode: u32) -> bool {
    mode < 2
}

impl OpSpec {
    /// The builds there are.
    pub(crate) fn builds(&self) -> &'static [Build] {
        match self.template {
            Template::Stamps => &[Build::Whole, Build::Lean, Build::Plain],
            Template::Composite => &[Build::Whole, Build::Plain],
            Template::Paths => &[Build::Whole, Build::Plain, Build::Fills],
            Template::Gather => &[Build::Whole, Build::Lean],
            Template::Pointwise if std::ptr::eq(self, &SCENE) => &[
                Build::Whole,
                Build::Lean,
                Build::SolidLean,
                Build::Untextured,
                Build::SolidUntextured,
                Build::Bare,
                Build::FastWhole,
                Build::FastLean,
                Build::FastSolidLean,
                Build::FastUntextured,
                Build::FastSolidUntextured,
                Build::FastBare,
                Build::Depth,
            ],
            Template::Pointwise if std::ptr::eq(self, &FRAME_PACK) => &[Build::Whole, Build::Bytes],
            Template::Grade
            | Template::Pointwise
            | Template::Separable
            | Template::Runs
            | Template::Reduce
            | Template::Boxes
            | Template::Resize
            | Template::Mosaic => &[Build::Whole],
        }
    }

    /// The build a dispatch of these fields' words takes.
    pub(crate) fn build(&self, fields: &[u32]) -> Build {
        let words = |name: &str| {
            let mut all = self.template.fields().iter().chain(self.fields);
            let mut at = 0;
            all.find(|f| {
                let found = f.name == name;
                at += if found { 0 } else { f.kind.words() as usize };
                found
            })
            .and_then(|f| fields.get(at..at + f.kind.words() as usize))
        };
        let word = |name: &str| words(name).and_then(<[u32]>::first);
        let when = |lean: bool, build| if lean { build } else { Build::Whole };
        match self.builds() {
            [Build::Whole] => Build::Whole,
            _ => match self.template {
                // The narrow kernels' words.
                Template::Gather => when(word("kernel").is_some_and(|k| *k < 2), Build::Lean),
                Template::Composite => {
                    when(word("mode").is_some_and(|m| lies_plain(*m)), Build::Plain)
                }
                // A run's records say it (`kernels::stamps_build`, `paths_build`).
                Template::Stamps | Template::Paths => Build::Whole,
                _ if std::ptr::eq(self, &FRAME_PACK) => {
                    let is = |name: &str, v: u32| word(name) == Some(&v);
                    // A component lies nowhere, or once in each four bytes.
                    let pixels = words("planes").is_some_and(|planes| {
                        let mut each = planes.as_chunks::<4>().0.iter();
                        each.all(|&[row, _, first, step]| {
                            step == 0 || (step == 4 && row == 0 && first < 4)
                        })
                    });
                    when(
                        pixels && is("size", 1) && is("packed", 0) && is("yuv", 0),
                        Build::Bytes,
                    )
                }
                // A scene's: the least that holds all it states it has.
                _ => {
                    let has = |name: &str| word(name) != Some(&0);
                    // Modes 1 and 3 keep a depth and shade nothing.
                    let deep = matches!(word("mode"), Some(1 | 3));
                    if deep && !has("wide") && !has("fast") {
                        return Build::Depth;
                    }
                    let [exact, fast] = if has("samples") || has("wide") {
                        [Build::Whole, Build::FastWhole]
                    } else if has("textured") {
                        match has("blended") {
                            true => [Build::Lean, Build::FastLean],
                            false => [Build::SolidLean, Build::FastSolidLean],
                        }
                    } else if has("blended") {
                        [Build::Untextured, Build::FastUntextured]
                    } else if has("effects") {
                        [Build::SolidUntextured, Build::FastSolidUntextured]
                    } else {
                        [Build::Bare, Build::FastBare]
                    };
                    if has("fast") { fast } else { exact }
                }
            },
        }
    }

    /// The header words this spec's family puts before its fields.
    fn header(&self) -> u32 {
        match self.template {
            Template::Grade => GRADE_HEADER,
            Template::Pointwise
            | Template::Composite
            | Template::Separable
            | Template::Runs
            | Template::Reduce
            | Template::Gather
            | Template::Stamps
            | Template::Paths
            | Template::Boxes
            | Template::Resize
            | Template::Mosaic => GRAPH_HEADER,
        }
    }

    /// The WGSL accessor of every field, generated from the field list:
    /// `fn <spec>_<field>() -> T` reading its words at their offset: from
    /// the running record (`op_at`) in the grade family, whose kernels share
    /// one dispatch's words, else from `p[0]`.
    pub(crate) fn accessors(&self) -> String {
        let base = match self.template {
            Template::Grade => "op_at + ",
            Template::Pointwise
            | Template::Composite
            | Template::Separable
            | Template::Runs
            | Template::Reduce
            | Template::Gather
            | Template::Stamps
            | Template::Paths
            | Template::Boxes
            | Template::Resize
            | Template::Mosaic => "",
        };
        let mut at = self.header();
        let mut s = format!(
            "// {}'s fields, generated from its field list (src/gpu/spec.rs).\n",
            self.name
        );
        let named = self
            .template
            .fields()
            .iter()
            .map(|f| (self.template.prefix(), f))
            .chain(self.fields.iter().map(|f| (self.name, f)));
        for (prefix, f) in named {
            let name = format!("{prefix}_{}", f.name);
            let line = match f.kind {
                FieldKind::F32 => {
                    format!("fn {name}() -> f32 {{ return bitcast<f32>(p[{base}{at}u]); }}\n")
                }
                FieldKind::U32 => format!("fn {name}() -> u32 {{ return p[{base}{at}u]; }}\n"),
                FieldKind::I32 => {
                    format!("fn {name}() -> i32 {{ return bitcast<i32>(p[{base}{at}u]); }}\n")
                }
                FieldKind::Vec2 => format!(
                    "fn {name}() -> vec2<f32> {{ return vec2<f32>(bitcast<f32>(p[{base}{at}u]), bitcast<f32>(p[{base}{}u])); }}\n",
                    at + 1
                ),
                FieldKind::Vec3 => format!(
                    "fn {name}() -> vec3<f32> {{ return vec3<f32>(bitcast<f32>(p[{base}{at}u]), bitcast<f32>(p[{base}{}u]), bitcast<f32>(p[{base}{}u])); }}\n",
                    at + 1,
                    at + 2
                ),
                FieldKind::Mat3 => format!(
                    "fn {name}(r: u32) -> vec3<f32> {{ let o = {base}{at}u + 3u * r; return vec3<f32>(bitcast<f32>(p[o]), bitcast<f32>(p[o + 1u]), bitcast<f32>(p[o + 2u])); }}\nfn {name}_at() -> u32 {{ return {base}{at}u; }}\n"
                ),
                FieldKind::Move => format!("fn {name}() -> u32 {{ return {base}{at}u; }}\n"),
                FieldKind::Array(_) => format!(
                    "fn {name}(i: u32) -> f32 {{ return bitcast<f32>(p[{base}{at}u + i]); }}\nfn {name}_at() -> u32 {{ return {base}{at}u; }}\n"
                ),
                FieldKind::Tail => format!(
                    "fn {name}(i: u32) -> f32 {{ return bitcast<f32>(p[{base}{at}u + i]); }}\nfn {name}_at() -> u32 {{ return {base}{at}u; }}\n"
                ),
            };
            s.push_str(&line);
            at += f.kind.words();
        }
        s
    }

    /// The field at `i` of the packing order: the template's, then the
    /// spec's.
    fn field_at(&self, i: usize) -> Option<&'static Field> {
        let t = self.template.fields();
        match i.checked_sub(t.len()) {
            None => t.get(i),
            Some(j) => self.fields.get(j),
        }
    }

    /// Every field the packer fills.
    fn field_count(&self) -> usize {
        self.template.fields().len() + self.fields.len()
    }

    /// A packer for this spec's fields, in list order.
    pub(crate) fn pack(&'static self) -> Pack {
        Pack {
            spec: self,
            next: 0,
            words: Vec::new(),
            wrong: None,
        }
    }
}

/// A spec's field words, packed in list order by name: each call names the
/// field it fills and is checked against the list, so a packer and the WGSL
/// accessors cannot disagree on an offset. [`Pack::done`] fails with
/// `Invariant` naming the first mismatch.
pub(crate) struct Pack {
    spec: &'static OpSpec,
    next: usize,
    words: Vec<u32>,
    wrong: Option<String>,
}

impl Pack {
    fn put(mut self, name: &str, kind: FieldKind, words: &[u32]) -> Pack {
        if self.wrong.is_some() {
            return self;
        }
        match self.spec.field_at(self.next) {
            Some(f) if f.name == name && f.kind == kind => {
                let fits = match kind {
                    FieldKind::Tail => true,
                    other => words.len() == other.words() as usize,
                };
                if fits {
                    self.words.extend_from_slice(words);
                    self.next += 1;
                } else {
                    self.wrong = Some(format!(
                        "{}.{name}: {} words packed for a {kind:?}",
                        self.spec.name,
                        words.len()
                    ));
                }
            }
            Some(f) => {
                self.wrong = Some(format!(
                    "{}: {name} ({kind:?}) packed where the list has {} ({:?})",
                    self.spec.name, f.name, f.kind
                ))
            }
            None => {
                self.wrong = Some(format!(
                    "{}: {name} packed past the list's end",
                    self.spec.name
                ))
            }
        }
        self
    }

    pub(crate) fn f(self, name: &str, v: f32) -> Pack {
        self.put(name, FieldKind::F32, &[v.to_bits()])
    }

    pub(crate) fn u(self, name: &str, v: u32) -> Pack {
        self.put(name, FieldKind::U32, &[v])
    }

    pub(crate) fn i(self, name: &str, v: i32) -> Pack {
        self.put(name, FieldKind::I32, &[v as u32])
    }

    pub(crate) fn v2(self, name: &str, v: [f32; 2]) -> Pack {
        self.put(name, FieldKind::Vec2, &v.map(f32::to_bits))
    }

    pub(crate) fn v3(self, name: &str, v: [f32; 3]) -> Pack {
        self.put(name, FieldKind::Vec3, &v.map(f32::to_bits))
    }

    pub(crate) fn m3(self, name: &str, m: [[f32; 3]; 3]) -> Pack {
        let w: Vec<u32> = m.iter().flatten().map(|v| v.to_bits()).collect();
        self.put(name, FieldKind::Mat3, &w)
    }

    pub(crate) fn moved(self, name: &str, m: &crate::color::cms::AnalyticParts) -> Pack {
        self.put(name, FieldKind::Move, &m.words())
    }

    pub(crate) fn array(self, name: &str, v: &[f32]) -> Pack {
        let w: Vec<u32> = v.iter().map(|x| x.to_bits()).collect();
        self.bits(name, &w)
    }

    /// An array, move or tail field as raw words (a hash's 64-bit streams, low
    /// word first), read in WGSL at `<name>_at()`.
    pub(crate) fn bits(self, name: &str, w: &[u32]) -> Pack {
        let kind = match self.spec.field_at(self.next) {
            Some(Field {
                kind: kind @ (FieldKind::Array(_) | FieldKind::Move),
                ..
            }) => *kind,
            Some(_) | None => FieldKind::Tail,
        };
        self.put(name, kind, w)
    }

    /// The words, or `Invariant` when a field was missed or misnamed.
    pub(crate) fn done(self) -> Result<Vec<u32>, PixlError> {
        if let Some(w) = self.wrong {
            return Err(PixlError::invariant("gpu kernel fields", w));
        }
        if self.next != self.spec.field_count() {
            return Err(PixlError::invariant(
                "gpu kernel fields",
                format!(
                    "{}: {} of {} fields packed",
                    self.spec.name,
                    self.next,
                    self.spec.field_count()
                ),
            ));
        }
        Ok(self.words)
    }
}

// ── The grade family ────────────────────────────────────────────────────────

/// cms.rs's analytic `SpaceMove`: decode, the joined matrix when `matrix_on`
/// is 1, encode.
pub(crate) static SPACE_MOVE: OpSpec = OpSpec {
    name: "space_move",
    template: Template::Grade,
    body: include_str!("ops/space_move.wgsl"),
    fields: &[field("move", FieldKind::Move)],
    parity: ParityClass::Pointwise,
};

/// grade_run's `apply_primary`.
pub(crate) static PRIMARY: OpSpec = OpSpec {
    name: "primary",
    template: Template::Grade,
    body: include_str!("ops/primary.wgsl"),
    fields: &[
        field("exposure_gain", FieldKind::F32),
        field("exposure", FieldKind::F32),
        field("lift", FieldKind::Vec3),
        field("gain", FieldKind::Vec3),
        field("gamma", FieldKind::Vec3),
        field("inverse_gamma", FieldKind::Vec3),
        field("contrast", FieldKind::F32),
        field("pivot", FieldKind::F32),
        field("saturation", FieldKind::F32),
        field("hue_shift", FieldKind::F32),
        field("hue_on", FieldKind::U32),
        field("luma", FieldKind::Vec3),
    ],
    parity: ParityClass::Pointwise,
};

/// grade_run's `apply_tone`, or `apply_tone_on_base` with the base plane at
/// `base` in the scratch (`base_on` 1).
pub(crate) static TONE: OpSpec = OpSpec {
    name: "tone",
    template: Template::Grade,
    body: include_str!("ops/tone.wgsl"),
    fields: &[
        field("luma", FieldKind::Vec3),
        field("highlights", FieldKind::F32),
        field("shadows", FieldKind::F32),
        field("whites", FieldKind::F32),
        field("blacks", FieldKind::F32),
        field("base_on", FieldKind::U32),
        field("base", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// grade_run's `apply_hsl_bands`: each band's hue, saturation and
/// luminance, red first.
pub(crate) static HSL_BANDS: OpSpec = OpSpec {
    name: "hsl_bands",
    template: Template::Grade,
    body: include_str!("ops/hsl_bands.wgsl"),
    fields: &[field("bands", FieldKind::Array(24))],
    parity: ParityClass::Pointwise,
};

/// A grade spec whose body is `ops/<name>.wgsl`, held to the pointwise bar.
macro_rules! grade_op {
    ($(#[$doc:meta])* $id:ident, $name:literal, [$($f:expr_2021),* $(,)?]) => {
        $(#[$doc])*
        pub(crate) static $id: OpSpec = OpSpec {
            name: $name,
            template: Template::Grade,
            body: include_str!(concat!("ops/", $name, ".wgsl")),
            fields: &[$($f),*],
            parity: ParityClass::Pointwise,
        };
    };
}

grade_op!(
    /// A 3 × 3 matrix on each pixel, rows summed left to right: WhiteBalance's
    /// Bradford matrix, ChannelMixer's rows, GainBalance's gains on the diagonal.
    CHANNEL_MATRIX,
    "channel_matrix",
    [field("m", FieldKind::Mat3)]
);
grade_op!(
    /// grade_run's `apply_levels`.
    LEVELS,
    "levels",
    [
        field("black", FieldKind::F32),
        field("range", FieldKind::F32),
        field("inv_gamma", FieldKind::F32),
    ]
);
grade_op!(
    /// grade_run's `apply_threshold`.
    THRESHOLD,
    "threshold",
    [
        field("level", FieldKind::F32),
        field("luma", FieldKind::Vec3)
    ]
);
grade_op!(
    /// grade_run's `apply_posterize`.
    POSTERIZE,
    "posterize",
    [field("levels", FieldKind::F32)]
);
grade_op!(
    /// grade_run's `apply_gradient_map`: `count` stops of four words
    /// (position, r, g, b).
    GRADIENT_MAP,
    "gradient_map",
    [
        field("luma", FieldKind::Vec3),
        field("count", FieldKind::U32),
        field("stops", FieldKind::Tail),
    ]
);
grade_op!(
    /// grade_run's `apply_cdl` (the saturation about BT.709's luma).
    CDL,
    "cdl",
    [
        field("slope", FieldKind::Vec3),
        field("offset", FieldKind::Vec3),
        field("power", FieldKind::Vec3),
        field("saturation", FieldKind::F32),
        field("luma", FieldKind::Vec3),
    ]
);
grade_op!(
    /// AddColour: each non-zero addend added.
    ADD_COLOR,
    "add_color",
    [field("add", FieldKind::Vec3)]
);
grade_op!(
    /// Fill: every pixel the colour.
    FILL,
    "fill",
    [field("colour", FieldKind::Vec3)]
);
grade_op!(
    /// grade_run's `apply_vibrance`.
    VIBRANCE,
    "vibrance",
    [
        field("amount", FieldKind::F32),
        field("skin", FieldKind::F32),
        field("luma", FieldKind::Vec3),
    ]
);
grade_op!(
    /// grade_run's `apply_luma_primary` (`LumaPrimary::transfer`, through
    /// `luminance_move` when `mix` is not 0).
    LUMA_PRIMARY,
    "luma_primary",
    [
        field("lift", FieldKind::F32),
        field("gain", FieldKind::F32),
        field("gamma", FieldKind::F32),
        field("inv_gamma", FieldKind::F32),
        field("mix", FieldKind::F32),
        field("luma", FieldKind::Vec3),
    ]
);
grade_op!(
    /// grade_run's `apply_curves`: `on`'s bit k says curve k is present
    /// (master, red, green, blue, luma vs saturation, hue vs saturation,
    /// saturation vs saturation, hue vs hue, hue vs luma), the present ones
    /// in that order in `splines` (each `n`, then n xs, ys and tangents).
    CURVES,
    "curves",
    [
        field("on", FieldKind::U32),
        field("refine_on", FieldKind::U32),
        field("refine", FieldKind::F32),
        field("luma", FieldKind::Vec3),
        field("splines", FieldKind::Tail),
    ]
);
grade_op!(
    /// grade_run's ParametricCurve: its spline on each sample in `0..=1`.
    PARAMETRIC_CURVE,
    "parametric_curve",
    [field("spline", FieldKind::Tail)]
);

/// A grade spec whose entry point lives in a shared file of the grade module
/// (`master.wgsl`), held to the pointwise bar.
macro_rules! grade_entry {
    ($(#[$doc:meta])* $id:ident, $name:literal, [$($f:expr_2021),* $(,)?]) => {
        $(#[$doc])*
        pub(crate) static $id: OpSpec = OpSpec {
            name: $name,
            template: Template::Grade,
            body: "",
            fields: &[$($f),*],
            parity: ParityClass::Pointwise,
        };
    };
}

/// The ICtCp path's table (`master.wgsl`'s `ic_*`): seven matrices, `T`,
/// the master's luma and whether the output's primaries are the master's.
const ICTCP: Field = field("ictcp", FieldKind::Array(68));
/// `hdr::Limit::words`.
const LIMIT: Field = field("limit", FieldKind::Array(7));

grade_entry!(
    /// `ToneMap`: `hdr::tone_map` between the moves into and out of Rec.2020
    /// in nits.
    TONE_MAP,
    "tone_map",
    [
        field("to_2020", FieldKind::Mat3),
        field("from_2020", FieldKind::Mat3),
        field("operator", FieldKind::U32),
        field("mode", FieldKind::U32),
        field("target", FieldKind::F32),
        field("w2", FieldKind::F32),
        field("norm", FieldKind::F32),
        field("src_max", FieldKind::F32),
        field("tgt_max", FieldKind::F32),
        field("luma", FieldKind::Vec3),
    ]
);
grade_entry!(
    /// `Expand`: a scale, or `hdr::bt2446a` between the moves.
    EXPAND,
    "expand",
    [
        field("to_2020", FieldKind::Mat3),
        field("from_2020", FieldKind::Mat3),
        field("operator", FieldKind::U32),
        field("scale", FieldKind::F32),
    ]
);
grade_entry!(
    /// `PeakLimit`: `hdr::Limit` on Rec.2020's channels, each held sample
    /// counted.
    PEAK_LIMIT,
    "peak_limit",
    [
        field("to_2020", FieldKind::Mat3),
        field("from_2020", FieldKind::Mat3),
        LIMIT,
        field("counter", FieldKind::U32),
    ]
);
grade_entry!(
    /// `master::hold`: the ceiling or the display tone map.
    MASTER_HOLD,
    "master_hold",
    [
        ICTCP,
        LIMIT,
        field("knee", FieldKind::F32),
        field("counter", FieldKind::U32),
    ]
);
grade_entry!(
    /// `master::compress_gamut` by a `Compression` (knee, scale, power).
    GAMUT_COMPRESS,
    "gamut_compress",
    [
        ICTCP,
        field("knee", FieldKind::F32),
        field("scale", FieldKind::F32),
        field("power", FieldKind::F32),
        field("counter", FieldKind::U32),
    ]
);
grade_entry!(
    /// The scratch's words from `at` to 0 (a histogram's bins).
    ZERO_WORDS,
    "zero_words",
    [field("at", FieldKind::U32)]
);
grade_entry!(
    /// `measure_peak`'s histogram, counted into the scratch at `at`.
    PEAK_BINS,
    "peak_bins",
    [
        field("luma", FieldKind::Vec3),
        field("lowest", FieldKind::F32),
        field("per_stop", FieldKind::F32),
        field("bins", FieldKind::U32),
        field("at", FieldKind::U32),
        field("alpha_on", FieldKind::U32),
    ]
);
grade_entry!(
    /// `measure_reach`'s histogram, counted into the scratch at `at`.
    REACH_BINS,
    "reach_bins",
    [
        ICTCP,
        field("per_stop", FieldKind::F32),
        field("bins", FieldKind::U32),
        field("at", FieldKind::U32),
        field("alpha_on", FieldKind::U32),
    ]
);
grade_entry!(
    /// `Look::apply`: the hue/saturation table (hue × sat × val entries of
    /// three words) in ProPhoto, then the contrast curve when `tone_on`.
    MASTER_LOOK,
    "master_look",
    [
        field("to_prophoto", FieldKind::Mat3),
        field("from_prophoto", FieldKind::Mat3),
        field("hue", FieldKind::U32),
        field("sat", FieldKind::U32),
        field("val", FieldKind::U32),
        field("tone_on", FieldKind::U32),
        field("shape", FieldKind::U32),
        field("contrast", FieldKind::F32),
        field("pivot", FieldKind::F32),
        field("width", FieldKind::F32),
        field("luma", FieldKind::Vec3),
        field("counter", FieldKind::U32),
        field("entries", FieldKind::Tail),
    ]
);
grade_entry!(
    /// `ProfileTone::apply`: `count` points of two words.
    PROFILE_TONE,
    "profile_tone",
    [
        field("to_prophoto", FieldKind::Mat3),
        field("from_prophoto", FieldKind::Mat3),
        field("counter", FieldKind::U32),
        field("count", FieldKind::U32),
        field("points", FieldKind::Tail),
    ]
);

/// Every spec of the grade family, compiled into the grade module.
/// The tonal weights' input (`effects.wgsl`'s `fx_tone`): `tone_on` 1 for
/// PQ's scale with white in nits and PQ⁻¹ of the peak, 0 for the stage's
/// luminance clamped.
/// `effects::Tones` as its words.
const TONES: Field = field("tones", FieldKind::Array(24));
/// The buffer's origin in the frame and its width, in pixels.
const WX: Field = field("wx", FieldKind::U32);
const WY: Field = field("wy", FieldKind::U32);
const WIDTH: Field = field("width", FieldKind::U32);

grade_entry!(
    /// effects.rs's `vignette`: `style` 0 Exposure, 1 ColourPriority (the
    /// pixels held at white counted into `bad[counter]`), 2 PaintOverlay;
    /// the shape is `VignetteShape`'s.
    VIGNETTE,
    "vignette",
    [
        WX,
        WY,
        WIDTH,
        TONES,
        field("style", FieldKind::U32),
        field("cx", FieldKind::F32),
        field("cy", FieldKind::F32),
        field("sin", FieldKind::F32),
        field("cos", FieldKind::F32),
        field("p", FieldKind::F32),
        field("sx", FieldKind::F32),
        field("sy", FieldKind::F32),
        field("corner", FieldKind::F32),
        field("start", FieldKind::F32),
        field("feather", FieldKind::F32),
        field("stops", FieldKind::F32),
        field("protect", FieldKind::F32),
        field("strength", FieldKind::F32),
        field("target", FieldKind::F32),
        field("counter", FieldKind::U32),
    ]
);
grade_entry!(
    /// effects.rs's `grain`: `GrainScale`'s cells, weights and amplitudes,
    /// its six streams as 64-bit words (low first), the colour grain's axes
    /// and the response's spline when `response_on` is 1.
    GRAIN,
    "grain",
    [
        WX,
        WY,
        WIDTH,
        TONES,
        field("wf", FieldKind::F32),
        field("wc", FieldKind::F32),
        field("amp", FieldKind::F32),
        field("camp", FieldKind::F32),
        field("cell", FieldKind::F32),
        field("coarse", FieldKind::F32),
        field("chroma_cell", FieldKind::F32),
        field("chroma_coarse", FieldKind::F32),
        field("axis_a", FieldKind::Vec3),
        field("axis_b", FieldKind::Vec3),
        field("streams", FieldKind::Array(12)),
        field("response_on", FieldKind::U32),
        field("response", FieldKind::Tail),
    ]
);
grade_entry!(
    /// effects.rs's `color_grade`: the four wheels' offsets (shadows,
    /// midtones, highlights, global) from `color_grade_wheels`.
    COLOR_GRADE,
    "color_grade",
    [
        TONES,
        field("wheels", FieldKind::Array(12)),
        field("balance_on", FieldKind::U32),
        field("exponent", FieldKind::F32),
        field("delta", FieldKind::F32),
    ]
);
grade_entry!(
    /// effects.rs's `log_wheels`, its offsets from `log_wheels_offsets`.
    LOG_WHEELS,
    "log_wheels",
    [
        field("luma", FieldKind::Vec3),
        field("base", FieldKind::Vec3),
        field("shadow", FieldKind::Vec3),
        field("highlight", FieldKind::Vec3),
        field("low", FieldKind::F32),
        field("high", FieldKind::F32),
        field("transition", FieldKind::F32),
    ]
);
grade_entry!(
    /// grade_run's `apply_selective_color`: `count` adjustments of five
    /// words (the family's index, then the cyan, magenta, yellow and black
    /// deltas).
    SELECTIVE_COLOR,
    "selective_color",
    [
        field("relative", FieldKind::U32),
        field("count", FieldKind::U32),
        field("adjustments", FieldKind::Tail),
    ]
);

grade_entry!(
    /// lut.rs's `apply_1d` (`kind` 0) and `apply_3d` (1): `ood` 0 Clamp, 1
    /// ScaleHeadroom (`scale` its `headroom_scale`), 2 ExtendSlope; the
    /// domain as `axes_of`'s (min, 1 / range) per axis; what went beyond
    /// counted into `bad[counter]`.
    LUT,
    "lut",
    [
        field("kind", FieldKind::U32),
        field("size", FieldKind::U32),
        field("amount", FieldKind::F32),
        field("ood", FieldKind::U32),
        field("min", FieldKind::Vec3),
        field("inv", FieldKind::Vec3),
        field("scale", FieldKind::Vec3),
        field("extend_limit", FieldKind::F32),
        field("counter", FieldKind::U32),
        field("table", FieldKind::Tail),
    ]
);

pub(crate) static GRADE_SPECS: [&OpSpec; 32] = [
    &SPACE_MOVE,
    &PRIMARY,
    &TONE,
    &HSL_BANDS,
    &CHANNEL_MATRIX,
    &LEVELS,
    &THRESHOLD,
    &POSTERIZE,
    &GRADIENT_MAP,
    &CDL,
    &ADD_COLOR,
    &FILL,
    &VIBRANCE,
    &LUMA_PRIMARY,
    &CURVES,
    &PARAMETRIC_CURVE,
    &TONE_MAP,
    &EXPAND,
    &PEAK_LIMIT,
    &MASTER_HOLD,
    &GAMUT_COMPRESS,
    &ZERO_WORDS,
    &PEAK_BINS,
    &REACH_BINS,
    &MASTER_LOOK,
    &PROFILE_TONE,
    &VIGNETTE,
    &GRAIN,
    &COLOR_GRADE,
    &LOG_WHEELS,
    &SELECTIVE_COLOR,
    &LUT,
];

// ── The graph family ────────────────────────────────────────────────────────

/// An input cut to the output's rectangle: colour 0 and alpha 0 outside it
/// (`ImageValue::cut`, `PlaneValue::cut`). `Crop`, `Retime`, `Switch`.
pub(crate) static CUT: OpSpec = OpSpec {
    name: "cut",
    template: Template::Pointwise,
    body: include_str!("ops/cut.wgsl"),
    fields: &[field("dx", FieldKind::I32), field("dy", FieldKind::I32)],
    parity: ParityClass::Exact,
};

/// A held picture and the strips a scroll shows beside it, as one
/// (`plan::moved`).
pub(crate) static MOVED: OpSpec = OpSpec {
    name: "moved",
    template: Template::Pointwise,
    body: include_str!("ops/moved.wgsl"),
    fields: &[],
    parity: ParityClass::Exact,
};

/// A part of a picture drawn over it where it lies (`plan::moved`).
pub(crate) static PATCH: OpSpec = OpSpec {
    name: "patch",
    template: Template::Pointwise,
    body: include_str!("ops/patch.wgsl"),
    fields: &[],
    parity: ParityClass::Exact,
};

/// `Framing`'s orientation, and its crop when nothing warps.
pub(crate) static TURN: OpSpec = OpSpec {
    name: "turn",
    template: Template::Pointwise,
    body: include_str!("ops/turn.wgsl"),
    fields: &[
        field("ox", FieldKind::I32),
        field("oy", FieldKind::I32),
        field("ax", FieldKind::I32),
        field("ay", FieldKind::I32),
        field("dx", FieldKind::I32),
        field("dy", FieldKind::I32),
    ],
    parity: ParityClass::Exact,
};

/// A picture's colour with a plane for its alpha. `SetAlpha`.
pub(crate) static SET_ALPHA: OpSpec = OpSpec {
    name: "set_alpha",
    template: Template::Pointwise,
    body: include_str!("ops/set_alpha.wgsl"),
    fields: &[],
    parity: ParityClass::Exact,
};

/// One colour and alpha everywhere. `Solid`.
pub(crate) static SOLID: OpSpec = OpSpec {
    name: "solid",
    template: Template::Pointwise,
    body: include_str!("ops/solid.wgsl"),
    fields: &[
        field("rgb", FieldKind::Vec3),
        field("alpha", FieldKind::F32),
    ],
    parity: ParityClass::Exact,
};

/// `Boxes`. Parity is `Warp`'s bar: a box's edges reach the device in f32,
/// counted from a whole pixel of its own, so a position moves by about one
/// ulp of the box's size (1e-4 px for one 2000 px wide) and a coverage by as
/// much; the corners' areas and the shadow's error functions are the CPU's
/// formulas in f32, each within a few ulps.
pub(crate) static BOXES: OpSpec = OpSpec {
    name: "boxes",
    template: Template::Boxes,
    body: include_str!("ops/boxes.wgsl"),
    fields: &[field("table", FieldKind::Tail)],
    parity: ParityClass::Warp,
};

/// The 27 blend modes, source-over. `Composite`, `Sequence`'s layers.
pub(crate) static COMPOSITE: OpSpec = OpSpec {
    name: "composite",
    template: Template::Composite,
    body: include_str!("ops/blend.wgsl"),
    fields: &[
        field("mode", FieldKind::U32),
        field("opacity", FieldKind::F32),
        field("clamp_inputs", FieldKind::U32),
        field("enter", FieldKind::Move),
        field("leave", FieldKind::Move),
        field("under_in_place", FieldKind::U32),
        field("over_solid", FieldKind::U32),
        field("over_rgb", FieldKind::Vec3),
        field("area", FieldKind::Vec3),
        field("dissolve", FieldKind::U32),
        field("frame", FieldKind::Vec3),
    ],
    parity: ParityClass::Pointwise,
};

/// The premultiplied mix of two pictures by opacity and mask. `Mix`.
pub(crate) static BACKDROP_MIX: OpSpec = OpSpec {
    name: "backdrop_mix",
    template: Template::Pointwise,
    body: include_str!("ops/backdrop_mix.wgsl"),
    fields: &[field("opacity", FieldKind::F32)],
    parity: ParityClass::Pointwise,
};

/// A weighted premultiplied mean, one image at a time into the scratch,
/// then divided out (`frame_blend::blend_images`). `FrameBlend`,
/// `ShutterIntegrate`.
pub(crate) static WEIGHTED_SUM: OpSpec = OpSpec {
    name: "weighted_sum",
    template: Template::Pointwise,
    body: include_str!("ops/weighted_sum.wgsl"),
    fields: &[
        field("stage", FieldKind::U32),
        field("weight", FieldKind::F32),
        field("weight_total", FieldKind::F32),
    ],
    parity: ParityClass::Pointwise,
};

/// Per-sample plane algebra and shaping: combine (Add, Subtract,
/// Intersect), invert, opacity, contrast, a curve. `PlaneCombine`,
/// `PlaneInvert`, `PlaneOpacity`, `PlaneContrast`, `PlaneCurve`.
pub(crate) static PLANE_ALGEBRA: OpSpec = OpSpec {
    name: "plane_algebra",
    template: Template::Pointwise,
    body: include_str!("ops/plane_algebra.wgsl"),
    fields: &[
        field("operation", FieldKind::U32),
        field("amount", FieldKind::F32),
    ],
    parity: ParityClass::Pointwise,
};

/// A picture's alpha or luma as a coverage plane. `AlphaToPlane`,
/// `LumaToPlane`.
pub(crate) static TO_PLANE: OpSpec = OpSpec {
    name: "to_plane",
    template: Template::Pointwise,
    body: include_str!("ops/to_plane.wgsl"),
    fields: &[
        field("luma_on", FieldKind::U32),
        field("luma", FieldKind::Vec3),
        field("encode", FieldKind::Move),
    ],
    parity: ParityClass::Pointwise,
};

/// Closed-form coverage: the mask gradients and ellipse
/// (`mask_run::Gradient::at`). `MaskLinearGradient`,
/// `MaskBidirectionalGradient`, `MaskRadialGradient`, `MaskEllipse`.
pub(crate) static MASK_GRADIENT: OpSpec = OpSpec {
    name: "mask_gradient",
    template: Template::Pointwise,
    body: include_str!("ops/mask_gradient.wgsl"),
    fields: &[
        field("shape", FieldKind::U32),
        field("frame_origin", FieldKind::Vec2),
        field("from", FieldKind::Vec2),
        field("d", FieldKind::Vec2),
        field("dd", FieldKind::F32),
        field("k", FieldKind::F32),
        field("centre", FieldKind::Vec2),
        field("sin_cos", FieldKind::Vec2),
        field("radii", FieldKind::Vec2),
        field("feather", FieldKind::F32),
        field("smoothstep", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// A polygon's coverage, `mask_raster::rasterise_pixels` per pixel: `count`
/// edges of five words (y_lo, y_hi, x at y_lo, dx/dy, direction ±1) in the
/// frame's pixels, `rule` 0 non-zero, 1 even-odd. `MaskRect`,
/// `MaskPolygon`.
pub(crate) static POLYGON: OpSpec = OpSpec {
    name: "polygon",
    template: Template::Pointwise,
    body: include_str!("ops/polygon.wgsl"),
    fields: &[
        field("frame_origin", FieldKind::Vec2),
        field("frame_width", FieldKind::F32),
        field("rule", FieldKind::U32),
        field("count", FieldKind::U32),
        field("edges", FieldKind::Tail),
    ],
    parity: ParityClass::Spatial,
};

/// The words of a path's header (`vector_parts.wgsl`'s `load_ink`).
pub(crate) const PATH_SHAPE_WORDS: u32 = 26;

/// The document's vector nodes (`vector.wgsl`): a paint times a coverage.
/// `VectorFill`, `VectorStroke`, `PaintFill`, `LinearGradientFill`,
/// `RadialGradientFill`.
pub(crate) static VECTOR: OpSpec = OpSpec {
    name: "vector",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/flats.wgsl"),
        include_str!("ops/vector_parts.wgsl"),
        include_str!("ops/vector.wgsl")
    ),
    fields: &[
        field("shape", FieldKind::Array(PATH_SHAPE_WORDS)),
        field("data", FieldKind::Tail),
    ],
    parity: ParityClass::Spatial,
};

/// A colour ramp in a space of its own, with alpha. `RampFill`.
pub(crate) static RAMP: OpSpec = OpSpec {
    name: "ramp",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/ramp_parts.wgsl"),
        include_str!("ops/ramp.wgsl")
    ),
    fields: &[
        field("per_canvas", FieldKind::Vec2),
        field("row_x", FieldKind::Vec3),
        field("row_y", FieldKind::Vec3),
        field("shape", FieldKind::U32),
        field("spread", FieldKind::U32),
        field("start", FieldKind::Vec2),
        field("axis", FieldKind::Vec2),
        field("lead", FieldKind::F32),
        field("focus_radius", FieldKind::F32),
        field("growth", FieldKind::F32),
        field("stop_count", FieldKind::U32),
        field("stops", FieldKind::Tail),
    ],
    parity: ParityClass::Spatial,
};

/// A three-pass box blur in each direction with each side's rule
/// (`mask_raster::feather`) in its fixed point, by running sums over runs of
/// `run` samples (across, a group to a run, summed by prefix; down, a thread
/// to a run), the last pass snapping below 1e-6 to 0 and above 1 to 1.
/// `PlaneFeather`, `PlaneSmooth`.
pub(crate) static FEATHER: OpSpec = OpSpec {
    name: "feather",
    template: Template::Runs,
    body: include_str!("ops/feather.wgsl"),
    fields: &[
        field("radius", FieldKind::U32),
        field("extend", FieldKind::Array(4)),
        field("from_output", FieldKind::U32),
        field("last", FieldKind::U32),
        field("run", FieldKind::U32),
    ],
    parity: ParityClass::Exact,
};

/// A Gaussian of `⌈3σ⌉` taps each side, taps outside the plane 0.
/// `PlaneBlur`.
pub(crate) static GAUSSIAN: OpSpec = OpSpec {
    name: "gaussian",
    template: Template::Separable,
    body: include_str!("ops/gaussian.wgsl"),
    fields: &[
        field("radius", FieldKind::I32),
        field("most", FieldKind::F32),
        field("from_output", FieldKind::U32),
        field("last", FieldKind::U32),
        field("weights", FieldKind::Tail),
    ],
    parity: ParityClass::Spatial,
};

/// A caller's `GpuFrame` (f16 or f32, RGB or RGBA, interleaved) into the
/// graph's layout: colour, then alpha as its own plane. `GpuFrameRead`.
pub(crate) static FRAME_INGEST: OpSpec = OpSpec {
    name: "frame_ingest",
    template: Template::Pointwise,
    body: include_str!("ops/frame_ingest.wgsl"),
    fields: &[
        field("channels", FieldKind::U32),
        field("f16", FieldKind::U32),
        field("row", FieldKind::U32),
    ],
    parity: ParityClass::Exact,
};

/// A decoder's bytes (`frame::Unpacking`) into linear PixlRGB: codes, range,
/// chroma, matrix, fields and alpha as `MemoryFrame::read` does them, then the move
/// the ingest makes. A still with a profile is read by its codes' tables
/// (`tabled` 1, `cms::Codes`) in place of the move's curves. `FrameSourceRead`
/// and the picture sources.
pub(crate) static FRAME_UNPACK: OpSpec = OpSpec {
    name: "frame_unpack",
    template: Template::Pointwise,
    body: include_str!("ops/frame_unpack.wgsl"),
    fields: &[
        field("kind", FieldKind::U32),
        field("shift", FieldKind::U32),
        field("mask", FieldKind::U32),
        field("packed", FieldKind::U32),
        field("height", FieldKind::U32),
        field("field", FieldKind::U32),
        field("channels", FieldKind::U32),
        field("alpha_mode", FieldKind::U32),
        field("planes", FieldKind::Array(16)),
        field("yuv", FieldKind::U32),
        field("weights", FieldKind::Vec2),
        field("luma", FieldKind::Vec2),
        field("chroma", FieldKind::Vec2),
        field("alpha", FieldKind::Vec2),
        field("chroma_w", FieldKind::U32),
        field("chroma_h", FieldKind::U32),
        field("across", FieldKind::U32),
        field("down", FieldKind::U32),
        field("tabled", FieldKind::U32),
        field("move", FieldKind::Move),
        field("tables", FieldKind::Tail),
    ],
    parity: ParityClass::Pointwise,
};

/// A picture as an encoder's frame (`frame::Packing`), one thread a word of
/// it: the move out of working light, then layout, range, chroma, matrix,
/// alpha, dither and the one rounding as `frame::Encoded::write` does them.
/// The words go into the counters' binding. `EncodeFrame`.
pub(crate) static FRAME_PACK: OpSpec = OpSpec {
    name: "frame_pack",
    template: Template::Pointwise,
    body: include_str!("ops/frame_pack.wgsl"),
    fields: &[
        field("kind", FieldKind::U32),
        field("shift", FieldKind::U32),
        field("size", FieldKind::U32),
        field("packed", FieldKind::U32),
        field("alpha_mode", FieldKind::U32),
        field("planes", FieldKind::Array(16)),
        field("yuv", FieldKind::U32),
        field("weights", FieldKind::Vec2),
        field("luma", FieldKind::Vec2),
        field("chroma", FieldKind::Vec2),
        field("alpha", FieldKind::Vec2),
        field("top", FieldKind::F32),
        field("chroma_w", FieldKind::U32),
        field("chroma_h", FieldKind::U32),
        field("across", FieldKind::U32),
        field("down", FieldKind::U32),
        field("matrix", FieldKind::Move),
        field("curve", FieldKind::Array(4)),
        field("compress", FieldKind::U32),
        field("about", FieldKind::Vec3),
        field("hold", FieldKind::U32),
        field("held", FieldKind::Vec2),
        field("dither", FieldKind::U32),
        field("seed", FieldKind::Array(2)),
    ],
    parity: ParityClass::Pointwise,
};

/// A picture into a caller's texture's rows (`GpuTexture::write`): RGBA f16
/// (rounded once) or f32, into the counters' binding.
pub(crate) static FRAME_EGRESS: OpSpec = OpSpec {
    name: "frame_egress",
    template: Template::Pointwise,
    body: include_str!("ops/frame_egress.wgsl"),
    fields: &[field("f16", FieldKind::U32), field("row", FieldKind::U32)],
    parity: ParityClass::Exact,
};

/// The samples a thread of [`CHECK`] takes (`ops/check.wgsl`'s `REDUCE_RUN`).
pub(crate) const CHECK_RUN: u64 = 8;

/// Pass 98's check on the device, after every GPU node: the first sample
/// that is not a number, or (from `bounded_from`) outside `0..=1`, by its
/// index, into the node's counter.
pub(crate) static CHECK: OpSpec = OpSpec {
    name: "check",
    template: Template::Reduce,
    body: include_str!("ops/check.wgsl"),
    fields: &[
        field("samples", FieldKind::U32),
        field("bounded_from", FieldKind::U32),
        field("counter", FieldKind::U32),
    ],
    parity: ParityClass::Exact,
};

/// `Place`: an image through a plane's homography (and a camera's depth
/// clip), `warp::PointSampler`.
pub(crate) static PLACE: OpSpec = OpSpec {
    name: "place",
    template: Template::Gather,
    body: concat!(
        include_str!("plane_map.wgsl"),
        include_str!("ops/place.wgsl")
    ),
    fields: &[
        field("inv", FieldKind::Mat3),
        field("depth", FieldKind::Vec3),
        field("clip_on", FieldKind::U32),
        field("clip", FieldKind::Vec2),
    ],
    parity: ParityClass::Warp,
};

/// The pictures and planes one run of `stamps` reads: with its words and the
/// picture it draws on, WebGPU's eight storage buffers a stage.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // the device's layout
pub(crate) const STAMP_SOURCES: usize = 6;

/// The header word a run of tiles (`tpl_tiles.wgsl`) reads the flat colour it
/// starts from at: its red, green and blue, then 1. They lie where the third
/// source's descriptor does, which no such run binds; all 0 where none is
/// stated.
pub(crate) const RUN_GROUND: usize = 22;

/// A run of layers laid on one picture: `Composite`s, their `over` read at the
/// pixel or a `Place` that is not made by itself.
pub(crate) static STAMPS: OpSpec = OpSpec {
    name: "stamps",
    template: Template::Stamps,
    body: include_str!("ops/blend.wgsl"),
    fields: &[field("words", FieldKind::Tail)],
    parity: ParityClass::Warp,
};

/// A run of document paths laid on one picture: `Composite`s whose `over` is a
/// `VectorFill`, a `VectorStroke`, a `RampFill` or a group of them that is not
/// made by itself, seen through no mask or one that is paths' coverage.
pub(crate) static PATHS: OpSpec = OpSpec {
    name: "paths",
    template: Template::Paths,
    body: concat!(
        include_str!("ops/blend.wgsl"),
        include_str!("ops/flats.wgsl"),
        include_str!("ops/vector_parts.wgsl"),
        include_str!("ops/ramp_parts.wgsl")
    ),
    fields: &[field("words", FieldKind::Tail)],
    parity: ParityClass::Spatial,
};

/// `Liquify`'s dabs as a displacement field (five words a dab: centre,
/// radius, push), `warp::PointSampler`.
pub(crate) static LIQUIFY: OpSpec = OpSpec {
    name: "liquify",
    template: Template::Gather,
    body: include_str!("ops/liquify.wgsl"),
    fields: &[
        field("diag", FieldKind::F32),
        field("count", FieldKind::U32),
        field("dabs", FieldKind::Tail),
    ],
    parity: ParityClass::Warp,
};

/// `WarpGrid`'s offsets bilinear over the content box,
/// `warp::PointSampler`.
pub(crate) static WARP_GRID: OpSpec = OpSpec {
    name: "warp_grid",
    template: Template::Gather,
    body: include_str!("ops/warp_grid.wgsl"),
    fields: &[
        field("rect", FieldKind::Array(4)),
        field("cols", FieldKind::U32),
        field("rows", FieldKind::U32),
        field("offsets", FieldKind::Tail),
    ],
    parity: ParityClass::Warp,
};

/// `MeshWarp`'s control offsets, the effects' bilinear.
pub(crate) static MESH_WARP: OpSpec = OpSpec {
    name: "mesh_warp",
    template: Template::Gather,
    body: include_str!("ops/mesh_warp.wgsl"),
    fields: &[
        field("frame", FieldKind::Array(4)),
        field("d", FieldKind::Vec2),
        field("cols", FieldKind::U32),
        field("rows", FieldKind::U32),
        field("offsets", FieldKind::Tail),
    ],
    parity: ParityClass::Warp,
};

/// `Displacement`: a map image's R and G as a shift, the effects' bilinear.
pub(crate) static DISPLACEMENT: OpSpec = OpSpec {
    name: "displacement",
    template: Template::Gather,
    body: include_str!("ops/displacement.wgsl"),
    fields: &[
        field("frame", FieldKind::Array(4)),
        field("map", FieldKind::Array(4)),
        field("scale", FieldKind::F32),
    ],
    parity: ParityClass::Warp,
};

/// `CornerPin`: the dst → src homography, corner-pin's bilinear.
pub(crate) static CORNER_PIN: OpSpec = OpSpec {
    name: "corner_pin",
    template: Template::Gather,
    body: include_str!("ops/corner_pin.wgsl"),
    fields: &[
        field("h", FieldKind::Mat3),
        field("ox", FieldKind::I32),
        field("oy", FieldKind::I32),
    ],
    parity: ParityClass::Warp,
};

/// `PlaneOffset`: a plane shifted, bilinear, 0 outside.
pub(crate) static PLANE_OFFSET: OpSpec = OpSpec {
    name: "plane_offset",
    template: Template::Gather,
    body: include_str!("ops/plane_offset.wgsl"),
    fields: &[field("d", FieldKind::Vec2)],
    parity: ParityClass::Warp,
};

/// `Framing`'s warp: the rotation and the transform's inverse,
/// `warp::PointSampler`, `Outside::Transparent`'s coverage.
pub(crate) static FRAMING: OpSpec = OpSpec {
    name: "framing",
    template: Template::Gather,
    body: include_str!("ops/framing.wgsl"),
    fields: &[
        field("ox", FieldKind::I32),
        field("oy", FieldKind::I32),
        field("rot_on", FieldKind::U32),
        field("rot", FieldKind::Array(4)),
        field("inv_on", FieldKind::U32),
        field("inv", FieldKind::Mat3),
        field("centre", FieldKind::Vec2),
        field("transparent", FieldKind::U32),
        field("canvas", FieldKind::Vec2),
    ],
    parity: ParityClass::Warp,
};

/// `Resample`: the resize template alone.
pub(crate) static RESAMPLE: OpSpec = OpSpec {
    name: "resample",
    template: Template::Resize,
    body: "",
    fields: &[],
    parity: ParityClass::Warp,
};

/// `InspectPlane`'s headroom: the luminance in Rec.2020 nits, 0 at white
/// and below, 1 at `stops` above (`hdr::headroom_plane`).
pub(crate) static HEADROOM_PLANE: OpSpec = OpSpec {
    name: "headroom_plane",
    template: Template::Pointwise,
    body: include_str!("ops/headroom_plane.wgsl"),
    fields: &[
        field("to_2020", FieldKind::Mat3),
        field("white", FieldKind::F32),
        field("stops", FieldKind::F32),
        field("luma", FieldKind::Vec3),
    ],
    parity: ParityClass::Pointwise,
};

// ── A RAW develop's kernels (`raw.rs`) ──────────────────────────────────────

/// A RAW's stored samples between their black and white levels.
pub(crate) static RAW_SCALE: OpSpec = OpSpec {
    name: "raw_scale",
    template: Template::Mosaic,
    body: include_str!("ops/raw_scale.wgsl"),
    fields: &[
        field("x0", FieldKind::U32),
        field("y0", FieldKind::U32),
        field("stride", FieldKind::U32),
        field("per_pixel", FieldKind::U32),
        field("is_float", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// A mosaic's defect repair, white balance and clip.
pub(crate) static RAW_BALANCE: OpSpec = OpSpec {
    name: "raw_balance",
    template: Template::Mosaic,
    body: include_str!("ops/raw_balance.wgsl"),
    fields: &[
        field("radius", FieldKind::I32),
        field("then", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// Inpaint opposed: its chroma sums, their fold, the rebuild.
pub(crate) static RAW_OPPOSED: OpSpec = OpSpec {
    name: "raw_opposed",
    template: Template::Mosaic,
    body: include_str!("ops/raw_opposed.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("items", FieldKind::U32),
        field("span", FieldKind::U32),
    ],
    parity: ParityClass::Spatial,
};

/// The Diffused highlight step's field: blocks, pyramid, fill.
pub(crate) static RAW_DIFFUSED: OpSpec = OpSpec {
    name: "raw_diffused",
    template: Template::Mosaic,
    body: include_str!("ops/raw_diffused.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("x0", FieldKind::I32),
        field("y0", FieldKind::I32),
        field("level_w", FieldKind::U32),
        field("level_h", FieldKind::U32),
        field("at", FieldKind::U32),
        field("to", FieldKind::U32),
        field("clip_at", FieldKind::U32),
    ],
    parity: ParityClass::Spatial,
};

/// Lin's PPG for a Bayer mosaic: green, then the three colours.
pub(crate) static RAW_PPG: OpSpec = OpSpec {
    name: "raw_ppg",
    template: Template::Mosaic,
    body: include_str!("ops/raw_ppg.wgsl"),
    fields: &[field("pass", FieldKind::U32)],
    parity: ParityClass::Vote,
};

/// AHD's interpolation for a Bayer mosaic, a window at a time.
pub(crate) static RAW_AHD: OpSpec = OpSpec {
    name: "raw_ahd",
    template: Template::Mosaic,
    body: include_str!("ops/raw_ahd.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("x0", FieldKind::I32),
        field("y0", FieldKind::I32),
        field("bw", FieldKind::U32),
        field("bh", FieldKind::U32),
        field("to_xyz", FieldKind::Mat3),
        field("white", FieldKind::Vec3),
    ],
    parity: ParityClass::Vote,
};

/// A picture's red or blue less its green, for the median.
pub(crate) static RAW_DIFFERENCE: OpSpec = OpSpec {
    name: "raw_difference",
    template: Template::Mosaic,
    body: include_str!("ops/raw_difference.wgsl"),
    fields: &[field("channel", FieldKind::U32)],
    parity: ParityClass::Pointwise,
};

/// One pass of AHD's colour-difference median.
pub(crate) static RAW_MEDIAN: OpSpec = OpSpec {
    name: "raw_median",
    template: Template::Mosaic,
    body: include_str!("ops/raw_median.wgsl"),
    fields: &[],
    parity: ParityClass::Vote,
};

/// Markesteijn's X-Trans demosaic, a tile at a time, and its border.
pub(crate) static RAW_MARKESTEIJN: OpSpec = OpSpec {
    name: "raw_markesteijn",
    template: Template::Mosaic,
    body: include_str!("ops/raw_markesteijn.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("top", FieldKind::U32),
        field("left", FieldKind::U32),
        field("solitary_row", FieldKind::U32),
        field("solitary_col", FieldKind::U32),
        field("hex", FieldKind::Array(72)),
        field("to_xyz", FieldKind::Mat3),
        field("band", FieldKind::U32),
    ],
    parity: ParityClass::Vote,
};

/// One pixel per cell of the filter array.
pub(crate) static RAW_CELLS: OpSpec = OpSpec {
    name: "raw_cells",
    template: Template::Mosaic,
    body: include_str!("ops/raw_cells.wgsl"),
    fields: &[
        field("k", FieldKind::U32),
        field("x0", FieldKind::U32),
        field("y0", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// Camera RGB to linear PixlRGB, upright: the highlight step after the demosaic, the matrix, a DCP's tables.
pub(crate) static RAW_FINISH: OpSpec = OpSpec {
    name: "raw_finish",
    template: Template::Mosaic,
    body: include_str!("ops/raw_finish.wgsl"),
    fields: &[
        field("orientation", FieldKind::U32),
        field("kept_w", FieldKind::U32),
        field("kept_h", FieldKind::U32),
        field("off_x", FieldKind::I32),
        field("off_y", FieldKind::I32),
        field("after", FieldKind::U32),
        field("to_working", FieldKind::Mat3),
        field("tables", FieldKind::U32),
        field("to_prophoto", FieldKind::Mat3),
        field("from_prophoto", FieldKind::Mat3),
        field("centre", FieldKind::Vec2),
        field("pitch", FieldKind::F32),
        field("blocks_w", FieldKind::U32),
        field("blocks_h", FieldKind::U32),
        field("clip_at", FieldKind::U32),
    ],
    parity: ParityClass::Spatial,
};

// ── Plane shapers, keys and frame effects ──

/// A plane or a grey image as an image of equal channels.
pub(crate) static GREY: OpSpec = OpSpec {
    name: "grey",
    template: Template::Pointwise,
    body: include_str!("ops/grey.wgsl"),
    fields: &[],
    parity: ParityClass::Exact,
};

/// A step of the sliding maximum or minimum along an axis.
pub(crate) static EXTREME: OpSpec = OpSpec {
    name: "extreme",
    template: Template::Pointwise,
    body: include_str!("ops/extreme.wgsl"),
    fields: &[
        field("axis", FieldKind::U32),
        field("stride", FieldKind::I32),
        field("shrink", FieldKind::U32),
        field("zero_lo", FieldKind::I32),
        field("zero_hi", FieldKind::I32),
    ],
    parity: ParityClass::Exact,
};

/// The maximum or minimum over a disc of fractional radius.
pub(crate) static DISC: OpSpec = OpSpec {
    name: "disc",
    template: Template::Pointwise,
    body: include_str!("ops/disc.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("w", FieldKind::I32),
        field("h", FieldKind::I32),
        field("pad", FieldKind::I32),
        field("sign", FieldKind::F32),
        field("rho", FieldKind::I32),
        field("which", FieldKind::U32),
        field("level", FieldKind::U32),
        field("lo", FieldKind::I32),
        field("hi", FieldKind::I32),
        field("blend", FieldKind::F32),
    ],
    parity: ParityClass::Pointwise,
};

/// A band against a silhouette's edge, by Manhattan distance.
pub(crate) static BAND: OpSpec = OpSpec {
    name: "band",
    template: Template::Pointwise,
    body: include_str!("ops/band.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("w", FieldKind::I32),
        field("h", FieldKind::I32),
        field("axis", FieldKind::U32),
        field("stride", FieldKind::I32),
        field("lo", FieldKind::F32),
        field("hi", FieldKind::F32),
    ],
    parity: ParityClass::Pointwise,
};

/// One side of a bevel from a silhouette and its blur.
pub(crate) static BEVEL: OpSpec = OpSpec {
    name: "bevel",
    template: Template::Pointwise,
    body: include_str!("ops/bevel.wgsl"),
    fields: &[
        field("lo_x", FieldKind::I32),
        field("lo_y", FieldKind::I32),
        field("hi_x", FieldKind::I32),
        field("hi_y", FieldKind::I32),
        field("light", FieldKind::Vec2),
        field("scale", FieldKind::F32),
        field("side", FieldKind::F32),
    ],
    parity: ParityClass::Spatial,
};

/// The chroma key and the keyer stack over it.
pub(crate) static KEYER: OpSpec = OpSpec {
    name: "keyer",
    template: Template::Pointwise,
    body: include_str!("ops/keyer.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("stack", FieldKind::U32),
        field("key", FieldKind::Vec3),
        field("dominant", FieldKind::U32),
        field("tolerance", FieldKind::F32),
        field("softness", FieldKind::F32),
        field("spill", FieldKind::F32),
        field("cleanup", FieldKind::F32),
        field("background", FieldKind::Vec3),
        field("wrap", FieldKind::F32),
        field("grain", FieldKind::F32),
        field("seed", FieldKind::U32),
    ],
    parity: ParityClass::Spatial,
};

/// A frame pulled toward the last where they nearly agree.
pub(crate) static TEMPORAL_DENOISE: OpSpec = OpSpec {
    name: "temporal_denoise",
    template: Template::Pointwise,
    body: include_str!("ops/temporal_denoise.wgsl"),
    fields: &[
        field("strength", FieldKind::F32),
        field("variance", FieldKind::F32),
    ],
    parity: ParityClass::Pointwise,
};

/// Exposure brackets averaged into radiance.
pub(crate) static MERGE_HDR: OpSpec = OpSpec {
    name: "merge_hdr",
    template: Template::Pointwise,
    body: include_str!("ops/merge_hdr.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("shift_x", FieldKind::I32),
        field("shift_y", FieldKind::I32),
        field("inverse_exposure", FieldKind::F32),
    ],
    parity: ParityClass::Spatial,
};

/// Per pixel, the sharpest frame's samples.
pub(crate) static FOCUS_STACK: OpSpec = OpSpec {
    name: "focus_stack",
    template: Template::Pointwise,
    body: include_str!("ops/focus_stack.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("first", FieldKind::U32),
        field("luma", FieldKind::Vec3),
    ],
    parity: ParityClass::Vote,
};

/// Value noise multiplied into the colour.
pub(crate) static FRACTAL_NOISE: OpSpec = OpSpec {
    name: "fractal_noise",
    template: Template::Pointwise,
    body: include_str!("ops/fractal_noise.wgsl"),
    fields: &[field("octaves", FieldKind::U32)],
    parity: ParityClass::Spatial,
};

/// Rows shifted and their colours split.
pub(crate) static GLITCH: OpSpec = OpSpec {
    name: "glitch",
    template: Template::Pointwise,
    body: include_str!("ops/glitch.wgsl"),
    fields: &[
        field("split", FieldKind::I32),
        field("frame_x", FieldKind::I32),
        field("frame_w", FieldKind::I32),
    ],
    parity: ParityClass::Exact,
};

/// One-sided streaks screened over the picture.
pub(crate) static LIGHT_RAYS: OpSpec = OpSpec {
    name: "light_rays",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/screen.wgsl"),
        include_str!("ops/light_rays.wgsl")
    ),
    fields: &[
        field("taps", FieldKind::U32),
        field("step", FieldKind::Vec2),
        field("strength", FieldKind::F32),
    ],
    parity: ParityClass::Spatial,
};

/// Soft discs along the line through a light.
pub(crate) static LENS_FLARE: OpSpec = OpSpec {
    name: "lens_flare",
    template: Template::Pointwise,
    body: include_str!("ops/lens_flare.wgsl"),
    fields: &[
        field("ghosts", FieldKind::U32),
        field("light_x", FieldKind::I32),
        field("light_y", FieldKind::I32),
        field("frame_x", FieldKind::I32),
        field("frame_y", FieldKind::I32),
        field("luma", FieldKind::Vec3),
    ],
    parity: ParityClass::Pointwise,
};

/// The Gaussian of an image along an axis, its edges mirrored.
pub(crate) static BLUR_IMAGE: OpSpec = OpSpec {
    name: "blur_image",
    template: Template::Pointwise,
    body: include_str!("ops/blur_image.wgsl"),
    fields: &[
        field("axis", FieldKind::U32),
        field("radius", FieldKind::I32),
        field("weights", FieldKind::Tail),
    ],
    parity: ParityClass::Spatial,
};

/// A pass of an `SvgFilter` (`gpu/svg_filter.rs`): one primitive, or one
/// axis of its blur.
pub(crate) static SVG_FILTER: OpSpec = OpSpec {
    name: "svg_filter",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/blend.wgsl"),
        include_str!("ops/svg_filter.wgsl")
    ),
    fields: &[
        field("kind", FieldKind::U32),
        field("mode", FieldKind::U32),
        field("edge", FieldKind::U32),
        field("area", FieldKind::Array(4)),
        field("bounds", FieldKind::Array(4)),
        field("data", FieldKind::Tail),
    ],
    parity: ParityClass::Spatial,
};

/// A tinted blur screened over the picture.
pub(crate) static GLOW: OpSpec = OpSpec {
    name: "glow",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/screen.wgsl"),
        include_str!("ops/glow.wgsl")
    ),
    fields: &[
        field("strength", FieldKind::F32),
        field("tinted", FieldKind::U32),
        field("colour", FieldKind::Vec3),
        field("luma", FieldKind::Vec3),
    ],
    parity: ParityClass::Spatial,
};

// ── Masks that read the picture ──

/// A key's weight, or the luma or colour, of a picture in a space.
pub(crate) static KEYED: OpSpec = OpSpec {
    name: "keyed",
    template: Template::Pointwise,
    body: include_str!("ops/keyed.wgsl"),
    fields: &[
        field("what", FieldKind::U32),
        field("move", FieldKind::Move),
        field("luma", FieldKind::Vec3),
        field("bands", FieldKind::Array(12)),
    ],
    parity: ParityClass::Pointwise,
};

/// The gradient of a blurred luma between two steps.
pub(crate) static EDGE: OpSpec = OpSpec {
    name: "edge",
    template: Template::Pointwise,
    body: include_str!("ops/edge.wgsl"),
    fields: &[field("low", FieldKind::F32), field("high", FieldKind::F32)],
    parity: ParityClass::Spatial,
};

/// Brush strokes from segments binned into tiles.
pub(crate) static STROKES: OpSpec = OpSpec {
    name: "strokes",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/segments.wgsl"),
        include_str!("ops/strokes.wgsl")
    ),
    fields: &[],
    parity: ParityClass::Spatial,
};

/// The fast guided filter of a plane by a luma or a colour.
pub(crate) static GUIDED: OpSpec = OpSpec {
    name: "guided",
    template: Template::Pointwise,
    body: include_str!("ops/guided.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("channels", FieldKind::U32),
        field("w", FieldKind::I32),
        field("h", FieldKind::I32),
        field("at_x", FieldKind::I32),
        field("at_y", FieldKind::I32),
        field("side", FieldKind::I32),
        field("radius", FieldKind::I32),
        field("cell_x", FieldKind::I32),
        field("cell_y", FieldKind::I32),
        field("cells_w", FieldKind::I32),
        field("cells_h", FieldKind::I32),
        field("epsilon", FieldKind::F32),
    ],
    parity: ParityClass::Spatial,
};

/// Block matching between two lumas and the masks carried by it.
pub(crate) static FLOW: OpSpec = OpSpec {
    name: "flow",
    template: Template::Pointwise,
    body: include_str!("ops/flow.wgsl"),
    fields: &[
        field("pass", FieldKind::U32),
        field("w", FieldKind::I32),
        field("h", FieldKind::I32),
        field("block", FieldKind::I32),
        field("search", FieldKind::I32),
        field("across", FieldKind::I32),
        field("down", FieldKind::I32),
        field("lo", FieldKind::I32),
        field("hi", FieldKind::I32),
        field("blend", FieldKind::Vec2),
        field("luma", FieldKind::Vec3),
    ],
    parity: ParityClass::Vote,
};

// ── Paint ──

/// What brush strokes paint, erase or drag.
pub(crate) static PAINT: OpSpec = OpSpec {
    name: "paint",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/segments.wgsl"),
        include_str!("ops/laid.wgsl"),
        include_str!("ops/paint.wgsl")
    ),
    fields: &[
        field("what", FieldKind::U32),
        field("colour", FieldKind::Vec3),
        field("lo_x", FieldKind::I32),
        field("lo_y", FieldKind::I32),
        field("hi_x", FieldKind::I32),
        field("hi_y", FieldKind::I32),
        field("amount", FieldKind::F32),
        field("loaded", FieldKind::U32),
    ],
    parity: ParityClass::Spatial,
};

/// A deep picture's fragments composited, premultiplied.
pub(crate) static DEEP_FLATTEN: OpSpec = OpSpec {
    name: "deep_flatten",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/blend.wgsl"),
        include_str!("ops/deep_flatten.wgsl")
    ),
    fields: &[
        field("each", FieldKind::U32),
        field("blends", FieldKind::Tail),
    ],
    parity: ParityClass::Pointwise,
};

/// A clip's picture behind the edge that wipes it.
pub(crate) static WIPE: OpSpec = OpSpec {
    name: "wipe",
    template: Template::Pointwise,
    body: include_str!("ops/wipe.wgsl"),
    fields: &[
        field("way", FieldKind::Vec2),
        field("edge", FieldKind::F32),
        field("soft", FieldKind::F32),
    ],
    parity: ParityClass::Warp,
};

/// A cell repeated along two steps.
pub(crate) static TILE_IMAGE: OpSpec = OpSpec {
    name: "tile_image",
    template: Template::Pointwise,
    body: concat!(
        include_str!("sampler.wgsl"),
        include_str!("ops/tile_image.wgsl")
    ),
    fields: &[
        field("kernel", FieldKind::U32),
        field("margin", FieldKind::F32),
        field("origin", FieldKind::Vec2),
        field("step_i", FieldKind::Vec2),
        field("step_j", FieldKind::Vec2),
        field("back_x", FieldKind::Vec2),
        field("back_y", FieldKind::Vec2),
    ],
    parity: ParityClass::Warp,
};

/// A live stroke's new dabs on a page of its state (`gpu::live`).
pub(crate) static LIVE: OpSpec = OpSpec {
    name: "live",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/segments.wgsl"),
        include_str!("ops/laid.wgsl"),
        include_str!("ops/live.wgsl")
    ),
    fields: &[
        field("what", FieldKind::U32),
        field("keep", FieldKind::U32),
        field("part_x", FieldKind::I32),
        field("part_y", FieldKind::I32),
        field("part_w", FieldKind::U32),
        field("page_x", FieldKind::I32),
        field("page_y", FieldKind::I32),
        field("page_w", FieldKind::U32),
        field("flow", FieldKind::F32),
        field("colour", FieldKind::Vec3),
        field("opacity", FieldKind::F32),
    ],
    parity: ParityClass::Spatial,
};

/// Colour glyphs' layers, over one another.
pub(crate) static GLYPH_LAYERS: OpSpec = OpSpec {
    name: "glyph_layers",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/flats.wgsl"),
        include_str!("ops/blend.wgsl"),
        include_str!("ops/glyph_layers.wgsl")
    ),
    fields: &[field("per_canvas", FieldKind::Vec2)],
    parity: ParityClass::Spatial,
};

// ── a layer over what it was given ──

/// A layer's or a masked group's result mixed over its input
/// (`grade_run::composite`): `mode` a place in `BLEND_MODES`, `dissolve` 1
/// makes the weight a choice; `frame` its origin and its width. `GradeOps`,
/// `Adjustment`, `LayerMix`.
pub(crate) static LAYER_MIX: OpSpec = OpSpec {
    name: "layer_mix",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ops/blend.wgsl"),
        include_str!("ops/layer_mix.wgsl")
    ),
    fields: &[
        field("mode", FieldKind::U32),
        field("opacity", FieldKind::F32),
        field("clamp_inputs", FieldKind::U32),
        field("enter", FieldKind::Move),
        field("leave", FieldKind::Move),
        field("dissolve", FieldKind::U32),
        field("frame", FieldKind::Vec3),
        field("under_in_place", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

// ── a lens ──

/// A lens's distortion and lateral CA (`lens::Geometry`): where each channel
/// reads, on Gather's kernel sampler; `ox, oy` the frame's origin on the
/// canvas. `LensCorrection`.
pub(crate) static LENS: OpSpec = OpSpec {
    name: "lens",
    template: Template::Gather,
    body: include_str!("ops/lens.wgsl"),
    fields: &[
        field("absolute", FieldKind::U32),
        field("maps", FieldKind::Array(48)),
        field("ox", FieldKind::I32),
        field("oy", FieldKind::I32),
        field("transparent", FieldKind::U32),
        field("canvas", FieldKind::Vec2),
    ],
    parity: ParityClass::Warp,
};

/// A lens's flat field and vignetting, and the moves into and out of the
/// planes its channels are placed apart in, `(ox, oy)` read from the output
/// pixel, `(cx, cy)` its canvas point. `LensCorrection`.
pub(crate) static LENS_GAIN: OpSpec = OpSpec {
    name: "lens_gain",
    template: Template::Pointwise,
    body: include_str!("ops/lens_gain.wgsl"),
    fields: &[
        field("moved", FieldKind::U32),
        field("into", FieldKind::Mat3),
        field("back", FieldKind::Mat3),
        field("ox", FieldKind::I32),
        field("oy", FieldKind::I32),
        field("cx", FieldKind::I32),
        field("cy", FieldKind::I32),
        field("vignetting", FieldKind::Array(6)),
        field("terms", FieldKind::U32),
        field("k", FieldKind::Tail),
    ],
    parity: ParityClass::Pointwise,
};

// ── a retouch ──

/// One retouch step blended over its own pixels (`retouch::blend`): `toward` a
/// pixel `(dx, dy)` away, a red eye's target, or a level a pixel; source 1 the
/// weights, source 2 the levels. `Retouch`.
pub(crate) static RETOUCH: OpSpec = OpSpec {
    name: "retouch",
    template: Template::Pointwise,
    body: include_str!("ops/retouch.wgsl"),
    fields: &[
        field("toward", FieldKind::U32),
        field("dx", FieldKind::I32),
        field("dy", FieldKind::I32),
        field("desaturate", FieldKind::F32),
        field("darken", FieldKind::F32),
        field("enter", FieldKind::Move),
        field("leave", FieldKind::Move),
    ],
    parity: ParityClass::Pointwise,
};

/// Source 0 laid on the output where it stands, a thread a pixel of the
/// source. `Retouch`.
pub(crate) static LAY: OpSpec = OpSpec {
    name: "lay",
    template: Template::Pointwise,
    body: include_str!("ops/lay.wgsl"),
    fields: &[],
    parity: ParityClass::Exact,
};

// ── a scene ──

/// Every coverage sample of one view of `raster::render` a pixel: source 0 the materials and
/// their texels, source 1 the view's lights, triangles and tile lists
/// (`raster::DeviceView`), `lists` where the lists start and `entries` their
/// entries, `rays` the background's ways, source 2 the faces' table; shadow maps
/// lie in the scratch, drawn there or copied from held ones; `samples` is 0 where nothing is
/// traced; `taps` samples at `offsets` (x then y each) inside the pixel.
/// `card` triangles are the card's, their records from `records` in source 1
/// and, in the scratch from `ids`, a plane of `stride` × `tall` words a sample
/// of which it left where.
/// `weight` of each is added to the output in turn, or the depth of the one
/// written. A colour's last dispatch resolves what it added (`finish`). `SceneRender`, `SceneDepth`.
pub(crate) static SCENE: OpSpec = OpSpec {
    name: "scene",
    template: Template::Pointwise,
    body: concat!(
        include_str!("sampler.wgsl"),
        include_str!("ds.wgsl"),
        include_str!("ops/scene_edge.wgsl"),
        include_str!("ops/scene_solid.wgsl"),
        include_str!("ops/scene.wgsl")
    ),
    fields: &[
        field("mode", FieldKind::U32),
        field("weight", FieldKind::F32),
        field("empty", FieldKind::F32),
        field("across", FieldKind::U32),
        // The tiles the dispatch takes: the first, across and down, and how
        // many a row.
        field("left", FieldKind::U32),
        field("top", FieldKind::U32),
        field("span", FieldKind::U32),
        field("lights", FieldKind::U32),
        field("lists", FieldKind::U32),
        field("boxes", FieldKind::U32),
        field("entries", FieldKind::U32),
        field("perspective", FieldKind::U32),
        field("to_eye", FieldKind::Vec3),
        field("shadows", FieldKind::U32),
        field("size", FieldKind::U32),
        field("bias", FieldKind::F32),
        field("softness", FieldKind::U32),
        field("first", FieldKind::U32),
        field("around", FieldKind::U32),
        field("environments", FieldKind::U32),
        field("samples", FieldKind::U32),
        field("max_roughness", FieldKind::F32),
        field("mirror_bias", FieldKind::F32),
        field("tree", FieldKind::U32),
        field("leaves", FieldKind::U32),
        field("rays", FieldKind::U32),
        field("taps", FieldKind::U32),
        // For `OpSpec::build`: whether a picture is read by a filter wider
        // than bilinear, whether any material has a texture, whether any
        // surface is shadowed or lit by an environment, and whether any is
        // see-through.
        field("wide", FieldKind::U32),
        field("textured", FieldKind::U32),
        field("effects", FieldKind::U32),
        field("blended", FieldKind::U32),
        field("card", FieldKind::U32),
        field("records", FieldKind::U32),
        field("ids", FieldKind::U32),
        field("stride", FieldKind::U32),
        // What the dispatch does with a pixel's sum (`scene_write`): 0 keeps
        // it for the next, 1 resolves it times `gain`, 2 lays that too at
        // `cover` on the opaque colour `under`.
        field("finish", FieldKind::U32),
        field("gain", FieldKind::F32),
        field("under", FieldKind::Vec3),
        field("cover", FieldKind::F32),
        // The stated fast paths taken, a bit each: 1 `FastPath::ShadeOnce` (a
        // pixel is shaded once a triangle), 2 `MipTextures`.
        field("fast", FieldKind::U32),
        field("offsets", FieldKind::Tail),
    ],
    parity: ParityClass::Vote,
};

/// The boxes and entries of one view's tile lists (`raster::DeviceView`),
/// written into the view's buffer, a thread an entry: source 0 each
/// triangle's `raster::MADE_WORDS`, then from `starts` the tiles' starts and
/// from `listed` the listed triangles. `SceneRender`, `SceneDepth`.
pub(crate) static SCENE_EXPAND: OpSpec = OpSpec {
    name: "scene_expand",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ds.wgsl"),
        include_str!("ops/scene_edge.wgsl"),
        include_str!("ops/scene_expand.wgsl")
    ),
    fields: &[
        field("tiles", FieldKind::U32),
        field("across", FieldKind::U32),
        field("starts", FieldKind::U32),
        field("listed", FieldKind::U32),
        field("boxes", FieldKind::U32),
        field("entries", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// The card's meshes (`raster::DeviceMeshes`, source 0) projected into
/// `raster::POINT_WORDS` a vertex, a thread each: source 1 the view's table of
/// draws; `x`, `y` the frame's centre and `k` the focal length, each a
/// double-single. `SceneRender`.
pub(crate) static SCENE_POINTS: OpSpec = OpSpec {
    name: "scene_points",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ds.wgsl"),
        include_str!("ops/scene_points.wgsl")
    ),
    fields: &[
        field("perspective", FieldKind::U32),
        field("x", FieldKind::Vec2),
        field("y", FieldKind::Vec2),
        field("k", FieldKind::Vec2),
    ],
    parity: ParityClass::Pointwise,
};

/// The record of every triangle of the card's meshes written into a view's
/// buffer from word `records`, a thread each: source 0 the meshes, its
/// triangles from `indices`; source 1 the view's table of draws; source 2 the
/// projected vertices. `SceneRender`.
pub(crate) static SCENE_RECORDS: OpSpec = OpSpec {
    name: "scene_records",
    template: Template::Pointwise,
    body: concat!(
        include_str!("ds.wgsl"),
        include_str!("ops/scene_records.wgsl")
    ),
    fields: &[
        field("indices", FieldKind::U32),
        field("records", FieldKind::U32),
        field("perspective", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// A picture's texels copied into a scene's materials from word `at`, as
/// `raster::device_materials` lays the host's; `data`: read as numbers.
/// `SceneRender`, `SceneDepth`.
pub(crate) static SCENE_TEXELS: OpSpec = OpSpec {
    name: "scene_texels",
    template: Template::Pointwise,
    body: include_str!("ops/scene_texels.wgsl"),
    fields: &[field("at", FieldKind::U32), field("data", FieldKind::U32)],
    parity: ParityClass::Pointwise,
};

/// A level of a texture in a scene's materials halved into the next
/// (`FastPath::MipTextures`), in place. `SceneRender`.
pub(crate) static SCENE_MIPS: OpSpec = OpSpec {
    name: "scene_mips",
    template: Template::Pointwise,
    body: include_str!("ops/scene_mips.wgsl"),
    fields: &[
        field("from", FieldKind::U32),
        field("to", FieldKind::U32),
        field("width", FieldKind::U32),
        field("height", FieldKind::U32),
        field("stride", FieldKind::U32),
    ],
    parity: ParityClass::Pointwise,
};

/// Which blocks of a picture's texels hold any alpha, in a scene's materials.
/// `SceneRender`.
pub(crate) static SCENE_CLEAR: OpSpec = OpSpec {
    name: "scene_clear",
    template: Template::Pointwise,
    body: include_str!("ops/scene_clear.wgsl"),
    fields: &[field("at", FieldKind::U32)],
    parity: ParityClass::Pointwise,
};

/// A shadow map's texels that no caster reaches, in the scratch
/// (`raster::covered`). `SceneRender`.
pub(crate) static SCENE_FILL: OpSpec = OpSpec {
    name: "scene_fill",
    template: Template::Pointwise,
    body: include_str!("ops/scene_fill.wgsl"),
    fields: &[
        field("first", FieldKind::U32),
        field("size", FieldKind::U32),
        field("x0", FieldKind::U32),
        field("y0", FieldKind::U32),
        field("x1", FieldKind::U32),
        field("y1", FieldKind::U32),
        field("empty", FieldKind::F32),
    ],
    parity: ParityClass::Exact,
};

/// A drawn scene as an image: divided by its alpha when premultiplied, times
/// the exposure, its peak counted. `SceneRender`.
pub(crate) static SCENE_RESOLVE: OpSpec = OpSpec {
    name: "scene_resolve",
    template: Template::Pointwise,
    body: include_str!("ops/scene_resolve.wgsl"),
    fields: &[
        field("premultiplied", FieldKind::U32),
        field("gain", FieldKind::F32),
        field("opacity", FieldKind::F32),
    ],
    parity: ParityClass::Pointwise,
};

/// Every spec of the graph family; each compiles as its own module.
pub(crate) static GRAPH_SPECS: [&OpSpec; 87] = [
    &CUT,
    &MOVED,
    &PATCH,
    &TURN,
    &SET_ALPHA,
    &SOLID,
    &COMPOSITE,
    &BACKDROP_MIX,
    &WEIGHTED_SUM,
    &PLANE_ALGEBRA,
    &TO_PLANE,
    &MASK_GRADIENT,
    &POLYGON,
    &VECTOR,
    &RAMP,
    &FEATHER,
    &GAUSSIAN,
    &FRAME_INGEST,
    &FRAME_UNPACK,
    &FRAME_EGRESS,
    &FRAME_PACK,
    &CHECK,
    &PLACE,
    &STAMPS,
    &PATHS,
    &LIQUIFY,
    &WARP_GRID,
    &MESH_WARP,
    &DISPLACEMENT,
    &CORNER_PIN,
    &PLANE_OFFSET,
    &FRAMING,
    &RESAMPLE,
    &HEADROOM_PLANE,
    &RAW_SCALE,
    &RAW_BALANCE,
    &RAW_OPPOSED,
    &RAW_DIFFUSED,
    &RAW_PPG,
    &RAW_AHD,
    &RAW_DIFFERENCE,
    &RAW_MEDIAN,
    &RAW_MARKESTEIJN,
    &RAW_CELLS,
    &RAW_FINISH,
    &GREY,
    &EXTREME,
    &DISC,
    &BAND,
    &BEVEL,
    &KEYER,
    &TEMPORAL_DENOISE,
    &MERGE_HDR,
    &FOCUS_STACK,
    &FRACTAL_NOISE,
    &GLITCH,
    &LIGHT_RAYS,
    &LENS_FLARE,
    &BLUR_IMAGE,
    &GLOW,
    &KEYED,
    &EDGE,
    &STROKES,
    &GUIDED,
    &FLOW,
    &PAINT,
    &LIVE,
    &WIPE,
    &TILE_IMAGE,
    &DEEP_FLATTEN,
    &GLYPH_LAYERS,
    &LAYER_MIX,
    &LENS,
    &LENS_GAIN,
    &RETOUCH,
    &LAY,
    &SCENE,
    &SCENE_EXPAND,
    &SCENE_POINTS,
    &SCENE_RECORDS,
    &SCENE_RESOLVE,
    &SCENE_TEXELS,
    &SCENE_CLEAR,
    &SCENE_FILL,
    &SCENE_MIPS,
    &BOXES,
    &SVG_FILTER,
];

/// The words before a chain's records: the pixel count, the records, 1 when
/// it starts from another picture (`frame`) than the one it writes, 1 when
/// that picture's alpha is copied with it.
pub(crate) const CHAIN_HEADER: u32 = 4;
/// The words before a record's own: its kernel's code (its place in
/// [`Kernel::ALL`]), how many words are its own, its program's tally.
pub(crate) const RECORD_HEADER: u32 = 3;

/// The chain's entry point: a pixel read once, every record run on it in
/// order through the table of `kernels`' pixel kernels, the pixel written once.
fn chain_entry(kernels: u128) -> String {
    let cases: String = Kernel::ALL
        .iter()
        .filter(|k| matches!(k.way(), Way::Pixel(_)) && kernels & k.bit() != 0)
        .map(|k| format!("            case {}u: {{ {}(i); }}\n", k.index(), k.name()))
        .collect();
    format!(
        "
@compute @workgroup_size(256)
fn chain(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {{
    let i = pixel_index(gid, groups);
    let n = p[0];
    if (i >= n) {{
        return;
    }}
    let o = i * 3u;
    if (p[2] == 1u) {{
        pixel = bitcast<vec3<f32>>(vec3<u32>(frame[o], frame[o + 1u], frame[o + 2u]));
        if (p[3] == 1u) {{
            px[n * 3u + i] = bitcast<f32>(frame[n * 3u + i]);
        }}
    }} else {{
        pixel = vec3<f32>(px[o], px[o + 1u], px[o + 2u]);
    }}
    var at = {CHAIN_HEADER}u;
    for (var k = 0u; k < p[1]; k++) {{
        op_at = at + {RECORD_HEADER}u;
        tally = p[at + 2u];
        switch p[at] {{
{cases}            default: {{}}
        }}
        at = op_at + p[at + 1u];
    }}
    px[o] = pixel.x;
    px[o + 1u] = pixel.y;
    px[o + 2u] = pixel.z;
}}
"
    )
}

/// The grade module's WGSL: the prelude of the CPU's constants, the shared
/// helpers, the grade family's bindings, every grade spec's accessors and
/// body, the guard, Dehaze, the local Laplacian and the ops that read past a
/// pixel (whose words their own planners pack: `dehaze.rs`, `laplacian.rs`,
/// `spatial.rs`), then the chain that runs the
/// pixel kernels of `kernels` ([`Kernel::bit`]).
pub(crate) fn grade_module(kernels: u128) -> String {
    let mut s = String::from(include_str!("prelude.wgsl"));
    s.push_str(include_str!("common.wgsl"));
    s.push_str(include_str!("grade.wgsl"));
    for spec in GRADE_SPECS {
        s.push_str(&spec.accessors());
        s.push_str(spec.body);
    }
    s.push_str(include_str!("ds.wgsl"));
    s.push_str(include_str!("guard.wgsl"));
    s.push_str(include_str!("master.wgsl"));
    s.push_str(include_str!("effects.wgsl"));
    s.push_str(include_str!("lut.wgsl"));
    s.push_str(include_str!("dehaze.wgsl"));
    s.push_str(include_str!("laplacian.wgsl"));
    s.push_str(include_str!("spatial.wgsl"));
    s.push_str(include_str!("smoothing.wgsl"));
    s.push_str(&chain_entry(kernels));
    s
}

/// One graph spec's module: the prelude, the shared helpers, the graph
/// family's bindings and accessors (`graph.wgsl`), the spec's field
/// accessors, its body, then its template's entry points.
pub(crate) fn graph_module(spec: &OpSpec, build: Build) -> String {
    let mut s = format!(
        "const WHOLE: bool = {};\nconst BLENDS: bool = {};\n\
         const TEXTURES: bool = {};\nconst EFFECTS: bool = {};\n\
         const BLENDED: bool = {};\nconst FILLS: bool = {};\nconst FAST: bool = {};\n\
         const DEPTH_ONLY: bool = {};\n",
        matches!(build, Build::Whole | Build::FastWhole),
        !matches!(build, Build::Plain | Build::Fills),
        !matches!(
            build,
            Build::Untextured
                | Build::SolidUntextured
                | Build::Bare
                | Build::FastUntextured
                | Build::FastSolidUntextured
                | Build::FastBare
        ),
        !matches!(build, Build::Bare | Build::FastBare | Build::Depth),
        !matches!(
            build,
            Build::Depth
                | Build::SolidLean
                | Build::SolidUntextured
                | Build::Bare
                | Build::FastSolidLean
                | Build::FastSolidUntextured
                | Build::FastBare
        ),
        build == Build::Fills,
        build.fast(),
        build == Build::Depth
    );
    s.push_str(include_str!("prelude.wgsl"));
    s.push_str(include_str!("common.wgsl"));
    s.push_str(include_str!("graph.wgsl"));
    s.push_str(&spec.accessors());
    s.push_str(spec.body);
    s.push_str(spec.template.source());
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window's eight-bit pixels take the short build; a frame of more bytes a
    /// sample, or of planes, the whole one.
    #[test]
    fn a_windows_pixels_take_the_short_build() {
        let bgra = [[0, 4, 2, 4], [0, 4, 1, 4], [0, 4, 0, 4], [0, 4, 3, 4]];
        let apart = [[0, 1, 0, 1], [4, 1, 0, 1], [8, 1, 0, 1], [0; 4]];
        for (size, planes, want) in [
            (1, bgra, Build::Bytes),
            (2, bgra, Build::Whole),
            (1, apart, Build::Whole),
        ] {
            let words: Vec<u32> = FRAME_PACK
                .template
                .fields()
                .iter()
                .chain(FRAME_PACK.fields)
                .flat_map(|f| match f.name {
                    "size" => vec![size],
                    "planes" => planes.as_flattened().to_vec(),
                    _ => vec![0; f.kind.words() as usize],
                })
                .collect();
            assert_eq!(FRAME_PACK.build(&words), want, "{size} {planes:?}");
        }
    }

    /// A scene's dispatch takes the least build that holds what its words state.
    #[test]
    fn a_scenes_words_choose_its_build() {
        let cases: [(&[&str], Build); 19] = [
            (&[], Build::Bare),
            (&["effects"], Build::SolidUntextured),
            (&["blended"], Build::Untextured),
            (&["effects", "blended"], Build::Untextured),
            (&["textured"], Build::SolidLean),
            (&["textured", "effects"], Build::SolidLean),
            (&["textured", "blended"], Build::Lean),
            (&["wide"], Build::Whole),
            (&["samples"], Build::Whole),
            (&["samples", "textured", "effects"], Build::Whole),
            (&["fast"], Build::FastBare),
            (&["fast", "effects"], Build::FastSolidUntextured),
            (&["fast", "blended"], Build::FastUntextured),
            (&["fast", "textured"], Build::FastSolidLean),
            (&["fast", "textured", "blended"], Build::FastLean),
            // A stated `mode` is 1: a depth.
            (&["mode"], Build::Depth),
            (&["mode", "textured", "effects", "samples"], Build::Depth),
            (&["mode", "wide"], Build::Whole),
            (&["mode", "fast"], Build::FastBare),
        ];
        for (stated, want) in cases {
            let words: Vec<u32> = SCENE
                .template
                .fields()
                .iter()
                .chain(SCENE.fields)
                .flat_map(|f| {
                    let word = u32::from(stated.contains(&f.name));
                    std::iter::repeat_n(word, f.kind.words() as usize)
                })
                .collect();
            assert_eq!(SCENE.build(&words), want, "{stated:?}");
        }
    }
}
