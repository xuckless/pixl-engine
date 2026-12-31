//! What the segmenting calls share: the frame shown to a model's grid, and a
//! model's answer brought back to the frame as a coverage plane.
//!
//! [`show`] decodes, orients and lens-corrects the source as `convert` does,
//! moves it into the model's space and onto the grid exactly as the request
//! describes. [`part_of`] and [`plane_to_frame`] take one plane of an answer
//! through its activation, cut it to the grid pixels the frame covers, and
//! bring it to the frame's resolution — resampled, or guided by the frame's
//! own luminance — as a 16-bit greyscale PNG, at the frame's size or at a
//! smaller one of the same aspect (`segment::plane_size`). `segment` and the
//! prompt calls run these and differ only in the model between them.

use super::grid::{Geometry, geometry};
use super::port::{ElementType, Tensor};
use super::runtime::{LoadedModel, element_of, names, stage};
use super::segment::{
    Activation, GridRect, InputScale, PlanePng, PlaneSource, PlaneUpsample, SegmentFit, SegmentSize,
};
use super::{ModelSpace, TensorLayout, TensorSpec};
use crate::analysis_frame::LinearFrame;
use crate::cancel::Cancel;
use crate::color::apply;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::request::{Depth, Resampler};
use crate::{par, resize};

/// BT.709 luma of interleaved RGB.
pub(crate) fn luma(rgb: &[f32], threads: usize) -> Vec<f32> {
    let mut out = vec![0f32; rgb.len() / 3];
    par::for_each_run(&mut out, 1, threads, |first, run| {
        for (k, o) in run.iter_mut().enumerate() {
            let p = &rgb[(first + k) * 3..][..3];
            *o = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        }
    });
    out
}

/// Clamp into `0..=1`, counting what moved by more than the tolerance
/// (NaN counts, and becomes 0).
pub(crate) fn clamp_counted(buf: &mut [f32], threads: usize) -> u64 {
    apply::clamp_unit(buf, threads)
}

/// How the frame is shown to the model: its space, the grid and the fit,
/// the kernel and the per-image scaling. `field` names the model's
/// description in a refusal (`"segmenter"`, `"encoder"`).
pub(crate) struct GridIn<'a> {
    pub model_space: ModelSpace,
    pub scale: InputScale,
    pub size: SegmentSize,
    pub fit: SegmentFit,
    pub resampler: Resampler,
    pub field: &'a str,
}

/// The luminance a guided upsample follows: the shown rectangle's own at
/// full resolution (the whole frame's, or a region's), and on the grid's
/// content what the model was shown.
pub(crate) struct Guide {
    pub full: Vec<f32>,
    pub low: Vec<f32>,
}

/// The frame as the model is shown it.
pub(crate) struct Shown {
    /// Interleaved RGB on the grid, `gw × gh`, after the scaling and the
    /// letterbox; the tensor's mean and std are still to come.
    pub grid: Vec<f32>,
    pub geo: Geometry,
    /// The oriented (and lens-corrected) frame's size.
    pub frame: (u32, u32),
    /// A lens correction changed the frame's pixels.
    pub lens_applied: bool,
    /// The model's space, described.
    pub space: String,
    pub input_clipped: u64,
    pub input_divisor: Option<f32>,
    pub grey: bool,
    pub decode_ms: u64,
    /// Made when asked for.
    pub guide: Option<Guide>,
    /// The whole frame in the model's space, interleaved RGB in its range
    /// (`0..=1`; `−1..=1` under `ModelSpace::PixlRgb`), kept when asked for
    /// (`faces` reads its landmark crops from it).
    pub kept: Option<Vec<f32>>,
    /// The rectangle of the frame shown to the grid, `(x, y, width, height)`
    /// in frame pixels: the whole frame, or the request's region.
    pub shown_rect: (u32, u32, u32, u32),
}

/// Show `frame` to the grid exactly as `g` describes; with `guide`, keep
/// the luminance a guided upsample needs.
pub(crate) fn show(
    frame: LinearFrame,
    g: GridIn,
    guide: bool,
    limits: Option<&crate::limits::Limits>,
    threads: usize,
    cancel: Cancel,
) -> Result<Shown, PixlError> {
    show_with(frame, g, guide, None, false, limits, threads, cancel)
}

/// [`show`], and two things `faces` needs: only `region` of the frame
/// (`(x, y, width, height)` in frame pixels, refused by `region` when it
/// does not lie inside the frame) is shown to the grid, and with `keep`
/// the whole frame in the model's space is kept beside the grid. With a
/// region, a guide's full-resolution luminance is the region's own
/// (`width × height`), what `segment`'s region needs (OBS-6). A region that
/// is the whole frame is shown exactly as no region is. `cancel` is checked
/// after the move into the model's space (stage `decode`).
#[expect(clippy::too_many_arguments)]
pub(crate) fn show_with(
    frame: LinearFrame,
    g: GridIn,
    guide: bool,
    region: Option<(u32, u32, u32, u32)>,
    keep: bool,
    limits: Option<&crate::limits::Limits>,
    threads: usize,
    cancel: Cancel,
) -> Result<Shown, PixlError> {
    let cap = Cap::new(limits, "source");
    let (fw, fh) = (frame.width, frame.height);
    let colour_ch = frame.channels;
    let grey = colour_ch == 1;
    let grey_to_rgb = |v: Vec<f32>| -> Vec<f32> {
        if grey {
            v.iter().flat_map(|&g| [g, g, g]).collect()
        } else {
            v
        }
    };
    // Into the model's space, from the frame's linear light. A `PixlRgb`
    // model is shown the working space's linear samples through its curve:
    // encoded here, whole, before the grid's kernel.
    let curve = g.model_space.curve();
    let mut rgb = match g.model_space {
        ModelSpace::Srgb => grey_to_rgb(frame.srgb(threads)?),
        ModelSpace::PixlRgb { .. } => grey_to_rgb(frame.samples.clone()),
    };
    let space = g.model_space.describe();
    let (lens_applied, decode_ms) = (frame.lens_applied, frame.decode_ms);
    drop(frame);
    cancel.check("decode")?;
    let mut input_clipped = match &curve {
        Some(c) => c.encode_counted(&mut rgb, threads),
        None => clamp_counted(&mut rgb, threads),
    };
    // Onto the grid: the whole frame, or the region of it.
    let rect = match region {
        None => (0, 0, fw, fh),
        Some((x, y, w, h)) => {
            if w == 0
                || h == 0
                || u64::from(x) + u64::from(w) > u64::from(fw)
                || u64::from(y) + u64::from(h) > u64::from(fh)
            {
                return Err(PixlError::invalid(
                    "region",
                    format!(
                        "{w}×{h} at ({x}, {y}) does not lie inside the {fw}×{fh} frame (oriented, lens-corrected)"
                    ),
                ));
            }
            (x, y, w, h)
        }
    };
    // The guide's full-resolution luminance: of the frame, or of the
    // region's own pixels.
    // A region that is the whole frame is the whole frame, bit for bit.
    let whole = rect == (0, 0, fw, fh);
    let guide_full = guide.then(|| {
        if whole {
            luma(&rgb, threads)
        } else {
            luma(&cut_rect(&rgb, fw, rect), threads)
        }
    });
    let geo = geometry(g.size, g.fit, rect.2, rect.3);
    let size_field = format!("{}.size", g.field);
    cap.at(&size_field)
        .check(u64::from(geo.gw), u64::from(geo.gh))?;
    let c = geo.content;
    let (mut shown, kept) = if whole && !keep {
        (
            resize::resize_f32(rgb, fw, fh, 3, c.width, c.height, g.resampler, threads)?,
            None,
        )
    } else {
        let (x, y, w, h) = rect;
        let cut = if (w, h) == (c.width, c.height) {
            // The rectangle at its own size: its pixels, copied.
            cut_rect(&rgb, fw, rect)
        } else {
            resize::resize_f32_rect(
                &rgb,
                fw,
                fh,
                3,
                (f64::from(x), f64::from(y), f64::from(w), f64::from(h)),
                c.width,
                c.height,
                g.resampler,
            )?
        };
        (cut, keep.then_some(rgb))
    };
    input_clipped += match &curve {
        Some(_) => apply::clamp_into(&mut shown, g.model_space.range(), threads),
        None => clamp_counted(&mut shown, threads),
    };
    let guide_low = guide.then(|| luma(&shown, threads));
    let input_divisor = match g.scale {
        InputScale::Unit => None,
        InputScale::ImageMax => {
            let max = shown.iter().copied().fold(0f32, f32::max);
            (max > 0.0).then(|| {
                par::for_each_run(&mut shown, 1, threads, |_, run| {
                    for v in run.iter_mut() {
                        *v /= max;
                    }
                });
                max
            })
        }
    };
    let grid = match g.fit {
        SegmentFit::Stretch => shown,
        SegmentFit::Letterbox { fill, .. } => {
            let (gw, cw) = (geo.gw as usize, c.width as usize);
            let mut grid: Vec<f32> =
                std::iter::repeat_n([fill.r, fill.g, fill.b], gw * geo.gh as usize)
                    .flatten()
                    .collect();
            for (row, src) in shown.chunks_exact(cw * 3).enumerate() {
                let at = ((c.y as usize + row) * gw + c.x as usize) * 3;
                grid[at..at + cw * 3].copy_from_slice(src);
            }
            grid
        }
    };
    Ok(Shown {
        grid,
        geo,
        frame: (fw, fh),
        lens_applied,
        space,
        input_clipped,
        input_divisor,
        grey,
        decode_ms,
        guide: guide_full
            .zip(guide_low)
            .map(|(full, low)| Guide { full, low }),
        kept,
        shown_rect: rect,
    })
}

/// The pixels of `(x, y, w, h)` of an interleaved RGB frame `fw` wide,
/// copied row by row.
pub(crate) fn cut_rect(rgb: &[f32], fw: u32, (x, y, w, h): (u32, u32, u32, u32)) -> Vec<f32> {
    let mut cut = Vec::with_capacity(w as usize * h as usize * 3);
    for row in y..y + h {
        let at = (row as usize * fw as usize + x as usize) * 3;
        cut.extend_from_slice(&rgb[at..at + w as usize * 3]);
    }
    cut
}

/// The image input against its description: the named input, rank 4, batch
/// one, three channels on the declared axis, the declared element type,
/// spatial dimensions the grid can feed. With `alone`, the model takes no
/// other input. `field` names the model's description.
pub(crate) fn check_image_input(
    session: &LoadedModel,
    input: &TensorSpec,
    geo: Geometry,
    field: &str,
    alone: &str,
) -> Result<(), PixlError> {
    let inputs = session.inputs();
    let Some(tin) = inputs.iter().find(|i| i.name == input.name) else {
        return Err(PixlError::invalid(
            &format!("{field}.input.name"),
            format!(
                "the model has no input `{}`; its inputs are {}",
                input.name,
                names(inputs)
            ),
        ));
    };
    if inputs.len() > 1 {
        return Err(PixlError::invalid(
            &format!("{field}.input.name"),
            format!(
                "{alone}, and this model also takes other inputs; its inputs are {}",
                names(inputs)
            ),
        ));
    }
    let declared = &tin.element;
    if *declared != element_of(input.element) {
        return Err(PixlError::invalid(
            &format!("{field}.input.element"),
            format!(
                "`{}` is {declared:?} in the model, not {:?}",
                input.name, input.element
            ),
        ));
    }
    let dims = tin.dims();
    if dims.len() != 4 || !matches!(dims[0], 1 | -1) {
        return Err(stage(
            "inspect-model",
            format!(
                "`{}` is shaped {dims:?}; an image model takes a batch of one, rank 4",
                input.name
            ),
        ));
    }
    let (c, (hy, wx)) = match input.layout {
        TensorLayout::Nchw => (1, (2, 3)),
        TensorLayout::Nhwc => (3, (1, 2)),
    };
    // A dynamic channel axis is fine unless the other layout's channel
    // axis holds exactly the three: then the layout is the other one.
    let other = if c == 1 { 3 } else { 1 };
    if dims[c] != 3 && (dims[c] != -1 || dims[other] == 3) {
        return Err(PixlError::invalid(
            &format!("{field}.input.layout"),
            format!(
                "`{}` is shaped {dims:?}: its channel axis under {:?} holds {}, not the 3 colour channels",
                input.name, input.layout, dims[c]
            ),
        ));
    }
    let (mh, mw) = (dims[hy], dims[wx]);
    let fits = |d: i64, g: u32| d == -1 || d == g as i64;
    if !fits(mh, geo.gh) || !fits(mw, geo.gw) {
        return Err(PixlError::invalid(
            &format!("{field}.size"),
            format!(
                "the model takes {}×{}, and the request shows it {}×{}; describe it with SegmentSize::Fixed {{ width: {mw}, height: {mh} }}",
                if mw < 0 {
                    "any".to_string()
                } else {
                    mw.to_string()
                },
                if mh < 0 {
                    "any".to_string()
                } else {
                    mh.to_string()
                },
                geo.gw,
                geo.gh
            ),
        ));
    }
    Ok(())
}

/// That an output named `name` exists and is `f32` or `f16`; `field` names
/// where the request names it.
pub(crate) fn check_float_output(
    session: &LoadedModel,
    name: &str,
    field: &str,
) -> Result<(), PixlError> {
    let outputs = session.outputs();
    let Some(t) = outputs.iter().find(|x| x.name == name) else {
        return Err(PixlError::invalid(
            field,
            format!(
                "the model has no output `{name}`; its outputs are {}",
                names(outputs)
            ),
        ));
    };
    if !matches!(t.element, ElementType::F32 | ElementType::F16) {
        return Err(stage(
            "inspect-model",
            format!(
                "`{name}` is {:?}; PIXL reads f32 and f16 tensors",
                t.element
            ),
        ));
    }
    Ok(())
}

/// One output tensor, read: `c` planes of `w × h`, planar.
pub(crate) struct Answer {
    pub c: usize,
    pub w: usize,
    pub h: usize,
    pub planar: Vec<f32>,
}

/// One of a model's answers as the planes `source` names; `field` is the
/// source's.
pub(crate) fn read_answer(
    answered: Tensor<'static>,
    source: &PlaneSource,
    field: &str,
) -> Result<Answer, PixlError> {
    let (dims, data) = answered.into_floats()?;
    // A rank-3 `[1, H, W]` answer (Depth Anything's `predicted_depth`) is
    // one plane, whichever layout is named: it has no class axis to place.
    let rank3 = dims.len() == 3;
    if !(dims.len() == 4 || rank3) || dims[0] != 1 || dims.iter().any(|&d| d < 1) {
        return Err(stage(
            "run",
            format!(
                "`{}` is shaped {dims:?}; planes come from a batch of one, rank 4 (or one plane, rank 3)",
                source.tensor
            ),
        ));
    }
    let (c, h, w) = match (rank3, source.layout) {
        (true, _) => (1, dims[1], dims[2]),
        (false, TensorLayout::Nchw) => (dims[1], dims[2], dims[3]),
        (false, TensorLayout::Nhwc) => (dims[3], dims[1], dims[2]),
    };
    let (c, h, w) = (c as usize, h as usize, w as usize);
    if data.len() != c * h * w {
        return Err(stage(
            "run",
            format!("`{}` is shorter than its shape claims", source.tensor),
        ));
    }
    if let Some((j, k)) = source.planes.iter().enumerate().find_map(|(j, p)| {
        p.indices
            .iter()
            .find(|&&k| k as usize >= c)
            .map(|&k| (j, k))
    }) {
        return Err(PixlError::invalid(
            &format!("{field}.planes[{j}].indices"),
            format!(
                "`{}` has {c} plane(s) on its class axis ({dims:?}, {:?}); there is no plane {}",
                source.tensor, source.layout, k
            ),
        ));
    }
    let planar = match source.layout {
        TensorLayout::Nchw => data,
        TensorLayout::Nhwc => {
            let n = w * h;
            let mut out = vec![0f32; c * n];
            for (i, px) in data.chunks_exact(c).enumerate() {
                for (k, &v) in px.iter().enumerate() {
                    out[k * n + i] = v;
                }
            }
            out
        }
    };
    finite_answer(&source.tensor, &planar)?;
    Ok(Answer { c, w, h, planar })
}

/// A model's answer must be numbers (Pass 98): an infinite logit made a
/// softmax NaN, and a NaN score lost every comparison silently.
pub(crate) fn finite_answer(tensor: &str, values: &[f32]) -> Result<(), PixlError> {
    match values.iter().position(|v| !v.is_finite()) {
        None => Ok(()),
        Some(i) => Err(stage(
            "run",
            format!("`{tensor}` answered {} at index {i}", values[i]),
        )),
    }
}

/// The grid pixels the frame covers, on an output grid of `w × h`
/// standing for an input grid of `gw × gh`: whole pixels, half-open.
fn covered(rect: (f64, f64, f64, f64), w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (x, y, rw, rh) = rect;
    let x0 = (x.floor() as usize).min(w - 1);
    let y0 = (y.floor() as usize).min(h - 1);
    let x1 = ((x + rw).ceil() as usize).clamp(x0 + 1, w);
    let y1 = ((y + rh).ceil() as usize).clamp(y0 + 1, h);
    (x0, y0, x1, y1)
}

/// The covered pixels of a `w`-wide plane, cut out, with `rect` in their
/// coordinates: a kernel resampling the frame's part of the plane then
/// reaches past its edge only into the frame's own edge pixels (clamped
/// there), never into the letterbox.
fn cut(
    plane: &[f32],
    w: usize,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    rect: (f64, f64, f64, f64),
) -> (Vec<f32>, u32, u32, (f64, f64, f64, f64)) {
    let mut out = Vec::with_capacity((x1 - x0) * (y1 - y0));
    for y in y0..y1 {
        out.extend_from_slice(&plane[y * w + x0..y * w + x1]);
    }
    (
        out,
        (x1 - x0) as u32,
        (y1 - y0) as u32,
        (rect.0 - x0 as f64, rect.1 - y0 as f64, rect.2, rect.3),
    )
}

/// Plane `k` of `answer` with `activation` applied, and the raw extremes
/// over the covered pixels.
fn activate(
    answer: &Answer,
    k: usize,
    activation: Activation,
    cover: (usize, usize, usize, usize),
) -> (Vec<f32>, f32, f32) {
    let n = answer.w * answer.h;
    let plane = &answer.planar[k * n..(k + 1) * n];
    let (x0, y0, x1, y1) = cover;
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for y in y0..y1 {
        for &v in &plane[y * answer.w + x0..y * answer.w + x1] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let out = match activation {
        Activation::None => plane.to_vec(),
        Activation::Sigmoid => plane.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect(),
        Activation::Softmax => (0..n)
            .map(|i| {
                let m = (0..answer.c)
                    .map(|c| answer.planar[c * n + i])
                    .fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = (0..answer.c)
                    .map(|c| (answer.planar[c * n + i] - m).exp())
                    .sum();
                (plane[i] - m).exp() / sum
            })
            .collect(),
        Activation::MinMax => {
            let span = hi - lo;
            plane
                .iter()
                .map(|&v| if span > 0.0 { (v - lo) / span } else { 0.0 })
                .collect()
        }
    };
    (out, lo, hi)
}

/// One plane of an answer, activated and cut to the grid pixels the frame
/// covers, with the frame's rectangle in the cut's own coordinates.
pub(crate) struct Part {
    plane: Vec<f32>,
    w: u32,
    h: u32,
    within: (f64, f64, f64, f64),
    pub raw_min: f32,
    pub raw_max: f32,
}

/// Planes `ks` of `answer`, each through the activation and summed in the
/// order given (one plane is that plane exactly), which covers the same
/// field as the input grid `gw × gh` with the frame at `content`. The raw
/// range is over every named plane.
pub(crate) fn part_of(
    answer: &Answer,
    ks: &[usize],
    activation: Activation,
    (gw, gh): (u32, u32),
    content: GridRect,
) -> Part {
    let (sx, sy) = (answer.w as f64 / gw as f64, answer.h as f64 / gh as f64);
    let rect = (
        content.x as f64 * sx,
        content.y as f64 * sy,
        content.width as f64 * sx,
        content.height as f64 * sy,
    );
    let cover = covered(rect, answer.w, answer.h);
    let (mut plane, mut raw_min, mut raw_max) = activate(answer, ks[0], activation, cover);
    for &k in &ks[1..] {
        let (more, lo, hi) = activate(answer, k, activation, cover);
        for (p, m) in plane.iter_mut().zip(more) {
            *p += m;
        }
        raw_min = raw_min.min(lo);
        raw_max = raw_max.max(hi);
    }
    let (plane, w, h, within) = cut(&plane, answer.w, cover, rect);
    Part {
        plane,
        w,
        h,
        within,
        raw_min,
        raw_max,
    }
}

/// The frame's full-resolution luminance a guided upsample multiplies by:
/// as computed, or as an embedding keeps it (`v / 65535`).
#[derive(Clone, Copy)]
pub(crate) enum FullLuma<'a> {
    F32(&'a [f32]),
    U16(&'a [u16]),
}

/// The frame's luminance at a smaller plane's size: `y` (`fw × fh`) resized
/// with the bilinear kernel, which `fast_image_resize` widens by the
/// reduction, so every frame pixel contributes. Bit-identical at any thread
/// count (`resize_f32`).
pub(crate) fn luma_at(
    y: FullLuma,
    (fw, fh): (u32, u32),
    (pw, ph): (u32, u32),
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let y = match y {
        FullLuma::F32(y) => y.to_vec(),
        FullLuma::U16(y) => {
            let mut out = vec![0f32; y.len()];
            par::for_each_run(&mut out, 1, threads, |first, run| {
                for (k, o) in run.iter_mut().enumerate() {
                    *o = y[first + k] as f32 / 65535.0;
                }
            });
            out
        }
    };
    resize::resize_f32(y, fw, fh, 1, pw, ph, Resampler::Bilinear, threads)
}

/// The two luminances a guided upsample follows: `full` at the plane's size
/// (the frame's own, or [`luma_at`] it), `low` on the grid's content.
#[derive(Clone, Copy)]
pub(crate) struct GuideRef<'a> {
    pub full: FullLuma<'a>,
    pub low: &'a [f32],
}

/// A plane at the frame's resolution, as the reports give it.
pub(crate) struct PlaneOut {
    pub png: Vec<u8>,
    pub coverage: f64,
    pub clamped: u64,
    pub bounds: Option<MaskBounds>,
}

/// `part` brought to `plane` (`frame`, or a smaller size of its aspect —
/// the guide's `full` is at that size), clamped into `0..=1` (counted),
/// refined when asked (the method and the picture it reads, interleaved RGB
/// at the plane's size; Pass 127b), measured and encoded; its bounds at
/// `bounds_at` when asked, in frame pixels.
#[expect(clippy::too_many_arguments)]
pub(crate) fn plane_to_frame(
    part: Part,
    upsample: PlaneUpsample,
    guide: Option<GuideRef>,
    refine: Option<(&crate::color::mask::Refine, &[f32])>,
    c: GridRect,
    frame: (u32, u32),
    plane: (u32, u32),
    png: PlanePng,
    bounds_at: Option<f32>,
    threads: usize,
) -> Result<PlaneOut, PixlError> {
    let (full, clamped) = plane_samples(part, upsample, guide, refine, c, plane, threads)?;
    finish_plane(full, clamped, frame, plane, png, bounds_at, threads)
}

/// `part` brought to `pw × ph` (the guide's `full` at that size), clamped
/// into `0..=1` (counted) and refined when asked: the samples, before they
/// are measured and encoded, and how many were clamped.
pub(crate) fn plane_samples(
    part: Part,
    upsample: PlaneUpsample,
    guide: Option<GuideRef>,
    refine: Option<(&crate::color::mask::Refine, &[f32])>,
    c: GridRect,
    (pw, ph): (u32, u32),
    threads: usize,
) -> Result<(Vec<f32>, u64), PixlError> {
    let Part {
        plane: part,
        w: cut_w,
        h: cut_h,
        within,
        ..
    } = part;
    let mut full = match (upsample, guide) {
        (PlaneUpsample::Resample { kernel }, _) => {
            resize::resize_f32_rect(&part, cut_w, cut_h, 1, within, pw, ph, kernel)?
        }
        (PlaneUpsample::Guided { radius, epsilon }, Some(guide)) => {
            let (cw, ch) = (c.width as usize, c.height as usize);
            let r = (radius as f64 * cw.min(ch) as f64).round() as usize;
            if r == 0 {
                return Err(PixlError::invalid(
                    "upsample.radius",
                    format!(
                        "{radius} of the grid content's shorter side ({} px) is less than one grid pixel; use at least {:.4}",
                        cw.min(ch),
                        0.5 / cw.min(ch) as f64
                    ),
                ));
            }
            // The plane on the content's own grid, where the guide the
            // model was shown lives.
            let low = resize::resize_f32_rect(
                &part,
                cut_w,
                cut_h,
                1,
                within,
                c.width,
                c.height,
                Resampler::Bilinear,
            )?;
            let (a, b) = crate::color::detail::guided_coefficients(
                guide.low, &low, cw, ch, r, epsilon, threads,
            );
            let a = resize::resize_f32(
                a,
                c.width,
                c.height,
                1,
                pw,
                ph,
                Resampler::Bilinear,
                threads,
            )?;
            let mut q = resize::resize_f32(
                b,
                c.width,
                c.height,
                1,
                pw,
                ph,
                Resampler::Bilinear,
                threads,
            )?;
            match guide.full {
                FullLuma::F32(y) => par::for_each_run(&mut q, 1, threads, |first, run| {
                    for (k, o) in run.iter_mut().enumerate() {
                        *o += a[first + k] * y[first + k];
                    }
                }),
                FullLuma::U16(y) => par::for_each_run(&mut q, 1, threads, |first, run| {
                    for (k, o) in run.iter_mut().enumerate() {
                        *o += a[first + k] * (y[first + k] as f32 / 65535.0);
                    }
                }),
            }
            q
        }
        (PlaneUpsample::Guided { .. }, None) => {
            return Err(stage("upsample", "the guide planes were not made"));
        }
    };
    let clamped = clamp_counted(&mut full, threads);
    if let Some((r, colour)) = refine {
        crate::color::mask_run::refine_plane(
            &mut full,
            colour,
            [0.2126, 0.7152, 0.0722],
            (pw as usize, ph as usize),
            (0, 0),
            (pw, ph),
            r,
            threads,
        );
    }
    Ok((full, clamped))
}

/// A plane's samples at `pw × ph` (`frame`, or a smaller size of its
/// aspect) measured and encoded: the coverage, the bounds at `bounds_at`
/// in frame pixels, the PNG.
pub(crate) fn finish_plane(
    full: Vec<f32>,
    clamped: u64,
    frame: (u32, u32),
    (pw, ph): (u32, u32),
    png: PlanePng,
    bounds_at: Option<f32>,
    threads: usize,
) -> Result<PlaneOut, PixlError> {
    let coverage = full.iter().map(|&v| v as f64).sum::<f64>() / full.len() as f64;
    let bounds = bounds_at
        .and_then(|t| bounds(&full, pw, ph, t, threads))
        .map(|b| in_frame(b, frame, (pw, ph)));
    let png = encode_plane(&full, pw, ph, png, threads)?;
    Ok(PlaneOut {
        png,
        coverage,
        clamped,
        bounds,
    })
}

/// A rectangle of a `pw × ph` plane as the frame pixels its pixels cover:
/// edges `⌊x · fw / pw⌋` and `⌈(x + width) · fw / pw⌉`, likewise down, in
/// exact integers — every frame pixel under a selected plane pixel is
/// inside, and at the frame's own size it is the rectangle itself.
fn in_frame(b: MaskBounds, (fw, fh): (u32, u32), (pw, ph): (u32, u32)) -> MaskBounds {
    let lo = |v: u32, f: u32, p: u32| (v as u64 * f as u64 / p as u64) as u32;
    let hi = |v: u32, f: u32, p: u32| (v as u64 * f as u64).div_ceil(p as u64) as u32;
    let (x0, y0) = (lo(b.x, fw, pw), lo(b.y, fh, ph));
    let (x1, y1) = (hi(b.x + b.width, fw, pw), hi(b.y + b.height, fh, ph));
    MaskBounds {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

/// The 16-bit code a plane value is written as.
#[inline]
fn code(v: f32) -> u16 {
    (v * 65535.0).round() as u16
}

/// The smallest rectangle holding every pixel whose written code reaches
/// `t` (`code ≥ ⌈t × 65535⌉`, in `f32` as the codes are computed), or
/// `None`. Integer minima and maxima per run of rows, so the answer is the
/// same at any thread count, and it is what a host scanning the PNG finds.
fn bounds(plane: &[f32], w: u32, h: u32, t: f32, threads: usize) -> Option<MaskBounds> {
    let at = (t * 65535.0).ceil() as u32;
    let w = w as usize;
    let runs = par::map_ranges_min(
        h as usize,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut found: Option<(usize, usize, usize, usize)> = None;
            for y in first..first + count {
                let row = &plane[y * w..(y + 1) * w];
                let Some(x0) = row.iter().position(|&v| code(v) as u32 >= at) else {
                    continue;
                };
                let x1 = row
                    .iter()
                    .rposition(|&v| code(v) as u32 >= at)
                    .unwrap_or(x0);
                found = Some(match found {
                    None => (x0, y, x1, y),
                    Some((a, b, c, _)) => (a.min(x0), b, c.max(x1), y),
                });
            }
            found
        },
    );
    runs.into_iter()
        .flatten()
        .reduce(|(a0, b0, c0, d0), (a1, b1, c1, d1)| {
            (a0.min(a1), b0.min(b1), c0.max(c1), d0.max(d1))
        })
        .map(|(x0, y0, x1, y1)| MaskBounds {
            x: x0 as u32,
            y: y0 as u32,
            width: (x1 - x0 + 1) as u32,
            height: (y1 - y0 + 1) as u32,
        })
}

/// A `0..=1` plane as a 16-bit greyscale PNG, `round(v × 65535)`.
fn encode_plane(
    plane: &[f32],
    w: u32,
    h: u32,
    png: PlanePng,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    let mut data = vec![0u8; plane.len() * 2];
    par::for_each_run(&mut data, 2, threads, |first, run| {
        for (k, px) in run.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            px.copy_from_slice(&code(plane[first + k]).to_ne_bytes());
        }
    });
    let img = Image {
        width: w,
        height: h,
        channels: 1,
        depth: Depth::Sixteen,
        data,
        meta: Meta::default(),
    };
    crate::encode::png::encode(&img, png.compression, png.filter, &Meta::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_hold_every_written_code_that_reaches_the_threshold() {
        let (w, h) = (9u32, 7u32);
        let mut plane = vec![0f32; (w * h) as usize];
        plane[(2 * w + 3) as usize] = 0.5;
        plane[(5 * w + 6) as usize] = 0.25;
        plane[(4 * w + 1) as usize] = 0.2499;
        for threads in [1, 3, 7] {
            assert_eq!(
                bounds(&plane, w, h, 0.25, threads),
                Some(MaskBounds {
                    x: 3,
                    y: 2,
                    width: 4,
                    height: 4
                })
            );
            assert_eq!(
                bounds(&plane, w, h, 0.2, threads),
                Some(MaskBounds {
                    x: 1,
                    y: 2,
                    width: 6,
                    height: 4
                })
            );
            assert_eq!(bounds(&plane, w, h, 0.75, threads), None);
        }
        // The threshold is on the written code: a value of exactly `t` is
        // written as a code that reaches `t`.
        for t in [0.25f32, 0.8, 0.1, 1.0 / 3.0, 1.0] {
            assert!(code(t) as u32 >= (t * 65535.0).ceil() as u32, "{t}");
        }
    }

    #[test]
    fn a_preview_planes_bounds_cover_the_frame_pixels_under_them() {
        let b = |x, y, width, height| MaskBounds {
            x,
            y,
            width,
            height,
        };
        // At the frame's own size the rectangle is itself.
        assert_eq!(in_frame(b(3, 4, 5, 6), (40, 30), (40, 30)), b(3, 4, 5, 6));
        // 4× smaller: plane pixel 3 is frame pixels 12..16.
        assert_eq!(
            in_frame(b(3, 4, 5, 6), (40, 40), (10, 10)),
            b(12, 16, 20, 24)
        );
        // An uneven scale (6000 → 2048): every frame pixel whose centre lies
        // under a selected plane pixel is inside the rectangle.
        let (fw, pw) = (6000u64, 2048u64);
        for x in [0u32, 1, 7, 1000, 2047] {
            let r = in_frame(b(x, 0, 1, 1), (6000, 4000), (2048, 1365));
            for f in 0..fw {
                let centre = (f as f64 + 0.5) * pw as f64 / fw as f64;
                if centre >= x as f64 && centre < x as f64 + 1.0 {
                    assert!(
                        (r.x as u64..(r.x + r.width) as u64).contains(&f),
                        "plane {x}: frame {f} outside {r:?}"
                    );
                }
            }
            assert!(r.width <= 4, "{r:?}");
        }
    }
}
