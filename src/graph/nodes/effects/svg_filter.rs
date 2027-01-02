//! `SvgFilter`: one SVG `<filter>` (Filter Effects 1) as one node: a list of
//! primitives over the filter region, each reading `source` (SourceGraphic),
//! its alpha, or an earlier step. Samples are premultiplied RGBA with sRGB
//! primaries, linear or sRGB-encoded as each step states
//! (`color-interpolation-filters`), and clamped to `0..=1` as the
//! specification clamps them: the light of the input past sRGB's range is not
//! carried through a filter. The output is linear PixlRGB, straight alpha.
//!
//! Every rectangle, length and position is in canvas pixels. A pixel is inside
//! a step's rectangle where its centre is; outside it a step is transparent
//! black. A step computes what its readers and the asked rectangle read of it
//! (the last step, the asked part of the region), each sample as the whole
//! region's has it, so a region render is the full render cut.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};

use super::svg_light::{self, Light, Lighting, Turbulence};
use crate::cancel::Cancel;
use crate::color::hdr::{Mat3, primaries_of_space};
use crate::color::{ColourSpaceRef, pixlrgb};
use crate::error::PixlError;
use crate::graph::nodes::document::plane_blur::{MAX_SIGMA, gaussian_kernel};
use crate::graph::{
    Arity, EvalCx, ImageValue, Ink, Inputs, NodeKind, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::par;
use crate::raw::look::{srgb_decode, srgb_encode};
use crate::time::Rational;

/// The most steps one filter holds.
pub(crate) const MAX_STEPS: usize = 64;
/// The most samples of a region's pixels over its steps: 8 GiB at 16 bytes a
/// pixel, were every result kept.
const MAX_WORK: usize = 1 << 29;
/// The widest morphology radius, pixels.
pub(crate) const MAX_RADIUS: f32 = 1000.0;
/// The most columns or rows of a convolution kernel.
pub(crate) const MAX_ORDER: u32 = 32;
/// The most values of a transfer table.
pub(crate) const MAX_TABLE: usize = 1024;
/// The most octaves of turbulence; the last is `2⁻¹⁵` of the first.
pub(crate) const MAX_OCTAVES: u32 = 16;

const SOURCE: usize = 0;
const IMAGE: usize = 1;

/// One premultiplied pixel.
pub(crate) type Px = [f32; 4];

/// The filter of one element.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SvgFilter {
    /// The filter region `[x, y, width, height]`, rounded out to whole
    /// pixels: the node's extent.
    pub region: [f32; 4],
    /// The primitives in order; the last one's result is the output. At most
    /// 64.
    pub steps: Vec<FilterStep>,
}

/// One filter primitive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FilterStep {
    /// The primitive subregion `[x, y, width, height]`.
    pub rect: [f32; 4],
    /// The space the step computes in.
    pub space: FilterSpace,
    /// What it does.
    pub op: FilterOp,
}

/// `color-interpolation-filters`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FilterSpace {
    /// Linear light, sRGB primaries.
    LinearRgb,
    /// sRGB code values.
    Srgb,
}

/// What a step reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FilterIn {
    /// `SourceGraphic`: the `source` input.
    Source,
    /// `SourceAlpha`: its alpha under black.
    SourceAlpha,
    /// The result of the step of this index, which comes before the reader.
    Step(u32),
}

/// `feBlend`'s modes (Compositing and Blending 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(missing_docs)]
pub enum FilterBlend {
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
}

/// `feComposite`'s operator, on premultiplied samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FilterOperator {
    /// `a + b·(1 − αa)`.
    Over,
    /// `a·αb`.
    In,
    /// `a·(1 − αb)`.
    Out,
    /// `a·αb + b·(1 − αa)`.
    Atop,
    /// `a·(1 − αb) + b·(1 − αa)`.
    Xor,
    /// `a + b`.
    Lighter,
    /// `k1·a·b + k2·a + k3·b + k4` on each of the four channels, colour then
    /// held to the alpha.
    Arithmetic([f32; 4]),
}

/// One channel's `feFunc*`, on the unpremultiplied value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(missing_docs)]
pub enum TransferFunction {
    Identity,
    /// Straight between the values, evenly spaced; none is the identity.
    Table(Vec<f32>),
    /// Steps of equal width; none is the identity.
    Discrete(Vec<f32>),
    Linear {
        slope: f32,
        intercept: f32,
    },
    /// `amplitude·c^exponent + offset`.
    Gamma {
        amplitude: f32,
        exponent: f32,
        offset: f32,
    },
}

/// How an input is read past its edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(missing_docs)]
pub enum EdgeMode {
    Duplicate,
    Wrap,
    None,
}

/// `feMorphology`'s operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(missing_docs)]
pub enum Morphology {
    Erode,
    Dilate,
}

/// `xChannelSelector`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(missing_docs)]
pub enum FilterChannel {
    R,
    G,
    B,
    A,
}

/// `feConvolveMatrix`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Convolve {
    /// Columns and rows, `1..=32` each.
    pub order: [u32; 2],
    /// `columns × rows` numbers, row by row, applied turned half round.
    pub kernel: Vec<f32>,
    /// The sum is divided by it; not 0.
    pub divisor: f32,
    /// Added, times the input's alpha.
    pub bias: f32,
    /// The kernel cell laid on the pixel.
    pub target: [u32; 2],
    /// Past the input's edges.
    pub edge: EdgeMode,
    /// The alpha is the input's and colour is convolved unpremultiplied.
    pub preserve_alpha: bool,
    /// `kernelUnitLength`: canvas pixels between cells, above 0.
    pub unit: [f32; 2],
}

/// What a primitive does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub enum FilterOp {
    /// `feFlood`: straight sRGB code values and alpha.
    Flood {
        colour: [f32; 4],
    },
    /// `feOffset`, by pixels; bilinear between them.
    Offset {
        input: FilterIn,
        by: [f32; 2],
    },
    /// `feBlend` of `input` (`in`) on `under` (`in2`).
    Blend {
        input: FilterIn,
        under: FilterIn,
        mode: FilterBlend,
    },
    /// `feComposite` of `input` (`a`) and `under` (`b`).
    Composite {
        input: FilterIn,
        under: FilterIn,
        operator: FilterOperator,
    },
    /// `feMerge`: each over those before it.
    Merge {
        inputs: Vec<FilterIn>,
    },
    /// `feColorMatrix`: four rows of five on unpremultiplied RGBA.
    ColourMatrix {
        input: FilterIn,
        matrix: [f32; 20],
    },
    /// `feComponentTransfer`: R, G, B, A.
    Transfer {
        input: FilterIn,
        functions: [TransferFunction; 4],
    },
    /// `feGaussianBlur`: `PlaneBlur`'s Gaussian on the premultiplied channels,
    /// σ `0..=1000` pixels an axis.
    Blur {
        input: FilterIn,
        sigma: [f32; 2],
        edge: EdgeMode,
    },
    /// `feMorphology`: radius `0..=1000` pixels an axis, rounded (at least 1
    /// above 0); 0 on either axis is transparent black.
    Morphology {
        input: FilterIn,
        operator: Morphology,
        radius: [f32; 2],
    },
    /// `feTile`: the input's rectangle repeated.
    Tile {
        input: FilterIn,
    },
    /// `feImage`: the `image` input of this place among them.
    Image {
        image: u32,
    },
    /// `feDisplacementMap`: `input` read at `x + scale·(map − ½)`, the map's
    /// channel unpremultiplied in this step's space; `input` keeps its own.
    Displacement {
        input: FilterIn,
        map: FilterIn,
        scale: [f32; 2],
        x: FilterChannel,
        y: FilterChannel,
    },
    Convolve {
        input: FilterIn,
        convolve: Convolve,
    },
    Turbulence(Turbulence),
    /// `feDiffuseLighting` and `feSpecularLighting` over the input's alpha.
    Lighting {
        input: FilterIn,
        lighting: Lighting,
    },
}

impl FilterOp {
    /// The inputs the step reads.
    pub(crate) fn reads(&self) -> Vec<FilterIn> {
        match self {
            FilterOp::Flood { .. } | FilterOp::Image { .. } | FilterOp::Turbulence(_) => Vec::new(),
            FilterOp::Offset { input, .. }
            | FilterOp::ColourMatrix { input, .. }
            | FilterOp::Transfer { input, .. }
            | FilterOp::Blur { input, .. }
            | FilterOp::Morphology { input, .. }
            | FilterOp::Tile { input }
            | FilterOp::Convolve { input, .. }
            | FilterOp::Lighting { input, .. } => vec![*input],
            FilterOp::Blend { input, under, .. } | FilterOp::Composite { input, under, .. } => {
                vec![*input, *under]
            }
            FilterOp::Displacement { input, map, .. } => vec![*input, *map],
            FilterOp::Merge { inputs } => inputs.clone(),
        }
    }

    /// This primitive with its lengths and positions `s` times as large.
    fn scaled(&self, s: f32) -> FilterOp {
        let both = |v: [f32; 2]| v.map(|v| v * s);
        let mut op = self.clone();
        match &mut op {
            FilterOp::Offset { by, .. } => *by = both(*by),
            FilterOp::Blur { sigma, .. } => *sigma = both(*sigma),
            FilterOp::Morphology { radius, .. } => *radius = both(*radius),
            FilterOp::Displacement { scale, .. } => *scale = both(*scale),
            FilterOp::Convolve { convolve, .. } => convolve.unit = both(convolve.unit),
            FilterOp::Turbulence(t) => {
                t.origin = both(t.origin);
                t.scale = both(t.scale);
            }
            FilterOp::Lighting { lighting, .. } => {
                lighting.surface_scale *= s;
                lighting.unit = both(lighting.unit);
                match &mut lighting.light {
                    Light::Distant { .. } => {}
                    Light::Point { at } => *at = at.map(|v| v * s),
                    Light::Spot { at, to, .. } => {
                        *at = at.map(|v| v * s);
                        *to = to.map(|v| v * s);
                    }
                }
            }
            FilterOp::Flood { .. }
            | FilterOp::Blend { .. }
            | FilterOp::Composite { .. }
            | FilterOp::Merge { .. }
            | FilterOp::ColourMatrix { .. }
            | FilterOp::Transfer { .. }
            | FilterOp::Tile { .. }
            | FilterOp::Image { .. } => {}
        }
        op
    }

    /// Refuse a number out of range, by its field.
    fn check(&self) -> Result<(), PixlError> {
        let finite = |v: &[f32], field: &str| {
            if v.iter().all(|v| v.is_finite()) {
                Ok(())
            } else {
                Err(PixlError::invalid(field, "must be finite"))
            }
        };
        let within = |v: &[f32], lo: f32, hi: f32, field: &str| {
            if v.iter().all(|v| (lo..=hi).contains(v)) {
                Ok(())
            } else {
                Err(PixlError::invalid(field, format!("must be in {lo}..={hi}")))
            }
        };
        match self {
            FilterOp::Flood { colour } => within(colour, 0.0, 1.0, "colour"),
            FilterOp::Offset { by, .. } => finite(by, "by"),
            FilterOp::ColourMatrix { matrix, .. } => finite(matrix, "matrix"),
            FilterOp::Composite { operator, .. } => match operator {
                FilterOperator::Arithmetic(k) => finite(k, "operator"),
                FilterOperator::Over
                | FilterOperator::In
                | FilterOperator::Out
                | FilterOperator::Atop
                | FilterOperator::Xor
                | FilterOperator::Lighter => Ok(()),
            },
            FilterOp::Transfer { functions, .. } => {
                for f in functions {
                    match f {
                        TransferFunction::Identity => {}
                        TransferFunction::Table(v) | TransferFunction::Discrete(v) => {
                            if v.len() > MAX_TABLE {
                                return Err(PixlError::invalid(
                                    "functions",
                                    format!("a table holds at most {MAX_TABLE} values"),
                                ));
                            }
                            finite(v, "functions")?;
                        }
                        TransferFunction::Linear { slope, intercept } => {
                            finite(&[*slope, *intercept], "functions")?;
                        }
                        TransferFunction::Gamma {
                            amplitude,
                            exponent,
                            offset,
                        } => finite(&[*amplitude, *exponent, *offset], "functions")?,
                    }
                }
                Ok(())
            }
            FilterOp::Blur { sigma, .. } => within(sigma, 0.0, MAX_SIGMA, "sigma"),
            FilterOp::Morphology { radius, .. } => within(radius, 0.0, MAX_RADIUS, "radius"),
            FilterOp::Displacement { scale, .. } => finite(scale, "scale"),
            FilterOp::Convolve { convolve: c, .. } => {
                if c.order.iter().any(|n| !(1..=MAX_ORDER).contains(n)) {
                    return Err(PixlError::invalid(
                        "order",
                        format!("must be 1..={MAX_ORDER}"),
                    ));
                }
                if c.kernel.len() != (c.order[0] * c.order[1]) as usize {
                    return Err(PixlError::invalid("kernel", "must hold columns × rows"));
                }
                if c.target[0] >= c.order[0] || c.target[1] >= c.order[1] {
                    return Err(PixlError::invalid("target", "must lie in the kernel"));
                }
                if c.divisor == 0.0 {
                    return Err(PixlError::invalid("divisor", "must not be 0"));
                }
                if c.unit.iter().any(|u| *u <= 0.0) {
                    return Err(PixlError::invalid("unit", "must be above 0"));
                }
                finite(&c.kernel, "kernel")?;
                finite(&[c.divisor, c.bias, c.unit[0], c.unit[1]], "convolve")
            }
            FilterOp::Turbulence(t) => t.check(),
            FilterOp::Lighting { lighting, .. } => lighting.check(),
            FilterOp::Blend { .. }
            | FilterOp::Merge { .. }
            | FilterOp::Tile { .. }
            | FilterOp::Image { .. } => Ok(()),
        }
    }
}

/// The pixels whose centres `[x, y, width, height]` holds.
pub(crate) fn pixels([x, y, w, h]: [f32; 4]) -> Rect {
    let edge = |v: f32| (f64::from(v) - 0.5).ceil() as i64;
    Rect::span(edge(x), edge(y), edge(x + w), edge(y + h))
}

impl SvgFilter {
    /// The node's extent.
    pub(crate) fn whole(&self) -> Rect {
        let [x, y, w, h] = self.region.map(f64::from);
        Rect::around(x, y, x + w, y + h)
    }
}

/// The region a step paints, and the threads it paints with.
pub(crate) struct Grid<'a> {
    pub rect: Rect,
    threads: &'a par::Threads,
    cancel: Cancel<'a>,
}

impl Grid<'_> {
    /// `f` at every pixel `(x, y)` of the region.
    pub fn paint(&self, f: impl Fn(i64, i64) -> Px + Sync) -> Vec<Px> {
        let (rect, cancel) = (self.rect, self.cancel);
        let w = rect.width as usize;
        let mut out = vec![[0.0f32; 4]; rect.pixels()];
        if w > 0 {
            par::for_each_run_min(
                &mut out,
                w,
                par::min_rows(w * 4),
                self.threads,
                |y0, rows| {
                    for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                        if cancel.requested() {
                            return;
                        }
                        let y = rect.y + (y0 + r) as i64;
                        for (x, px) in row.iter_mut().enumerate() {
                            *px = f(rect.x + x as i64, y);
                        }
                    }
                },
            );
        }
        out
    }

    /// A buffer of the region, clear but for the rows of `area` (inside the
    /// region), which `f` paints: each row's canvas `y` and its pixels in
    /// `area`.
    fn rows(&self, area: Rect, f: impl Fn(i64, &mut [Px]) + Sync) -> Vec<Px> {
        let cancel = self.cancel;
        let w = self.rect.width as usize;
        let (left, across) = ((area.x - self.rect.x) as usize, area.width as usize);
        self.runs(area, |top, rows| {
            for (y, row) in (top..).zip(rows.chunks_exact_mut(w)) {
                if cancel.requested() {
                    return;
                }
                f(y, &mut row[left..][..across]);
            }
        })
    }

    /// [`Grid::rows`], a thread's run of rows at a time: the canvas `y` of the
    /// first and the rows, whole.
    fn runs(&self, area: Rect, f: impl Fn(i64, &mut [Px]) + Sync) -> Vec<Px> {
        let rect = self.rect;
        let w = rect.width as usize;
        let mut out = vec![[0.0f32; 4]; rect.pixels()];
        if !area.is_empty() {
            let held = &mut out[(area.y - rect.y) as usize * w..][..area.height as usize * w];
            par::for_each_run_min(held, w, par::min_rows(w * 4), self.threads, |y0, rows| {
                f(area.y + y0 as i64, rows);
            });
        }
        out
    }

    /// The pixels of `buf` in row `y` of `area`.
    fn line<'b>(&self, buf: &'b [Px], y: i64, area: Rect) -> &'b [Px] {
        let r = self.rect;
        let at = (y - r.y) as usize * r.width as usize + (area.x - r.x) as usize;
        &buf[at..][..area.width as usize]
    }

    /// The whole row `y` of `buf`, if the region has it.
    fn row<'b>(&self, buf: &'b [Px], y: i64) -> Option<&'b [Px]> {
        let r = self.rect;
        let w = r.width as usize;
        (y >= r.y && y < r.bottom()).then(|| &buf[(y - r.y) as usize * w..][..w])
    }

    /// `f` of every pixel of `buf` in `area`.
    fn map(&self, area: Rect, buf: &[Px], f: impl Fn(Px) -> Px + Sync) -> Vec<Px> {
        self.rows(area, |y, row| {
            for (out, px) in row.iter_mut().zip(self.line(buf, y, area)) {
                *out = f(*px);
            }
        })
    }

    /// The pixel of `buf` (which covers the region) at canvas `(x, y)`,
    /// read as `edge` says past `bounds`.
    pub fn tap(&self, buf: &[Px], x: i64, y: i64, bounds: Rect, edge: EdgeMode) -> Px {
        let r = self.rect;
        match (
            along(x, bounds.x, bounds.width, edge),
            along(y, bounds.y, bounds.height, edge),
        ) {
            (Some(x), Some(y)) if x >= r.x && x < r.right() && y >= r.y && y < r.bottom() => {
                buf[(y - r.y) as usize * r.width as usize + (x - r.x) as usize]
            }
            _ => [0.0; 4],
        }
    }

    /// [`Grid::tap`] between pixels, bilinear on the premultiplied samples.
    pub fn sample(&self, buf: &[Px], x: f64, y: f64, bounds: Rect, edge: EdgeMode) -> Px {
        let (x0, y0) = (x.floor(), y.floor());
        let (u, v) = ((x - x0) as f32, (y - y0) as f32);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let at = |dx: i64, dy: i64| {
            self.tap(
                buf,
                x0.saturating_add(dx),
                y0.saturating_add(dy),
                bounds,
                edge,
            )
        };
        if u == 0.0 && v == 0.0 {
            return at(0, 0);
        }
        bilinear([at(0, 0), at(1, 0), at(0, 1), at(1, 1)], u, v)
    }
}

/// Where a tap at `v` reads along an axis of `n` pixels from `lo`.
fn along(v: i64, lo: i64, n: u32, edge: EdgeMode) -> Option<i64> {
    let n = i64::from(n);
    if n == 0 {
        return None;
    }
    match edge {
        EdgeMode::Duplicate => Some(v.clamp(lo, lo + n - 1)),
        EdgeMode::Wrap => Some(lo + (v - lo).rem_euclid(n)),
        EdgeMode::None => (v >= lo && v < lo + n).then_some(v),
    }
}

/// The four pixels about a point `(u, v)` past the first.
fn bilinear([c00, c10, c01, c11]: [Px; 4], u: f32, v: f32) -> Px {
    std::array::from_fn(|k| {
        let top = c00[k] + (c10[k] - c00[k]) * u;
        let bottom = c01[k] + (c11[k] - c01[k]) * u;
        top + (bottom - top) * v
    })
}

/// Straight colour and alpha of a premultiplied pixel.
fn straight([r, g, b, a]: Px) -> Px {
    if a > 0.0 {
        [r / a, g / a, b / a, a]
    } else {
        [0.0; 4]
    }
}

/// A NaN is 0.
pub(crate) fn unit(v: f32) -> f32 {
    if v > 0.0 { v.min(1.0) } else { 0.0 }
}

/// Straight values, held to `0..=1`, premultiplied.
pub(crate) fn premultiplied([r, g, b, a]: Px) -> Px {
    let a = unit(a);
    [unit(r) * a, unit(g) * a, unit(b) * a, a]
}

/// A premultiplied result held to `0..=1`, its colour to its alpha.
fn held([r, g, b, a]: Px) -> Px {
    let a = unit(a);
    [r, g, b, a].map(|v| unit(v).min(a))
}

/// Linear light with sRGB primaries in `space`.
pub(crate) fn encoded(v: f32, space: FilterSpace) -> f32 {
    match space {
        FilterSpace::LinearRgb => v,
        FilterSpace::Srgb => srgb_encode(f64::from(v)) as f32,
    }
}

/// An sRGB code value in `space`.
pub(crate) fn from_code(v: f32, space: FilterSpace) -> f32 {
    match space {
        FilterSpace::LinearRgb => srgb_decode(f64::from(v)) as f32,
        FilterSpace::Srgb => v,
    }
}

/// `f`, of a pixel alone, worked once a run of pixels equal to the bit: the
/// curves are `pow`, whose bits no table has.
fn once_a_run(f: impl Fn(Px) -> Px) -> impl FnMut(Px) -> Px {
    let mut held: Option<([u32; 4], Px)> = None;
    move |px| {
        let bits = px.map(f32::to_bits);
        match held {
            Some((last, made)) if last == bits => made,
            _ => {
                let made = f(px);
                held = Some((bits, made));
                made
            }
        }
    }
}

fn product(m: &Mat3, v: [f32; 3]) -> [f32; 3] {
    let v = v.map(f64::from);
    std::array::from_fn(|r| (m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]) as f32)
}

/// A linear PixlRGB picture on the region, premultiplied in `space`,
/// transparent where it has no pixel.
fn taken(
    grid: &Grid,
    image: &ImageValue,
    into: &Mat3,
    space: FilterSpace,
    area: Rect,
) -> Result<Vec<Px>, PixlError> {
    let rgb = image.rgb.cpu()?;
    let alpha = image.alpha.as_ref().map(Pixels::cpu).transpose()?;
    let (r, ch) = (image.rect, usize::from(image.channels));
    let held = area.intersect(r);
    let across = held.width as usize;
    Ok(grid.rows(held, |y, row| {
        let i = (y - r.y) as usize * r.width as usize + (held.x - r.x) as usize;
        let colours = rgb[i * ch..][..across * ch].chunks_exact(ch);
        // A picture with no alpha plane is opaque.
        let alphas = alpha.map_or(&[][..], |a| &a[i..][..across]);
        let alphas = alphas.iter().copied().chain(std::iter::repeat(1.0));
        let mut taken = once_a_run(|[cr, cg, cb, a]: Px| {
            // A clear pixel is four zeros, whatever its colour.
            if a <= 0.0 {
                return [0.0; 4];
            }
            let [cr, cg, cb] = product(into, [cr, cg, cb]).map(|v| encoded(unit(v), space));
            premultiplied([cr, cg, cb, a])
        });
        for ((out, c), a) in row.iter_mut().zip(colours).zip(alphas) {
            let [cr, cg, cb] = if let [grey] = c {
                [*grey; 3]
            } else {
                [c[0], c[1], c[2]]
            };
            *out = taken([cr, cg, cb, a]);
        }
    }))
}

/// `buf`, whose samples are in `from`, in `to`.
fn in_space<'a>(
    grid: &Grid,
    buf: &'a [Px],
    from: FilterSpace,
    to: FilterSpace,
    area: Rect,
) -> Cow<'a, [Px]> {
    if from == to {
        return Cow::Borrowed(buf);
    }
    Cow::Owned(grid.rows(area, |y, row| {
        let mut moved = once_a_run(|px: Px| {
            if px[3] <= 0.0 {
                return [0.0; 4];
            }
            let [cr, cg, cb, a] = straight(px);
            let curve = |v: f32| match to {
                FilterSpace::LinearRgb => from_code(v, to),
                FilterSpace::Srgb => encoded(v, to),
            };
            premultiplied([curve(cr), curve(cg), curve(cb), a])
        });
        for (out, px) in row.iter_mut().zip(grid.line(buf, y, area)) {
            *out = moved(*px);
        }
    }))
}

impl TransferFunction {
    fn apply(&self, c: f32) -> f32 {
        match self {
            TransferFunction::Identity => c,
            TransferFunction::Table(v) => match v.len() {
                0 => c,
                1 => v[0],
                len => {
                    let at = c * (len - 1) as f32;
                    let k = (at as usize).min(len - 2);
                    v[k] + (at - k as f32) * (v[k + 1] - v[k])
                }
            },
            TransferFunction::Discrete(v) => match v.len() {
                0 => c,
                len => v[((c * len as f32) as usize).min(len - 1)],
            },
            TransferFunction::Linear { slope, intercept } => slope * c + intercept,
            TransferFunction::Gamma {
                amplitude,
                exponent,
                offset,
            } => amplitude * c.powf(*exponent) + offset,
        }
    }
}

// The formulas of Compositing and Blending 1, `b` the backdrop and `s` the
// source, straight colour.

fn hard_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b * (2.0 * s)
    } else {
        let s = 2.0 * s - 1.0;
        b + s - b * s
    }
}

fn soft_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b - (1.0 - 2.0 * s) * b * (1.0 - b)
    } else {
        let d = if b <= 0.25 {
            ((16.0 * b - 12.0) * b + 4.0) * b
        } else {
            b.sqrt()
        };
        b + (2.0 * s - 1.0) * (d - b)
    }
}

fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn low_high(c: [f32; 3]) -> (f32, f32) {
    (c[0].min(c[1]).min(c[2]), c[0].max(c[1]).max(c[2]))
}

fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let c = c.map(|v| v + (l - lum(c)));
    let (l, (lo, hi)) = (lum(c), low_high(c));
    let c = if lo < 0.0 {
        c.map(|v| l + (v - l) * l / (l - lo))
    } else {
        c
    };
    if hi > 1.0 {
        c.map(|v| l + (v - l) * (1.0 - l) / (hi - l))
    } else {
        c
    }
}

fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let (lo, hi) = low_high(c);
    if hi > lo {
        c.map(|v| (v - lo) * s / (hi - lo))
    } else {
        [0.0; 3]
    }
}

impl FilterBlend {
    fn mix(self, b: [f32; 3], s: [f32; 3]) -> [f32; 3] {
        let each = |f: fn(f32, f32) -> f32| std::array::from_fn(|i| f(b[i], s[i]));
        let sat = |c: [f32; 3]| {
            let (lo, hi) = low_high(c);
            hi - lo
        };
        match self {
            FilterBlend::Normal => s,
            FilterBlend::Multiply => each(|b, s| b * s),
            FilterBlend::Screen => each(|b, s| b + s - b * s),
            FilterBlend::Overlay => each(|b, s| hard_light(s, b)),
            FilterBlend::Darken => each(f32::min),
            FilterBlend::Lighten => each(f32::max),
            FilterBlend::ColorDodge => each(|b, s| {
                if b == 0.0 {
                    0.0
                } else if s >= 1.0 {
                    1.0
                } else {
                    (b / (1.0 - s)).min(1.0)
                }
            }),
            FilterBlend::ColorBurn => each(|b, s| {
                if b >= 1.0 {
                    1.0
                } else if s <= 0.0 {
                    0.0
                } else {
                    1.0 - ((1.0 - b) / s).min(1.0)
                }
            }),
            FilterBlend::HardLight => each(hard_light),
            FilterBlend::SoftLight => each(soft_light),
            FilterBlend::Difference => each(|b, s| (b - s).abs()),
            FilterBlend::Exclusion => each(|b, s| b + s - 2.0 * b * s),
            FilterBlend::Hue => set_lum(set_sat(s, sat(b)), lum(b)),
            FilterBlend::Saturation => set_lum(set_sat(b, sat(s)), lum(b)),
            FilterBlend::Color => set_lum(s, lum(b)),
            FilterBlend::Luminosity => set_lum(b, lum(s)),
        }
    }

    /// Premultiplied `s` blended on premultiplied `b`.
    fn apply(self, s: Px, b: Px) -> Px {
        let (cs, cb) = (straight(s), straight(b));
        let mixed = self.mix([cb[0], cb[1], cb[2]], [cs[0], cs[1], cs[2]]);
        let (sa, ba) = (s[3], b[3]);
        held(std::array::from_fn(|i| {
            if i == 3 {
                sa + ba * (1.0 - sa)
            } else {
                s[i] * (1.0 - ba) + b[i] * (1.0 - sa) + sa * ba * mixed[i]
            }
        }))
    }
}

impl FilterOperator {
    fn apply(self, a: Px, b: Px) -> Px {
        // `a·fa + b·fb`.
        let (fa, fb) = match self {
            FilterOperator::Over => (1.0, 1.0 - a[3]),
            FilterOperator::In => (b[3], 0.0),
            FilterOperator::Out => (1.0 - b[3], 0.0),
            FilterOperator::Atop => (b[3], 1.0 - a[3]),
            FilterOperator::Xor => (1.0 - b[3], 1.0 - a[3]),
            FilterOperator::Lighter => (1.0, 1.0),
            FilterOperator::Arithmetic([k1, k2, k3, k4]) => {
                return held(std::array::from_fn(|i| {
                    k1 * a[i] * b[i] + k2 * a[i] + k3 * b[i] + k4
                }));
            }
        };
        held(std::array::from_fn(|i| a[i] * fa + b[i] * fb))
    }
}

/// The most pixels of a row or columns of a picture whose sums the blur takes
/// at once, every tap of them before the next strip's: 4 KB of sums, which
/// stay in the nearest cache.
const STRIP: usize = 128;

/// Whether a pixel's colour is 0, of either sign.
fn colourless(px: &Px) -> bool {
    px[0] == 0.0 && px[1] == 0.0 && px[2] == 0.0
}

/// A pixel's last `N` channels, as the blur sums them: all four, or the alpha
/// of a picture with no colour.
fn widened<const N: usize>(px: &Px) -> [f64; N] {
    std::array::from_fn(|c| f64::from(px[4 - N + c]))
}

/// `acc + w·src`, sample for sample.
fn weigh<const N: usize>(acc: &mut [[f64; N]], src: &[[f64; N]], w: f64) {
    for (a, v) in acc.iter_mut().zip(src) {
        *a = std::array::from_fn(|c| a[c] + w * v[c]);
    }
}

/// The sums as the last `N` channels of their pixels; the others stay.
fn narrowed<const N: usize>(row: &mut [Px], acc: &[[f64; N]]) {
    for (px, a) in row.iter_mut().zip(acc) {
        px[4 - N..].copy_from_slice(&a.map(|v| v as f32));
    }
}

/// The Gaussian of `sigma` on the last `N` channels of `src`, over `area`: the
/// others are 0 in `src`, and stay.
fn blurred<const N: usize>(
    grid: &Grid,
    src: Cow<'_, [Px]>,
    area: Rect,
    bounds: Rect,
    edge: EdgeMode,
    sigma: [f32; 2],
) -> Vec<Px> {
    let [x, y] = sigma.map(|s| (s > 0.0).then(|| gaussian_kernel(s)));
    match (x, y) {
        (None, None) => src.into_owned(),
        (Some(x), None) => blurred_across::<N>(grid, &src, area, bounds, edge, &x),
        (None, Some(y)) => blurred_down::<N>(grid, &src, area, bounds, edge, &y),
        (Some(x), Some(y)) => {
            // What the pass down reads of the pass across.
            let first = match edge {
                EdgeMode::None => area.grow(y.len() / 2).intersect(grid.rect),
                EdgeMode::Duplicate | EdgeMode::Wrap => bounds,
            };
            let across = blurred_across::<N>(grid, &src, first, bounds, edge, &x);
            blurred_down::<N>(grid, &across, area, bounds, edge, &y)
        }
    }
}

/// The blur along each row of `area`, a strip of it at a time, each sum taken
/// in tap order. A tap of a clear sample adds nothing to a sum that starts at
/// 0 (the taps are finite and not negative), so only those that reach the
/// strip's ink are taken, and a strip that reaches none is left clear.
fn blurred_across<const N: usize>(
    grid: &Grid,
    src: &[Px],
    area: Rect,
    bounds: Rect,
    edge: EdgeMode,
    kernel: &[f64],
) -> Vec<Px> {
    let k = kernel.len() / 2;
    let r = grid.rect;
    grid.rows(area, |y, row| {
        let Some(line) = along(y, bounds.y, bounds.height, edge).and_then(|y| grid.row(src, y))
        else {
            return;
        };
        // What the taps read, from `k` left of the area to `k` right of it.
        let from = area.x - k as i64;
        let reached: Vec<[f64; N]> = (from..)
            .take(row.len() + 2 * k)
            .map(|x| {
                let px = along(x, bounds.x, bounds.width, edge)
                    .and_then(|x| line.get(usize::try_from(x - r.x).ok()?))
                    .copied()
                    .unwrap_or_default();
                widened(&px)
            })
            .collect();
        let ink = |v: &[f64; N]| *v != [0.0; N];
        let mut sums = [[0.0f64; N]; STRIP];
        for (s, out) in row.chunks_mut(STRIP).enumerate() {
            let reach = &reached[s * STRIP..][..out.len() + 2 * k];
            let (Some(first), Some(last)) =
                (reach.iter().position(ink), reach.iter().rposition(ink))
            else {
                continue;
            };
            let acc = &mut sums[..out.len()];
            acc.fill([0.0; N]);
            for (j, w) in kernel.iter().enumerate() {
                // The sums whose tap `j` lands in `first..=last`.
                let lo = first.saturating_sub(j);
                let hi = (last + 1).saturating_sub(j).min(acc.len());
                if lo < hi {
                    weigh(&mut acc[lo..hi], &reach[lo + j..hi + j], *w);
                }
            }
            narrowed(out, acc);
        }
    })
}

/// The blur along each column, a strip of columns at a time down a thread's
/// rows, each sum taken in tap order. The rows the taps of one output row read
/// are kept widened in a ring, each widened once; one with nothing in the
/// strip is left out.
fn blurred_down<const N: usize>(
    grid: &Grid,
    src: &[Px],
    area: Rect,
    bounds: Rect,
    edge: EdgeMode,
    kernel: &[f64],
) -> Vec<Px> {
    let k = (kernel.len() / 2) as i64;
    let taps = kernel.len();
    let r = grid.rect;
    // The area's columns `lo..hi` are read where they are; the others where
    // the edge mode says, if anywhere.
    let lo = bounds.x.clamp(area.x, area.right());
    let hi = bounds.right().clamp(lo, area.right());
    let (left, lo, hi) = (
        (area.x - r.x) as usize,
        (lo - area.x) as usize,
        (hi - area.x) as usize,
    );
    let across = area.width as usize;
    let elsewhere: Vec<(usize, usize)> = (0..lo)
        .chain(hi..across)
        .filter_map(|i| {
            let x = along(area.x + i as i64, bounds.x, bounds.width, edge)?;
            Some((i, usize::try_from(x - r.x).ok()?))
        })
        .collect();
    grid.runs(area, |top, rows| {
        let wide = STRIP.min(across);
        // Row `v` of the taps is in slot `v mod taps`, with whether it holds
        // anything.
        let mut ring = vec![[0.0f64; N]; taps * wide];
        let mut inked = vec![false; taps];
        let slot = |v: i64| v.rem_euclid(taps as i64) as usize;
        let mut sums = [[0.0f64; N]; STRIP];
        for s in (0..across).step_by(STRIP) {
            let n = STRIP.min(across - s);
            let direct = lo.max(s)..hi.min(s + n);
            // The first row not yet in the ring.
            let mut next = top - k;
            for (y, row) in (top..).zip(rows.chunks_exact_mut(r.width as usize)) {
                if grid.cancel.requested() {
                    return;
                }
                while next <= y + k {
                    let at = slot(next);
                    let held = &mut ring[at * wide..][..n];
                    held.fill([0.0; N]);
                    if let Some(line) = along(next, bounds.y, bounds.height, edge)
                        .and_then(|v| grid.row(src, v))
                    {
                        if !direct.is_empty() {
                            let read = &line[left + direct.start..left + direct.end];
                            for (to, px) in held[direct.start - s..].iter_mut().zip(read) {
                                *to = widened(px);
                            }
                        }
                        for &(i, c) in &elsewhere {
                            if (s..s + n).contains(&i) {
                                held[i - s] = widened(&line[c]);
                            }
                        }
                    }
                    inked[at] = held.iter().any(|v| *v != [0.0; N]);
                    next += 1;
                }
                let acc = &mut sums[..n];
                acc.fill([0.0; N]);
                for (v, w) in (y - k..).zip(kernel) {
                    let at = slot(v);
                    if inked[at] {
                        weigh(acc, &ring[at * wide..][..n], *w);
                    }
                }
                narrowed(&mut row[left + s..][..n], acc);
            }
        }
    })
}

/// The least or most of `2r + 1` pixels along one axis, a channel at a time.
fn extreme(grid: &Grid, src: &[Px], operator: Morphology, r: i64, step: (i64, i64)) -> Vec<Px> {
    let pick: fn(f32, f32) -> f32 = match operator {
        Morphology::Erode => f32::min,
        Morphology::Dilate => f32::max,
    };
    grid.paint(|x, y| {
        let at = |j: i64| {
            grid.tap(
                src,
                x + j * step.0,
                y + j * step.1,
                grid.rect,
                EdgeMode::None,
            )
        };
        (1 - r..=r).fold(at(-r), |acc, j| {
            let px = at(j);
            std::array::from_fn(|k| pick(acc[k], px[k]))
        })
    })
}

fn convolved(grid: &Grid, src: &[Px], bounds: Rect, c: &Convolve) -> Vec<Px> {
    let [cols, rows] = c.order.map(|n| n as usize);
    let r = grid.rect;
    grid.paint(|x, y| {
        let own = src[(y - r.y) as usize * r.width as usize + (x - r.x) as usize];
        let mut sum = [0.0f32; 4];
        for j in 0..rows {
            let dy = (j as f64 - f64::from(c.target[1])) * f64::from(c.unit[1]);
            for i in 0..cols {
                let dx = (i as f64 - f64::from(c.target[0])) * f64::from(c.unit[0]);
                let weight = c.kernel[(rows - j - 1) * cols + (cols - i - 1)];
                let px = grid.sample(src, x as f64 + dx, y as f64 + dy, bounds, c.edge);
                let px = if c.preserve_alpha { straight(px) } else { px };
                for (s, v) in sum.iter_mut().zip(px) {
                    *s += weight * v;
                }
            }
        }
        if c.preserve_alpha {
            // The bias is on the straight colour, which the alpha then weights.
            let [cr, cg, cb, _] = sum.map(|s| s / c.divisor + c.bias);
            premultiplied([cr, cg, cb, own[3]])
        } else {
            held(sum.map(|s| s / c.divisor + c.bias * own[3]))
        }
    })
}

/// The source and what the steps have made of it.
struct Results<'a> {
    /// In linear light.
    source: Vec<Px>,
    /// A step's result and its space, until its last reader is done.
    made: Vec<Option<(Vec<Px>, FilterSpace)>>,
    field: &'a str,
}

impl Results<'_> {
    fn step(&self, k: u32) -> Result<(&[Px], FilterSpace), PixlError> {
        self.made
            .get(k as usize)
            .and_then(Option::as_ref)
            .map(|(buf, space)| (buf.as_slice(), *space))
            .ok_or_else(|| PixlError::invariant(self.field, "a step's result is not kept"))
    }

    /// The space `input` is in.
    fn space(&self, input: FilterIn) -> Result<FilterSpace, PixlError> {
        Ok(match input {
            FilterIn::Source | FilterIn::SourceAlpha => FilterSpace::LinearRgb,
            FilterIn::Step(k) => self.step(k)?.1,
        })
    }

    /// `input` in the space `to`, over `area` at least.
    fn read(
        &self,
        grid: &Grid,
        input: FilterIn,
        to: FilterSpace,
        area: Rect,
    ) -> Result<Cow<'_, [Px]>, PixlError> {
        Ok(match input {
            FilterIn::Source => in_space(grid, &self.source, FilterSpace::LinearRgb, to, area),
            FilterIn::SourceAlpha => {
                Cow::Owned(grid.map(area, &self.source, |px| [0.0, 0.0, 0.0, px[3]]))
            }
            FilterIn::Step(k) => {
                let (buf, from) = self.step(k)?;
                in_space(grid, buf, from, to, area)
            }
        })
    }
}

impl FilterOp {
    /// What of its inputs the step reads to make `area`: `bounds` is its
    /// input's rectangle, `region` the filter's.
    fn taps(&self, area: Rect, bounds: Rect, region: Rect) -> Rect {
        let read = match self {
            FilterOp::Offset { by, .. } => {
                // The pixel at or before each point, and the one after it.
                let [dx, dy] = by.map(|v| (-f64::from(v)).floor() as i64);
                Rect::span(
                    area.x.saturating_add(dx),
                    area.y.saturating_add(dy),
                    area.right().saturating_add(dx).saturating_add(1),
                    area.bottom().saturating_add(dy).saturating_add(1),
                )
            }
            FilterOp::Blur {
                sigma,
                edge: EdgeMode::None,
                ..
            } => {
                let most = sigma[0].max(sigma[1]);
                area.grow((3.0 * f64::from(most)).ceil().max(1.0) as usize)
            }
            FilterOp::Blur {
                edge: EdgeMode::Duplicate | EdgeMode::Wrap,
                ..
            }
            | FilterOp::Tile { .. } => bounds,
            FilterOp::Flood { .. }
            | FilterOp::Image { .. }
            | FilterOp::Turbulence(_)
            | FilterOp::Blend { .. }
            | FilterOp::Composite { .. }
            | FilterOp::Merge { .. }
            | FilterOp::ColourMatrix { .. }
            | FilterOp::Transfer { .. } => area,
            FilterOp::Morphology { .. }
            | FilterOp::Displacement { .. }
            | FilterOp::Convolve { .. }
            | FilterOp::Lighting { .. } => region,
        };
        read.intersect(region)
    }
}

impl SvgFilter {
    /// The rectangle a reader sees `input` in.
    pub(crate) fn rect_of(&self, input: FilterIn) -> Rect {
        match input {
            FilterIn::Source | FilterIn::SourceAlpha => self.whole(),
            FilterIn::Step(k) => pixels(self.steps[k as usize].rect).intersect(self.whole()),
        }
    }

    /// What of each step's result is read to make `asked` of the last one's,
    /// and what of the source.
    fn needed(&self, asked: Rect) -> (Vec<Rect>, Rect) {
        let region = self.whole();
        let mut need = vec![Rect::new(region.x, region.y, 0, 0); self.steps.len()];
        let mut source = Rect::new(region.x, region.y, 0, 0);
        if let Some(last) = need.last_mut() {
            *last = asked.intersect(self.rect_of(FilterIn::Step(self.steps.len() as u32 - 1)));
        }
        for (i, step) in self.steps.iter().enumerate().rev() {
            if need[i].is_empty() {
                continue;
            }
            for input in step.op.reads() {
                let read = step.op.taps(need[i], self.rect_of(input), region);
                match input {
                    FilterIn::Source | FilterIn::SourceAlpha => source = source.union(read),
                    FilterIn::Step(k) => {
                        let own = self.rect_of(input);
                        let k = k as usize;
                        need[k] = need[k].union(read.intersect(own));
                    }
                }
            }
        }
        (need, source)
    }

    /// The steps run on the region for `asked` of it: the last one's samples
    /// and their space.
    fn run(
        &self,
        cx: &EvalCx,
        inputs: &Inputs,
        asked: Rect,
    ) -> Result<(Vec<Px>, FilterSpace), PixlError> {
        let grid = Grid {
            rect: self.whole(),
            threads: &cx.threads,
            cancel: cx.cancel,
        };
        let primaries = primaries_of_space(&ColourSpaceRef::Srgb)
            .ok_or_else(|| PixlError::invariant(&cx.field, "sRGB has primaries"))?;
        let into = pixlrgb::into_primaries(primaries);
        let (need, read_of_source) = self.needed(asked);
        let source = taken(
            &grid,
            inputs
                .image(SOURCE)
                .ok_or_else(|| PixlError::invariant(&cx.field, "no source to filter"))?,
            &into,
            FilterSpace::LinearRgb,
            read_of_source,
        )?;
        // What reads each result last, so that none is kept past it.
        let mut last = vec![0usize; self.steps.len()];
        for (i, step) in self.steps.iter().enumerate() {
            for read in step.op.reads() {
                if let FilterIn::Step(k) = read {
                    last[k as usize] = i;
                }
            }
        }
        let mut results = Results {
            source,
            made: Vec::with_capacity(self.steps.len()),
            field: &cx.field,
        };
        for (i, step) in self.steps.iter().enumerate() {
            cx.cancel.check(&cx.field)?;
            let mut space = step.space;
            let r = grid.rect;
            let at =
                move |x: i64, y: i64| (y - r.y) as usize * r.width as usize + (x - r.x) as usize;
            let area = need[i];
            // What a read of `input` covers.
            let over = |input: FilterIn| step.op.taps(area, self.rect_of(input), r);
            let mut out = match &step.op {
                FilterOp::Flood { colour } => {
                    let [cr, cg, cb] =
                        [colour[0], colour[1], colour[2]].map(|v| from_code(v, space));
                    let px = premultiplied([cr, cg, cb, colour[3]]);
                    grid.rows(area, |_, row| row.fill(px))
                }
                FilterOp::Offset { input, by } => {
                    let src = results.read(&grid, *input, space, over(*input))?;
                    let [dx, dy] = by.map(f64::from);
                    // By whole pixels, each row is a row of the source, moved.
                    let whole = dx.fract() == 0.0 && dy.fract() == 0.0;
                    grid.rows(area, |y, row| {
                        if whole {
                            let Some(line) = grid.row(&src, y.saturating_sub(dy as i64)) else {
                                return;
                            };
                            // The source's column of the row's first pixel.
                            let c = area.x.saturating_sub(dx as i64).saturating_sub(r.x);
                            let skip = usize::try_from(c.saturating_neg()).unwrap_or(0);
                            let from = usize::try_from(c).unwrap_or(0);
                            let n = row
                                .len()
                                .saturating_sub(skip)
                                .min(line.len().saturating_sub(from));
                            if n > 0 {
                                row[skip..skip + n].copy_from_slice(&line[from..from + n]);
                            }
                            return;
                        }
                        let from = y as f64 - dy;
                        let y0 = from.floor();
                        let v = (from - y0) as f32;
                        let top = grid.row(&src, y0 as i64);
                        let bottom = grid.row(&src, (y0 as i64).saturating_add(1));
                        let at = |line: Option<&[Px]>, c: i64| {
                            line.zip(usize::try_from(c).ok())
                                .and_then(|(line, c)| line.get(c))
                                .copied()
                                .unwrap_or_default()
                        };
                        for (x, px) in (area.x..).zip(row) {
                            let from = x as f64 - dx;
                            let x0 = from.floor();
                            let u = (from - x0) as f32;
                            let c = (x0 as i64).saturating_sub(r.x);
                            let next = c.saturating_add(1);
                            *px = if u == 0.0 && v == 0.0 {
                                at(top, c)
                            } else {
                                let four =
                                    [at(top, c), at(top, next), at(bottom, c), at(bottom, next)];
                                bilinear(four, u, v)
                            };
                        }
                    })
                }
                FilterOp::Blend { input, under, mode } => {
                    let a = results.read(&grid, *input, space, over(*input))?;
                    let b = results.read(&grid, *under, space, over(*under))?;
                    grid.rows(area, |y, row| {
                        let read = grid.line(&a, y, area).iter().zip(grid.line(&b, y, area));
                        for (px, (a, b)) in row.iter_mut().zip(read) {
                            *px = mode.apply(*a, *b);
                        }
                    })
                }
                FilterOp::Composite {
                    input,
                    under,
                    operator,
                } => {
                    let a = results.read(&grid, *input, space, over(*input))?;
                    let b = results.read(&grid, *under, space, over(*under))?;
                    grid.rows(area, |y, row| {
                        let read = grid.line(&a, y, area).iter().zip(grid.line(&b, y, area));
                        for (px, (a, b)) in row.iter_mut().zip(read) {
                            *px = operator.apply(*a, *b);
                        }
                    })
                }
                FilterOp::Merge { inputs } => {
                    let layers = inputs
                        .iter()
                        .map(|input| results.read(&grid, *input, space, over(*input)))
                        .collect::<Result<Vec<_>, _>>()?;
                    grid.rows(area, |y, row| {
                        for layer in &layers {
                            for (px, top) in row.iter_mut().zip(grid.line(layer, y, area)) {
                                *px = FilterOperator::Over.apply(*top, *px);
                            }
                        }
                    })
                }
                FilterOp::ColourMatrix { input, matrix } => {
                    let src = results.read(&grid, *input, space, over(*input))?;
                    grid.map(area, &src, |px| {
                        let c = straight(px);
                        premultiplied(std::array::from_fn(|row| {
                            let m = &matrix[row * 5..row * 5 + 5];
                            m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3] * c[3] + m[4]
                        }))
                    })
                }
                FilterOp::Transfer { input, functions } => {
                    let src = results.read(&grid, *input, space, over(*input))?;
                    grid.map(area, &src, |px| {
                        let c = straight(px);
                        premultiplied(std::array::from_fn(|i| functions[i].apply(c[i])))
                    })
                }
                FilterOp::Blur { input, sigma, edge } => {
                    let bounds = self.rect_of(*input);
                    let src = results.read(&grid, *input, space, over(*input))?;
                    // A picture with no colour (`SourceAlpha`, a shadow) has
                    // its alpha alone summed: sums of `w·±0` from 0 are +0.
                    let alone = par::map_ranges_min(
                        src.len(),
                        par::MIN_UNITS_PER_RUN,
                        grid.threads,
                        |first, n| src[first..first + n].iter().all(colourless),
                    );
                    if alone.into_iter().all(|alone| alone) {
                        blurred::<1>(&grid, src, area, bounds, *edge, *sigma)
                    } else {
                        blurred::<4>(&grid, src, area, bounds, *edge, *sigma)
                    }
                }
                FilterOp::Morphology {
                    input,
                    operator,
                    radius,
                } => {
                    if radius.iter().all(|v| *v > 0.0) {
                        let src = results.read(&grid, *input, space, over(*input))?;
                        let [rx, ry] = radius.map(|v| (v.round() as i64).max(1));
                        let across = extreme(&grid, &src, *operator, rx, (1, 0));
                        extreme(&grid, &across, *operator, ry, (0, 1))
                    } else {
                        vec![[0.0; 4]; r.pixels()]
                    }
                }
                FilterOp::Tile { input } => {
                    let bounds = self.rect_of(*input);
                    let src = results.read(&grid, *input, space, over(*input))?;
                    grid.paint(|x, y| grid.tap(&src, x, y, bounds, EdgeMode::Wrap))
                }
                FilterOp::Image { image } => {
                    let picture = inputs.images(IMAGE).nth(*image as usize).ok_or_else(|| {
                        PixlError::invalid(
                            &format!("steps[{i}].op.Image.image"),
                            format!("no image input {image}"),
                        )
                    })?;
                    taken(&grid, picture, &into, space, area)?
                }
                FilterOp::Displacement {
                    input,
                    map,
                    scale,
                    x: xc,
                    y: yc,
                } => {
                    let shift = results.read(&grid, *map, space, over(*map))?;
                    // The picture moved keeps its own space.
                    space = results.space(*input)?;
                    let src = results.read(&grid, *input, space, over(*input))?;
                    let [sx, sy] = scale.map(f64::from);
                    grid.paint(|x, y| {
                        let m = straight(shift[at(x, y)]);
                        let dx = sx * (f64::from(m[*xc as usize]) - 0.5);
                        let dy = sy * (f64::from(m[*yc as usize]) - 0.5);
                        grid.sample(
                            &src,
                            x as f64 + dx,
                            y as f64 + dy,
                            grid.rect,
                            EdgeMode::None,
                        )
                    })
                }
                FilterOp::Convolve { input, convolve } => {
                    let src = results.read(&grid, *input, space, over(*input))?;
                    convolved(&grid, &src, self.rect_of(*input), convolve)
                }
                FilterOp::Turbulence(t) => svg_light::turbulence(&grid, t, pixels(step.rect)),
                FilterOp::Lighting { input, lighting } => {
                    let src = results.read(&grid, *input, space, over(*input))?;
                    let of = pixels(step.rect).intersect(grid.rect);
                    svg_light::lit(&grid, &src, of, lighting, space)
                }
            };
            let own = pixels(step.rect).intersect(r);
            if own.is_empty() {
                out.fill([0.0; 4]);
            } else if own != r {
                let (lo, hi) = ((own.x - r.x) as usize, (own.right() - r.x) as usize);
                for (y, row) in (r.y..).zip(out.chunks_exact_mut(r.width as usize)) {
                    if y < own.y || y >= own.bottom() {
                        row.fill([0.0; 4]);
                    } else {
                        row[..lo].fill([0.0; 4]);
                        row[hi..].fill([0.0; 4]);
                    }
                }
            }
            for read in step.op.reads() {
                if let FilterIn::Step(k) = read
                    && last[k as usize] == i
                {
                    results.made[k as usize] = None;
                }
            }
            results.made.push(Some((out, space)));
        }
        results
            .made
            .pop()
            .flatten()
            .ok_or_else(|| PixlError::invariant(&cx.field, "a filter with no step"))
    }
}

impl Op for SvgFilter {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("source", ValueType::Image, Arity::Required),
            PortSpec::new("image", ValueType::Image, Arity::Variadic),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn at_scale(&self, scale: Rational) -> Option<NodeKind> {
        let s = scale.to_f64() as f32;
        Some(NodeKind::SvgFilter(SvgFilter {
            region: self.region.map(|v| v * s),
            steps: self
                .steps
                .iter()
                .map(|step| FilterStep {
                    rect: step.rect.map(|v| v * s),
                    space: step.space,
                    op: step.op.scaled(s),
                })
                .collect(),
        }))
    }

    fn validate(&self) -> Result<(), PixlError> {
        let finite = |r: [f32; 4]| r.iter().all(|v| v.is_finite()) && r[2] >= 0.0 && r[3] >= 0.0;
        if !finite(self.region) || self.region[2] == 0.0 || self.region[3] == 0.0 {
            return Err(PixlError::invalid(
                "region",
                "must be finite, with a width and a height above 0",
            ));
        }
        if !(1..=MAX_STEPS).contains(&self.steps.len()) {
            return Err(PixlError::invalid(
                "steps",
                format!("a filter holds 1..={MAX_STEPS} steps"),
            ));
        }
        if self.whole().pixels().saturating_mul(self.steps.len()) > MAX_WORK {
            return Err(PixlError::invalid(
                "region",
                format!("its pixels times the steps pass {MAX_WORK}"),
            ));
        }
        for (i, step) in self.steps.iter().enumerate() {
            let field = |of: &str| format!("steps[{i}].{of}");
            if !finite(step.rect) {
                return Err(PixlError::invalid(
                    &field("rect"),
                    "must be finite, with no negative side",
                ));
            }
            let later = |r: &FilterIn| matches!(r, FilterIn::Step(k) if *k as usize >= i);
            if step.op.reads().iter().any(later) {
                return Err(PixlError::invalid(
                    &field("op"),
                    "reads a step that does not come before it",
                ));
            }
            step.op
                .check()
                .map_err(|e| crate::graph::under(e, &field("op")))?;
        }
        Ok(())
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(self.whole()))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(self.whole())
    }

    fn ink(&self) -> Option<Ink> {
        Some(Ink::Within(self.whole()))
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(source), Some(out)) = (inputs.image(SOURCE), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no source to filter"));
        };
        let (buf, space) = self.run(cx, inputs, out)?;
        cx.cancel.check(&cx.field)?;
        let primaries = primaries_of_space(&ColourSpaceRef::Srgb)
            .ok_or_else(|| PixlError::invariant(&cx.field, "sRGB has primaries"))?;
        let back = pixlrgb::from_primaries(primaries);
        let whole = self.whole();
        let inner = out.intersect(whole);
        let (cancel, held): (_, &[Px]) = (cx.cancel, &buf);
        // The region's samples along row `y` of `out`, clear outside it.
        let line = move |y: i64| {
            let there = !inner.is_empty() && y >= inner.y && y < inner.bottom();
            let (lead, part) = if there {
                let at =
                    (y - whole.y) as usize * whole.width as usize + (inner.x - whole.x) as usize;
                (
                    (inner.x - out.x) as usize,
                    &held[at..][..inner.width as usize],
                )
            } else {
                (0, &held[..0])
            };
            let clear = std::iter::repeat([0.0f32; 4]);
            clear
                .clone()
                .take(lead)
                .chain(part.iter().copied())
                .chain(clear)
        };
        // Both planes are written once, where they are to lie.
        let w = out.width as usize;
        let mut rgb = vec![0.0f32; out.pixels() * 3];
        let mut alpha = vec![0.0f32; out.pixels()];
        if w > 0 {
            let rows = par::min_rows(w * 4);
            par::for_each_run_min(&mut rgb, w * 3, rows, &cx.threads, |y0, run| {
                for (r, row) in run.chunks_exact_mut(w * 3).enumerate() {
                    if cancel.requested() {
                        return;
                    }
                    let mut made = once_a_run(|px: Px| {
                        let [r, g, b, _] = straight(px);
                        let linear = [r, g, b].map(|v| match space {
                            FilterSpace::LinearRgb => v,
                            FilterSpace::Srgb => from_code(v, FilterSpace::LinearRgb),
                        });
                        let [r, g, b] = product(&back, linear);
                        [r, g, b, 0.0]
                    });
                    let y = out.y + (y0 + r) as i64;
                    for (to, px) in row.as_chunks_mut::<3>().0.iter_mut().zip(line(y)) {
                        let [r, g, b, _] = made(px);
                        *to = [r, g, b];
                    }
                }
            });
            par::for_each_run_min(&mut alpha, w, rows, &cx.threads, |y0, run| {
                for (r, row) in run.chunks_exact_mut(w).enumerate() {
                    let y = out.y + (y0 + r) as i64;
                    for (to, px) in row.iter_mut().zip(line(y)) {
                        *to = straight(px)[3];
                    }
                }
            });
        }
        cx.cancel.check(&cx.field)?;
        Ok(Value::Image(std::sync::Arc::new(ImageValue::new(
            out,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            source.colour,
        ))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{ColourState, Referred};

    const RECT: Rect = Rect {
        x: -3,
        y: 2,
        width: 41,
        height: 9,
    };

    fn bits(v: &[Px]) -> Vec<[u32; 4]> {
        v.iter().map(|px| px.map(f32::to_bits)).collect()
    }

    /// The blur as it was: each pass a row of sums at a time, in tap order.
    fn summed(
        grid: &Grid,
        src: &[Px],
        area: Rect,
        bounds: Rect,
        edge: EdgeMode,
        kernel: &[f64],
        (dx, dy): (i64, i64),
    ) -> Vec<Px> {
        let k = (kernel.len() / 2) as i64;
        grid.paint(|x, y| {
            if !(area.x..area.right()).contains(&x) || !(area.y..area.bottom()).contains(&y) {
                return [0.0; 4];
            }
            let mut acc = [0.0f64; 4];
            for (j, w) in (-k..=k).zip(kernel) {
                // The axis blurred along is read as the edge says; so is the
                // other, whose place does not move.
                let px = grid.tap(src, x + j * dx, y + j * dy, bounds, edge);
                for (a, v) in acc.iter_mut().zip(px) {
                    *a += w * f64::from(v);
                }
            }
            acc.map(|v| v as f32)
        })
    }

    #[test]
    fn a_blur_by_strips_is_the_blur() {
        // Wider than two strips, with rows and columns of several runs.
        let rect = Rect::new(-7, 3, 301, 70);
        let clear = |x: usize, y: usize| (40..230).contains(&x) || (20..45).contains(&y);
        let pictures = [false, true].map(|alone| {
            (0..rect.pixels())
                .map(|i| {
                    let (x, y) = (i % rect.width as usize, i / rect.width as usize);
                    // A gap of clear pixels, and a few specks in it.
                    if clear(x, y) && i % 977 != 0 {
                        return [0.0; 4];
                    }
                    let a = (i % 29) as f32 / 28.0;
                    let colour = |c: usize| {
                        if alone {
                            if (i + c).is_multiple_of(3) { -0.0 } else { 0.0 }
                        } else {
                            ((i * 7 + c) % 13) as f32 / 12.0 * a
                        }
                    };
                    [colour(0), colour(1), colour(2), a]
                })
                .collect::<Vec<Px>>()
        });
        let areas = [rect, Rect::new(2, 11, 270, 41), Rect::new(100, 30, 3, 2)];
        let within = [rect, Rect::new(5, 9, 200, 50)];
        // Narrow, wider than a strip, and wider than the picture.
        let sigmas = [0.6, 3.0, 25.0, 60.0];
        for threads in [1, 3] {
            let threads = par::Threads::Scoped(threads);
            let grid = Grid {
                rect,
                threads: &threads,
                cancel: Cancel::NONE,
            };
            for (alone, src) in pictures.iter().enumerate() {
                for edge in [EdgeMode::None, EdgeMode::Duplicate, EdgeMode::Wrap] {
                    for bounds in within {
                        for area in areas {
                            for sigma in sigmas {
                                let kernel = gaussian_kernel(sigma);
                                let at = format!("{alone} {edge:?} {bounds:?} {area:?} {sigma}");
                                let want =
                                    summed(&grid, src, area, bounds, edge, &kernel, (1, 0));
                                let four = blurred_across::<4>(
                                    &grid, src, area, bounds, edge, &kernel,
                                );
                                assert_eq!(bits(&four), bits(&want), "across {at}");
                                if alone == 1 {
                                    let one = blurred_across::<1>(
                                        &grid, src, area, bounds, edge, &kernel,
                                    );
                                    assert_eq!(bits(&one), bits(&want), "across, alpha {at}");
                                }
                                let want =
                                    summed(&grid, src, area, bounds, edge, &kernel, (0, 1));
                                let four =
                                    blurred_down::<4>(&grid, src, area, bounds, edge, &kernel);
                                assert_eq!(bits(&four), bits(&want), "down {at}");
                                if alone == 1 {
                                    let one = blurred_down::<1>(
                                        &grid, src, area, bounds, edge, &kernel,
                                    );
                                    assert_eq!(bits(&one), bits(&want), "down, alpha {at}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// The source read and a move between the spaces, a run of equal pixels
    /// at a time, are each pixel's own.
    #[test]
    fn runs_of_pixels_are_each_pixels_own() {
        let n = RECT.pixels();
        // Runs of one pixel, of clear ones and of single ones.
        let of = |i: usize| match i % 23 {
            0..=8 => (i / 23) as f32 * 0.07,
            9..=12 => -0.0,
            _ => (i % 17) as f32 / 13.0,
        };
        let rgb: Vec<f32> = (0..n * 3)
            .map(|i| of(i / 3) + (i % 3) as f32 * 0.1)
            .collect();
        let alpha: Vec<f32> = (0..n).map(|i| of(i).min(1.0)).collect();
        let threads = par::Threads::Scoped(3);
        let grid = Grid {
            rect: RECT,
            threads: &threads,
            cancel: Cancel::NONE,
        };
        let into = [[0.8, 0.15, 0.05], [0.1, 0.85, 0.05], [0.0, 0.1, 0.9]];
        let colour = ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        };
        for alpha in [Some(alpha), None] {
            let image = ImageValue::new(
                RECT,
                3,
                Pixels::Cpu(rgb.clone()),
                alpha.clone().map(Pixels::Cpu),
                colour,
            );
            let space = FilterSpace::Srgb;
            let got = taken(&grid, &image, &into, space, RECT).expect("taken");
            let want: Vec<Px> = (0..n)
                .map(|i| {
                    let a = alpha.as_ref().map_or(1.0, |a| a[i]);
                    if a <= 0.0 {
                        return [0.0; 4];
                    }
                    let c = std::array::from_fn(|c| rgb[i * 3 + c]);
                    let [r, g, b] = product(&into, c).map(|v| encoded(unit(v), space));
                    premultiplied([r, g, b, a])
                })
                .collect();
            assert_eq!(bits(&got), bits(&want));

            let back = in_space(&grid, &got, space, FilterSpace::LinearRgb, RECT);
            let want: Vec<Px> = got
                .iter()
                .map(|&px| {
                    if px[3] <= 0.0 {
                        return [0.0; 4];
                    }
                    let [r, g, b, a] = straight(px);
                    let [r, g, b] = [r, g, b].map(|v| from_code(v, FilterSpace::LinearRgb));
                    premultiplied([r, g, b, a])
                })
                .collect();
            assert_eq!(bits(&back), bits(&want));
        }
    }
}
