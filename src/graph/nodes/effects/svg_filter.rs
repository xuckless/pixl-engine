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
//! black. The node computes its whole region whatever part is asked, so a
//! region render is the full render cut.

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
    fn whole(&self) -> Rect {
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

    /// The pixel of `buf` (which covers the region) at canvas `(x, y)`,
    /// read as `edge` says past `bounds`.
    pub fn tap(&self, buf: &[Px], x: i64, y: i64, bounds: Rect, edge: EdgeMode) -> Px {
        let along = |v: i64, lo: i64, n: u32| -> Option<i64> {
            let n = i64::from(n);
            if n == 0 {
                return None;
            }
            match edge {
                EdgeMode::Duplicate => Some(v.clamp(lo, lo + n - 1)),
                EdgeMode::Wrap => Some(lo + (v - lo).rem_euclid(n)),
                EdgeMode::None => (v >= lo && v < lo + n).then_some(v),
            }
        };
        let r = self.rect;
        match (
            along(x, bounds.x, bounds.width),
            along(y, bounds.y, bounds.height),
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
        let (c00, c10, c01, c11) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
        std::array::from_fn(|k| {
            let top = c00[k] + (c10[k] - c00[k]) * u;
            let bottom = c01[k] + (c11[k] - c01[k]) * u;
            top + (bottom - top) * v
        })
    }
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
) -> Result<Vec<Px>, PixlError> {
    let rgb = image.rgb.cpu()?;
    let alpha = image.alpha.as_ref().map(Pixels::cpu).transpose()?;
    let (r, ch) = (image.rect, usize::from(image.channels));
    Ok(grid.paint(|x, y| {
        if x < r.x || x >= r.right() || y < r.y || y >= r.bottom() {
            return [0.0; 4];
        }
        let i = (y - r.y) as usize * r.width as usize + (x - r.x) as usize;
        let colour = std::array::from_fn(|c| rgb[i * ch + if ch == 1 { 0 } else { c }]);
        let [cr, cg, cb] = product(into, colour).map(|v| encoded(unit(v), space));
        premultiplied([cr, cg, cb, alpha.map_or(1.0, |a| a[i])])
    }))
}

/// `buf`, whose samples are in `from`, in `to`.
fn in_space<'a>(grid: &Grid, buf: &'a [Px], from: FilterSpace, to: FilterSpace) -> Cow<'a, [Px]> {
    if from == to {
        return Cow::Borrowed(buf);
    }
    let r = grid.rect;
    Cow::Owned(grid.paint(|x, y| {
        let [cr, cg, cb, a] =
            straight(buf[(y - r.y) as usize * r.width as usize + (x - r.x) as usize]);
        let moved = |v: f32| match to {
            FilterSpace::LinearRgb => from_code(v, to),
            FilterSpace::Srgb => encoded(v, to),
        };
        premultiplied([moved(cr), moved(cg), moved(cb), a])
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

/// The blur along one axis, `step` being `(1, 0)` or `(0, 1)`.
fn blurred(
    grid: &Grid,
    src: &[Px],
    bounds: Rect,
    edge: EdgeMode,
    sigma: f32,
    step: (i64, i64),
) -> Vec<Px> {
    let kernel = gaussian_kernel(sigma);
    let k = (kernel.len() / 2) as i64;
    grid.paint(|x, y| {
        let mut acc = [0.0f64; 4];
        for (j, w) in (-k..=k).zip(&kernel) {
            let px = grid.tap(src, x + j * step.0, y + j * step.1, bounds, edge);
            for (a, v) in acc.iter_mut().zip(px) {
                *a += w * f64::from(v);
            }
        }
        acc.map(|v| v as f32)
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

    /// `input` in the space `to`.
    fn read(
        &self,
        grid: &Grid,
        input: FilterIn,
        to: FilterSpace,
    ) -> Result<Cow<'_, [Px]>, PixlError> {
        Ok(match input {
            FilterIn::Source => in_space(grid, &self.source, FilterSpace::LinearRgb, to),
            FilterIn::SourceAlpha => {
                let r = grid.rect;
                Cow::Owned(grid.paint(|x, y| {
                    let i = (y - r.y) as usize * r.width as usize + (x - r.x) as usize;
                    [0.0, 0.0, 0.0, self.source[i][3]]
                }))
            }
            FilterIn::Step(k) => {
                let (buf, from) = self.step(k)?;
                in_space(grid, buf, from, to)
            }
        })
    }
}

impl SvgFilter {
    /// The steps run on the region: the last one's samples and their space.
    fn run(&self, cx: &EvalCx, inputs: &Inputs) -> Result<(Vec<Px>, FilterSpace), PixlError> {
        let grid = Grid {
            rect: self.whole(),
            threads: &cx.threads,
            cancel: cx.cancel,
        };
        let primaries = primaries_of_space(&ColourSpaceRef::Srgb)
            .ok_or_else(|| PixlError::invariant(&cx.field, "sRGB has primaries"))?;
        let into = pixlrgb::into_primaries(primaries);
        let source = taken(
            &grid,
            inputs
                .image(SOURCE)
                .ok_or_else(|| PixlError::invariant(&cx.field, "no source to filter"))?,
            &into,
            FilterSpace::LinearRgb,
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
        let rect_of = |input: FilterIn| match input {
            FilterIn::Source | FilterIn::SourceAlpha => grid.rect,
            FilterIn::Step(k) => pixels(self.steps[k as usize].rect).intersect(grid.rect),
        };
        for (i, step) in self.steps.iter().enumerate() {
            cx.cancel.check(&cx.field)?;
            let mut space = step.space;
            let r = grid.rect;
            let at =
                move |x: i64, y: i64| (y - r.y) as usize * r.width as usize + (x - r.x) as usize;
            let mut out = match &step.op {
                FilterOp::Flood { colour } => {
                    let [cr, cg, cb] =
                        [colour[0], colour[1], colour[2]].map(|v| from_code(v, space));
                    let px = premultiplied([cr, cg, cb, colour[3]]);
                    grid.paint(|_, _| px)
                }
                FilterOp::Offset { input, by } => {
                    let src = results.read(&grid, *input, space)?;
                    let [dx, dy] = by.map(f64::from);
                    grid.paint(|x, y| {
                        grid.sample(
                            &src,
                            x as f64 - dx,
                            y as f64 - dy,
                            grid.rect,
                            EdgeMode::None,
                        )
                    })
                }
                FilterOp::Blend { input, under, mode } => {
                    let a = results.read(&grid, *input, space)?;
                    let b = results.read(&grid, *under, space)?;
                    grid.paint(|x, y| mode.apply(a[at(x, y)], b[at(x, y)]))
                }
                FilterOp::Composite {
                    input,
                    under,
                    operator,
                } => {
                    let a = results.read(&grid, *input, space)?;
                    let b = results.read(&grid, *under, space)?;
                    grid.paint(|x, y| operator.apply(a[at(x, y)], b[at(x, y)]))
                }
                FilterOp::Merge { inputs } => {
                    let mut top = vec![[0.0f32; 4]; r.pixels()];
                    for input in inputs {
                        let over = results.read(&grid, *input, space)?;
                        top = grid.paint(|x, y| {
                            FilterOperator::Over.apply(over[at(x, y)], top[at(x, y)])
                        });
                    }
                    top
                }
                FilterOp::ColourMatrix { input, matrix } => {
                    let src = results.read(&grid, *input, space)?;
                    grid.paint(|x, y| {
                        let c = straight(src[at(x, y)]);
                        premultiplied(std::array::from_fn(|row| {
                            let m = &matrix[row * 5..row * 5 + 5];
                            m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3] * c[3] + m[4]
                        }))
                    })
                }
                FilterOp::Transfer { input, functions } => {
                    let src = results.read(&grid, *input, space)?;
                    grid.paint(|x, y| {
                        let c = straight(src[at(x, y)]);
                        premultiplied(std::array::from_fn(|i| functions[i].apply(c[i])))
                    })
                }
                FilterOp::Blur { input, sigma, edge } => {
                    let bounds = rect_of(*input);
                    let mut buf = results.read(&grid, *input, space)?.into_owned();
                    for (sigma, axis) in sigma.iter().zip([(1, 0), (0, 1)]) {
                        if *sigma > 0.0 {
                            buf = blurred(&grid, &buf, bounds, *edge, *sigma, axis);
                        }
                    }
                    buf
                }
                FilterOp::Morphology {
                    input,
                    operator,
                    radius,
                } => {
                    if radius.iter().all(|v| *v > 0.0) {
                        let src = results.read(&grid, *input, space)?;
                        let [rx, ry] = radius.map(|v| (v.round() as i64).max(1));
                        let across = extreme(&grid, &src, *operator, rx, (1, 0));
                        extreme(&grid, &across, *operator, ry, (0, 1))
                    } else {
                        vec![[0.0; 4]; r.pixels()]
                    }
                }
                FilterOp::Tile { input } => {
                    let bounds = rect_of(*input);
                    let src = results.read(&grid, *input, space)?;
                    grid.paint(|x, y| grid.tap(&src, x, y, bounds, EdgeMode::Wrap))
                }
                FilterOp::Image { image } => {
                    let picture = inputs.images(IMAGE).nth(*image as usize).ok_or_else(|| {
                        PixlError::invalid(
                            &format!("steps[{i}].op.Image.image"),
                            format!("no image input {image}"),
                        )
                    })?;
                    taken(&grid, picture, &into, space)?
                }
                FilterOp::Displacement {
                    input,
                    map,
                    scale,
                    x: xc,
                    y: yc,
                } => {
                    let shift = results.read(&grid, *map, space)?;
                    // The picture moved keeps its own space.
                    space = results.space(*input)?;
                    let src = results.read(&grid, *input, space)?;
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
                    let src = results.read(&grid, *input, space)?;
                    convolved(&grid, &src, rect_of(*input), convolve)
                }
                FilterOp::Turbulence(t) => svg_light::turbulence(&grid, t, pixels(step.rect)),
                FilterOp::Lighting { input, lighting } => {
                    let src = results.read(&grid, *input, space)?;
                    let of = pixels(step.rect).intersect(grid.rect);
                    svg_light::lit(&grid, &src, of, lighting, space)
                }
            };
            let own = pixels(step.rect);
            if own.intersect(r) != r {
                for (k, px) in out.iter_mut().enumerate() {
                    let (x, y) = (
                        r.x + (k % r.width as usize) as i64,
                        r.y + (k / r.width as usize) as i64,
                    );
                    if x < own.x || x >= own.right() || y < own.y || y >= own.bottom() {
                        *px = [0.0; 4];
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
        let (buf, space) = self.run(cx, inputs)?;
        cx.cancel.check(&cx.field)?;
        let primaries = primaries_of_space(&ColourSpaceRef::Srgb)
            .ok_or_else(|| PixlError::invariant(&cx.field, "sRGB has primaries"))?;
        let back = pixlrgb::from_primaries(primaries);
        let whole = self.whole();
        let grid = Grid {
            rect: out,
            threads: &cx.threads,
            cancel: cx.cancel,
        };
        let made = grid.paint(|x, y| {
            // The region's samples, clear outside it.
            let inside = x >= whole.x && x < whole.right() && y >= whole.y && y < whole.bottom();
            let px = if inside {
                buf[(y - whole.y) as usize * whole.width as usize + (x - whole.x) as usize]
            } else {
                [0.0; 4]
            };
            let [r, g, b, a] = straight(px);
            let linear = [r, g, b].map(|v| match space {
                FilterSpace::LinearRgb => v,
                FilterSpace::Srgb => from_code(v, FilterSpace::LinearRgb),
            });
            let [r, g, b] = product(&back, linear);
            [r, g, b, a]
        });
        cx.cancel.check(&cx.field)?;
        let rgb = made.iter().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let alpha = made.iter().map(|p| p[3]).collect();
        Ok(Value::Image(std::sync::Arc::new(ImageValue::new(
            out,
            3,
            Pixels::Cpu(rgb),
            Some(Pixels::Cpu(alpha)),
            source.colour,
        ))))
    }
}
