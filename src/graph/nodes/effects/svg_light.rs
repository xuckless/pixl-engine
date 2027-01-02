//! `SvgFilter`'s generator and lighting: `feTurbulence` by the
//! specification's own generator, `feDiffuseLighting` and
//! `feSpecularLighting` by its surface normals (Filter Effects 1).

use serde::{Deserialize, Serialize};

use super::svg_filter::{
    EdgeMode, FilterSpace, Grid, MAX_OCTAVES, Px, from_code, premultiplied, unit,
};
use crate::error::PixlError;
use crate::graph::Rect;

/// `feTurbulence`, evaluated in the element's user space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Turbulence {
    /// `baseFrequency` across and down, cycles a user unit, at least 0.
    pub frequency: [f32; 2],
    /// `1..=16` is drawn; 0 is transparent black.
    pub octaves: u32,
    /// `seed`, truncated.
    pub seed: i32,
    /// `stitchTiles="stitch"`: the noise wraps at the step's rectangle.
    pub stitch: bool,
    /// What is summed.
    pub kind: TurbulenceKind,
    /// Where user `(0, 0)` lies, canvas pixels.
    pub origin: [f32; 2],
    /// Canvas pixels a user unit, not 0.
    pub scale: [f32; 2],
}

/// `type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(missing_docs)]
pub enum TurbulenceKind {
    FractalNoise,
    Turbulence,
}

impl Turbulence {
    pub(crate) fn check(&self) -> Result<(), PixlError> {
        if !self.frequency.iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(PixlError::invalid("frequency", "must be at least 0"));
        }
        if self.octaves > MAX_OCTAVES {
            return Err(PixlError::invalid(
                "octaves",
                format!("must be at most {MAX_OCTAVES}"),
            ));
        }
        let finite = self.origin.iter().chain(&self.scale).all(|v| v.is_finite());
        if !finite || self.scale.contains(&0.0) {
            return Err(PixlError::invalid("scale", "must be finite and not 0"));
        }
        Ok(())
    }
}

/// `feDiffuseLighting` or `feSpecularLighting`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Lighting {
    /// The height of alpha 1, canvas pixels.
    pub surface_scale: f32,
    /// `kernelUnitLength`: canvas pixels between the normal's samples.
    pub unit: [f32; 2],
    /// `lighting-color`, sRGB code values.
    pub colour: [f32; 3],
    /// The light; `x` and `y` canvas pixels, `z` towards the viewer.
    pub light: Light,
    /// The reflection.
    pub model: Reflection,
}

/// The light source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub enum Light {
    /// Degrees.
    Distant { azimuth: f32, elevation: f32 },
    Point {
        at: [f32; 3],
    },
    /// `cone` is `limitingConeAngle` in degrees.
    Spot {
        at: [f32; 3],
        to: [f32; 3],
        exponent: f32,
        cone: Option<f32>,
    },
}

/// Which reflection is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
#[allow(missing_docs)]
pub enum Reflection {
    /// `diffuseConstant`, at least 0; opaque.
    Diffuse { constant: f32 },
    /// `specularConstant`, at least 0, and `specularExponent`, `1..=128`;
    /// the alpha is the largest colour.
    Specular { constant: f32, exponent: f32 },
}

impl Lighting {
    pub(crate) fn check(&self) -> Result<(), PixlError> {
        let light = match &self.light {
            Light::Distant { azimuth, elevation } => vec![*azimuth, *elevation],
            Light::Point { at } => at.to_vec(),
            Light::Spot {
                at,
                to,
                exponent,
                cone,
            } => [&at[..], &to[..], &[*exponent, cone.unwrap_or(0.0)]].concat(),
        };
        if !light.iter().all(|v| v.is_finite()) {
            return Err(PixlError::invalid("light", "must be finite"));
        }
        if !self.surface_scale.is_finite() {
            return Err(PixlError::invalid("surface_scale", "must be finite"));
        }
        if !self.unit.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(PixlError::invalid("unit", "must be above 0"));
        }
        if !self.colour.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err(PixlError::invalid("colour", "must be in 0..=1"));
        }
        let (constant, exponent) = match self.model {
            Reflection::Diffuse { constant } => (constant, 1.0),
            Reflection::Specular { constant, exponent } => (constant, exponent),
        };
        if !(constant.is_finite() && constant >= 0.0) {
            return Err(PixlError::invalid("model", "the constant is at least 0"));
        }
        if !(1.0..=128.0).contains(&exponent) {
            return Err(PixlError::invalid("model", "the exponent is in 1..=128"));
        }
        Ok(())
    }
}

// ── Turbulence: the specification's reference code ──────────────────────────

const RAND_M: i64 = 2_147_483_647;
const RAND_A: i64 = 16_807;
const RAND_Q: i64 = 127_773;
const RAND_R: i64 = 2_836;
const B_SIZE: usize = 0x100;
const B_MASK: i64 = 0xff;
const PERLIN_N: f64 = 4096.0;

fn random(seed: i64) -> i64 {
    let next = RAND_A * (seed % RAND_Q) - RAND_R * (seed / RAND_Q);
    if next <= 0 { next + RAND_M } else { next }
}

struct Lattice {
    selector: [usize; B_SIZE + B_SIZE + 2],
    gradient: [[[f64; 2]; B_SIZE + B_SIZE + 2]; 4],
}

impl Lattice {
    fn new(seed: i32) -> Box<Lattice> {
        let mut seed = i64::from(seed);
        if seed <= 0 {
            seed = -(seed % (RAND_M - 1)) + 1;
        }
        seed = seed.min(RAND_M - 1);
        let mut l = Box::new(Lattice {
            selector: [0; B_SIZE + B_SIZE + 2],
            gradient: [[[0.0; 2]; B_SIZE + B_SIZE + 2]; 4],
        });
        for channel in &mut l.gradient {
            for (i, g) in channel.iter_mut().take(B_SIZE).enumerate() {
                l.selector[i] = i;
                for v in g.iter_mut() {
                    seed = random(seed);
                    *v = ((seed % (2 * B_SIZE as i64)) - B_SIZE as i64) as f64 / B_SIZE as f64;
                }
                let length = (g[0] * g[0] + g[1] * g[1]).sqrt();
                // The reference divides 0 by 0 here; such a gradient stays 0.
                if length > 0.0 {
                    *g = g.map(|v| v / length);
                }
            }
        }
        for i in (1..B_SIZE).rev() {
            seed = random(seed);
            l.selector.swap(i, (seed % B_SIZE as i64) as usize);
        }
        for i in 0..B_SIZE + 2 {
            l.selector[B_SIZE + i] = l.selector[i];
            for channel in &mut l.gradient {
                channel[B_SIZE + i] = channel[i];
            }
        }
        l
    }

    /// `noise2`; `wrap` is `(width, wrap)` of a stitched tile on each axis.
    fn noise(&self, channel: usize, at: [f64; 2], wrap: Option<[(i64, i64); 2]>) -> f64 {
        let axis = |k: usize| {
            let t = at[k] + PERLIN_N;
            let whole = t as i64;
            let (mut low, mut high) = (whole, whole.saturating_add(1));
            if let Some(wrap) = wrap {
                let (width, edge) = wrap[k];
                if low >= edge {
                    low -= width;
                }
                if high >= edge {
                    high -= width;
                }
            }
            let part = t - whole as f64;
            (
                (low & B_MASK) as usize,
                (high & B_MASK) as usize,
                part,
                part - 1.0,
            )
        };
        let (bx0, bx1, rx0, rx1) = axis(0);
        let (by0, by1, ry0, ry1) = axis(1);
        let (i, j) = (self.selector[bx0], self.selector[bx1]);
        let s = |t: f64| t * t * (3.0 - 2.0 * t);
        let lerp = |t: f64, a: f64, b: f64| a + t * (b - a);
        let dot = |b: usize, x: f64, y: f64| {
            let g = self.gradient[channel][b];
            x * g[0] + y * g[1]
        };
        let a = lerp(
            s(rx0),
            dot(self.selector[i + by0], rx0, ry0),
            dot(self.selector[j + by0], rx1, ry0),
        );
        let b = lerp(
            s(rx0),
            dot(self.selector[i + by1], rx0, ry1),
            dot(self.selector[j + by1], rx1, ry1),
        );
        lerp(s(ry0), a, b)
    }
}

/// `feTurbulence` on the region, its stitched tile the rectangle `tile`.
pub(crate) fn turbulence(grid: &Grid, t: &Turbulence, tile: Rect) -> Vec<Px> {
    if t.octaves == 0 {
        return grid.paint(|_, _| [0.0; 4]);
    }
    let lattice = Lattice::new(t.seed);
    let origin = t.origin.map(f64::from);
    let scale = t.scale.map(f64::from);
    let mut frequency = t.frequency.map(f64::from);
    // A stitched tile holds a whole number of periods, so the frequency moves
    // to the nearer of the two that give one.
    let size = [
        f64::from(tile.width) / scale[0].abs(),
        f64::from(tile.height) / scale[1].abs(),
    ];
    let corner = [
        (tile.x as f64 - origin[0]) / scale[0],
        (tile.y as f64 - origin[1]) / scale[1],
    ];
    let stitched = (t.stitch && size.iter().all(|v| *v > 0.0)).then(|| {
        std::array::from_fn::<(i64, i64), 2, _>(|k| {
            let f = &mut frequency[k];
            if *f != 0.0 {
                let low = (size[k] * *f).floor() / size[k];
                let high = (size[k] * *f).ceil() / size[k];
                *f = if *f / low < high / *f { low } else { high };
            }
            let width = (size[k] * *f + 0.5) as i64;
            let wrap = (corner[k] * *f + PERLIN_N) as i64;
            (width, wrap.saturating_add(width))
        })
    });
    grid.paint(|x, y| {
        // The pixel's centre in user space.
        let point = [
            (x as f64 + 0.5 - origin[0]) / scale[0],
            (y as f64 + 0.5 - origin[1]) / scale[1],
        ];
        let value = |channel: usize| {
            let mut at = [point[0] * frequency[0], point[1] * frequency[1]];
            let mut wrap = stitched;
            let (mut sum, mut ratio) = (0.0, 1.0);
            for _ in 0..t.octaves {
                let noise = lattice.noise(channel, at, wrap);
                sum += match t.kind {
                    TurbulenceKind::FractalNoise => noise,
                    TurbulenceKind::Turbulence => noise.abs(),
                } / ratio;
                at = at.map(|v| v * 2.0);
                ratio *= 2.0;
                wrap = wrap.map(|w| {
                    w.map(|(width, edge)| {
                        (
                            width.saturating_mul(2),
                            edge.saturating_mul(2).saturating_sub(PERLIN_N as i64),
                        )
                    })
                });
            }
            let sum = match t.kind {
                TurbulenceKind::FractalNoise => (sum + 1.0) / 2.0,
                TurbulenceKind::Turbulence => sum,
            };
            unit(sum as f32)
        };
        premultiplied(std::array::from_fn(value))
    })
}

// ── Lighting ────────────────────────────────────────────────────────────────

fn normalised(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if n > 0.0 { v.map(|c| c / n) } else { [0.0; 3] }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The difference's two offsets and the other axis's three weights at a
/// pixel with nothing before it, nothing after it, or both: the
/// specification's nine Sobel kernels are their products.
const SIDES: [(f64, f64, [f64; 3]); 3] = [
    (0.0, 1.0, [0.0, 2.0, 1.0]),
    (-1.0, 0.0, [1.0, 2.0, 0.0]),
    (-1.0, 1.0, [1.0, 2.0, 1.0]),
];

/// The light on the surface whose height is `src`'s alpha, over `of`.
pub(crate) fn lit(
    grid: &Grid,
    src: &[Px],
    of: Rect,
    l: &Lighting,
    space: FilterSpace,
) -> Vec<Px> {
    let colour = l.colour.map(|v| f64::from(from_code(v, space)));
    let height = f64::from(l.surface_scale);
    let step = l.unit.map(f64::from);
    let alpha = |x: f64, y: f64| f64::from(grid.sample(src, x, y, of, EdgeMode::Duplicate)[3]);
    grid.paint(|x, y| {
        let (px, py) = (x as f64, y as f64);
        let side = |at: f64, low: i64, high: i64, step: f64| {
            if at - step < low as f64 {
                SIDES[0]
            } else if at + step > (high - 1) as f64 {
                SIDES[1]
            } else {
                SIDES[2]
            }
        };
        let across = side(px, of.x, of.right(), step[0]);
        let down = side(py, of.y, of.bottom(), step[1]);
        // The slope along `axis`, `a` its side and `b` the other axis's.
        let slope = |axis: usize, a: (f64, f64, [f64; 3]), b: (f64, f64, [f64; 3])| {
            let (mut sum, mut weights) = (0.0, 0.0);
            for (k, weight) in b.2.into_iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                let off = (k as f64 - 1.0) * step[1 - axis];
                let read = |d: f64| {
                    let d = d * step[axis];
                    if axis == 0 {
                        alpha(px + d, py + off)
                    } else {
                        alpha(px + off, py + d)
                    }
                };
                sum += weight * (read(a.1) - read(a.0));
                weights += weight;
            }
            -height * 2.0 / (weights * (a.1 - a.0)) * sum / step[axis]
        };
        let normal = normalised([slope(0, across, down), slope(1, down, across), 1.0]);
        let surface = [px + 0.5, py + 0.5, height * alpha(px, py)];
        let towards = |at: &[f32; 3]| {
            normalised(std::array::from_fn(|k| f64::from(at[k]) - surface[k]))
        };
        let (light, strength) = match &l.light {
            Light::Distant { azimuth, elevation } => {
                let (a, e) = (
                    f64::from(*azimuth).to_radians(),
                    f64::from(*elevation).to_radians(),
                );
                ([a.cos() * e.cos(), a.sin() * e.cos(), e.sin()], 1.0)
            }
            Light::Point { at } => (towards(at), 1.0),
            Light::Spot {
                at,
                to,
                exponent,
                cone,
            } => {
                let light = towards(at);
                let axis = normalised(std::array::from_fn(|k| f64::from(to[k] - at[k])));
                let along = -dot(light, axis);
                let outside = cone.is_some_and(|c| along < f64::from(c).abs().to_radians().cos());
                let strength = if along <= 0.0 || outside {
                    0.0
                } else {
                    along.powf(f64::from(*exponent))
                };
                (light, strength)
            }
        };
        let (amount, opaque) = match l.model {
            Reflection::Diffuse { constant } => {
                (f64::from(constant) * dot(normal, light).max(0.0), true)
            }
            Reflection::Specular { constant, exponent } => {
                let half = normalised([light[0], light[1], light[2] + 1.0]);
                let shine = dot(normal, half).max(0.0).powf(f64::from(exponent));
                (f64::from(constant) * shine, false)
            }
        };
        let [r, g, b] = colour.map(|c| unit((amount * strength * c) as f32));
        let a = if opaque { 1.0 } else { r.max(g).max(b) };
        [r, g, b, a]
    })
}
