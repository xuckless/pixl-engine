//! Light from a picture of the surroundings: its diffuse light as nine
//! spherical-harmonic numbers (Ramamoorthi and Hanrahan 2001), its mirrored
//! light blurred ahead of time for a few roughnesses, and the BRDF's part of
//! the split sum as an analytic fit (Karis 2014).

use std::f64::consts::{PI, TAU};

use super::shade::{V3, dot, unit};
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::graph::ImageValue;
use crate::par;

/// The roughnesses the mirrored light is made for; between them by a line.
const ROUGHNESSES: [f64; 5] = [0.2, 0.4, 0.6, 0.8, 1.0];
/// The blurred maps' size, and the source's when it is blurred.
const BLURRED: (usize, usize) = (64, 32);
const SOURCE: (usize, usize) = (128, 64);

/// The words of [`Environment::words`].
pub(crate) const RECORD: usize = 43;

/// A panorama ready to light with, in its own frame: its middle is −Z, its
/// top +Y, its right +X.
#[derive(Debug, Clone)]
pub struct Environment {
    /// The radiance as nine numbers a channel, the cosine already in them.
    diffuse: [V3; 9],
    sharp: Map,
    blurred: Vec<Map>,
}

/// An equirectangular picture, RGB.
#[derive(Debug, Clone)]
struct Map {
    width: usize,
    height: usize,
    rgb: Vec<[f32; 3]>,
}

impl Environment {
    /// Its maps' bytes, for the render cache.
    pub(crate) fn bytes(&self) -> usize {
        std::iter::once(&self.sharp)
            .chain(&self.blurred)
            .map(|m| std::mem::size_of_val(m.rgb.as_slice()))
            .sum()
    }
}

/// The BRDF's part of the split sum at the cosine `n_v`: the mirrored light
/// is times `f0 · scale + offset`.
pub(crate) fn split_sum(n_v: f64, roughness: f64) -> (f64, f64) {
    let r = [
        1.0 - roughness,
        0.0425 - 0.0275 * roughness,
        1.04 - 0.572 * roughness,
        0.022 * roughness - 0.04,
    ];
    let glance = (r[0] * r[0]).min((-9.28 * n_v).exp2()) * r[0] + r[1];
    (r[2] - 1.04 * glance, r[3] + 1.04 * glance)
}

impl Map {
    /// The way to the texel at `(x, y)` (its middle at a half).
    fn way(&self, x: f64, y: f64) -> V3 {
        let round = (x / self.width as f64 - 0.5) * TAU;
        let down = y / self.height as f64 * PI;
        [
            down.sin() * round.sin(),
            down.cos(),
            -down.sin() * round.cos(),
        ]
    }

    /// The solid angle of a texel in row `y`.
    fn angle(&self, y: usize) -> f64 {
        let edge = |y: usize| (y as f64 / self.height as f64 * PI).cos();
        TAU / self.width as f64 * (edge(y) - edge(y + 1))
    }

    /// Every texel: its way, its solid angle, its light.
    fn texels(&self) -> impl Iterator<Item = (V3, f64, V3)> + '_ {
        self.rgb.iter().enumerate().map(|(i, c)| {
            let (x, y) = (i % self.width, i / self.width);
            (
                self.way(x as f64 + 0.5, y as f64 + 0.5),
                self.angle(y),
                c.map(f64::from),
            )
        })
    }

    /// Toward `d`, between texels by lines; round the sides, held at the
    /// poles.
    fn read(&self, d: V3) -> V3 {
        let x = (d[0].atan2(-d[2]) / TAU + 0.5) * self.width as f64 - 0.5;
        let y = d[1].clamp(-1.0, 1.0).acos() / PI * self.height as f64 - 0.5;
        let (x0, y0) = (x.floor(), y.floor());
        let (tx, ty) = (x - x0, y - y0);
        let at = |i: i64, j: i64| {
            let i = i.rem_euclid(self.width as i64) as usize;
            let j = j.clamp(0, self.height as i64 - 1) as usize;
            self.rgb[j * self.width + i].map(f64::from)
        };
        let (i, j) = (x0 as i64, y0 as i64);
        let (a, b, c, e) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
        [0, 1, 2].map(|k| {
            let top = a[k] + (b[k] - a[k]) * tx;
            let bottom = c[k] + (e[k] - c[k]) * tx;
            top + (bottom - top) * ty
        })
    }

    /// The mean over boxes, at most `width × height` of them.
    fn smaller(&self, (width, height): (usize, usize)) -> Map {
        let (width, height) = (width.min(self.width), height.min(self.height));
        let mut rgb = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let xs = x * self.width / width..(x + 1) * self.width / width;
                let ys = y * self.height / height..(y + 1) * self.height / height;
                let count = (xs.len() * ys.len()) as f64;
                let mut sum = [0.0f64; 3];
                for j in ys {
                    for i in xs.clone() {
                        for (s, c) in sum.iter_mut().zip(self.rgb[j * self.width + i]) {
                            *s += f64::from(c);
                        }
                    }
                }
                rgb.push(sum.map(|s| (s / count) as f32));
            }
        }
        Map { width, height, rgb }
    }

    /// The mean of this light round every way, weighted as a surface of
    /// `roughness` mirrors it seen from straight above.
    /// Left part made once `cancel` is asked for.
    fn mirrored(&self, roughness: f64, threads: &par::Threads, cancel: Cancel) -> Map {
        let a2 = roughness.powi(4);
        let texels: Vec<_> = self.texels().collect();
        let mut out = Map {
            width: BLURRED.0,
            height: BLURRED.1,
            rgb: Vec::new(),
        };
        let mut rgb = vec![[0f32; 3]; out.width * out.height];
        par::for_each_run_min(&mut rgb, 1, 16, threads, |first, run| {
            for (i, c) in run.iter_mut().enumerate() {
                if cancel.requested() {
                    return;
                }
                let k = first + i;
                let n = out.way((k % out.width) as f64 + 0.5, (k / out.width) as f64 + 0.5);
                let (mut sum, mut whole) = ([0.0f64; 3], 0.0f64);
                for (l, angle, light) in &texels {
                    let n_l = dot(n, *l);
                    if n_l <= 0.0 {
                        continue;
                    }
                    let h = unit([n[0] + l[0], n[1] + l[1], n[2] + l[2]]);
                    let n_h = dot(n, h);
                    let d = a2 / (n_h * n_h * (a2 - 1.0) + 1.0).powi(2);
                    let w = d * n_l * angle;
                    whole += w;
                    for (s, c) in sum.iter_mut().zip(light) {
                        *s += w * c;
                    }
                }
                *c = sum.map(|s| (s / whole.max(1e-300)) as f32);
            }
        });
        out.rgb = rgb;
        out
    }
}

/// The first nine real spherical harmonics toward `d`.
fn harmonics(d: V3) -> [f64; 9] {
    let [x, y, z] = d;
    [
        0.282_094_791_773_878_1,
        0.488_602_511_902_919_9 * y,
        0.488_602_511_902_919_9 * z,
        0.488_602_511_902_919_9 * x,
        1.092_548_430_592_079_2 * x * y,
        1.092_548_430_592_079_2 * y * z,
        0.315_391_565_252_520_05 * (3.0 * z * z - 1.0),
        1.092_548_430_592_079_2 * x * z,
        0.546_274_215_296_039_6 * (x * x - y * y),
    ]
}

impl Environment {
    /// `image` as a panorama, its light times `brightness`. Refused by
    /// `image` when a sample is below 0 or no number. `cancel` is read at each
    /// texel of a blurred map, and names `stage`.
    pub(crate) fn new(
        image: &ImageValue,
        brightness: f32,
        threads: &par::Threads,
        (cancel, stage): (Cancel, &str),
    ) -> Result<Environment, PixlError> {
        let ch = usize::from(image.channels);
        let samples = image.rgb.cpu()?;
        if image.rect.is_empty() || samples.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(PixlError::invalid(
                "image",
                "a panorama's samples are light: at least one, each finite and at least 0",
            ));
        }
        let sharp = Map {
            width: image.rect.width as usize,
            height: image.rect.height as usize,
            rgb: samples
                .chunks_exact(ch)
                .map(|px| [0, 1, 2].map(|c| px[c.min(ch - 1)] * brightness))
                .collect(),
        };
        let source = sharp.smaller(SOURCE);
        let mut diffuse = [[0.0f64; 3]; 9];
        for (way, angle, light) in source.texels() {
            for (sum, h) in diffuse.iter_mut().zip(harmonics(way)) {
                for (s, c) in sum.iter_mut().zip(light) {
                    *s += h * angle * c;
                }
            }
        }
        // The cosine's own harmonics, over π: what a white surface sends back.
        const COSINE: [f64; 9] = [
            1.0,
            2.0 / 3.0,
            2.0 / 3.0,
            2.0 / 3.0,
            0.25,
            0.25,
            0.25,
            0.25,
            0.25,
        ];
        for (sum, by) in diffuse.iter_mut().zip(COSINE) {
            *sum = sum.map(|s| s * by);
        }
        let mut blurred = Vec::with_capacity(ROUGHNESSES.len());
        for roughness in ROUGHNESSES {
            blurred.push(source.mirrored(roughness, threads, cancel));
            cancel.check(stage)?;
        }
        Ok(Environment {
            diffuse,
            sharp,
            blurred,
        })
    }

    /// The words its maps add to `words`' `texels`.
    pub(crate) fn texel_words(&self) -> usize {
        let maps = std::iter::once(&self.sharp).chain(&self.blurred);
        maps.map(|m| m.rgb.len() * 3).sum()
    }

    /// As `ops/scene.wgsl` reads it: the way `into` its frame by rows, the
    /// nine numbers, then where the sharp map lies and its size, and the same
    /// for the first blurred one, the rest after it, then 1 where it is drawn
    /// behind everything. The maps join `texels` and will lie from word
    /// `first`.
    pub(crate) fn words(
        &self,
        into: &[f64; 16],
        shown: bool,
        first: usize,
        texels: &mut Vec<u32>,
    ) -> [u32; RECORD] {
        let mut words = [0; RECORD];
        let turn = (0..3).flat_map(|r| [into[r], into[4 + r], into[8 + r]]);
        for (w, v) in words
            .iter_mut()
            .zip(turn.chain(self.diffuse.into_iter().flatten()))
        {
            *w = (v as f32).to_bits();
        }
        let sharp = self.sharp.rgb.len() * 3;
        words[42] = u32::from(shown);
        words[36..42].copy_from_slice(&[
            first as u32,
            self.sharp.width as u32,
            self.sharp.height as u32,
            (first + sharp) as u32,
            BLURRED.0 as u32,
            BLURRED.1 as u32,
        ]);
        let maps = std::iter::once(&self.sharp).chain(&self.blurred);
        texels.extend(maps.flat_map(|m| m.rgb.iter().flatten().map(|v| v.to_bits())));
        words
    }

    /// The panorama itself toward `d` (unit, in this frame).
    pub(crate) fn sharp(&self, d: V3) -> V3 {
        self.sharp.read(d)
    }

    /// The diffuse light on a surface facing `normal` (unit, in this frame),
    /// in output units.
    pub(crate) fn diffuse(&self, normal: V3) -> V3 {
        let mut diffuse = [0.0f64; 3];
        for (light, h) in self.diffuse.iter().zip(harmonics(normal)) {
            for (d, l) in diffuse.iter_mut().zip(light) {
                *d += h * l;
            }
        }
        diffuse.map(|d| d.max(0.0))
    }

    /// The light a surface of `roughness` mirrors toward `off` (unit, in
    /// this frame), in output units.
    pub(crate) fn mirror(&self, off: V3, roughness: f64) -> V3 {
        let above = ROUGHNESSES.partition_point(|r| *r <= roughness);
        let map = |k: usize| match k {
            0 => (0.0, &self.sharp),
            k => (ROUGHNESSES[k - 1], &self.blurred[k - 1]),
        };
        let (low, below) = map(above);
        if above == ROUGHNESSES.len() {
            below.read(off)
        } else {
            let (high, next) = map(above + 1);
            let t = (roughness - low) / (high - low);
            let (a, b) = (below.read(off), next.read(off));
            [0, 1, 2].map(|c| a[c] + (b[c] - a[c]) * t)
        }
    }
}
