//! Reflections of the scene in itself: rays from a mirroring surface over
//! the half vectors its roughness spreads them by, each met with every
//! triangle through a tree of boxes by Woop, Benthin and Wald's watertight
//! test (2013). `raster` shades what a ray meets.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use super::shade::{V3, cross, dot, sub, unit};
use crate::error::PixlError;
use crate::graph::value::Faces;

/// Whether surfaces mirror the scene.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Reflections {
    /// A surface mirrors the environments' blurred maps only.
    None,
    /// A `MetallicRoughness` surface no rougher than `max_roughness` mirrors
    /// what rays from it meet: the scene's surfaces, each shaded with its
    /// lights, shadows and environments, and past them the environments'
    /// sharp maps. One bounce: what a ray meets mirrors only the
    /// environments.
    Traced {
        /// Rays a lit coverage sample, `1..=256` (a perfect mirror casts
        /// one).
        samples: u32,
        /// The roughest surface that is traced, `0..=1`.
        max_roughness: f32,
        /// World units a ray starts off the surface along its normal, at
        /// least 0: more if a surface mirrors itself in specks, less if a
        /// reflection leaves its object.
        bias: f64,
    },
}

impl Reflections {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let Reflections::Traced {
            samples,
            max_roughness,
            bias,
        } = *self
        else {
            return Ok(());
        };
        let refuse =
            |leaf: &str, why: &str| Err(PixlError::invalid(&format!("{field}.Traced.{leaf}"), why));
        if !(1..=256).contains(&samples) {
            return refuse("samples", "must be in 1..=256");
        }
        if !(0.0..=1.0).contains(&max_roughness) {
            return refuse("max_roughness", "must be in 0..=1");
        }
        if !(bias.is_finite() && bias >= 0.0) {
            return refuse("bias", "must be finite and at least 0");
        }
        Ok(())
    }
}

/// The most boxes a ray keeps waiting, `ops/scene.wgsl`'s too. A box is split
/// into halves by count, so 2^24 triangles make a tree 22 boxes deep.
const STACK: usize = 32;
/// The most triangles in a leaf.
const LEAF: usize = 4;

/// A box of the tree: a leaf holds `count` of [`Bvh::order`] from `first`; an
/// inner box (`count` 0) the boxes `first` and `first + 1`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Bound {
    pub low: V3,
    pub high: V3,
    pub first: u32,
    pub count: u32,
}

/// The tree of boxes over a scene's triangles, the root first.
pub(crate) struct Bvh {
    pub boxes: Vec<Bound>,
    /// The triangles' numbers, leaf after leaf.
    pub order: Vec<u32>,
}

fn take_in((low, high): &mut (V3, V3), p: V3) {
    for c in 0..3 {
        low[c] = low[c].min(p[c]);
        high[c] = high[c].max(p[c]);
    }
}

const NOTHING: (V3, V3) = ([f64::MAX; 3], [f64::MIN; 3]);

/// The places along an axis a run of triangles may be split at, one fewer.
const BINS: usize = 16;

/// Half a box's surface: the chance that a ray meets it goes by this.
fn surface((low, high): (V3, V3)) -> f64 {
    let d = sub(high, low).map(|v| v.max(0.0));
    d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
}

/// Where the triangles `held` (each its bin and its box) are split so that a ray
/// has the least to test: the last bin of the first side, and that side's count.
/// `None` where they all lie in one bin.
fn split(held: impl Iterator<Item = (usize, (V3, V3))>) -> Option<(usize, usize)> {
    let mut bins = [(NOTHING, 0usize); BINS];
    for (k, (low, high)) in held {
        take_in(&mut bins[k].0, low);
        take_in(&mut bins[k].0, high);
        bins[k].1 += 1;
    }
    let add = |(mut bound, count): ((V3, V3), usize), (more, n): ((V3, V3), usize)| {
        if n > 0 {
            take_in(&mut bound, more.0);
            take_in(&mut bound, more.1);
        }
        (bound, count + n)
    };
    let empty = (NOTHING, 0);
    // What lies past each bin, then what lies up to it.
    let mut past = [empty; BINS];
    for k in (0..BINS - 1).rev() {
        past[k] = add(past[k + 1], bins[k + 1]);
    }
    let cost = |(bound, n): ((V3, V3), usize)| surface(bound) * n as f64;
    let mut before = empty;
    let mut best: Option<(f64, usize, usize)> = None;
    for k in 0..BINS - 1 {
        before = add(before, bins[k]);
        if before.1 == 0 || past[k].1 == 0 {
            continue;
        }
        let both = cost(before) + cost(past[k]);
        if best.is_none_or(|(least, ..)| both < least) {
            best = Some((both, k, before.1));
        }
    }
    best.map(|(_, k, n)| (k, n))
}

impl Bvh {
    /// Over `count` triangles, the same tree for the same triangles.
    pub(crate) fn of(count: usize, corners: impl Fn(u32) -> [V3; 3]) -> Bvh {
        let middle = |i: u32| {
            let [a, b, c] = corners(i);
            [0, 1, 2].map(|k| a[k] + b[k] + c[k])
        };
        let none = Bound {
            low: [0.0; 3],
            high: [0.0; 3],
            first: 0,
            count: 0,
        };
        let mut order: Vec<u32> = (0..count as u32).collect();
        let mut boxes = Vec::new();
        let mut waiting = Vec::new();
        if count > 0 {
            boxes.push(none);
            waiting.push((0, 0..count, 1));
        }
        while let Some((at, run, depth)) = waiting.pop() {
            let (mut bound, mut middles) = (NOTHING, NOTHING);
            for &i in &order[run.clone()] {
                for p in corners(i) {
                    take_in(&mut bound, p);
                }
                take_in(&mut middles, middle(i));
            }
            (boxes[at].low, boxes[at].high) = bound;
            if run.len() <= LEAF {
                boxes[at].first = run.start as u32;
                boxes[at].count = run.len() as u32;
                continue;
            }
            // Across the longest way, where the two boxes are least to test;
            // halved by count where there is no such place, or where a lopsided
            // tree would grow deeper than a walk remembers. Equals by number.
            let wide = sub(middles.1, middles.0);
            let axis = (1..3).fold(0, |a, k| if wide[k] > wide[a] { k } else { a });
            let bin = |i: u32| {
                let along = (middle(i)[axis] - middles.0[axis]) / wide[axis];
                ((along * BINS as f64) as usize).min(BINS - 1)
            };
            let shallow = depth + run.len().ilog2() as usize + 1 < STACK;
            let cut = (shallow && wide[axis] > 0.0)
                .then(|| {
                    split(order[run.clone()].iter().map(|&i| {
                        let mut bound = NOTHING;
                        for p in corners(i) {
                            take_in(&mut bound, p);
                        }
                        (bin(i), bound)
                    }))
                })
                .flatten();
            let half = match cut {
                Some((last, n)) => {
                    order[run.clone()].select_nth_unstable_by_key(n, |&i| (bin(i) > last, i));
                    n
                }
                None => {
                    let half = run.len() / 2;
                    order[run.clone()].select_nth_unstable_by(half, |&a, &b| {
                        middle(a)[axis].total_cmp(&middle(b)[axis]).then(a.cmp(&b))
                    });
                    half
                }
            };
            let child = boxes.len();
            boxes[at].first = child as u32;
            boxes.extend([none, none]);
            waiting.push((child, run.start..run.start + half, depth + 1));
            waiting.push((child + 1, run.start + half..run.end, depth + 1));
        }
        // A little wider than what they hold, so a flat box is met too.
        if let Some(root) = boxes.first() {
            let wide = sub(root.high, root.low);
            let pad = 1e-5 * wide[0].max(wide[1]).max(wide[2]);
            for b in &mut boxes {
                b.low = b.low.map(|v| v - pad);
                b.high = b.high.map(|v| v + pad);
            }
        }
        Bvh { boxes, order }
    }
}

/// Where a ray meets a triangle.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Met {
    /// Along the ray, in its direction's lengths.
    pub t: f64,
    pub face: u32,
    /// The corners' weights.
    pub w: V3,
    /// Met from behind.
    pub back: bool,
}

/// A ray made ready for the watertight test.
pub(crate) struct Ray {
    origin: V3,
    /// The axes in the test's order, the longest of the direction last.
    k: [usize; 3],
    shear: V3,
    inverse: V3,
}

impl Ray {
    pub(crate) fn new(origin: V3, direction: V3) -> Ray {
        let d = direction;
        let z = (1..3).fold(0, |a, k| if d[k].abs() > d[a].abs() { k } else { a });
        let (mut x, mut y) = ((z + 1) % 3, (z + 2) % 3);
        if d[z] < 0.0 {
            std::mem::swap(&mut x, &mut y);
        }
        Ray {
            origin,
            k: [x, y, z],
            shear: [d[x] / d[z], d[y] / d[z], 1.0 / d[z]],
            // A way the ray does not go is crossed very far off.
            inverse: d.map(|v| if v.abs() > 1e-20 { 1.0 / v } else { 1e20 }),
        }
    }

    /// The triangle's distance, weights and side, where the ray goes through
    /// it ahead of its origin. A point on an edge or a corner is one
    /// triangle's of those that share it (the rasteriser's top-left rule, in
    /// the plane across the ray).
    fn meets(&self, corners: [V3; 3]) -> Option<(f64, V3, bool)> {
        let [kx, ky, kz] = self.k;
        let rel = corners.map(|p| sub(p, self.origin));
        let s = rel.map(|p| [p[kx] - self.shear[0] * p[kz], p[ky] - self.shear[1] * p[kz]]);
        // Each corner's opposite edge, from and to.
        let edges = [(1, 2), (2, 0), (0, 1)];
        let v = edges.map(|(a, b): (usize, usize)| s[b][0] * s[a][1] - s[b][1] * s[a][0]);
        let det = v[0] + v[1] + v[2];
        if det == 0.0 {
            return None;
        }
        let side = det.signum();
        for (value, (a, b)) in v.into_iter().zip(edges) {
            let (dx, dy) = (side * (s[b][0] - s[a][0]), side * (s[b][1] - s[a][1]));
            let owns = dy < 0.0 || (dy == 0.0 && dx > 0.0);
            if !(value * side > 0.0 || (value == 0.0 && owns)) {
                return None;
            }
        }
        let w = v.map(|v| v / det);
        let t = self.shear[2] * (w[0] * rel[0][kz] + w[1] * rel[1][kz] + w[2] * rel[2][kz]);
        (t > 0.0).then_some((t, w, det < 0.0))
    }

    /// Where the box is met, if no farther than `limit`.
    fn enters(&self, b: &Bound, limit: f64) -> Option<f64> {
        let (mut near, mut far) = (0.0f64, limit);
        for c in 0..3 {
            let a = (b.low[c] - self.origin[c]) * self.inverse[c];
            let z = (b.high[c] - self.origin[c]) * self.inverse[c];
            near = near.max(a.min(z));
            far = far.min(a.max(z));
        }
        (near <= far).then_some(near)
    }

    /// The first triangle met after `after` (its distance and number; equal
    /// distances go by number), whatever order the tree is walked in. `face`
    /// gives a triangle's corners and which sides of it are there.
    pub(crate) fn nearest(
        &self,
        bvh: &Bvh,
        after: Option<(f64, u32)>,
        face: impl Fn(u32) -> ([V3; 3], Faces),
    ) -> Option<Met> {
        let mut best: Option<Met> = None;
        // The boxes met and not walked yet, and where each is met. Of two the
        // nearer is walked first, so that what it holds hides the other.
        let mut stack = [(0u32, 0.0f64); STACK];
        let mut top = usize::from(!bvh.boxes.is_empty());
        while top > 0 {
            top -= 1;
            let (at, from) = stack[top];
            let limit = best.map_or(f64::INFINITY, |m| m.t);
            if from > limit {
                continue;
            }
            let b = &bvh.boxes[at as usize];
            if b.count == 0 {
                let mut met = [b.first, b.first + 1]
                    .map(|k| self.enters(&bvh.boxes[k as usize], limit).map(|at| (k, at)));
                if let [Some(a), Some(z)] = met
                    && a.1 < z.1
                {
                    met.swap(0, 1);
                }
                for child in met.into_iter().flatten() {
                    stack[top] = child;
                    top += 1;
                }
                continue;
            }
            for &i in &bvh.order[b.first as usize..(b.first + b.count) as usize] {
                let (corners, faces) = face(i);
                let Some((t, w, back)) = self.meets(corners) else {
                    continue;
                };
                if (back && faces == Faces::Front)
                    || after.is_some_and(|a| (t, i) <= a)
                    || best.is_some_and(|m| (m.t, m.face) < (t, i))
                {
                    continue;
                }
                best = Some(Met {
                    t,
                    face: i,
                    w,
                    back,
                });
            }
        }
        best
    }
}

/// The light a surface facing `normal` mirrors about `off` (both unit):
/// `seen` along rays reflected about `samples` half vectors of GGX
/// (`α = roughness²`) round `off`, averaged by the cosine to `off`, which is
/// the integral `Environment` blurs its maps by. The pattern is the same
/// everywhere. A ray under the surface counts nothing.
pub(crate) fn mirrored(
    samples: u32,
    roughness: f64,
    off: V3,
    normal: V3,
    mut seen: impl FnMut(V3) -> V3,
) -> V3 {
    let a2 = roughness.powi(4);
    let samples = if a2 == 0.0 { 1 } else { samples };
    let helper = if off[2].abs() < 0.999 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let right = unit(cross(helper, off));
    let up = cross(off, right);
    let golden = PI * (3.0 - 5f64.sqrt());
    let (mut sum, mut whole) = ([0.0f64; 3], 0.0f64);
    for i in 0..samples {
        let u = (f64::from(i) + 0.5) / f64::from(samples);
        // cos²θ = (1 − u) / (1 + (a² − 1) u), its two parts kept apart.
        let under = (1.0 - u) + a2 * u;
        let (along, out) = (((1.0 - u) / under).sqrt(), (a2 * u / under).sqrt());
        let (s, c) = (f64::from(i) * golden).sin_cos();
        let half = [0, 1, 2].map(|k| (right[k] * c + up[k] * s) * out + off[k] * along);
        let way = [0, 1, 2].map(|k| 2.0 * along * half[k] - off[k]);
        let weight = dot(off, way);
        if weight <= 0.0 || dot(normal, way) <= 0.0 {
            continue;
        }
        for (s, l) in sum.iter_mut().zip(seen(way)) {
            *s += weight * l;
        }
        whole += weight;
    }
    if whole > 0.0 {
        sum.map(|s| s / whole)
    } else {
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Four triangles round the origin, a square of them: a ray through the
    /// square meets exactly one, wherever it crosses, from either side.
    #[test]
    fn a_shared_edge_or_corner_is_met_once() {
        let rim = [[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]];
        let at = |p: [f64; 2]| [p[0], p[1], 0.0];
        let faces: Vec<[V3; 3]> = (0..4)
            .map(|i| [[0.0; 3], at(rim[i]), at(rim[(i + 1) % 4])])
            .collect();
        let bvh = Bvh::of(faces.len(), |i| faces[i as usize]);
        for (name, through) in [
            ("corner", [0.0, 0.0]),
            ("edge", [0.5, 0.5]),
            ("other edge", [-0.25, 0.25]),
            ("inside", [0.5, 0.1]),
        ] {
            // Straight, slanted and from behind, all through one point.
            for way in [[0.0, 0.0, -1.0], [0.5, -0.25, -1.0], [0.25, 0.5, 1.0]] {
                let start = [through[0] - way[0], through[1] - way[1], -way[2]];
                let ray = Ray::new(start, way);
                let face = |i: u32| (faces[i as usize], Faces::Both);
                let first = ray.nearest(&bvh, None, face).map(|m| (m.t, m.face));
                assert!(
                    first.is_some_and(|m| (m.0 - 1.0).abs() < 1e-12),
                    "{name} {way:?}: {first:?}"
                );
                let second = ray.nearest(&bvh, first, face);
                assert!(second.is_none(), "{name} {way:?}: {second:?}");
            }
        }
    }
}
