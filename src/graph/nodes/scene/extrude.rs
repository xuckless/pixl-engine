//! A filled path as a solid: the fill (its fill rule, its holes, its
//! components' `PathOp`s) found exactly by a slab sweep over the flattened
//! outline, its boundary chained into loops, and the loops swept back along
//! −Z through a bevel profile.
//!
//! The path is in canvas pixels (y down); the solid is in its own local
//! frame `(x, −y, z)`: the front cap at `z = 0` facing +Z, the back cap at
//! `z = −depth`, so text reads the right way round to a camera looking down
//! −Z. Faces are flat-shaded (each triangle its own normal); texture
//! coordinates are the path's box mapped onto `0..1` (planar, every face).
//!
//! The fill is exact up to the flattening (`document::flatten`): every
//! edge is split where it crosses another, the plane cut into vertical
//! slabs at every vertex, and inside each slab the crossings are walked
//! upward counting each component's winding, so every trapezoid of the fill
//! is emitted. A boundary is an edge piece with the fill on one side only.
//! A bevel insets each boundary loop by mitred offsets (the miter capped at
//! four times the inset); a bevel wider than a stroke of the outline folds
//! over itself (not refused: the outline would have to be measured first).

use std::collections::HashMap;
use std::f64::consts::FRAC_PI_2;

use serde::{Deserialize, Serialize};

use super::shade::{dot, unit};
use crate::cancel::Cancel;
use crate::document::{FillRule, PathOp, VectorPath, flatten};
use crate::error::PixlError;
use crate::graph::value::MeshGeometry;

/// The edge between the caps and the sides.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Bevel {
    /// Square edges.
    None,
    /// A quarter circle of `radius` (path pixels), `segments` steps (`1..=64`).
    Round {
        /// The circle's radius in path pixels, above 0, at most half the depth.
        radius: f64,
        /// Steps round the quarter circle, `1..=64`.
        segments: u32,
    },
    /// A 45° cut `size` (path pixels) deep and wide.
    Chamfer {
        /// Depth and width of the cut in path pixels, above 0, at most half
        /// the depth.
        size: f64,
    },
}

/// How the solid's sides and bevels are shaded.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Sides {
    /// Every facet flat.
    Flat,
    /// Facets that meet at `max_degrees` or less (above 0, at most 180) shade
    /// as one curve; a sharper corner stays sharp. 30 rounds an outline's
    /// curves and keeps its corners.
    Smooth {
        /// The sharpest corner still rounded, in degrees.
        max_degrees: f64,
    },
}

impl Sides {
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        match *self {
            Sides::Smooth { max_degrees } if !(max_degrees > 0.0 && max_degrees <= 180.0) => {
                Err(PixlError::invalid(
                    "sides.Smooth.max_degrees",
                    "must be above 0 and at most 180",
                ))
            }
            Sides::Flat | Sides::Smooth { .. } => Ok(()),
        }
    }
}

/// Each corner's normal as the mean, by area, of the facets at its point that
/// turn at most `max_degrees` from its own. The mesh's triangles each hold
/// their own three vertices.
fn smooth(mesh: &mut MeshGeometry, max_degrees: f64) {
    let least = max_degrees.to_radians().cos() - 1e-9;
    let facets: Vec<([f64; 3], f64)> = mesh
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .zip(mesh.normals.as_chunks::<3>().0)
        .map(|(p, n)| {
            let e = |k: usize| [0, 1, 2].map(|c| f64::from(p[k][c]) - f64::from(p[0][c]));
            let (a, b) = (e(1), e(2));
            let area = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            (n[0].map(f64::from), dot(area, area).sqrt())
        })
        .collect();
    // Adding 0 makes one zero of the two.
    let key = |p: &[f32; 3]| p.map(|c| (c + 0.0).to_bits());
    let mut meeting: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    for (i, p) in mesh.positions.iter().enumerate() {
        meeting.entry(key(p)).or_default().push(i / 3);
    }
    for (i, p) in mesh.positions.iter().enumerate() {
        let own = facets[i / 3].0;
        let mut sum = [0.0f64; 3];
        for f in &meeting[&key(p)] {
            let (n, area) = facets[*f];
            if dot(n, own) >= least {
                sum = [0, 1, 2].map(|c| sum[c] + n[c] * area);
            }
        }
        mesh.normals[i] = unit(sum).map(|c| c as f32);
    }
}

/// The most edge pieces one island of a path may have (the intersection
/// search is quadratic in it).
const MAX_ISLAND_EDGES: usize = 20_000;

/// The most pieces its edges may be cut into where they cross: the boundary
/// is found by asking every piece about every piece, and a star polygon
/// crosses itself about as often as its edges squared.
const MAX_ISLAND_PIECES: usize = 2 * MAX_ISLAND_EDGES;

type P = [f64; 2];

/// One piece of an edge after splitting at crossings.
#[derive(Clone, Copy)]
struct Piece {
    a: P,
    b: P,
    comp: usize,
}

/// The components of the fill and how each folds into the ones before.
struct Fill {
    rule: FillRule,
    ops: Vec<PathOp>,
}

impl Fill {
    /// Inside, from each component's winding number.
    fn inside(&self, winding: &[i32]) -> bool {
        let mut acc = false;
        for (c, op) in self.ops.iter().enumerate() {
            let w = winding[c];
            let fill = match self.rule {
                FillRule::NonZero => w != 0,
                FillRule::EvenOdd => w % 2 != 0,
            };
            acc = match op {
                PathOp::Combine | PathOp::Join => acc || fill,
                PathOp::Subtract => acc && !fill,
                PathOp::Intersect => acc && fill,
                PathOp::Exclude => acc != fill,
            };
        }
        acc
    }
}

/// `a`'s crossing of `b` strictly inside both (parameters along each).
fn crossing(a: &Piece, b: &Piece) -> Option<(f64, f64)> {
    let r = [a.b[0] - a.a[0], a.b[1] - a.a[1]];
    let s = [b.b[0] - b.a[0], b.b[1] - b.a[1]];
    let den = r[0] * s[1] - r[1] * s[0];
    if den == 0.0 {
        return None;
    }
    let q = [b.a[0] - a.a[0], b.a[1] - a.a[1]];
    let t = (q[0] * s[1] - q[1] * s[0]) / den;
    let u = (q[0] * r[1] - q[1] * r[0]) / den;
    (t > 0.0 && t < 1.0 && u > 0.0 && u < 1.0).then_some((t, u))
}

fn bbox(p: &Piece) -> [f64; 4] {
    [
        p.a[0].min(p.b[0]),
        p.a[1].min(p.b[1]),
        p.a[0].max(p.b[0]),
        p.a[1].max(p.b[1]),
    ]
}

fn overlap(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// Every edge split where it crosses another (the crossing point computed
/// once, shared exactly by both pieces). Refused by `geometry` past
/// [`MAX_ISLAND_PIECES`].
fn split(edges: &[Piece], cancel: Cancel, stage: &str) -> Result<Vec<Piece>, PixlError> {
    let boxes: Vec<[f64; 4]> = edges.iter().map(bbox).collect();
    let mut cuts: Vec<Vec<(f64, P)>> = vec![Vec::new(); edges.len()];
    // A crossing cuts two edges once each.
    let mut pieces = edges.len();
    for i in 0..edges.len() {
        cancel.check(stage)?;
        if pieces > MAX_ISLAND_PIECES {
            break;
        }
        for j in i + 1..edges.len() {
            if !overlap(boxes[i], boxes[j]) {
                continue;
            }
            if let Some((t, u)) = crossing(&edges[i], &edges[j]) {
                let e = &edges[i];
                let x = [
                    e.a[0] + (e.b[0] - e.a[0]) * t,
                    e.a[1] + (e.b[1] - e.a[1]) * t,
                ];
                cuts[i].push((t, x));
                cuts[j].push((u, x));
                pieces += 2;
                if pieces > MAX_ISLAND_PIECES {
                    break;
                }
            }
        }
    }
    if pieces > MAX_ISLAND_PIECES {
        return Err(PixlError::invalid(
            "geometry",
            format!(
                "one connected part of the path crosses itself into more than {MAX_ISLAND_PIECES} pieces; split it or simplify it (PathSimplify)"
            ),
        ));
    }
    let mut out = Vec::with_capacity(edges.len());
    for (e, mut c) in edges.iter().zip(cuts) {
        c.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut from = e.a;
        for (_, x) in c {
            if x != from {
                out.push(Piece {
                    a: from,
                    b: x,
                    comp: e.comp,
                });
                from = x;
            }
        }
        if e.b != from {
            out.push(Piece {
                a: from,
                b: e.b,
                comp: e.comp,
            });
        }
    }
    Ok(out)
}

/// The winding of every component at `p` (a ray to +x, half-open in y).
fn winding_at(pieces: &[Piece], comps: usize, p: P) -> Vec<i32> {
    let mut w = vec![0i32; comps];
    for e in pieces {
        let (a, b) = (e.a, e.b);
        let up = a[1] <= p[1] && p[1] < b[1];
        let down = b[1] <= p[1] && p[1] < a[1];
        if !(up || down) {
            continue;
        }
        let x = a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
        if x > p[0] {
            w[e.comp] += if up { 1 } else { -1 };
        }
    }
    w
}

/// The fill as trapezoids `[(x0, y0 low), (x1, y1 low), (x1, y1 high), (x0, y0 high)]`.
fn trapezoids(
    pieces: &[Piece],
    fill: &Fill,
    cancel: Cancel,
    stage: &str,
) -> Result<Vec<[P; 4]>, PixlError> {
    let mut xs: Vec<f64> = pieces.iter().flat_map(|p| [p.a[0], p.b[0]]).collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    let mut slanted: Vec<&Piece> = pieces.iter().filter(|p| p.a[0] != p.b[0]).collect();
    slanted.sort_by(|p, q| p.a[0].min(p.b[0]).total_cmp(&q.a[0].min(q.b[0])));
    let mut out = Vec::new();
    let mut next = 0;
    let mut active: Vec<&Piece> = Vec::new();
    for &[x0, x1] in xs.array_windows() {
        cancel.check(stage)?;
        while next < slanted.len() && slanted[next].a[0].min(slanted[next].b[0]) <= x0 {
            active.push(slanted[next]);
            next += 1;
        }
        active.retain(|p| p.a[0].max(p.b[0]) > x0);
        let y_at = |p: &Piece, x: f64| {
            if x == p.a[0] {
                p.a[1]
            } else if x == p.b[0] {
                p.b[1]
            } else {
                p.a[1] + (x - p.a[0]) / (p.b[0] - p.a[0]) * (p.b[1] - p.a[1])
            }
        };
        let xm = (x0 + x1) / 2.0;
        let mut spanning: Vec<(&Piece, f64)> = active
            .iter()
            .filter(|p| p.a[0].min(p.b[0]) <= x0 && p.a[0].max(p.b[0]) >= x1)
            .map(|p| (*p, y_at(p, xm)))
            .collect();
        spanning.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut winding = vec![0i32; fill.ops.len()];
        for k in 0..spanning.len() {
            let p = spanning[k].0;
            winding[p.comp] += if p.b[0] > p.a[0] { 1 } else { -1 };
            if k + 1 < spanning.len() && fill.inside(&winding) {
                let q = spanning[k + 1].0;
                out.push([
                    [x0, y_at(p, x0)],
                    [x1, y_at(p, x1)],
                    [x1, y_at(q, x1)],
                    [x0, y_at(q, x0)],
                ]);
            }
        }
    }
    Ok(out)
}

/// The boundary of the fill as closed loops, each edge with the fill on
/// its `(−dy, dx)` side.
fn loops(
    pieces: &[Piece],
    fill: &Fill,
    extent: f64,
    cancel: Cancel,
    stage: &str,
) -> Result<Vec<Vec<P>>, PixlError> {
    let eps = extent.max(1.0) * 1e-7;
    let comps = fill.ops.len();
    let mut directed: Vec<(P, P)> = Vec::new();
    for e in pieces {
        cancel.check(stage)?;
        let d = [e.b[0] - e.a[0], e.b[1] - e.a[1]];
        let l = d[0].hypot(d[1]);
        if l == 0.0 {
            continue;
        }
        let n = [-d[1] / l * eps, d[0] / l * eps];
        let m = [(e.a[0] + e.b[0]) / 2.0, (e.a[1] + e.b[1]) / 2.0];
        let left = fill.inside(&winding_at(pieces, comps, [m[0] + n[0], m[1] + n[1]]));
        let right = fill.inside(&winding_at(pieces, comps, [m[0] - n[0], m[1] - n[1]]));
        match (left, right) {
            (true, false) => directed.push((e.a, e.b)),
            (false, true) => directed.push((e.b, e.a)),
            (true, true) | (false, false) => {}
        }
    }
    let key = |p: P| (p[0].to_bits(), p[1].to_bits());
    let mut from: HashMap<(u64, u64), Vec<usize>> = HashMap::new();
    for (i, (a, _)) in directed.iter().enumerate() {
        from.entry(key(*a)).or_default().push(i);
    }
    let mut used = vec![false; directed.len()];
    let mut out = Vec::new();
    for start in 0..directed.len() {
        if used[start] {
            continue;
        }
        let mut lp = Vec::new();
        let mut at = start;
        loop {
            used[at] = true;
            lp.push(directed[at].0);
            let end = directed[at].1;
            let Some(next) = from
                .get(&key(end))
                .and_then(|v| v.iter().copied().find(|j| !used[*j]))
            else {
                break;
            };
            at = next;
        }
        if lp.len() >= 3 {
            out.push(lp);
        }
    }
    Ok(out)
}

/// `lp` moved `by` toward the fill along mitred normals.
fn inset(lp: &[P], by: f64) -> Vec<P> {
    if by == 0.0 {
        return lp.to_vec();
    }
    let n = lp.len();
    let normal = |a: P, b: P| {
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]).max(1e-300);
        [-d[1] / l, d[0] / l]
    };
    (0..n)
        .map(|i| {
            let (prev, cur, next) = (lp[(i + n - 1) % n], lp[i], lp[(i + 1) % n]);
            let (n0, n1) = (normal(prev, cur), normal(cur, next));
            let c = 1.0 + n0[0] * n1[0] + n0[1] * n1[1];
            let mut m = if c > 1e-9 {
                [(n0[0] + n1[0]) / c, (n0[1] + n1[1]) / c]
            } else {
                n0
            };
            let l = m[0].hypot(m[1]);
            if l > 4.0 {
                m = [m[0] * 4.0 / l, m[1] * 4.0 / l];
            }
            [cur[0] + by * m[0], cur[1] + by * m[1]]
        })
        .collect()
}

/// Triangles with a flat normal each.
struct Out {
    mesh: MeshGeometry,
    origin: P,
    size: P,
}

impl Out {
    /// A triangle of path points at depths, turned to face `toward`
    /// (local frame).
    fn tri(&mut self, p: [(P, f64); 3], toward: [f64; 3]) {
        let v = p.map(|(q, z)| [q[0], -q[1], z]);
        let e1 = [v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]];
        let e2 = [v[2][0] - v[0][0], v[2][1] - v[0][1], v[2][2] - v[0][2]];
        let mut n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if l.is_nan() || l <= 1e-12 {
            return;
        }
        let order = if n[0] * toward[0] + n[1] * toward[1] + n[2] * toward[2] < 0.0 {
            n = n.map(|c| -c);
            [0, 2, 1]
        } else {
            [0, 1, 2]
        };
        let n = n.map(|c| (c / l) as f32);
        for k in order {
            let (q, z) = p[k];
            self.mesh
                .positions
                .push([v[k][0] as f32, v[k][1] as f32, z as f32]);
            self.mesh.normals.push(n);
            self.mesh.uvs.push([
                ((q[0] - self.origin[0]) / self.size[0]) as f32,
                ((q[1] - self.origin[1]) / self.size[1]) as f32,
            ]);
            self.mesh.indices.push(self.mesh.indices.len() as u32);
        }
    }

    fn quad(&mut self, p: [(P, f64); 4], toward: [f64; 3]) {
        self.tri([p[0], p[1], p[2]], toward);
        self.tri([p[0], p[2], p[3]], toward);
    }
}

/// The bevel's rings from the front: `(inset, z)`.
fn profile(depth: f64, bevel: &Bevel) -> Vec<(f64, f64)> {
    let front: Vec<(f64, f64)> = match *bevel {
        Bevel::None => vec![(0.0, 0.0)],
        Bevel::Chamfer { size } => vec![(size, 0.0), (0.0, -size)],
        Bevel::Round { radius, segments } => (0..=segments)
            .map(|k| {
                let phi = FRAC_PI_2 * f64::from(k) / f64::from(segments);
                (radius * (1.0 - phi.sin()), -radius * (1.0 - phi.cos()))
            })
            .collect(),
    };
    let back = front.iter().rev().map(|(i, z)| (*i, -depth - z));
    front.iter().copied().chain(back).collect()
}

impl Bevel {
    /// Refused by `bevel`: sizes finite and above 0, both bevels within
    /// `depth`.
    pub(crate) fn validate(&self, depth: f64) -> Result<(), PixlError> {
        let size = match *self {
            Bevel::None => return Ok(()),
            Bevel::Chamfer { size } => size,
            Bevel::Round { radius, segments } => {
                if !(1..=64).contains(&segments) {
                    return Err(PixlError::invalid("bevel.segments", "must be in 1..=64"));
                }
                radius
            }
        };
        if !(size.is_finite() && size > 0.0 && 2.0 * size <= depth) {
            return Err(PixlError::invalid(
                "bevel",
                "the bevel's size must be above 0 and at most half the depth (front and back are bevelled)",
            ));
        }
        Ok(())
    }
}

/// `path` filled and extruded `depth` deep with `bevel`, shaded by `sides`. Refused by
/// `geometry`: an inverted path (it fills the unbounded plane), an island
/// past the edge or piece cap. `stage` is what a cancel names.
pub(crate) fn extrude(
    path: &VectorPath,
    depth: f64,
    bevel: &Bevel,
    sides: &Sides,
    cancel: Cancel,
    stage: &str,
) -> Result<MeshGeometry, PixlError> {
    if path.inverted {
        return Err(PixlError::invalid(
            "geometry",
            "an inverted path fills the unbounded plane and has no solid; invert it inside a bounded shape first",
        ));
    }
    // Components: a subpath starts one unless it Joins the one before.
    let mut ops: Vec<PathOp> = Vec::new();
    let mut edges: Vec<Piece> = Vec::new();
    let mut boxes: Vec<[f64; 4]> = Vec::new();
    for f in flatten(path) {
        if ops.is_empty() || f.op != PathOp::Join {
            ops.push(f.op);
            boxes.push([f64::MAX, f64::MAX, f64::MIN, f64::MIN]);
        }
        let comp = ops.len() - 1;
        let n = f.pts.len();
        if n < 2 {
            continue;
        }
        // Every subpath fills as if closed.
        for i in 0..n {
            let (a, b) = (f.pts[i], f.pts[(i + 1) % n]);
            if a != b {
                edges.push(Piece { a, b, comp });
            }
            let bx = &mut boxes[comp];
            *bx = [
                bx[0].min(a[0]),
                bx[1].min(a[1]),
                bx[2].max(a[0]),
                bx[3].max(a[1]),
            ];
        }
    }
    let mut out = Out {
        mesh: MeshGeometry {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            second_uvs: Vec::new(),
            indices: Vec::new(),
            skin: Vec::new(),
            targets: Vec::new(),
        },
        origin: [0.0; 2],
        size: [1.0; 2],
    };
    if edges.is_empty() {
        return Ok(out.mesh);
    }
    let all = edges
        .iter()
        .fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, e| {
            let e = bbox(e);
            [
                b[0].min(e[0]),
                b[1].min(e[1]),
                b[2].max(e[2]),
                b[3].max(e[3]),
            ]
        });
    out.origin = [all[0], all[1]];
    out.size = [(all[2] - all[0]).max(1e-12), (all[3] - all[1]).max(1e-12)];
    // Islands: when every component only adds, components whose boxes do
    // not touch are independent; otherwise the whole path is one island.
    let comps = ops.len();
    let mut island: Vec<usize> = (0..comps).collect();
    if ops.iter().skip(1).all(|o| *o == PathOp::Combine) {
        let find = |island: &mut Vec<usize>, mut i: usize| {
            while island[i] != i {
                island[i] = island[island[i]];
                i = island[i];
            }
            i
        };
        for i in 0..comps {
            for j in i + 1..comps {
                if overlap(boxes[i], boxes[j]) {
                    let (a, b) = (find(&mut island, i), find(&mut island, j));
                    island[a.max(b)] = a.min(b);
                }
            }
        }
        for i in 0..comps {
            island[i] = find(&mut island, i);
        }
    } else {
        island = vec![0; comps];
    }
    let mut groups: Vec<usize> = island.clone();
    groups.sort_unstable();
    groups.dedup();
    let rings = profile(depth, bevel);
    for g in groups {
        // The island's components, renumbered from 0.
        let members: Vec<usize> = (0..comps).filter(|c| island[*c] == g).collect();
        let local: HashMap<usize, usize> =
            members.iter().enumerate().map(|(i, c)| (*c, i)).collect();
        let es: Vec<Piece> = edges
            .iter()
            .filter_map(|e| local.get(&e.comp).map(|c| Piece { comp: *c, ..*e }))
            .collect();
        if es.len() > MAX_ISLAND_EDGES {
            return Err(PixlError::invalid(
                "geometry",
                format!(
                    "one connected part of the path has {} edges after flattening, past {MAX_ISLAND_EDGES}; split it or simplify it (PathSimplify)",
                    es.len()
                ),
            ));
        }
        let fill = Fill {
            rule: path.fill_rule,
            ops: members.iter().map(|c| ops[*c]).collect(),
        };
        let pieces = split(&es, cancel, stage)?;
        let extent = (all[2] - all[0]).max(all[3] - all[1]);
        let boundary = loops(&pieces, &fill, extent, cancel, stage)?;
        let ringed: Vec<Vec<Vec<P>>> = rings
            .iter()
            .map(|(by, _)| boundary.iter().map(|lp| inset(lp, *by)).collect())
            .collect();
        // Caps: the innermost rings filled (non-zero over the loops).
        for (r, toward) in [(0, 1.0), (rings.len() - 1, -1.0)] {
            let z = rings[r].1;
            let cap: Vec<Piece> = ringed[r]
                .iter()
                .flat_map(|lp| {
                    (0..lp.len()).map(move |i| Piece {
                        a: lp[i],
                        b: lp[(i + 1) % lp.len()],
                        comp: 0,
                    })
                })
                .filter(|p| p.a != p.b)
                .collect();
            let cap_fill = Fill {
                rule: FillRule::NonZero,
                ops: vec![PathOp::Combine],
            };
            let cap = split(&cap, cancel, stage)?;
            for t in trapezoids(&cap, &cap_fill, cancel, stage)? {
                out.quad(t.map(|p| (p, z)), [0.0, 0.0, toward]);
            }
        }
        // Sides: a band between each pair of rings, along every loop edge.
        for k in 0..rings.len() - 1 {
            let (za, zb) = (rings[k].1, rings[k + 1].1);
            for (la, lb) in ringed[k].iter().zip(&ringed[k + 1]) {
                let n = la.len();
                for i in 0..n {
                    let j = (i + 1) % n;
                    let d = [la[j][0] - la[i][0], la[j][1] - la[i][1]];
                    // Outward: the edge's (dy, −dx) side, in the local frame (x, −y).
                    let toward = [d[1], d[0], 0.0];
                    out.quad([(la[i], za), (la[j], za), (lb[j], zb), (lb[i], zb)], toward);
                }
            }
        }
    }
    match *sides {
        Sides::Flat => {}
        Sides::Smooth { max_degrees } => smooth(&mut out.mesh, max_degrees),
    }
    Ok(out.mesh)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::{Knot, Subpath};

    fn polygon(points: &[[f32; 2]], op: PathOp) -> Subpath {
        Subpath {
            closed: true,
            knots: points
                .iter()
                .map(|p| Knot {
                    anchor: *p,
                    in_ctrl: *p,
                    out_ctrl: *p,
                })
                .collect(),
            op,
        }
    }

    fn square(at: f32, side: f32, op: PathOp) -> Subpath {
        let end = at + side;
        polygon(&[[at, at], [end, at], [end, end], [at, end]], op)
    }

    fn solid(subpaths: Vec<Subpath>, bevel: Bevel) -> Result<MeshGeometry, PixlError> {
        let path = VectorPath {
            subpaths,
            fill_rule: FillRule::NonZero,
            inverted: false,
        };
        extrude(&path, 2.0, &bevel, &Sides::Flat, Cancel::NONE, "n")
    }

    /// The signed volume of a closed mesh, positive when it faces out.
    fn volume(m: &MeshGeometry) -> f64 {
        m.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| m.positions[t[k] as usize].map(f64::from));
                let cross = [
                    b[1] * c[2] - b[2] * c[1],
                    b[2] * c[0] - b[0] * c[2],
                    b[0] * c[1] - b[1] * c[0],
                ];
                dot(a, cross) / 6.0
            })
            .sum()
    }

    /// Area times depth, for a fill, a hole and each path operation on two
    /// squares of side 4 that share a 2 × 2 corner; a 45° cut of 0.5 takes
    /// its frustum off both ends of a square of side 10.
    #[test]
    fn an_extrusion_has_its_closed_form_volume() {
        let pair = |op| vec![square(0.0, 4.0, PathOp::Combine), square(2.0, 4.0, op)];
        // A 0.5 deep frustum from side 9 to side 10, in place of its box.
        let cut = 2.0 * (0.5 * 100.0 - 0.5 / 3.0 * (100.0 + 81.0 + 90.0));
        for (name, subpaths, bevel, want) in [
            (
                "square",
                vec![square(0.0, 4.0, PathOp::Combine)],
                Bevel::None,
                32.0,
            ),
            (
                "hole",
                vec![
                    square(0.0, 4.0, PathOp::Combine),
                    square(1.0, 2.0, PathOp::Subtract),
                ],
                Bevel::None,
                24.0,
            ),
            ("union", pair(PathOp::Combine), Bevel::None, 56.0),
            ("subtract", pair(PathOp::Subtract), Bevel::None, 24.0),
            ("intersect", pair(PathOp::Intersect), Bevel::None, 8.0),
            ("exclude", pair(PathOp::Exclude), Bevel::None, 48.0),
            (
                "chamfer",
                vec![square(0.0, 10.0, PathOp::Combine)],
                Bevel::Chamfer { size: 0.5 },
                200.0 - cut,
            ),
        ] {
            let got = volume(&solid(subpaths, bevel).unwrap());
            assert!((got - want).abs() < 1e-4, "{name}: {got} for {want}");
        }
    }

    /// The star polygon {401/200}: every edge crosses nearly every other.
    #[test]
    fn a_path_that_crosses_itself_without_end_is_refused() {
        let star: Vec<[f32; 2]> = (0..401)
            .map(|k| {
                let a = std::f64::consts::TAU * f64::from(k * 200 % 401) / 401.0;
                // Short enough that no edge is subdivided.
                [(0.9 * a.cos()) as f32, (0.9 * a.sin()) as f32]
            })
            .collect();
        match solid(vec![polygon(&star, PathOp::Combine)], Bevel::None) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "geometry"),
            other => panic!("{:?}", other.map(|m| m.indices.len())),
        }
    }
}
