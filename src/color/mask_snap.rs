//! The refines that read the whole frame (Pass 127): EdgeSnap, the bilateral
//! solver and matting, as stated on [`crate::color::mask::EdgeSnap`],
//! [`crate::color::mask::BilateralSolver`] and [`crate::color::mask::Matting`].
//!
//! Each takes the component's plane (`w × h`, in place) and the picture in
//! the mask's space as interleaved RGB (`3 w h`), and leaves a plane in
//! `0..=1`. What a pixel comes to can depend on any other in the buffer, so
//! their reach is `usize::MAX`. Every step is either per element (on any
//! thread split) or runs on one thread in a fixed order, and every sum that
//! decides a number is in `f64` in index order: every thread count gives
//! the same plane.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use crate::color::mask_raster;
use crate::par;

/// No index: a pixel outside the band, a vertex's missing neighbour.
const NONE: u32 = u32::MAX;

// ── The band ─────────────────────────────────────────────────────────────────

const OUTSIDE: u8 = 0;
const INSIDE: u8 = 1;
const BAND: u8 = 2;

/// Each pixel's place against the plane's 0.5 contour at distance `d`:
/// [`INSIDE`] where every pixel within the disc of radius `d` is selected
/// (`≥ 0.5`), [`OUTSIDE`] where none is, [`BAND`] between. The disc filters
/// are Shift Edge's, exact, with taps beyond the buffer left out.
fn band(plane: &[f32], w: usize, h: usize, d: usize, threads: usize) -> Vec<u8> {
    let selected: Vec<f32> = plane
        .iter()
        .map(|&v| if v >= 0.5 { 1.0 } else { 0.0 })
        .collect();
    let mut shrunk = selected.clone();
    mask_raster::shift(&mut shrunk, w, h, d, 0.0, false, threads);
    let mut grown = selected;
    mask_raster::shift(&mut grown, w, h, d, 0.0, true, threads);
    shrunk
        .iter()
        .zip(&grown)
        .map(|(&s, &g)| {
            if s >= 0.5 {
                INSIDE
            } else if g < 0.5 {
                OUTSIDE
            } else {
                BAND
            }
        })
        .collect()
}

/// A plane's samples closed to `0..=1`, a NaN (which a finite guide and
/// plane cannot give) selecting nothing.
fn close(v: f64) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0) as f32
    }
}

// ── EdgeSnap ─────────────────────────────────────────────────────────────────

/// The colour gradient's magnitude: `√(Σ_c Scharr_x² + Scharr_y²) / 32`, the
/// buffer's edge pixel repeated past it.
fn scharr(guide: &[f32], w: usize, h: usize, threads: usize) -> Vec<f32> {
    let mut g = vec![0f32; w * h];
    par::for_each_run_min(
        &mut g,
        w,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (r, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = first + r;
                let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
                for (x, o) in row.iter_mut().enumerate() {
                    let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
                    let at = |yy: usize, xx: usize, c: usize| guide[(yy * w + xx) * 3 + c];
                    let mut sum = 0f32;
                    for c in 0..3 {
                        let gx = 3.0 * (at(ym, xp, c) - at(ym, xm, c))
                            + 10.0 * (at(y, xp, c) - at(y, xm, c))
                            + 3.0 * (at(yp, xp, c) - at(yp, xm, c));
                        let gy = 3.0 * (at(yp, xm, c) - at(ym, xm, c))
                            + 10.0 * (at(yp, x, c) - at(ym, x, c))
                            + 3.0 * (at(yp, xp, c) - at(ym, xp, c));
                        sum += gx * gx + gy * gy;
                    }
                    *o = sum.sqrt() / 32.0;
                }
            }
        },
    );
    g
}

/// EdgeSnap at `d` pixels: Meyer's flood of the band from its seeds, by the
/// colour gradient. The queue is ordered by (gradient, the order pushed), so
/// equal gradients flood first come first served; it runs on one thread.
pub(crate) fn edge_snap(
    plane: &mut [f32],
    guide: &[f32],
    w: usize,
    h: usize,
    d: usize,
    threads: usize,
) {
    if w == 0 || h == 0 {
        return;
    }
    let mut label = band(plane, w, h, d, threads);
    let grad = scharr(guide, w, h, threads);
    // A finite, non-negative f32's bits order as the number does.
    let key = |i: usize| {
        let g = grad[i];
        if g.is_finite() { g.to_bits() } else { u32::MAX }
    };
    let mut queue: BinaryHeap<Reverse<(u32, u64, usize, u8)>> = BinaryHeap::new();
    let mut seq = 0u64;
    let neighbours = |i: usize| {
        let (x, y) = (i % w, i / w);
        let up = if y > 0 { Some(i - w) } else { None };
        let left = if x > 0 { Some(i - 1) } else { None };
        let right = if x + 1 < w { Some(i + 1) } else { None };
        let down = if y + 1 < h { Some(i + w) } else { None };
        [up, left, right, down]
    };
    for (i, &l) in label.iter().enumerate() {
        if l == BAND {
            continue;
        }
        for n in neighbours(i).into_iter().flatten() {
            if label[n] == BAND {
                queue.push(Reverse((key(n), seq, n, l)));
                seq += 1;
            }
        }
    }
    while let Some(Reverse((_, _, i, l))) = queue.pop() {
        if label[i] != BAND {
            continue;
        }
        label[i] = l;
        for n in neighbours(i).into_iter().flatten() {
            if label[n] == BAND {
                queue.push(Reverse((key(n), seq, n, l)));
                seq += 1;
            }
        }
    }
    par::for_each_run(plane, 1, threads, |first, run| {
        for (k, v) in run.iter_mut().enumerate() {
            *v = match label[first + k] {
                INSIDE => 1.0,
                OUTSIDE => 0.0,
                // No seed reached it: it keeps the selection.
                _ => {
                    if *v >= 0.5 {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
        }
    });
}

// ── The bilateral solver ─────────────────────────────────────────────────────

/// FxHash's step: the grid's keys are small integers, and the map is only
/// looked up, never iterated, so its order never reaches a result.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_i32(&mut self, v: i32) {
        self.write_u64(v as u32 as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
}

/// The bilateral solver's numbers in the frame's pixels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SolverPlan {
    pub sigma_px: f64,
    pub sigma_luma: f64,
    pub sigma_chroma: f64,
    pub lambda: f64,
    pub iterations: u32,
}

/// The grid's five axes, each `[1 2 1]`: `blur(x)_v = 2·5·x_v + Σ` its
/// neighbours' along each axis that exist.
fn blur(x: &[f64], nb: &[[u32; 10]], out: &mut [f64], threads: usize) {
    par::for_each_run(out, 1, threads, |first, run| {
        for (k, o) in run.iter_mut().enumerate() {
            let v = first + k;
            let mut s = 10.0 * x[v];
            for &n in &nb[v] {
                if n != NONE {
                    s += x[n as usize];
                }
            }
            *o = s;
        }
    });
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// The bilateral solver, as stated on [`crate::color::mask::BilateralSolver`].
/// `luma` is the mask space's luma weights.
pub(crate) fn bilateral_solver(
    plane: &mut [f32],
    guide: &[f32],
    w: usize,
    h: usize,
    luma: [f32; 3],
    s: &SolverPlan,
    threads: usize,
) {
    let pixels = w * h;
    if pixels == 0 {
        return;
    }
    // Each pixel's vertex, numbered in the order pixels first reach it.
    let mut index: HashMap<[i32; 5], u32, BuildHasherDefault<Fx>> = HashMap::default();
    let mut keys: Vec<[i32; 5]> = Vec::new();
    let mut vertex = vec![0u32; pixels];
    let cell =
        |v: f64, sigma: f64| (v / sigma).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
    for (i, slot) in vertex.iter_mut().enumerate() {
        let px = &guide[i * 3..][..3];
        let l = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
        let key = [
            cell((i % w) as f64, s.sigma_px),
            cell((i / w) as f64, s.sigma_px),
            cell(l as f64, s.sigma_luma),
            cell((px[2] - l) as f64, s.sigma_chroma),
            cell((px[0] - l) as f64, s.sigma_chroma),
        ];
        *slot = *index.entry(key).or_insert_with(|| {
            keys.push(key);
            (keys.len() - 1) as u32
        });
    }
    let n_v = keys.len();
    let nb: Vec<[u32; 10]> = keys
        .iter()
        .map(|k| {
            let mut out = [NONE; 10];
            for (axis, &at) in k.iter().enumerate() {
                for (side, step) in [-1i32, 1].into_iter().enumerate() {
                    let mut q = *k;
                    q[axis] = at.saturating_add(step);
                    if q[axis] != at {
                        out[axis * 2 + side] = index.get(&q).copied().unwrap_or(NONE);
                    }
                }
            }
            out
        })
        .collect();
    drop(index);
    drop(keys);

    // The splats, in pixel order.
    let (mut m, mut kc, mut kt, mut t) = (
        vec![0f64; n_v],
        vec![0f64; n_v],
        vec![0f64; n_v],
        vec![0f64; n_v],
    );
    for (i, &v) in vertex.iter().enumerate() {
        let (v, c) = (v as usize, plane[i] as f64);
        let k = (2.0 * c - 1.0).abs();
        m[v] += 1.0;
        kc[v] += k;
        kt[v] += k * c;
        t[v] += c;
    }

    // Bistochastise: n ∘ blur(n) = m.
    let mut n = vec![1f64; n_v];
    let mut scratch = vec![0f64; n_v];
    for _ in 0..10 {
        blur(&n, &nb, &mut scratch, threads);
        for ((n, &m), &b) in n.iter_mut().zip(&m).zip(&scratch) {
            *n = if b > 0.0 { (*n * m / b).sqrt() } else { 0.0 };
        }
    }

    // A x = λ (m ∘ x − n ∘ blur(n ∘ x)) + kc ∘ x.
    let lambda = s.lambda;
    let mut nx = vec![0f64; n_v];
    let mut apply = |x: &[f64], out: &mut [f64]| {
        for ((o, &x), &n) in nx.iter_mut().zip(x).zip(&n) {
            *o = n * x;
        }
        blur(&nx, &nb, out, threads);
        for ((((o, &x), &m), &n), &kc) in out.iter_mut().zip(x).zip(&m).zip(&n).zip(&kc) {
            *o = lambda * (m * x - n * *o) + kc * x;
        }
    };
    let inv_diag: Vec<f64> = (0..n_v)
        .map(|v| {
            let d = lambda * (m[v] - 10.0 * n[v] * n[v]) + kc[v];
            if d > 0.0 { 1.0 / d } else { 0.0 }
        })
        .collect();

    // Jacobi-preconditioned conjugate gradients, every round run.
    let mut x: Vec<f64> = (0..n_v)
        .map(|v| {
            if kc[v] > 0.0 {
                kt[v] / kc[v]
            } else {
                t[v] / m[v]
            }
        })
        .collect();
    drop(t);
    let mut ap = vec![0f64; n_v];
    apply(&x, &mut ap);
    let mut r: Vec<f64> = kt.iter().zip(&ap).map(|(b, a)| b - a).collect();
    let mut z: Vec<f64> = r.iter().zip(&inv_diag).map(|(r, d)| r * d).collect();
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    for _ in 0..s.iterations {
        apply(&p, &mut ap);
        let pap = dot(&p, &ap);
        let alpha = if pap > 0.0 && pap.is_finite() {
            rz / pap
        } else {
            0.0
        };
        for (x, &p) in x.iter_mut().zip(&p) {
            *x += alpha * p;
        }
        for (((r, z), &ap), &d) in r.iter_mut().zip(z.iter_mut()).zip(&ap).zip(&inv_diag) {
            *r -= alpha * ap;
            *z = *r * d;
        }
        let rz_next = dot(&r, &z);
        let beta = if rz > 0.0 && rz.is_finite() {
            rz_next / rz
        } else {
            0.0
        };
        rz = rz_next;
        for (p, &z) in p.iter_mut().zip(&z) {
            *p = z + beta * *p;
        }
    }

    par::for_each_run(plane, 1, threads, |first, run| {
        for (k, o) in run.iter_mut().enumerate() {
            *o = close(x[vertex[first + k] as usize]);
        }
    });
}

// ── Matting ──────────────────────────────────────────────────────────────────

/// One 3×3 window's numbers: its centre, the guide's mean, and `(Σ + ε/9
/// U)⁻¹`'s upper triangle.
#[derive(Clone, Copy)]
struct Window {
    centre: usize,
    mean: [f64; 3],
    inv: [f64; 6],
}

/// Levin's matting at `d` pixels, as stated on
/// [`crate::color::mask::Matting`]: conjugate gradients on the band's
/// unknowns, the known pixels held at the plane's values.
#[expect(clippy::too_many_arguments)]
pub(crate) fn matting(
    plane: &mut [f32],
    guide: &[f32],
    w: usize,
    h: usize,
    d: usize,
    eps: f32,
    iterations: u32,
    threads: usize,
) {
    if w < 3 || h < 3 {
        // No window lies wholly in the buffer: L is zero, and the solve
        // leaves the plane as it is.
        return;
    }
    let label = band(plane, w, h, d, threads);
    // The unknowns in index order, and each pixel's place among them.
    let unknown: Vec<usize> = (0..w * h).filter(|&i| label[i] == BAND).collect();
    if unknown.is_empty() {
        return;
    }
    drop(label);
    let mut slot = vec![NONE; w * h];
    for (u, &i) in unknown.iter().enumerate() {
        slot[i] = u as u32;
    }
    // The windows holding an unknown: centres in 1..w−1 × 1..h−1 within one
    // pixel of one, in index order.
    let mut held = vec![false; w * h];
    for &i in &unknown {
        let (x, y) = (i % w, i / w);
        for cy in y.saturating_sub(1).max(1)..=(y + 1).min(h - 2) {
            for cx in x.saturating_sub(1).max(1)..=(x + 1).min(w - 2) {
                held[cy * w + cx] = true;
            }
        }
    }
    let centres: Vec<usize> = (0..w * h).filter(|&i| held[i]).collect();
    drop(held);
    let mut wslot = vec![NONE; w * h];
    for (k, &c) in centres.iter().enumerate() {
        wslot[c] = k as u32;
    }
    let taps = |c: usize| {
        let mut t = [0usize; 9];
        for (k, o) in t.iter_mut().enumerate() {
            *o = c - w - 1 + (k / 3) * w + k % 3;
        }
        t
    };
    let colour = |i: usize| {
        let p = &guide[i * 3..][..3];
        [p[0] as f64, p[1] as f64, p[2] as f64]
    };

    let e9 = eps as f64 / 9.0;
    let mut windows: Vec<Window> = centres
        .iter()
        .map(|&centre| Window {
            centre,
            mean: [0.0; 3],
            inv: [0.0; 6],
        })
        .collect();
    par::for_each_run(&mut windows, 1, threads, |_, run| {
        for win in run.iter_mut() {
            let (mut mean, mut sq) = ([0f64; 3], [0f64; 6]);
            for j in taps(win.centre) {
                let c = colour(j);
                for (m, &c) in mean.iter_mut().zip(&c) {
                    *m += c;
                }
                for (q, (a, b)) in [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
                    .into_iter()
                    .enumerate()
                {
                    sq[q] += c[a] * c[b];
                }
            }
            for v in mean.iter_mut() {
                *v /= 9.0;
            }
            let cov = |q: usize, a: usize, b: usize| sq[q] / 9.0 - mean[a] * mean[b];
            let (s00, s01, s02) = (cov(0, 0, 0) + e9, cov(1, 0, 1), cov(2, 0, 2));
            let (s11, s12, s22) = (cov(3, 1, 1) + e9, cov(4, 1, 2), cov(5, 2, 2) + e9);
            let (c00, c01, c02) = (
                s11 * s22 - s12 * s12,
                s02 * s12 - s01 * s22,
                s01 * s12 - s02 * s11,
            );
            let (c11, c12, c22) = (
                s00 * s22 - s02 * s02,
                s01 * s02 - s00 * s12,
                s00 * s11 - s01 * s01,
            );
            let det = s00 * c00 + s01 * c01 + s02 * c02;
            win.mean = mean;
            win.inv = if det > 0.0 && det.is_finite() {
                [
                    c00 / det,
                    c01 / det,
                    c02 / det,
                    c11 / det,
                    c12 / det,
                    c22 / det,
                ]
            } else {
                // a = 0: the window's alpha is held to flat.
                [0.0; 6]
            };
        }
    });

    // (L v)_u for every unknown u, with v the unknowns' `vu` and, when
    // `known`, the plane's values elsewhere (else 0 there).
    let mut ab = vec![[0f64; 4]; windows.len()];
    let mut apply = |vu: &[f64], known: bool, out: &mut [f64]| {
        let value = |j: usize| match slot[j] {
            NONE if known => plane[j] as f64,
            NONE => 0.0,
            u => vu[u as usize],
        };
        let wins = &windows;
        par::for_each_run(&mut ab, 1, threads, |first, run| {
            for (k, o) in run.iter_mut().enumerate() {
                let win = &wins[first + k];
                let (mut mean_v, mut mean_iv) = (0f64, [0f64; 3]);
                for j in taps(win.centre) {
                    let (v, c) = (value(j), colour(j));
                    mean_v += v;
                    for (m, &c) in mean_iv.iter_mut().zip(&c) {
                        *m += c * v;
                    }
                }
                mean_v /= 9.0;
                let cv = [
                    mean_iv[0] / 9.0 - win.mean[0] * mean_v,
                    mean_iv[1] / 9.0 - win.mean[1] * mean_v,
                    mean_iv[2] / 9.0 - win.mean[2] * mean_v,
                ];
                let m = &win.inv;
                let a = [
                    m[0] * cv[0] + m[1] * cv[1] + m[2] * cv[2],
                    m[1] * cv[0] + m[3] * cv[1] + m[4] * cv[2],
                    m[2] * cv[0] + m[4] * cv[1] + m[5] * cv[2],
                ];
                let b = mean_v - a[0] * win.mean[0] - a[1] * win.mean[1] - a[2] * win.mean[2];
                *o = [a[0], a[1], a[2], b];
            }
        });
        let ab = &ab;
        par::for_each_run(out, 1, threads, |first, run| {
            for (k, o) in run.iter_mut().enumerate() {
                let i = unknown[first + k];
                let (x, y) = (i % w, i / w);
                let c = colour(i);
                let v = value(i);
                let mut s = 0f64;
                for cy in y.saturating_sub(1).max(1)..=(y + 1).min(h - 2) {
                    for cx in x.saturating_sub(1).max(1)..=(x + 1).min(w - 2) {
                        let k = wslot[cy * w + cx] as usize;
                        let [a0, a1, a2, b] = ab[k];
                        s += v - (a0 * c[0] + a1 * c[1] + a2 * c[2] + b);
                    }
                }
                *o = s;
            }
        });
    };

    let nu = unknown.len();
    // L_uu x = −L_uk c_k, from x = c on the band.
    let mut rhs = vec![0f64; nu];
    apply(&vec![0f64; nu], true, &mut rhs);
    for v in rhs.iter_mut() {
        *v = -*v;
    }
    let mut x: Vec<f64> = unknown.iter().map(|&i| plane[i] as f64).collect();
    let mut ap = vec![0f64; nu];
    apply(&x, false, &mut ap);
    let mut r: Vec<f64> = rhs.iter().zip(&ap).map(|(b, a)| b - a).collect();
    drop(rhs);
    let mut p = r.clone();
    let mut rr = dot(&r, &r);
    for _ in 0..iterations {
        apply(&p, false, &mut ap);
        let pap = dot(&p, &ap);
        let alpha = if pap > 0.0 && pap.is_finite() {
            rr / pap
        } else {
            0.0
        };
        for ((x, r), (&p, &ap)) in x.iter_mut().zip(r.iter_mut()).zip(p.iter().zip(&ap)) {
            *x += alpha * p;
            *r -= alpha * ap;
        }
        let rr_next = dot(&r, &r);
        let beta = if rr > 0.0 && rr.is_finite() {
            rr_next / rr
        } else {
            0.0
        };
        rr = rr_next;
        for (p, &r) in p.iter_mut().zip(&r) {
            *p = r + beta * *p;
        }
    }
    for (u, &i) in unknown.iter().enumerate() {
        plane[i] = close(x[u]);
    }
}
