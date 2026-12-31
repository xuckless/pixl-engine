//! Tone's local Laplacian base (Pass 118a): `b`, the stage's luma with its
//! detail removed, edge-aware by construction (Paris, Hasinoff & Kautz 2011,
//! in the fast form of Aubry et al. 2014).
//!
//! # The pyramid
//!
//! Frame-anchored: level `k`'s samples sit at frame coordinates that are
//! multiples of `2^k`, so a region's buffer holds the same lattice the whole
//! frame does. REDUCE is the 5-tap binomial `[1 4 6 4 1]` on level `k`'s
//! samples around `2J`; EXPAND puts level `k + 1`'s samples back on level
//! `k`'s lattice with the same kernel (`[1 6 1]` at an even index, `[4 4]` at
//! an odd one). Both are separable, and both divide by the weights of the
//! taps the buffer has, so at a buffer's edge they average what is there —
//! the feather's rule; at the frame's own edges the whole frame and a region
//! do the same thing. Every sum runs over its taps in index order, per
//! element, in f32.
//!
//! # The levels
//!
//! `γ_j = j × spacing` for every integer `j`. Level `j` remaps the luma by
//! Aubry et al.'s remap at α = −1: with `d = i − γ`, `r(i) = i −
//! d·exp(−d² / 2σ²)` (detail within σ of `γ` flattened, a step well past σ
//! passed through), and builds that remapped plane's Laplacian pyramid.
//! Paris et al.'s piecewise remap (α = 4, β = 1) was tried too and did worse
//! on both of 106b's figures (`docs/engine/grading.md`). Each output coefficient `L_k(p)` is
//! `(1 − a)·L^j_k(p) + a·L^{j+1}_k(p)`, with `t = G_k(p) / spacing`, `j =
//! ⌊t⌋` and `a = t − j`, `G_k` the luma's own Gaussian pyramid. Only the
//! levels some `G_k(p)` falls between are built (`⌊min l / spacing⌋ ..=
//! ⌊max l / spacing⌋ + 1`), ascending, so each coefficient takes its two
//! contributions in the same order whatever the buffer; no value depends on
//! which levels were built. The pyramid collapses onto `G_n`, the luma's own
//! coarsest level.
//!
//! # Reach
//!
//! A sample of level `k` can differ from the whole frame's within `2(2^k −
//! 1)` px of a buffer's edge; a coefficient within `3·2^(k+1) − 2`; the
//! collapse within `4·2^n − 4`. The stated reach is `6·2^n` ([`reach`]),
//! above that.
//!
//! A buffer too small to hold a sample of some level (smaller than `2^k`
//! across with none of the lattice in it) stops its pyramid at the level
//! before; it is then short of its reach anyway.

use crate::error::PixlError;
use crate::par;

/// The most intensity levels one base builds. Each level is a full
/// Gaussian pyramid, so the unbounded count (luma range over `spacing`,
/// both legal at plan time) was a hang, not a cost: a LinearWorking
/// stage pushed to luma ~1000 at the finest spacing asked for ~800k.
/// Past this the base refuses by name instead of building.
const MAX_LEVELS: i64 = 16_384;

/// The furthest an intensity level stands from zero: `f32` counts every
/// integer up to 2²⁴, so past it a level's own value and a sample's
/// position between two levels are lost.
const MAX_LEVEL: f64 = 16_777_216.0;

/// The first and last intensity level of a luma range `lo..hi`, refused by
/// the spacing when they are too many to build or too far out to tell
/// apart. Worked in `f64`, which no finite range over a spacing overflows.
pub(crate) fn level_span((lo, hi): (f32, f32), spacing: f32) -> Result<(i64, i64), PixlError> {
    let level = |v: f32| (f64::from(v) / f64::from(spacing)).floor();
    let (jlo, jhi) = (level(lo), level(hi) + 1.0);
    let built = jhi - jlo + 1.0;
    // Stated so that a NaN is refused too.
    let held = built <= MAX_LEVELS as f64 && jlo.abs() <= MAX_LEVEL && jhi.abs() <= MAX_LEVEL;
    match held {
        // The division in `f32`, as each sample's own level is found.
        true => Ok((
            (lo / spacing).floor() as i64,
            (hi / spacing).floor() as i64 + 1,
        )),
        false => Err(PixlError::grade(
            "tone local Laplacian base",
            format!(
                "the luma spans {lo}..{hi}, which over a spacing of {spacing} is {built} intensity levels to build (each a full pyramid); PIXL builds at most {MAX_LEVELS}, none further than {MAX_LEVEL} from zero — raise the base's spacing (base.spacing), or narrow the luma range before this op"
            ),
        )),
    }
}

/// The REDUCE kernel's taps for offsets −2..=2.
const TAPS: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];

/// How far the base of a depth-`n` pyramid reads past a pixel, in frame
/// pixels: `6 · 2ⁿ`.
pub(crate) fn reach(depth: u32) -> usize {
    6usize << depth
}

/// What a run built, for the report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Levels {
    /// The pyramid's depth this buffer reached (the plan's, unless the
    /// buffer is too small).
    pub depth: u32,
    /// Intensity levels built.
    pub built: u32,
    /// The luma's range over the buffer.
    pub lo: f32,
    pub hi: f32,
}

/// One level's lattice over a buffer: the first lattice index in x and y,
/// and how many there are.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Grid {
    pub(crate) x0: i64,
    pub(crate) y0: i64,
    pub(crate) w: usize,
    pub(crate) h: usize,
}

impl Grid {
    /// Level `k`'s lattice over the buffer at `(x, y)`, `w × h` frame px.
    pub(crate) fn of(x: usize, y: usize, w: usize, h: usize, k: u32) -> Grid {
        let s = 1i64 << k;
        let span = |o: usize, n: usize| {
            let first = (o as i64 + s - 1).div_euclid(s);
            let last = (o as i64 + n as i64 - 1).div_euclid(s);
            (first, (last - first + 1).max(0) as usize)
        };
        let (x0, w) = span(x, w);
        let (y0, h) = span(y, h);
        Grid { x0, y0, w, h }
    }
}

/// `src` on `gs` reduced onto `gd`, the next level's lattice.
fn reduce(src: &[f32], gs: Grid, gd: Grid, threads: usize) -> Vec<f32> {
    // Across: gd.w × gs.h.
    let mut across = vec![0f32; gd.w * gs.h];
    par::for_each_run_min(
        &mut across,
        gd.w,
        par::min_rows(gd.w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (r, row) in run.chunks_exact_mut(gd.w).enumerate() {
                let s = &src[(first + r) * gs.w..(first + r + 1) * gs.w];
                for (j, o) in row.iter_mut().enumerate() {
                    let c = 2 * (gd.x0 + j as i64) - gs.x0;
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for (t, &k) in TAPS.iter().enumerate() {
                        let i = c + t as i64 - 2;
                        if i >= 0 && (i as usize) < gs.w {
                            sum += k * s[i as usize];
                            norm += k;
                        }
                    }
                    *o = sum / norm;
                }
            }
        },
    );
    // Down: gd.w × gd.h.
    let mut out = vec![0f32; gd.w * gd.h];
    par::for_each_run_min(
        &mut out,
        gd.w,
        par::min_rows(gd.w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (r, row) in run.chunks_exact_mut(gd.w).enumerate() {
                let c = 2 * (gd.y0 + (first + r) as i64) - gs.y0;
                for (x, o) in row.iter_mut().enumerate() {
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for (t, &k) in TAPS.iter().enumerate() {
                        let i = c + t as i64 - 2;
                        if i >= 0 && (i as usize) < gs.h {
                            sum += k * across[i as usize * gd.w + x];
                            norm += k;
                        }
                    }
                    *o = sum / norm;
                }
            }
        },
    );
    out
}

/// The coarse samples (on a lattice starting at `c0`, `cn` of them) a fine
/// index `i` takes, with their weights: `J` with `|i − 2J| ≤ 2`, ascending.
fn expand_taps(i: i64, c0: i64, cn: usize) -> ([(usize, f32); 3], usize) {
    let mut taps = [(0usize, 0f32); 3];
    let mut n = 0;
    for j in (i - 2).div_euclid(2)..=(i + 2).div_euclid(2) {
        let d = i - 2 * j;
        if !(-2..=2).contains(&d) {
            continue;
        }
        let k = j - c0;
        if k >= 0 && (k as usize) < cn {
            taps[n] = (k as usize, TAPS[(d + 2) as usize]);
            n += 1;
        }
    }
    (taps, n)
}

/// `src` on `gc` expanded onto `gf`, the finer level's lattice.
fn expand(src: &[f32], gc: Grid, gf: Grid, threads: usize) -> Vec<f32> {
    // Across: gf.w × gc.h.
    let mut across = vec![0f32; gf.w * gc.h];
    par::for_each_run_min(
        &mut across,
        gf.w,
        par::min_rows(gf.w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (r, row) in run.chunks_exact_mut(gf.w).enumerate() {
                let s = &src[(first + r) * gc.w..(first + r + 1) * gc.w];
                for (i, o) in row.iter_mut().enumerate() {
                    let (taps, n) = expand_taps(gf.x0 + i as i64, gc.x0, gc.w);
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for &(k, wt) in &taps[..n] {
                        sum += wt * s[k];
                        norm += wt;
                    }
                    *o = sum / norm;
                }
            }
        },
    );
    // Down: gf.w × gf.h.
    let mut out = vec![0f32; gf.w * gf.h];
    par::for_each_run_min(
        &mut out,
        gf.w,
        par::min_rows(gf.w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (r, row) in run.chunks_exact_mut(gf.w).enumerate() {
                let (taps, n) = expand_taps(gf.y0 + (first + r) as i64, gc.y0, gc.h);
                for (x, o) in row.iter_mut().enumerate() {
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for &(k, wt) in &taps[..n] {
                        sum += wt * across[k * gf.w + x];
                        norm += wt;
                    }
                    *o = sum / norm;
                }
            }
        },
    );
    out
}

/// The Gaussian pyramid of `l` over `grids` (level 0 is `l` itself).
fn gaussian(l: Vec<f32>, grids: &[Grid], threads: usize) -> Vec<Vec<f32>> {
    let mut pyr = Vec::with_capacity(grids.len());
    pyr.push(l);
    for k in 1..grids.len() {
        let next = reduce(&pyr[k - 1], grids[k - 1], grids[k], threads);
        pyr.push(next);
    }
    pyr
}

/// The lattices of a depth-`depth` pyramid over the `w × h` buffer at `at`
/// (level 0 the buffer itself), stopped before the first level the buffer
/// holds no sample of: the GPU's plan (Pass 118b) uses these too.
pub(crate) fn grids(at: (usize, usize), (w, h): (usize, usize), depth: u32) -> Vec<Grid> {
    let mut grids = vec![Grid::of(at.0, at.1, w, h, 0)];
    for k in 1..=depth {
        let g = Grid::of(at.0, at.1, w, h, k);
        if g.w == 0 || g.h == 0 {
            break;
        }
        grids.push(g);
    }
    grids
}

/// The local Laplacian base of `l`, a `w × h` luma plane whose top-left
/// pixel is `at` in the frame: depth `depth`, edge threshold `sigma`, levels
/// `spacing` apart. Bit-identical at any `threads`.
pub(crate) fn base(
    l: &[f32],
    (w, h): (usize, usize),
    at: (usize, usize),
    depth: u32,
    sigma: f32,
    spacing: f32,
    threads: usize,
) -> Result<(Vec<f32>, Levels), PixlError> {
    let grids = grids(at, (w, h), depth);
    let n = grids.len() - 1;
    let (lo, hi) = l
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    if n == 0 || l.is_empty() {
        let levels = Levels {
            depth: 0,
            built: 0,
            lo,
            hi,
        };
        return Ok((l.to_vec(), levels));
    }
    let gl = gaussian(l.to_vec(), &grids, threads);
    let (jlo, jhi) = level_span((lo, hi), spacing)?;
    let built = jhi - jlo + 1;
    let inv = 1.0 / (2.0 * sigma * sigma);
    let mut out: Vec<Vec<f32>> = grids[..n].iter().map(|g| vec![0f32; g.w * g.h]).collect();
    for j in jlo..=jhi {
        let gamma = j as f32 * spacing;
        let mut r = l.to_vec();
        par::for_each_run(&mut r, 1, threads, |_, run| {
            for v in run.iter_mut() {
                let d = *v - gamma;
                *v -= d * (-(d * d) * inv).exp();
            }
        });
        let gr = gaussian(r, &grids, threads);
        for k in 0..n {
            let e = expand(&gr[k + 1], grids[k + 1], grids[k], threads);
            let (g, own) = (&gr[k], &gl[k]);
            par::for_each_run(&mut out[k], 1, threads, |first, run| {
                for (i, o) in run.iter_mut().enumerate() {
                    let p = first + i;
                    let t = own[p] / spacing;
                    let f = t.floor();
                    let lap = g[p] - e[p];
                    let jp = f as i64;
                    if jp == j {
                        *o += (1.0 - (t - f)) * lap;
                    } else if jp == j - 1 {
                        *o += (t - f) * lap;
                    }
                }
            });
        }
    }
    // Collapse onto the luma's own coarsest level.
    let mut o = gl[n].clone();
    for k in (0..n).rev() {
        let mut e = expand(&o, grids[k + 1], grids[k], threads);
        let lap = &out[k];
        par::for_each_run(&mut e, 1, threads, |first, run| {
            for (i, v) in run.iter_mut().enumerate() {
                *v += lap[first + i];
            }
        });
        o = e;
    }
    let levels = Levels {
        depth: n as u32,
        built: built as u32,
        lo,
        hi,
    };
    Ok((o, levels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(i: usize) -> f32 {
        let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A picture with large edges and fine texture, `fw × fh`.
    fn picture(fw: usize, fh: usize) -> Vec<f32> {
        (0..fw * fh)
            .map(|i| {
                let (x, y) = (i % fw, i / fw);
                let big = if (x as f32 - 0.4 * fw as f32).hypot(y as f32 - 0.5 * fh as f32)
                    < 0.25 * fh as f32
                {
                    0.7
                } else {
                    0.2
                };
                big + 0.05 * (noise(i) - 0.5)
            })
            .collect()
    }

    #[test]
    fn a_buffer_is_the_frames_base_past_the_reach_at_any_thread_count() {
        let (fw, fh) = (300usize, 220usize);
        let l = picture(fw, fh);
        let depth = 3;
        let (full, levels) = base(&l, (fw, fh), (0, 0), depth, 0.1, 0.05, 1).unwrap();
        assert_eq!(levels.depth, depth);
        let (four, _) = base(&l, (fw, fh), (0, 0), depth, 0.1, 0.05, 4).unwrap();
        assert_eq!(full, four, "threads");
        let r = reach(depth);
        // One window inside the frame, one on its right and bottom edges.
        for (x0, y0, w, h) in [(37usize, 23usize, 160usize, 150usize), (101, 61, 199, 159)] {
            let cut: Vec<f32> = (0..h)
                .flat_map(|y| l[(y0 + y) * fw + x0..(y0 + y) * fw + x0 + w].to_vec())
                .collect();
            let (part, _) = base(&cut, (w, h), (x0, y0), depth, 0.1, 0.05, 3).unwrap();
            for y in 0..h {
                for x in 0..w {
                    let inside = |p: usize, o: usize, n: usize, f: usize| {
                        (o == 0 || p >= r) && (o + n == f || p + r < n)
                    };
                    if inside(x, x0, w, fw) && inside(y, y0, h, fh) {
                        assert_eq!(
                            part[y * w + x].to_bits(),
                            full[(y0 + y) * fw + x0 + x].to_bits(),
                            "({x0}, {y0}) at ({x}, {y})"
                        );
                    }
                }
            }
        }
    }

    /// The local Laplacian of Paris et al. (2011) as written: each output
    /// coefficient from a pyramid of the whole plane remapped about that
    /// coefficient's own Gaussian value, with the base's kernels and
    /// borders. The base's sampled intensity levels approach it.
    #[test]
    fn the_base_is_the_direct_local_laplacian_within_the_levels_step() {
        let (w, h, depth, sigma) = (64usize, 48usize, 3u32, 0.2f32);
        let l: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                (if x < w / 2 { 0.2 } else { 0.65 }) + 0.2 * (noise(i) - 0.5) + y as f32 * 0.002
            })
            .collect();
        let grids = grids((0, 0), (w, h), depth);
        let n = grids.len() - 1;
        let gl = gaussian(l.clone(), &grids, 1);
        let mut laps = Vec::with_capacity(n);
        for k in 0..n {
            let mut lap = vec![0f32; grids[k].w * grids[k].h];
            for (p, out) in lap.iter_mut().enumerate() {
                let g = f64::from(gl[k][p]);
                let remapped: Vec<f32> = l
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - g;
                        let s = f64::from(sigma);
                        (f64::from(v) - d * (-d * d / (2.0 * s * s)).exp()) as f32
                    })
                    .collect();
                let gr = gaussian(remapped, &grids, 1);
                let up = expand(&gr[k + 1], grids[k + 1], grids[k], 1);
                *out = gr[k][p] - up[p];
            }
            laps.push(lap);
        }
        let mut want = gl[n].clone();
        for k in (0..n).rev() {
            let up = expand(&want, grids[k + 1], grids[k], 1);
            want = up.iter().zip(&laps[k]).map(|(a, b)| a + b).collect();
        }
        let (got, levels) = base(&l, (w, h), (0, 0), depth, sigma, sigma / 8.0, 1).unwrap();
        assert!(levels.depth > 0);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 2e-3, "{worst}");
    }

    #[test]
    fn a_luma_range_over_the_finest_spacing_is_refused_not_built() {
        // Range 0..1000 at spacing 0.00125 (σ/8 at σ = 0.01, both legal at
        // plan time): ~800k levels, each a full pyramid. The base refuses
        // by name instead of hanging a legal request.
        let l: Vec<f32> = (0..64).map(|i| i as f32 * 16.0).collect();
        match base(&l, (8, 8), (0, 0), 2, 0.01, 0.00125, 1) {
            Err(PixlError::Grade { stage, .. }) => assert_eq!(stage, "tone local Laplacian base"),
            other => panic!(
                "expected a Grade refusal, got {} levels",
                other.map(|(_, l)| l.built).unwrap_or(0)
            ),
        }
        // Luma past what an `i64` level holds (an exposure of +100 stops),
        // as a range and as one flat value: refused, not wrapped.
        for l in [[0.0f32, 1e30, 1.0, 2.0], [1e20; 4], [-1e30, 0.0, 0.0, 0.0]] {
            assert!(
                matches!(
                    base(&l, (2, 2), (0, 0), 1, 0.1, 0.05, 1),
                    Err(PixlError::Grade { .. })
                ),
                "{l:?}"
            );
        }
        // The same range at a coarse spacing builds (1000 / 0.5 levels).
        assert!(base(&l, (8, 8), (0, 0), 2, 0.5, 0.5, 1).is_ok());
    }

    #[test]
    fn the_base_keeps_a_large_step_and_drops_fine_texture() {
        let (fw, fh) = (256usize, 64usize);
        let l: Vec<f32> = (0..fw * fh)
            .map(|i| {
                let x = i % fw;
                (if x < 128 { 0.15 } else { 0.6 }) + 0.02 * (noise(i) - 0.5)
            })
            .collect();
        let (b, levels) = base(&l, (fw, fh), (0, 0), 4, 0.1, 0.05, 2).unwrap();
        // ⌊lo / 0.05⌋ ..= ⌊hi / 0.05⌋ + 1 (the luma spans about 0.14..0.61).
        let expected =
            (levels.hi / 0.05).floor() as u32 + 1 - (levels.lo / 0.05).floor() as u32 + 1;
        assert_eq!(levels.built, expected, "{levels:?}");
        // Six pixels from the step, each side keeps its own level.
        for y in 8..56 {
            assert!(
                (b[y * fw + 122] - 0.15).abs() < 0.015,
                "{}",
                b[y * fw + 122]
            );
            assert!((b[y * fw + 134] - 0.6).abs() < 0.015, "{}", b[y * fw + 134]);
        }
        // Texture is mostly gone from the base.
        let dev = |v: &[f32], m: f32| {
            (v.iter().map(|&x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
        };
        let row: Vec<f32> = (40..100).map(|x| l[32 * fw + x]).collect();
        let brow: Vec<f32> = (40..100).map(|x| b[32 * fw + x]).collect();
        assert!(
            dev(&brow, 0.15) < 0.3 * dev(&row, 0.15),
            "{} vs {}",
            dev(&brow, 0.15),
            dev(&row, 0.15)
        );
    }

    #[test]
    fn a_flat_plane_is_its_own_base() {
        let l = vec![0.37f32; 90 * 70];
        let (b, levels) = base(&l, (90, 70), (13, 7), 3, 0.1, 0.05, 2).unwrap();
        assert_eq!(levels.built, 2);
        assert!(b.iter().all(|&v| (v - 0.37).abs() < 1e-6));
    }

    #[test]
    fn a_buffer_smaller_than_the_coarsest_step_stops_its_pyramid_early() {
        let l = picture(5, 5);
        let (b, levels) = base(&l, (5, 5), (17, 17), 6, 0.1, 0.05, 1).unwrap();
        assert!(levels.depth < 6);
        assert_eq!(b.len(), 25);
        assert!(b.iter().all(|v| v.is_finite()));
    }

    /// Pass 118a's timing: the base alone at 24 MP and at a 2560 × 1707
    /// proxy, 8 threads, the strip's numbers (radius 0.05, σ 0.1, spacing
    /// 0.05), on a picture spanning the luma 0.15..0.75 with texture. Run
    /// once, by hand, alone: `--ignored laplacian_base_at_24_mp_and_a_proxy
    /// --nocapture`; the peak is the process's.
    #[test]
    #[ignore]
    fn laplacian_base_at_24_mp_and_a_proxy() {
        for (fw, fh) in [(6000usize, 4000usize), (2560, 1707)] {
            let l = picture(fw, fh);
            let depth = {
                let px = 0.05 * fh.min(fw) as f64;
                (px.log2().round() as u32).max(1)
            };
            let mut times = Vec::new();
            let mut last = None;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                let (b, levels) = base(&l, (fw, fh), (0, 0), depth, 0.1, 0.05, 8).unwrap();
                times.push(t.elapsed().as_millis());
                assert!(b.iter().all(|v| v.is_finite()));
                last = Some(levels);
            }
            times.sort();
            let peak = std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("VmHWM"))
                        .map(str::to_string)
                })
                .unwrap_or_default();
            eprintln!(
                "{fw}x{fh}: depth {depth}, {:?}; median {} ms of {times:?}; {peak}",
                last.unwrap(),
                times[1]
            );
        }
    }
}
