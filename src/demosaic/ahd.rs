//! AHD for a Bayer sensor (Pass 107b, `SceneDemosaic::Ahd`): K. Hirakawa and
//! T. W. Parks, "Adaptive homogeneity-directed demosaicing algorithm", IEEE
//! Trans. Image Processing 14(3), 2005, with the paper's artifact reduction.
//!
//! - **The interpolation** is ported from LightCraft's
//!   `crates/raw/src/demosaic/ahd.rs` at
//!   5cee0c08d00245a0660d3de3ced6d7e18528a667 (dual-licensed MIT OR
//!   Apache-2.0; PIXL takes it under MIT): a horizontal and a vertical green,
//!   each completed by colour differences, the more homogeneous in CIELAB
//!   over 3 × 3 kept per pixel (their mean on a tie). The CIELAB here reads
//!   the camera's own `camera → XYZ` (as Markesteijn's and dcraw's AHD do)
//!   where LightCraft reads sRGB's.
//! - **The artifact reduction** is written from the paper: three passes of a
//!   3 × 3 median on R − G and B − G, each photosite keeping its own sample.
//!
//! The same per-pixel arithmetic, in the same order, as R2's test-only
//! reference (`r2.rs`, "ahd_median"), so given sRGB's matrix it is that
//! reference bit for bit (`r2_ahd_is_the_reference`, by hand).
//!
//! Each pixel is a function of the mosaic within [`REACH`] photosites (5 for
//! the interpolation, 1 for each median pass), reflected at the frame's
//! edges: any tiling, any thread count and any band holding `REACH` rows
//! beyond its own give the same bytes.
//!
//! Portions derived from storytold/lightcraft (MIT), Copyright (c) 2026
//! ArtCraft Team and the LightCraft contributors:
//!
//! > Permission is hereby granted, free of charge, to any person obtaining a
//! > copy of this software and associated documentation files (the
//! > "Software"), to deal in the Software without restriction, including
//! > without limitation the rights to use, copy, modify, merge, publish,
//! > distribute, sublicense, and/or sell copies of the Software, and to
//! > permit persons to whom the Software is furnished to do so, subject to
//! > the following conditions: The above copyright notice and this
//! > permission notice shall be included in all copies or substantial
//! > portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
//! > WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
//! > THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
//! > NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
//! > LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
//! > OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
//! > WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

use super::Cfa;
use crate::par;

/// How far a pixel reads: 5 photosites for the interpolation (the greens
/// ±2, the colour differences ±1, the homogeneity ±1, its 3 × 3 sum ±1),
/// 1 for each of the [`PASSES`] median passes.
pub(crate) const REACH: usize = 5 + PASSES;

/// The interpolation's tiles: their side, and the photosites read beyond
/// it (more than its reach of 5, so no tile edge is ever read).
const TILE: usize = 128;
const MARGIN: usize = 6;

/// The paper's median passes.
const PASSES: usize = 3;

/// The homogeneity's CIELAB: `XYZ_i = (Σ_j m[i][j] · rgb_j) / white_i`, the
/// white-balanced camera's RGB to XYZ, divided by the white's XYZ.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LabFrom {
    pub m: [[f32; 3]; 3],
    pub white: [f32; 3],
}

/// AHD with the paper's median: `mosaic` (`width × height`) into
/// interleaved RGB.
pub(crate) fn ahd(
    mosaic: &[f32],
    width: usize,
    height: usize,
    cfa: &Cfa,
    lab: LabFrom,
    threads: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; width * height * 3];
    par::for_each_run_min(
        &mut out,
        3 * width,
        par::min_rows(3 * width).max(1),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            let rows = run.len() / (3 * width);
            for ty in (0..rows).step_by(TILE) {
                let th = TILE.min(rows - ty);
                for x0 in (0..width).step_by(TILE) {
                    let tw = TILE.min(width - x0);
                    let px = tile(mosaic, width, height, cfa, lab, x0, first + ty, tw, th);
                    for y in 0..th {
                        let o = 3 * ((ty + y) * width + x0);
                        for (x, p) in px[y * tw..(y + 1) * tw].iter().enumerate() {
                            run[o + 3 * x..o + 3 * x + 3].copy_from_slice(p);
                        }
                    }
                }
            }
        },
    );
    median_refine(&mut out, width, height, cfa, threads);
    out
}

/// Mirror reflection that keeps the CFA's parity: −k → k, n−1+k → n−1−k.
fn reflect(i: isize, n: usize) -> usize {
    if i >= 0 && (i as usize) < n {
        return i as usize;
    }
    let n = n as isize;
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let mut i = i.rem_euclid(period);
    if i >= n {
        i = period - i;
    }
    i as usize
}

/// The white-balanced camera's RGB to CIELAB.
fn to_lab(p: [f32; 3], lab: &LabFrom) -> [f32; 3] {
    let m = &lab.m;
    let x = (m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2]) / lab.white[0];
    let y = (m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2]) / lab.white[1];
    let z = (m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2]) / lab.white[2];
    let f = |t: f32| {
        if t > 0.008856 {
            t.cbrt()
        } else {
            7.787 * t + 16.0 / 116.0
        }
    };
    let (fx, fy, fz) = (f(x), f(y), f(z));
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// The interpolation of the `tw × th` pixels at `(x0, y0)`, from the mosaic
/// `MARGIN` photosites around them (reflected at the frame's edges).
#[expect(clippy::too_many_arguments)]
fn tile(
    m: &[f32],
    w: usize,
    h: usize,
    cfa: &Cfa,
    lab: LabFrom,
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
) -> Vec<[f32; 3]> {
    let (bw, bh) = (tw + 2 * MARGIN, th + 2 * MARGIN);
    let n = bw * bh;
    let (ox, oy) = (x0 as isize - MARGIN as isize, y0 as isize - MARGIN as isize);
    let mut mos = vec![0f32; n];
    let mut col = vec![0u8; n];
    for y in 0..bh {
        for x in 0..bw {
            let (sx, sy) = (reflect(ox + x as isize, w), reflect(oy + y as isize, h));
            mos[y * bw + x] = m[sy * w + sx];
            col[y * bw + x] = cfa.colour(sy, sx) as u8;
        }
    }
    let cl = |x: isize, y: isize| -> usize {
        y.clamp(0, bh as isize - 1) as usize * bw + x.clamp(0, bw as isize - 1) as usize
    };
    // 1. Directional greens.
    let mut gh = vec![0f32; n];
    let mut gv = vec![0f32; n];
    for y in 0..bh as isize {
        for x in 0..bw as isize {
            let i = cl(x, y);
            let c = mos[i];
            if col[i] == 1 {
                gh[i] = c;
                gv[i] = c;
                continue;
            }
            let (l, r) = (mos[cl(x - 1, y)], mos[cl(x + 1, y)]);
            let est = (l + r) * 0.5 + (2.0 * c - mos[cl(x - 2, y)] - mos[cl(x + 2, y)]) * 0.25;
            gh[i] = est.clamp(l.min(r), l.max(r));
            let (u, d) = (mos[cl(x, y - 1)], mos[cl(x, y + 1)]);
            let est = (u + d) * 0.5 + (2.0 * c - mos[cl(x, y - 2)] - mos[cl(x, y + 2)]) * 0.25;
            gv[i] = est.clamp(u.min(d), u.max(d));
        }
    }
    // 2. Each candidate completed by colour differences.
    let complete = |g: &[f32]| -> Vec<[f32; 3]> {
        let mut rgb = vec![[0f32; 3]; n];
        for y in 0..bh as isize {
            for x in 0..bw as isize {
                let i = cl(x, y);
                let own = col[i] as usize;
                let d = |dx: isize, dy: isize| {
                    let j = cl(x + dx, y + dy);
                    mos[j] - g[j]
                };
                let p = &mut rgb[i];
                p[1] = g[i];
                if own == 1 {
                    let ch = col[cl(x + 1, y)] as usize;
                    let cv = col[cl(x, y + 1)] as usize;
                    p[ch] = g[i] + (d(-1, 0) + d(1, 0)) * 0.5;
                    p[cv] = g[i] + (d(0, -1) + d(0, 1)) * 0.5;
                } else {
                    p[own] = mos[i];
                    p[2 - own] = g[i] + (d(-1, -1) + d(1, -1) + d(-1, 1) + d(1, 1)) * 0.25;
                }
            }
        }
        rgb
    };
    let rh = complete(&gh);
    let rv = complete(&gv);
    // 3. CIELAB and homogeneity.
    let lh: Vec<[f32; 3]> = rh.iter().map(|&p| to_lab(p, &lab)).collect();
    let lv: Vec<[f32; 3]> = rv.iter().map(|&p| to_lab(p, &lab)).collect();
    let dl = |a: &[f32; 3], b: &[f32; 3]| (a[0] - b[0]).abs();
    let dc = |a: &[f32; 3], b: &[f32; 3]| (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
    let mut hh = vec![0u8; n];
    let mut hv = vec![0u8; n];
    for y in 1..bh as isize - 1 {
        for x in 1..bw as isize - 1 {
            let i = cl(x, y);
            let (l, r, u, d) = (cl(x - 1, y), cl(x + 1, y), cl(x, y - 1), cl(x, y + 1));
            let eps_l = dl(&lh[i], &lh[l])
                .max(dl(&lh[i], &lh[r]))
                .min(dl(&lv[i], &lv[u]).max(dl(&lv[i], &lv[d])));
            let eps_c = dc(&lh[i], &lh[l])
                .max(dc(&lh[i], &lh[r]))
                .min(dc(&lv[i], &lv[u]).max(dc(&lv[i], &lv[d])));
            let (mut ch, mut cv) = (0, 0);
            for j in [l, r, u, d] {
                if dl(&lh[i], &lh[j]) <= eps_l && dc(&lh[i], &lh[j]) <= eps_c {
                    ch += 1;
                }
                if dl(&lv[i], &lv[j]) <= eps_l && dc(&lv[i], &lv[j]) <= eps_c {
                    cv += 1;
                }
            }
            hh[i] = ch;
            hv[i] = cv;
        }
    }
    // 4. The more homogeneous candidate over 3 × 3, the mean on a tie.
    let mut out = Vec::with_capacity(tw * th);
    for y in MARGIN..MARGIN + th {
        for x in MARGIN..MARGIN + tw {
            let (mut sh, mut sv) = (0u32, 0u32);
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let j = cl(x as isize + dx, y as isize + dy);
                    sh += hh[j] as u32;
                    sv += hv[j] as u32;
                }
            }
            let i = y * bw + x;
            out.push(if sh > sv {
                rh[i]
            } else if sv > sh {
                rv[i]
            } else {
                [
                    (rh[i][0] + rv[i][0]) * 0.5,
                    (rh[i][1] + rv[i][1]) * 0.5,
                    (rh[i][2] + rv[i][2]) * 0.5,
                ]
            });
        }
    }
    out
}

/// `f32::total_cmp`'s order as an `i32`: the sign-magnitude bits with the
/// magnitude flipped below 0 (what `total_cmp` itself compares). The map is
/// its own inverse.
#[inline]
fn order_key(bits: i32) -> i32 {
    bits ^ (((bits >> 31) as u32) >> 1) as i32
}

/// The median of 9 under `f32::total_cmp`: what sorting them and taking the
/// fifth gives, bit for bit (Paeth's 19-exchange network, as Devillard's
/// `opt_med9`). Pass 124 (P4): on `total_cmp`'s integer keys, each exchange
/// a branchless min and max. Under a total order the fifth of nine is one
/// bit pattern whatever the method; equal keys are equal bits.
fn median9(p: [f32; 9]) -> f32 {
    let mut k = p.map(|v| order_key(v.to_bits() as i32));
    for (a, b) in [
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 1),
        (3, 4),
        (6, 7),
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 3),
        (5, 8),
        (4, 7),
        (3, 6),
        (1, 4),
        (2, 5),
        (4, 7),
        (4, 2),
        (6, 4),
        (4, 2),
    ] {
        let (lo, hi) = (k[a].min(k[b]), k[a].max(k[b]));
        k[a] = lo;
        k[b] = hi;
    }
    f32::from_bits(order_key(k[4]) as u32)
}

/// [`PASSES`] of a 3 × 3 median on R − G and B − G (reflected at the
/// edges); a photosite keeps its own sample and takes the other two from it
/// and the medians. Rows on `threads`; each pass reads the last one's planes
/// only.
fn median_refine(rgb: &mut [f32], w: usize, h: usize, cfa: &Cfa, threads: usize) {
    let min = par::min_rows(3 * w).max(1);
    for _ in 0..PASSES {
        let mut planes = vec![0f32; 2 * w * h];
        par::for_each_run_min(
            &mut planes,
            2 * w,
            min,
            &crate::par::Threads::Scoped(threads as u32),
            |first, run| {
                for (k, d) in run.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let p = &rgb[3 * (first * w + k)..3 * (first * w + k) + 3];
                    d[0] = p[0] - p[1];
                    d[1] = p[2] - p[1];
                }
            },
        );
        let med = |c: usize, x: usize, y: usize| {
            let mut v = [0f32; 9];
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                // Pass 124 (P4): inside, the neighbours are where they are;
                // `reflect` only matters at the frame's edge.
                let mut k = 0;
                for row in y - 1..=y + 1 {
                    let at = 2 * (row * w + x - 1) + c;
                    v[k] = planes[at];
                    v[k + 1] = planes[at + 2];
                    v[k + 2] = planes[at + 4];
                    k += 3;
                }
                return median9(v);
            }
            let mut k = 0;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let at = reflect(y as isize + dy, h) * w + reflect(x as isize + dx, w);
                    v[k] = planes[2 * at + c];
                    k += 1;
                }
            }
            median9(v)
        };
        par::for_each_run_min(
            rgb,
            3 * w,
            min,
            &crate::par::Threads::Scoped(threads as u32),
            |first, run| {
                for (r, row) in run.chunks_exact_mut(3 * w).enumerate() {
                    let y = first + r;
                    for (x, p) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let (mrg, mbg) = (med(0, x, y), med(1, x, y));
                        match cfa.colour(y, x) {
                            0 => {
                                p[1] = p[0] - mrg;
                                p[2] = p[1] + mbg;
                            }
                            2 => {
                                p[1] = p[2] - mbg;
                                p[0] = p[1] + mrg;
                            }
                            _ => {
                                p[0] = p[1] + mrg;
                                p[2] = p[1] + mbg;
                            }
                        }
                    }
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median9_is_the_sorted_fifth() {
        // Every arrangement of a few repeated values, signed zeros included,
        // and a deterministic scatter.
        let pool = [-0.0f32, 0.0, 1.0, -1.0, 2.5, f32::MIN_POSITIVE, 1e9];
        let mut seed = 0x9e37_79b9u32;
        for _ in 0..200_000 {
            let mut v = [0f32; 9];
            for x in v.iter_mut() {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *x = if seed.is_multiple_of(3) {
                    pool[(seed >> 8) as usize % pool.len()]
                } else {
                    (seed >> 8) as f32 / 1e6 - 8.0
                };
            }
            let mut sorted = v;
            sorted.sort_by(f32::total_cmp);
            assert_eq!(median9(v).to_bits(), sorted[4].to_bits(), "{v:?}");
        }
    }

    /// Pass 124 (P4): the integer key orders as `total_cmp` does, specials
    /// included, and maps back to the same bits.
    #[test]
    fn the_order_key_is_total_cmp() {
        let specials = [
            f32::NEG_INFINITY,
            f32::MIN,
            -1.0,
            -f32::MIN_POSITIVE,
            -1e-45,
            -0.0,
            0.0,
            1e-45,
            f32::MIN_POSITIVE,
            1.0,
            f32::MAX,
            f32::INFINITY,
            f32::NAN,
            -f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(0xffc0_0001),
        ];
        for a in specials {
            let ka = order_key(a.to_bits() as i32);
            assert_eq!(order_key(ka) as u32, a.to_bits());
            for b in specials {
                let kb = order_key(b.to_bits() as i32);
                assert_eq!(ka.cmp(&kb), a.total_cmp(&b), "{a:?} {b:?}");
            }
        }
    }

    /// `median_refine` before Pass 124: `reflect` everywhere and the median
    /// by a sort. The reference the fast path is held to.
    fn median_refine_by_sort(rgb: &mut [f32], w: usize, h: usize, cfa: &Cfa) {
        for _ in 0..PASSES {
            let planes: Vec<f32> = rgb
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| [p[0] - p[1], p[2] - p[1]])
                .collect();
            let med = |c: usize, x: usize, y: usize| {
                let mut v = Vec::with_capacity(9);
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let at = reflect(y as isize + dy, h) * w + reflect(x as isize + dx, w);
                        v.push(planes[2 * at + c]);
                    }
                }
                v.sort_by(f32::total_cmp);
                v[4]
            };
            for y in 0..h {
                for x in 0..w {
                    let (mrg, mbg) = (med(0, x, y), med(1, x, y));
                    let p = &mut rgb[3 * (y * w + x)..3 * (y * w + x) + 3];
                    match cfa.colour(y, x) {
                        0 => {
                            p[1] = p[0] - mrg;
                            p[2] = p[1] + mbg;
                        }
                        2 => {
                            p[1] = p[2] - mbg;
                            p[0] = p[1] + mrg;
                        }
                        _ => {
                            p[0] = p[1] + mrg;
                            p[2] = p[1] + mbg;
                        }
                    }
                }
            }
        }
    }

    /// Pass 124 (P4): the interior fast path and the keyed network give the
    /// sorted, reflected refinement bit for bit, edges and corners included,
    /// on frames with repeated values and signed zeros, at 1 thread and 7.
    #[test]
    fn the_fast_median_refine_is_the_reference_bit_for_bit() {
        let mut seed = 0x51ed_270bu32;
        for (w, h) in [(1, 1), (2, 3), (7, 5), (96, 64)] {
            let rgb: Vec<f32> = (0..w * h * 3)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    match seed % 7 {
                        0 => -0.0,
                        1 => 0.0,
                        2 => 0.25,
                        _ => (seed >> 8) as f32 / 1.6e7 - 0.4,
                    }
                })
                .collect();
            let c = cfa("RGGB");
            let mut want = rgb.clone();
            median_refine_by_sort(&mut want, w, h, &c);
            for threads in [1, 7] {
                let mut got = rgb.clone();
                median_refine(&mut got, w, h, &c, threads);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert!(bits(&got) == bits(&want), "{w}×{h} at {threads}");
            }
        }
    }

    fn cfa(letters: &str) -> Cfa {
        let colours: Vec<u8> = letters
            .bytes()
            .map(|b| match b {
                b'R' => 0,
                b'G' => 1,
                _ => 2,
            })
            .collect();
        Cfa::new(2, 2, colours).expect("a Bayer tile")
    }

    const LAB: LabFrom = LabFrom {
        m: [
            [0.4124, 0.3576, 0.1805],
            [0.2126, 0.7152, 0.0722],
            [0.0193, 0.1192, 0.9505],
        ],
        white: [0.95047, 1.0, 1.08883],
    };

    #[test]
    fn a_flat_colour_stays_and_every_photosite_keeps_its_sample() {
        for letters in ["RGGB", "GRBG", "GBRG", "BGGR"] {
            let cfa = cfa(letters);
            let (w, h) = (300, 270);
            let colour = [0.6f32, 0.3, 0.15];
            let flat: Vec<f32> = (0..w * h)
                .map(|i| colour[cfa.colour(i / w, i % w)])
                .collect();
            for (i, p) in ahd(&flat, w, h, &cfa, LAB, 4)
                .as_chunks::<3>()
                .0
                .iter()
                .enumerate()
            {
                for c in 0..3 {
                    assert!((p[c] - colour[c]).abs() < 1e-6, "{letters} at {i}: {p:?}");
                }
            }
            let ramp: Vec<f32> = (0..w * h)
                .map(|i| ((i % w) as f32 * 0.003 + (i / w) as f32 * 0.001) % 1.0)
                .collect();
            let rgb = ahd(&ramp, w, h, &cfa, LAB, 4);
            for i in 0..w * h {
                assert_eq!(
                    rgb[3 * i + cfa.colour(i / w, i % w)],
                    ramp[i],
                    "{letters} at {i}"
                );
            }
        }
    }

    #[test]
    fn threads_and_tiles_change_nothing() {
        let cfa = cfa("GRBG");
        let (w, h) = (403, 389);
        let mut seed = 7u32;
        let mosaic: Vec<f32> = (0..w * h)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((i % w) as f32 / w as f32) * 0.8 + (seed >> 9) as f32 / (1u32 << 23) as f32 * 0.4
            })
            .collect();
        let one = ahd(&mosaic, w, h, &cfa, LAB, 1);
        for threads in [2, 7, 16] {
            let other = ahd(&mosaic, w, h, &cfa, LAB, threads);
            assert!(
                one.iter()
                    .zip(&other)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{threads}"
            );
        }
    }
}
