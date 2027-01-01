//! Tone's local Laplacian base on the device (Pass 118b): `laplacian::base`
//! as dispatches over the render's rectangle, held to the CPU's output by
//! the parity bar.
//!
//! Before the program's read: the stage's luma into a plane (`G_0`), its
//! Gaussian pyramid `G_1..=G_n`, the coefficient planes zeroed, and the
//! luma's range into counters 3 and 4 (ordered bits, exact). The read takes
//! the range back, and its continuation plans what the CPU decides from it:
//! the levels `⌊lo/s⌋ ..= ⌊hi/s⌋ + 1`, ascending, each remapped, reduced
//! and expanded into the coefficients; then the collapse onto `G_n`; then
//! Tone reading the base plane, with the CPU's report line. The lattices are
//! the CPU's own ([`crate::color::laplacian::grids`]).

use super::{Kernel, Read, SPARE_COUNTERS, Scratchpad, Step, Then};
use crate::color::grade::Tone;
use crate::color::laplacian::{self, Grid};
use crate::error::PixlError;
use crate::framing::Window;

/// Where each plane sits in `planes`, in f32 elements.
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    pub grids: Vec<Grid>,
    /// `G_k`, `k = 0..=n` (`G_0` is the luma).
    pub g: Vec<u32>,
    /// One level's remapped pyramid, `R_k`, `k = 0..=n`.
    pub r: Vec<u32>,
    /// The coefficients, `k = 0..n`; after the collapse `out[0]` is the base.
    pub out: Vec<u32>,
    /// The across passes' plane.
    pub t: u32,
    /// Every plane, in elements.
    pub total: u64,
}

impl Layout {
    pub(crate) fn of(window: &Window, depth: u32) -> Layout {
        let grids = laplacian::grids(
            (window.x as usize, window.y as usize),
            (window.width as usize, window.height as usize),
            depth,
        );
        let n = grids.len() - 1;
        let size = |g: &Grid| (g.w * g.h) as u64;
        let mut at = 0u64;
        let mut take = |len: u64| {
            let here = at as u32;
            at += len;
            here
        };
        let g: Vec<u32> = grids.iter().map(|g| take(size(g))).collect();
        let r: Vec<u32> = grids.iter().map(|g| take(size(g))).collect();
        let out: Vec<u32> = grids[..n].iter().map(|g| take(size(g))).collect();
        let across = (0..n)
            .map(|k| {
                let (f, c) = (grids[k], grids[k + 1]);
                (c.w * f.h).max(f.w * c.h) as u64
            })
            .max()
            .unwrap_or(0);
        let t = take(across);
        Layout {
            grids,
            g,
            r,
            out,
            t,
            total: at,
        }
    }

    fn depth(&self) -> usize {
        self.grids.len() - 1
    }

    /// The plane the base ends in.
    pub(crate) fn base(&self) -> u32 {
        self.out.first().copied().unwrap_or(self.g[0])
    }
}

/// `src` on level `k`'s lattice reduced into `dst` on level `k + 1`'s.
fn reduce(l: &Layout, k: usize, src: u32, dst: u32) -> [Step; 2] {
    let (gs, gd) = (l.grids[k], l.grids[k + 1]);
    [
        Step {
            kernel: Kernel::LlReduceX,
            words: vec![
                (gd.w * gs.h) as u32,
                src,
                l.t,
                gs.w as u32,
                gd.w as u32,
                (2 * gd.x0 - gs.x0) as i32 as u32,
            ],
        },
        Step {
            kernel: Kernel::LlReduceY,
            words: vec![
                (gd.w * gd.h) as u32,
                l.t,
                dst,
                gd.w as u32,
                gs.h as u32,
                (2 * gd.y0 - gs.y0) as i32 as u32,
            ],
        },
    ]
}

/// What an expand down does once it has `e`.
enum Then2 {
    /// Level `j`'s coefficient (`R_k − e`) into `out[k]`.
    Coefficient { j: i64, spacing: f32 },
    /// `e` added to `out[k]`.
    Collapse,
}

/// `src` on level `k + 1`'s lattice expanded onto level `k`'s, then `then`.
fn expand(l: &Layout, k: usize, src: u32, then: Then2) -> [Step; 2] {
    let (gf, gc) = (l.grids[k], l.grids[k + 1]);
    let (mode, j, spacing) = match then {
        Then2::Coefficient { j, spacing } => (0, j as i32 as u32, spacing.to_bits()),
        Then2::Collapse => (1, 0, 0),
    };
    [
        Step {
            kernel: Kernel::LlExpandX,
            words: vec![
                (gf.w * gc.h) as u32,
                src,
                l.t,
                gc.w as u32,
                gf.w as u32,
                gf.x0 as i32 as u32,
                gc.x0 as i32 as u32,
            ],
        },
        Step {
            kernel: Kernel::LlExpandY,
            words: vec![
                (gf.w * gf.h) as u32,
                l.t,
                l.out[k],
                gf.w as u32,
                gc.h as u32,
                gf.y0 as i32 as u32,
                gc.y0 as i32 as u32,
                mode,
                l.r[k],
                l.g[k],
                spacing,
                j,
            ],
        },
    ]
}

/// The steps before the read: the luma, its pyramid, the coefficients
/// zeroed, the range.
pub(crate) fn before(l: &Layout, luma: &[u32]) -> Vec<Step> {
    let pixels = (l.grids[0].w * l.grids[0].h) as u32;
    let mut words = vec![pixels];
    words.extend_from_slice(luma);
    words.push(l.g[0]);
    let mut steps = vec![Step {
        kernel: Kernel::LlLuma,
        words,
    }];
    for k in 0..l.depth() {
        steps.extend(reduce(l, k, l.g[k], l.g[k + 1]));
    }
    if let (Some(&first), Some(&last)) = (l.out.first(), l.out.last()) {
        let n = l.depth() - 1;
        let len = last - first + (l.grids[n].w * l.grids[n].h) as u32;
        steps.push(Step {
            kernel: Kernel::LlFill,
            words: vec![len, first, 0f32.to_bits()],
        });
    }
    steps.push(Step {
        kernel: Kernel::LlRange,
        words: vec![pixels, l.g[0]],
    });
    steps
}

/// The float counter word `o` stands for ([`ll_ordered`] in the shader).
fn from_ordered(o: u32) -> f32 {
    if o & 0x8000_0000 != 0 {
        f32::from_bits(o & 0x7FFF_FFFF)
    } else {
        f32::from_bits(!o)
    }
}

/// The luma's range from counters 3 and 4.
pub(crate) fn range(words: &[u32]) -> (f32, f32) {
    (from_ordered(!words[0]), from_ordered(words[1]))
}

/// The steps after the read, for the range `lo..hi`: every level, the
/// collapse, then `tone` reading the base; and the CPU's line.
pub(crate) fn after(
    l: &Layout,
    (lo, hi): (f32, f32),
    depth: u32,
    sigma: f32,
    spacing: f32,
    t: &Tone,
    tone: Vec<u32>,
) -> Result<Then, PixlError> {
    let n = l.depth();
    let (jlo, jhi) = match n {
        // No level is built, so none is refused (`laplacian::base`).
        0 => (0, -1),
        _ => laplacian::level_span((lo, hi), spacing)?,
    };
    let mut steps = Vec::new();
    let built = if n == 0 {
        0
    } else {
        // Every step is planned before any runs, so the CPU's cap holds here.
        let built = jhi - jlo + 1;
        let pixels = (l.grids[0].w * l.grids[0].h) as u32;
        let inv = 1.0 / (2.0 * sigma * sigma);
        for j in jlo..=jhi {
            let gamma = j as f32 * spacing;
            steps.push(Step {
                kernel: Kernel::LlRemap,
                words: vec![pixels, l.g[0], l.r[0], gamma.to_bits(), inv.to_bits()],
            });
            for k in 0..n {
                steps.extend(reduce(l, k, l.r[k], l.r[k + 1]));
            }
            for k in 0..n {
                steps.extend(expand(l, k, l.r[k + 1], Then2::Coefficient { j, spacing }));
            }
        }
        let mut src = l.g[n];
        for k in (0..n).rev() {
            steps.extend(expand(l, k, src, Then2::Collapse));
            src = l.out[k];
        }
        built as u32
    };
    // `tone`'s words were packed with this layout's base (`TONE`'s fields).
    steps.push(Step {
        kernel: Kernel::Tone,
        words: tone,
    });
    Ok(Then::Steps {
        steps,
        line: Some(format!(
            "tone: highlights {:+.2}, shadows {:+.2}, whites {:+.2}, blacks {:+.2}; weights from a local Laplacian base (depth {n} of {depth}, {} px, σ {sigma}, spacing {spacing}; {built} levels over luma {lo:.4}..{hi:.4})",
            t.highlights,
            t.shadows,
            t.whites,
            t.blacks,
            1u64 << n,
        )),
    })
}

/// The read that plans the rest once the range is known, before `before`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn read(
    l: Layout,
    before: usize,
    op: (usize, usize, usize),
    depth: u32,
    sigma: f32,
    spacing: f32,
    t: Tone,
    tone: Vec<u32>,
) -> Read {
    Read {
        before,
        from: Scratchpad::Counters,
        at: SPARE_COUNTERS,
        len: 2,
        op: Some(op),
        then: Box::new(move |words| after(&l, range(words), depth, sigma, spacing, &t, tone)),
    }
}

#[cfg(test)]
mod tests {
    //! The dispatch plan run by a Rust f32 emulation of each kernel (the
    //! WGSL's loops line for line): an indexing slip shows here on any
    //! machine, without a GPU. The emulation is the CPU's arithmetic, so it
    //! is held to `laplacian::base` exactly.

    use super::*;

    const TAPS: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];

    fn signed(w: &[u32], i: usize) -> i32 {
        w[i] as i32
    }

    fn half_floor(a: i32) -> i32 {
        a.div_euclid(2)
    }

    fn ordered(v: f32) -> u32 {
        let b = v.to_bits();
        if b & 0x8000_0000 != 0 {
            !b
        } else {
            b | 0x8000_0000
        }
    }

    /// One step over `planes` and `counters`, with `px` the working buffer.
    fn run(step: &Step, planes: &mut [f32], counters: &mut [u32], px: &mut [f32]) {
        let p = &step.words;
        let word = |i: usize| f32::from_bits(p[i]);
        for i in 0..p[0] as usize {
            match step.kernel {
                Kernel::LlLuma => {
                    let c = &px[i * 3..i * 3 + 3];
                    planes[p[4] as usize + i] = word(1) * c[0] + word(2) * c[1] + word(3) * c[2];
                }
                Kernel::LlRange => {
                    let o = ordered(planes[p[1] as usize + i]);
                    counters[0] = counters[0].max(!o);
                    counters[1] = counters[1].max(o);
                }
                Kernel::LlFill => planes[p[1] as usize + i] = word(2),
                Kernel::LlRemap => {
                    let v = planes[p[1] as usize + i];
                    let d = v - word(3);
                    planes[p[2] as usize + i] = v - d * (-(d * d) * word(4)).exp();
                }
                Kernel::LlReduceX => {
                    let (src_w, r) = (p[3] as i32, i as u32 / p[4]);
                    let c = signed(p, 5) + 2 * (i as u32 % p[4]) as i32;
                    let row = (p[1] + r * p[3]) as usize;
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for (t, &k) in TAPS.iter().enumerate() {
                        let x = c + t as i32 - 2;
                        if x >= 0 && x < src_w {
                            sum += k * planes[row + x as usize];
                            norm += k;
                        }
                    }
                    planes[p[2] as usize + i] = sum / norm;
                }
                Kernel::LlReduceY => {
                    let (src_h, x) = (p[4] as i32, i as u32 % p[3]);
                    let c = signed(p, 5) + 2 * (i as u32 / p[3]) as i32;
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for (t, &k) in TAPS.iter().enumerate() {
                        let y = c + t as i32 - 2;
                        if y >= 0 && y < src_h {
                            sum += k * planes[(p[1] + y as u32 * p[3] + x) as usize];
                            norm += k;
                        }
                    }
                    planes[p[2] as usize + i] = sum / norm;
                }
                Kernel::LlExpandX => {
                    let (src_w, r) = (p[3] as i32, i as u32 / p[4]);
                    let fi = signed(p, 5) + (i as u32 % p[4]) as i32;
                    let row = (p[1] + r * p[3]) as usize;
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for j in half_floor(fi - 2)..=half_floor(fi + 2) {
                        let (d, k) = (fi - 2 * j, j - signed(p, 6));
                        if (-2..=2).contains(&d) && k >= 0 && k < src_w {
                            sum += TAPS[(d + 2) as usize] * planes[row + k as usize];
                            norm += TAPS[(d + 2) as usize];
                        }
                    }
                    planes[p[2] as usize + i] = sum / norm;
                }
                Kernel::LlExpandY => {
                    let (src_h, x) = (p[4] as i32, i as u32 % p[3]);
                    let fi = signed(p, 5) + (i as u32 / p[3]) as i32;
                    let (mut sum, mut norm) = (0f32, 0f32);
                    for j in half_floor(fi - 2)..=half_floor(fi + 2) {
                        let (d, k) = (fi - 2 * j, j - signed(p, 6));
                        if (-2..=2).contains(&d) && k >= 0 && k < src_h {
                            sum += TAPS[(d + 2) as usize]
                                * planes[(p[1] + k as u32 * p[3] + x) as usize];
                            norm += TAPS[(d + 2) as usize];
                        }
                    }
                    let e = sum / norm;
                    let o = p[2] as usize + i;
                    if p[7] == 1 {
                        planes[o] += e;
                        continue;
                    }
                    let lap = planes[p[8] as usize + i] - e;
                    let t = planes[p[9] as usize + i] / word(10);
                    let f = t.floor();
                    let (jp, level) = (f as i32, signed(p, 11));
                    if jp == level {
                        planes[o] += (1.0 - (t - f)) * lap;
                    } else if jp == level - 1 {
                        planes[o] += (t - f) * lap;
                    }
                }
                Kernel::Tone => {}
                other => panic!("not a base kernel: {other:?}"),
            }
        }
    }

    fn noise(i: usize) -> f32 {
        let x = (i as u32).wrapping_mul(2_654_435_761) ^ 0x9E37_79B9;
        (x >> 8) as f32 / (1u32 << 24) as f32
    }

    /// A step, texture and a slope, over `fw × fh`, as RGB with the luma
    /// equal in every channel (weights summing to 1).
    fn frame(fw: usize, fh: usize) -> Vec<f32> {
        (0..fw * fh)
            .flat_map(|i| {
                let (x, y) = (i % fw, i / fw);
                let step = if x * 3 > fw * 2 { 0.75 } else { 0.18 };
                let v = step + 0.04 * (noise(i) - 0.5) + 0.1 * y as f32 / fh as f32;
                [v, v, v]
            })
            .collect()
    }

    /// The base the plan makes of the `window` of `frame` (`fw` wide), by
    /// emulation, with its report line.
    fn emulated(frame: &[f32], fw: usize, window: Window, depth: u32) -> (Vec<f32>, String) {
        let luma = [0.25f32, 0.5, 0.25].map(f32::to_bits);
        let mut px: Vec<f32> = (0..window.height as usize)
            .flat_map(|y| {
                let row = (window.y as usize + y) * fw + window.x as usize;
                frame[row * 3..(row + window.width as usize) * 3].to_vec()
            })
            .collect();
        let l = Layout::of(&window, depth);
        let mut planes = vec![f32::NAN; l.total as usize];
        let mut counters = [0u32; 2];
        for s in before(&l, &luma) {
            run(&s, &mut planes, &mut counters, &mut px);
        }
        let tone = Tone {
            highlights: -1.0,
            shadows: 1.0,
            whites: 0.0,
            blacks: 0.0,
            smoothing: None,
            base: None,
        };
        let then = after(&l, range(&counters), depth, 0.1, 0.05, &tone, vec![1]).unwrap();
        let Then::Steps { steps, line } = then else {
            panic!("the range plans the rest");
        };
        for s in &steps {
            run(s, &mut planes, &mut counters, &mut px);
        }
        let base = l.base() as usize;
        let n = (window.width * window.height) as usize;
        (planes[base..base + n].to_vec(), line.unwrap_or_default())
    }

    fn cpu(frame: &[f32], fw: usize, window: Window, depth: u32) -> Vec<f32> {
        let l: Vec<f32> = (0..window.height as usize)
            .flat_map(|y| {
                let row = (window.y as usize + y) * fw + window.x as usize;
                (row..row + window.width as usize)
                    .map(|i| 0.25 * frame[i * 3] + 0.5 * frame[i * 3 + 1] + 0.25 * frame[i * 3 + 2])
                    .collect::<Vec<_>>()
            })
            .collect();
        laplacian::base(
            &l,
            (window.width as usize, window.height as usize),
            (window.x as usize, window.y as usize),
            depth,
            0.1,
            0.05,
            4,
        )
        .unwrap()
        .0
    }

    #[test]
    fn the_dispatch_plan_emulated_is_the_cpus_base() {
        let (fw, fh) = (97, 61);
        let frame = frame(fw, fh);
        let whole = Window::full(fw as u32, fh as u32);
        let inner = Window {
            x: 13,
            y: 7,
            width: 70,
            height: 45,
            ..whole
        };
        for (window, depth) in [(whole, 4), (inner, 3), (whole, 0), (inner, 9)] {
            let (got, line) = emulated(&frame, fw, window, depth);
            let want = cpu(&frame, fw, window, depth);
            assert_eq!(got.len(), want.len());
            let apart = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert_eq!(apart, 0.0, "{window:?} depth {depth}: {line}");
            assert!(
                line.contains("weights from a local Laplacian base (depth"),
                "{line}"
            );
        }
    }

    #[test]
    fn a_luma_range_past_the_cpus_level_cap_is_refused_before_a_step_is_planned() {
        let l = Layout::of(&Window::full(8, 8), 2);
        let tone = Tone {
            highlights: -1.0,
            shadows: 1.0,
            whites: 0.0,
            blacks: 0.0,
            smoothing: None,
            base: None,
        };
        // 0..1000 at spacing 0.00125 is ~800k levels; an infinite luma
        // saturates rather than overflowing.
        for hi in [1000.0, f32::INFINITY] {
            let then = after(&l, (0.0, hi), 2, 0.01, 0.00125, &tone, vec![1]);
            assert!(matches!(then, Err(PixlError::Grade { .. })), "{hi}");
        }
    }

    #[test]
    fn the_range_comes_back_from_ordered_bits_exactly() {
        for v in [-3.5f32, -0.0, 0.0, 1e-30, 0.18, 1.0, 37.25] {
            assert_eq!(from_ordered(ordered(v)).to_bits(), v.to_bits());
        }
        let mut c = [0u32; 2];
        for v in [0.4f32, -0.25, 3.0, 0.9] {
            c[0] = c[0].max(!ordered(v));
            c[1] = c[1].max(ordered(v));
        }
        assert_eq!(range(&c), (-0.25, 3.0));
    }
}
