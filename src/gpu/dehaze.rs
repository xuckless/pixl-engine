//! Dehaze on the device (Pass 116e, part 2): `detail::dehaze_held` with its
//! atmospheric light given, planned as the device's steps (`dehaze.wgsl`).
//! The light is held ([`crate::held`]) or measured: the device lists the
//! pixels it can be made of ([`light`]) and the CPU reads only those back and
//! chooses. Either way the arithmetic after it is the CPU's, transcribed, and
//! the box means are the CPU's exactly (integer sums; the tests below emulate
//! them in Rust's `u32`).

use super::{Kernel, Step, WORKGROUP, spec, with_count};
use crate::color::detail::{
    self, DEHAZE_EPSILON, DEHAZE_GUIDE_SCALE, DEHAZE_KNEE, DEHAZE_MIN_LIGHT, DEHAZE_OMEGA,
    DEHAZE_T0, DEHAZE_VEIL,
};
use crate::color::grade::Dehaze;
use crate::error::PixlError;
use crate::framing::Window;

/// A Dehaze's steps with its light known, the line the grade reports, and
/// the f32 scratch (`planes`) the steps use.
pub(crate) struct Planned {
    pub steps: Vec<Step>,
    pub line: String,
    pub planes: u64,
}

/// The patch radius in pixels on `window`'s frame, as the CPU measures it.
pub(crate) fn radius_px(d: &Dehaze, window: &Window) -> usize {
    detail::dehaze_radius_px(d, window)
}

/// The planes a positive Dehaze uses on `window`: three of the rectangle
/// and five of the guided filter's cells.
pub(crate) fn planes_for(d: &Dehaze, window: &Window) -> u64 {
    let n = u64::from(window.width) * u64::from(window.height);
    3 * n + guided_planes(guide_radius(d, window), window)
}

/// The u32 scratch `light_cut` and `light_list` share (`dehaze.wgsl`): the
/// cut's bucket, how many pixels reach it, then the list, `LIGHT_ENTRY`
/// words a pixel (its index, its key, r, g, b).
pub(crate) const LIGHT_HEAD: usize = 2;
pub(crate) const LIGHT_ENTRY: usize = 5;
/// The fewest entries the device's list holds where the picture has them.
const LIGHT_FLOOR: usize = 1 << 16;

/// The device's half of measuring the atmospheric light: its steps, which
/// leave the pixels at or above the cut listed, and what their pause reads.
pub(crate) struct Light {
    pub steps: Vec<Step>,
    /// How many pixels the light is the mean of.
    pub take: usize,
    /// How many entries the list holds.
    pub cap: usize,
    /// The u32 scratch the steps use.
    pub words: u64,
}

/// `len` words a kernel addresses, or the render's rectangle is refused.
fn addressed(len: u64) -> Result<u32, PixlError> {
    u32::try_from(len).map_err(|_| {
        PixlError::invalid(
            "region",
            "Dehaze's planes on this rectangle are past what a GPU word addresses; render a smaller frame",
        )
    })
}

/// The steps that list, from the working buffer, every pixel the light of
/// `d` over `window` can be made of: `detail::atmospheric_light`'s dark
/// channel, patch minimum and histogram of keys, all in integers or exact
/// minima. The list holds four times what the light takes, and at least
/// `LIGHT_FLOOR` (no more than the picture).
pub(crate) fn light(d: &Dehaze, window: &Window) -> Result<Light, PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    // The three planes of the rectangle the patch minimum works in.
    addressed(3 * u64::from(window.width) * u64::from(window.height))?;
    let n = w * h;
    let take = detail::haziest_count(n);
    let cap = take.saturating_mul(4).max(LIGHT_FLOOR).min(n);
    let list = LIGHT_HEAD + LIGHT_ENTRY * cap;
    // The histogram past the list: 256 bins of a key's top 8 bits, then
    // 65536 of its top 16.
    let (heads, bins) = (list, list + 256);
    let u = |v: usize| v as u32;
    let (n, pt) = (u(n), 0);
    let zero = |count: u32, at: usize| -> Result<Step, PixlError> {
        Ok(Step {
            kernel: Kernel::ZeroWords,
            words: with_count(count, spec::ZERO_WORDS.pack().u("at", u(at)))?,
        })
    };
    let mut steps = vec![
        zero(1, 1)?,
        zero(256 + (1 << 16), heads)?,
        Step {
            kernel: Kernel::LightDark,
            words: vec![n, pt],
        },
    ];
    patch_min(&mut steps, (w, h), radius_px(d, window), n);
    steps.extend([
        Step {
            kernel: Kernel::LightHist,
            words: vec![n, pt, u(heads), u(bins)],
        },
        Step {
            kernel: Kernel::LightCut,
            words: vec![1, u(heads), u(bins), u(take)],
        },
        Step {
            kernel: Kernel::LightList,
            words: vec![n, pt, u(cap)],
        },
    ]);
    Ok(Light {
        steps,
        take,
        cap,
        words: (bins + (1 << 16)) as u64,
    })
}

/// The minimum over a patch of radius `r` of the `w × h` plane at 0, rows
/// then columns, in place through the block minima in the two planes of `n`
/// after it (`min_blocks`, `min_out`).
fn patch_min(steps: &mut Vec<Step>, (w, h): (usize, usize), r: usize, n: u32) {
    let u = |v: usize| v as u32;
    let (pt, pl, ps) = (0, n, 2 * n);
    let k = 2 * r + 1;
    for (len, lines, line_step, along) in [(w, h, w, 1), (h, w, 1, w)] {
        steps.push(Step {
            kernel: Kernel::MinBlocks,
            words: vec![
                u(lines * len.div_ceil(k)),
                pt,
                pl,
                ps,
                u(len),
                u(lines),
                u(line_step),
                u(along),
                u(k),
            ],
        });
        steps.push(Step {
            kernel: Kernel::MinOut,
            words: vec![
                n,
                pl,
                ps,
                pt,
                u(len),
                u(lines),
                u(line_step),
                u(along),
                u(r),
                u(k),
            ],
        });
    }
}

/// The radius of the filter that refines the transmission.
fn guide_radius(d: &Dehaze, window: &Window) -> usize {
    radius_px(d, window).saturating_mul(DEHAZE_GUIDE_SCALE)
}

/// How many of [`guided`]'s four planes a box mean takes in one dispatch:
/// together where a cell is many pixels, so that a small plane's threads fill
/// the device; one where it is a pixel, which fills it alone and whose scratch
/// is as large as the picture.
fn together(r: usize) -> u32 {
    match detail::fast_guided_geometry(r) {
        (1, _) => 1,
        _ => 4,
    }
}

/// The planes [`guided`] works on, in samples: four of its cells, and its box
/// means' scratch.
pub(super) fn guided_planes(r: usize, window: &Window) -> u64 {
    let (lw, lh) = cells(r, window);
    u64::from(4 + together(r)) * (lw * lh) as u64
}

/// Whether the box means of radius `r` over the rectangle, and [`guided`]'s
/// of radius `r`, count what the device divides by (a window in 16-bit
/// digits) and what it dispatches: a `box_rows` of four planes takes at most
/// `4 · (pixels + 256 · rows)` threads.
pub(super) fn counts(r: usize, window: &Window, field: &str) -> Result<(), PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    addressed(4 * (w as u64 + 256) * h as u64)?;
    let (s, coarse) = detail::fast_guided_geometry(r);
    let (lw, lh) = cells(r, window);
    let longest = |r: usize, a: usize, b: usize| (2 * r + 1).min(a.max(b));
    match longest(r, w, h) >= 1 << 16 || longest(coarse, lw, lh) >= 1 << 16 || s >= 1 << 16 {
        true => Err(PixlError::invalid(
            &format!("{field}.radius"),
            "past the window the GPU's box mean divides by (65535 samples a side); run this node on the CPU (Placement::PerNode)",
        )),
        false => Ok(()),
    }
}

/// The sides of a box mean whose taps past the end count as zeros, a bit a
/// side; the others average the taps there are.
pub(super) const LEFT: u32 = 1;
pub(super) const RIGHT: u32 = 2;
pub(super) const TOP: u32 = 4;
pub(super) const BOTTOM: u32 = 8;

/// `planes` planes of `w × h`, one after another from `plane`, each
/// box-averaged over radius `r` in place through as many from `scratch`, in
/// one dispatch a direction: rows (`box_rows`), then columns (`box_runs`),
/// each by running sums over runs of at least a window. The caller has asked
/// [`counts`], so the threads are a `u32`.
pub(super) fn box_mean(
    steps: &mut Vec<Step>,
    plane: u32,
    scratch: u32,
    (w, h): (usize, usize),
    r: usize,
    zeros: u32,
    planes: u32,
) {
    let u = |v: usize| v as u32;
    let window = r.saturating_mul(2).saturating_add(1);
    let group = WORKGROUP as usize;
    for (kernel, src, dst, len, lines, line_step, along, run, each, zeros) in [
        (
            Kernel::BoxRows,
            plane,
            scratch,
            w,
            h,
            w,
            1,
            window.next_multiple_of(group),
            WORKGROUP,
            zeros & 3,
        ),
        (
            Kernel::BoxRuns,
            scratch,
            plane,
            h,
            w,
            1,
            w,
            window.max(64).min(h.max(1)),
            1,
            zeros >> 2,
        ),
    ] {
        steps.push(Step {
            kernel,
            words: vec![
                planes * u(lines * len.div_ceil(run)) * each,
                src,
                dst,
                u(len),
                u(lines),
                u(line_step),
                u(along),
                u(r),
                zeros,
                u(run),
            ],
        });
    }
}

/// The plane at `plane` through the fast guided filter of radius `r` and `ε`
/// `eps`, guided by the one at `guide`, in place; its cells stand from
/// `cells_at` ([`guided_planes`]).
pub(super) fn guided(
    steps: &mut Vec<Step>,
    window: &Window,
    guide: u32,
    plane: u32,
    cells_at: u32,
    r: usize,
    eps: f32,
) {
    let u = |v: usize| v as u32;
    let (w, h) = (window.width as usize, window.height as usize);
    let (fx, fy) = (window.x as usize, window.y as usize);
    let (s, coarse) = detail::fast_guided_geometry(r);
    let (lw, lh) = cells(r, window);
    let (cx0, cy0) = (fx / s, fy / s);
    let count = u(lw * lh);
    // The four planes a box mean takes together lie side by side, then its
    // scratch; `low_p` and `ip` are the pair of the second.
    let [low_i, low_p, ip, ii, scratch] = std::array::from_fn(|k| cells_at + k as u32 * count);
    steps.push(Step {
        kernel: Kernel::CellMeans,
        words: vec![
            count,
            u(lw),
            u(cx0),
            u(cy0),
            u(fx),
            u(fy),
            u(w),
            u(h),
            u(s),
            guide,
            plane,
            low_i,
            low_p,
        ],
    });
    steps.push(Step {
        kernel: Kernel::CoarseProducts,
        words: vec![count, low_i, low_p, ip, ii],
    });
    let each = together(r);
    for first in (0..4).step_by(each as usize) {
        let plane = low_i + first * count;
        box_mean(steps, plane, scratch, (lw, lh), coarse, 0, each);
    }
    steps.push(Step {
        kernel: Kernel::CoarseAb,
        words: vec![count, low_i, low_p, ip, ii, eps.to_bits()],
    });
    let each = each.min(2);
    for first in (0..2).step_by(each as usize) {
        let plane = low_p + first * count;
        box_mean(steps, plane, scratch, (lw, lh), coarse, 0, each);
    }
    // Where each column and row falls between cell centres, as the CPU
    // places them (frame cell coordinates, held to the cells here).
    let place = |first: usize, len: usize, c0: usize, cells: usize| -> Vec<u32> {
        (0..len)
            .flat_map(|k| {
                let v = ((first + k) as f64 + 0.5) / s as f64 - 0.5;
                let v = v.clamp(c0 as f64, (c0 + cells - 1) as f64);
                let i0 = v.floor();
                let t = (v - i0) as f32;
                let i0 = i0 as usize - c0;
                [u(i0), u((i0 + 1).min(cells - 1)), t.to_bits()]
            })
            .collect()
    };
    let mut words = vec![
        u(w * h),
        u(w),
        ip,
        low_p,
        u(lw),
        guide,
        plane,
        9,
        9 + 3 * u(w),
    ];
    words.extend(place(fx, w, cx0, lw));
    words.extend(place(fy, h, cy0, lh));
    steps.push(Step {
        kernel: Kernel::GuidedUp,
        words,
    });
}

/// The cells of the fast guided filter of radius `r` the rectangle touches,
/// across and down.
pub(super) fn cells(r: usize, window: &Window) -> (usize, usize) {
    let (s, _) = detail::fast_guided_geometry(r);
    let (fx, fy) = (window.x as usize, window.y as usize);
    let (w, h) = (window.width as usize, window.height as usize);
    (
        (fx + w.max(1) - 1) / s - fx / s + 1,
        (fy + h.max(1) - 1) / s - fy / s + 1,
    )
}

/// `d`'s steps over `window` with the atmospheric light `a` (`from` says
/// where it came from, for the line), the stage's `luma`, `field` the op's
/// path. Nothing at amount 0, and nothing (with the CPU's line) for a light
/// too dark to model haze against.
pub(crate) fn plan(
    d: &Dehaze,
    a: [f32; 3],
    from: &str,
    window: &Window,
    luma: [f32; 3],
    field: &str,
) -> Result<Planned, PixlError> {
    let none = |line: String| Planned {
        steps: Vec::new(),
        line,
        planes: 0,
    };
    if d.amount == 0.0 {
        return Ok(none("dehaze: amount 0.00, nothing to do".to_string()));
    }
    let r = radius_px(d, window);
    let patch = format!(
        "patch radius {:.4} of {} px = {r} px",
        d.radius,
        window.shorter_side()
    );
    let ya = luma[0] * a[0] + luma[1] * a[1] + luma[2] * a[2];
    let light = format!(
        "atmospheric light ({:.4}, {:.4}, {:.4}) {from}",
        a[0], a[1], a[2]
    );
    if a.iter().any(|&c| c.is_nan() || c < DEHAZE_MIN_LIGHT) {
        return Ok(none(format!(
            "dehaze: amount {:+.2}, {patch}, {light}: the haziest part of the picture is black, so there is no haze to model; nothing done",
            d.amount
        )));
    }
    if ya.is_nan() || ya < DEHAZE_MIN_LIGHT {
        return Ok(none(format!(
            "dehaze: amount {:+.2}, {patch}, {light}: its luminance is {ya:.4}, too dark to model haze against; nothing done",
            d.amount
        )));
    }
    let n32 = window.width.checked_mul(window.height);
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<u32>>();
    let Some(n) = n32 else {
        return Err(PixlError::invalid(
            "region",
            "the render's rectangle has more pixels than a GPU dispatch counts",
        ));
    };
    if d.amount < 0.0 {
        let t = 1.0 - DEHAZE_VEIL * (-d.amount);
        let veil = [a[0] * (1.0 - t), a[1] * (1.0 - t), a[2] * (1.0 - t)];
        let mut words = vec![n, t.to_bits()];
        words.extend(bits(&veil));
        return Ok(Planned {
            steps: vec![Step {
                kernel: Kernel::DehazeVeil,
                words,
            }],
            line: format!(
                "dehaze: amount {:+.2} (adding haze: veil t' {t:.3}), {patch}, {light}",
                d.amount
            ),
            planes: 0,
        });
    }

    let (w, h) = (window.width as usize, window.height as usize);
    let rg = guide_radius(d, window);
    let (s, coarse) = detail::fast_guided_geometry(rg);
    counts(rg, window, field)?;
    let total = planes_for(d, window);
    addressed(total)?;
    let (pt, pl, ps) = (0, n, 2 * n);
    let mut steps = Vec::new();
    // The raw transmission: the dark channel of I / Y_A, its minimum over
    // the patch, then 1 − ω·it.
    steps.push(Step {
        kernel: Kernel::DehazeDark,
        words: vec![n, pt, (1.0 / ya).to_bits()],
    });
    // Its minimum over the patch, through L and S (free until the guide is
    // made).
    patch_min(&mut steps, (w, h), r, n);
    steps.push(Step {
        kernel: Kernel::DehazeT,
        words: vec![n, pt, DEHAZE_OMEGA.to_bits()],
    });

    // Refined along the picture's edges: the fast guided filter, by the
    // luminance, on frame-anchored cells.
    let mut lw_words = vec![n, pl];
    lw_words.extend(bits(&luma));
    steps.push(Step {
        kernel: Kernel::DehazeLuma,
        words: lw_words,
    });
    guided(&mut steps, window, pl, pt, 3 * n, rg, DEHAZE_EPSILON);

    // Each channel about its own local mean.
    for c in 0..3u32 {
        steps.push(Step {
            kernel: Kernel::ChannelPlane,
            words: vec![n, pl, c],
        });
        box_mean(&mut steps, pl, ps, (w, h), rg, 0, 1);
        steps.push(Step {
            kernel: Kernel::DehazeRecover,
            words: vec![
                n,
                pt,
                pl,
                c,
                d.amount.to_bits(),
                DEHAZE_T0.to_bits(),
                DEHAZE_KNEE.to_bits(),
            ],
        });
    }
    Ok(Planned {
        steps,
        line: format!(
            "dehaze v2 (gpu): amount {:+.2}, {patch}, {light}, transmission against its luminance {ya:.4}, ω {DEHAZE_OMEGA}, refined by a fast guided filter over {rg} px (ε {DEHAZE_EPSILON}; subsampled {s}×, coarse radius {coarse}), floor {DEHAZE_T0}; recovered about each channel's local mean over {rg} px, held in its input's range",
            d.amount
        ),
        planes: total,
    })
}

#[cfg(test)]
mod tests {
    use crate::color::detail;
    use crate::gpu::prefix_stretch;

    // `dehaze.wgsl` in Rust's u32, function for function: wrapping where
    // WGSL wraps, shifts guarded as the shader guards them.
    type U96 = [u32; 3];

    fn i96_add(a: U96, b: U96) -> U96 {
        let lo = a[0].wrapping_add(b[0]);
        let c0 = u32::from(lo < a[0]);
        let mid = a[1].wrapping_add(b[1]);
        let c1 = u32::from(mid < a[1]);
        let mid2 = mid.wrapping_add(c0);
        let c2 = u32::from(mid2 < mid);
        [
            lo,
            mid2,
            a[2].wrapping_add(b[2]).wrapping_add(c1).wrapping_add(c2),
        ]
    }

    fn i96_neg(a: U96) -> U96 {
        i96_add([!a[0], !a[1], !a[2]], [1, 0, 0])
    }

    fn i96_sub(a: U96, b: U96) -> U96 {
        i96_add(a, i96_neg(b))
    }

    fn u96_shl(a: U96, n: u32) -> U96 {
        if n == 0 {
            return a;
        }
        if n >= 64 {
            return [0, 0, a[0] << (n - 64)];
        }
        if n >= 32 {
            let k = n - 32;
            if k == 0 {
                return [0, a[0], a[1]];
            }
            return [0, a[0] << k, (a[1] << k) | (a[0] >> (32 - k))];
        }
        [
            a[0] << n,
            (a[1] << n) | (a[0] >> (32 - n)),
            (a[2] << n) | (a[1] >> (32 - n)),
        ]
    }

    fn u96_shr(a: U96, n: u32) -> U96 {
        if n == 0 {
            return a;
        }
        if n >= 64 {
            return [a[2] >> (n - 64), 0, 0];
        }
        if n >= 32 {
            let k = n - 32;
            if k == 0 {
                return [a[1], a[2], 0];
            }
            return [(a[1] >> k) | (a[2] << (32 - k)), a[2] >> k, 0];
        }
        [
            (a[0] >> n) | (a[1] << (32 - n)),
            (a[1] >> n) | (a[2] << (32 - n)),
            a[2] >> n,
        ]
    }

    fn u96_clz(a: U96) -> u32 {
        if a[2] != 0 {
            a[2].leading_zeros()
        } else if a[1] != 0 {
            32 + a[1].leading_zeros()
        } else {
            64 + a[0].leading_zeros()
        }
    }

    fn box_fixed(v: f32) -> U96 {
        let bits = v.to_bits();
        let e = (bits >> 23) & 0xff;
        let frac = bits & 0x7fffff;
        if e == 0xff && frac != 0 {
            return [0; 3];
        }
        let mag = if (bits & 0x7fffffff) > 0x4d800000 {
            [0, 0, 0x1000]
        } else {
            let (m, ee) = if e != 0 {
                (frac | 0x800000, e)
            } else {
                (frac, 1)
            };
            if ee >= 102 {
                u96_shl([m, 0, 0], ee - 102)
            } else {
                let k = 102 - ee;
                if k < 32 {
                    [(m + (1 << (k - 1))) >> k, 0, 0]
                } else {
                    [0; 3]
                }
            }
        };
        if bits >> 31 == 1 { i96_neg(mag) } else { mag }
    }

    fn u96_div16(n: U96, d: u32) -> (U96, u32) {
        let mut q = [0u32; 3];
        let mut rem = 0u32;
        for i in 0..6u32 {
            let limb = (2 - i / 2) as usize;
            let shift = if i.is_multiple_of(2) { 16 } else { 0 };
            let digit = (n[limb] >> shift) & 0xffff;
            let cur = (rem << 16) | digit;
            let qd = cur / d;
            rem = cur - qd * d;
            q[limb] |= qd << shift;
        }
        (q, rem)
    }

    fn fixed_mean(sum: U96, a: u32, b: u32) -> f32 {
        let neg = sum[2] >> 31 == 1;
        let mut m = if neg { i96_neg(sum) } else { sum };
        if m == [0; 3] {
            return 0.0;
        }
        let sh = u96_clz(m);
        m = u96_shl(m, sh);
        let (qa, ra) = u96_div16(m, a);
        let (q, rb) = u96_div16(qa, b);
        let sticky_rem = ra != 0 || rb != 0;
        let lead = 95 - u96_clz(q);
        let mut mant = u96_shr(q, lead - 23)[0];
        let round = u96_shr(q, lead - 24)[0] & 1 == 1;
        let below = u96_shl(q, 96 - (lead - 24)) != [0; 3];
        let mut exp = lead;
        if round && (below || sticky_rem || mant & 1 == 1) {
            mant += 1;
            if mant == 0x1000000 {
                mant = 0x800000;
                exp += 1;
            }
        }
        let biased = exp + 127 - 48 - sh;
        f32::from_bits((biased << 23) | (mant & 0x7fffff) | if neg { 0x80000000 } else { 0 })
    }

    /// The device's box mean along a plane's rows, as `box_rows` runs it:
    /// every group a run of one row, summed 256 samples at a time by prefix.
    fn box_rows(src: &[f32], dst: &mut [f32], len: usize, lines: usize, r: usize) {
        let run = (2 * r + 1).next_multiple_of(256);
        for g in 0..lines * len.div_ceil(run) {
            let base = (g % lines) * len;
            let first = (g / lines) * run;
            let end = (first + run).min(len);
            let at = |i: usize| box_fixed(src[base + i]);
            let (lo, hi) = (first.saturating_sub(r), (first + r).min(len - 1));
            let mut stretch: [U96; 256] = std::array::from_fn(|j| {
                (lo + j..=hi)
                    .step_by(256)
                    .fold([0; 3], |s, i| i96_add(s, at(i)))
            });
            prefix_stretch(&mut stretch, i96_add);
            let mut sum = stretch[255];
            for from in (first..end).step_by(256) {
                let mut stretch: [U96; 256] = std::array::from_fn(|j| {
                    let i = from + j;
                    let mut delta = [0; 3];
                    if i > first && i < end {
                        if i + r < len {
                            delta = at(i + r);
                        }
                        if i > r {
                            delta = i96_sub(delta, at(i - r - 1));
                        }
                    }
                    delta
                });
                prefix_stretch(&mut stretch, i96_add);
                for i in from..(from + 256).min(end) {
                    let taps = (i + r).min(len - 1) - i.saturating_sub(r) + 1;
                    dst[base + i] = fixed_mean(i96_add(sum, stretch[i - from]), taps as u32, 1);
                }
                sum = i96_add(sum, stretch[255]);
            }
        }
    }

    /// The device's box mean down a plane's columns, as `box_runs` runs it:
    /// every thread a run of one column, its first window added, then slid.
    fn box_runs(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize) {
        let run = (2 * r + 1).max(64).min(h);
        for t in 0..w * h.div_ceil(run) {
            let base = t % w;
            let first = (t / w) * run;
            let at = |i: usize| box_fixed(src[base + i * w]);
            let mut sum = [0u32; 3];
            for i in first.saturating_sub(r)..=(first + r).min(h - 1) {
                sum = i96_add(sum, at(i));
            }
            for i in first..(first + run).min(h) {
                if i > first {
                    if i + r < h {
                        sum = i96_add(sum, at(i + r));
                    }
                    if i > r {
                        sum = i96_sub(sum, at(i - r - 1));
                    }
                }
                let taps = (i + r).min(h - 1) - i.saturating_sub(r) + 1;
                dst[base + i * w] = fixed_mean(sum, taps as u32, 1);
            }
        }
    }

    fn box_mean(plane: &mut [f32], w: usize, h: usize, r: usize) {
        let mut scratch = vec![0f32; w * h];
        box_rows(plane, &mut scratch, w, h, r);
        box_runs(&scratch, plane, w, h, r);
    }

    fn light_key(b: u32) -> u32 {
        let z = if b == 0x8000_0000 { 0 } else { b };
        if z & 0x8000_0000 != 0 {
            !z
        } else {
            z | 0x8000_0000
        }
    }

    fn exact_min(a: f32, b: f32) -> f32 {
        if light_key(b.to_bits()) < light_key(a.to_bits()) {
            b
        } else {
            a
        }
    }

    /// The device's keys are the CPU's, on every kind of sample, and one of
    /// either zero.
    #[test]
    fn the_devices_keys_are_the_cpus() {
        let mut s = 5u64;
        for v in (0..100_000).map(|_| sample(&mut s)).chain([
            0.0,
            -0.0,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ]) {
            assert_eq!(light_key(v.to_bits()), detail::order_key(v), "{v:e}");
        }
    }

    /// One pass of the device's patch minimum, as `min_blocks` and
    /// `min_out` run it.
    fn min_pass(t: &mut [f32], len: usize, lines: usize, line_step: usize, along: usize, r: usize) {
        let k = 2 * r + 1;
        let (mut g, mut h) = (vec![0f32; t.len()], vec![0f32; t.len()]);
        let blocks = len.div_ceil(k);
        for tt in 0..lines * blocks {
            let (b, l) = match along {
                1 => (tt % blocks, tt / blocks),
                _ => (tt / lines, tt % lines),
            };
            let base = l * line_step;
            let (first, last) = (b * k, ((b + 1) * k).min(len) - 1);
            let mut m = t[base + first * along];
            g[base + first * along] = m;
            for i in first + 1..=last {
                m = exact_min(m, t[base + i * along]);
                g[base + i * along] = m;
            }
            m = t[base + last * along];
            h[base + last * along] = m;
            for i in (first + 1..=last).rev() {
                m = exact_min(m, t[base + (i - 1) * along]);
                h[base + (i - 1) * along] = m;
            }
        }
        for tt in 0..lines * len {
            let (i, line) = match along {
                1 => (tt % len, tt / len),
                _ => (tt / lines, tt % lines),
            };
            let base = line * line_step;
            let (a, b) = (i.saturating_sub(r), (i + r).min(len - 1));
            t[base + i * along] = if a / k != b / k {
                exact_min(h[base + a * along], g[base + b * along])
            } else if a.is_multiple_of(k) {
                g[base + b * along]
            } else {
                h[base + a * along]
            };
        }
    }

    /// SplitMix64, for test data without a crate.
    fn next(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    /// A sample of every kind the working buffer holds: ordinary [0, 1],
    /// HDR, negative, tiny, subnormal, zero of both signs, past the clamp.
    fn sample(s: &mut u64) -> f32 {
        let u = (next(s) >> 11) as f64 / (1u64 << 53) as f64;
        match next(s) % 10 {
            0 => (u * 2e4 - 1e4) as f32,
            1 => -(u as f32) * 3.0,
            2 => (u * 1e-9) as f32,
            3 => f32::from_bits((next(s) as u32) & 0x807fffff),
            4 => [
                0.0,
                -0.0,
                16384.0,
                -16384.0,
                3e4,
                268_435_456.0,
                -1e12,
                f32::INFINITY,
            ][next(s) as usize % 8],
            5 => (u * 64.0) as f32,
            _ => u as f32,
        }
    }

    #[test]
    fn the_integer_box_sums_are_the_cpus() {
        // Exactly the fixed-point grid first: every kind of sample.
        let mut s = 7u64;
        for _ in 0..200_000 {
            let v = sample(&mut s);
            let limit = 268_435_456.0;
            let x = v.clamp(-limit, limit) as f64 * (1u64 << 48) as f64;
            let want = (x + 0.5f64.copysign(x)) as i128;
            let got = box_fixed(v);
            let got =
                (u128::from(got[0]) | u128::from(got[1]) << 32 | u128::from(got[2]) << 64) as i128;
            let got = (got << 32) >> 32; // sign-extend 96 bits
            assert_eq!(got, want, "{v:e} ({:#x})", v.to_bits());
        }
        // Then the box mean, against the CPU's, plane after plane. The sums are
        // the same; of a mean exactly between two f32, the device takes the even
        // one, and the CPU, whose `1 / count` is rounded, may land on the other.
        let mut apart = 0usize;
        let mut total = 0usize;
        for (w, h, r) in [
            (64, 48, 1),
            (97, 61, 5),
            (40, 300, 23),
            (300, 7, 150),
            (1, 50, 4),
            (33, 1, 40),
            (331, 203, 1),
            (331, 203, 7),
            (331, 203, 100),
            // Past a stretch: two runs and more of 256, a radius that makes
            // the run two stretches, and one wider than the picture.
            (700, 9, 3),
            (1100, 5, 200),
            (270, 4, 400),
            (1, 1, 1),
        ] {
            let plane: Vec<f32> = (0..w * h).map(|_| sample(&mut s)).collect();
            let mut cpu = plane.clone();
            let mut scratch = vec![0f32; w * h];
            detail::box_mean(&mut cpu, &mut scratch, w, h, r, 4);
            let mut dev = plane.clone();
            box_mean(&mut dev, w, h, r);
            for (i, (c, d)) in cpu.iter().zip(&dev).enumerate() {
                total += 1;
                if c.to_bits() != d.to_bits() {
                    assert_eq!(c.to_bits().abs_diff(d.to_bits()), 1, "{w}×{h} r {r} at {i}");
                    apart += 1;
                    eprintln!("{w}×{h} r {r} at {i}: CPU {c:e}, device {d:e}");
                }
            }
        }
        eprintln!("the device's box mean: {apart} of {total} samples apart from the CPU's");
        assert!(apart * 100_000 <= total);
    }

    /// The device's patch minimum (van Herk's blocks) is the CPU's exactly,
    /// at radii from 0 to past the line, on planes with every kind of sample.
    #[test]
    fn the_block_minimum_is_the_cpus_exactly() {
        let mut s = 11u64;
        for (w, h, r) in [
            (64, 48, 0),
            (64, 48, 1),
            (97, 61, 5),
            (40, 300, 23),
            (300, 7, 150),
            (1, 50, 4),
            (33, 1, 40),
            (70, 70, 34),
        ] {
            let plane: Vec<f32> = (0..w * h)
                .map(|_| sample(&mut s))
                .filter(|v| !v.is_nan())
                .chain(std::iter::repeat(0.5))
                .take(w * h)
                .collect();
            let mut cpu = plane.clone();
            detail::min_filter(&mut cpu, w, h, r, 4);
            let mut dev = plane;
            min_pass(&mut dev, w, h, w, 1, r);
            min_pass(&mut dev, h, w, 1, w, r);
            let apart = cpu
                .iter()
                .zip(&dev)
                // Equal values, not bits: the minimum of +0 and −0 may be
                // either (f32::min leaves it open), and that can't reach an
                // output. `dehaze_t`'s `1 − ω·m` is exactly 1 for either,
                // and the light's keys give both zeros one key.
                .filter(|(c, d)| c != d)
                .count();
            assert_eq!(apart, 0, "{w}×{h} r {r}: {apart} apart");
        }
    }
}
