//! Halation and bloom (E41, E42): light spread around where it came from,
//! on one kernel — the code for the statements on [`Halation`] and
//! [`Bloom`].
//!
//! The kernel is three exact box means of radius `r` in a row
//! ([`crate::color::detail::box_means`]: the clipped `(2r + 1)²` mean summed
//! on a fixed-point grid, the three in one walk), a Gaussian of standard
//! deviation `√(r(r + 1))` to within the box shape. Each pass is the exact mean of its taps, so a
//! pixel's glow is a function of the `3r` pixels around it alone: the same
//! at any thread count, and the same in a region whose margin covers `3r`
//! as in the full frame (the clipped mean at the frame's own edge is the
//! same in both). `r` is placed on the **frame**'s shorter side, never the
//! buffer's, so a region and a masked group's crop spread as far as the
//! export does.
//!
//! What spreads is stated on each op: an excitation `e` for halation (the
//! luminance above a threshold, one plane), the picture or its highlights
//! for bloom (one plane per channel, a channel at a time). The tone `l` the
//! thresholds read is the effects' (`effects.rs`): the stage's luminance
//! clamped to `0..=1` in an SDR pipeline, the tone on PQ's scale in an HDR
//! pipeline with headroom. Each op returns before it allocates at its
//! identity, and a sample whose addend is 0 keeps its bits.

use crate::color::detail::box_means;
use crate::color::effects::smoothstep;
use crate::color::grade::{Bloom, BloomSource, Halation};
use crate::error::PixlError;
use crate::framing::Window;

/// The box radius in pixels for a standard deviation of `radius` × the
/// frame's shorter side: the `r ≥ 1` whose three boxes' `√(r(r + 1))` is
/// nearest it, `round(√(σ² + ¼) − ½)`.
pub(crate) fn box_radius(radius: f32, shorter: u32) -> usize {
    let sigma = radius as f64 * shorter as f64;
    (((sigma * sigma + 0.25).sqrt() - 0.5).round() as usize).max(1)
}

/// How far the kernel reads past the pixel it writes: three boxes of
/// radius `r`.
pub(crate) fn reach(r: usize) -> usize {
    r.saturating_mul(3)
}

/// Halation's reach on a frame whose shorter side is `shorter`.
pub(crate) fn halation_reach(h: &Halation, shorter: u32) -> usize {
    reach(box_radius(h.radius, shorter))
}

/// Bloom's reach on a frame whose shorter side is `shorter`.
pub(crate) fn bloom_reach(b: &Bloom, shorter: u32) -> usize {
    reach(box_radius(b.radius, shorter))
}

/// `plane` spread by three box means of radius `r`, into `out` (the plane's
/// size).
fn spread(plane: &[f32], out: &mut [f32], w: usize, h: usize, r: usize, threads: usize) {
    box_means(plane, out, w, h, r, 3, threads);
}

/// Halation — the maths is stated on [`Halation`]. `colour` is the glow's
/// colour already in the stage's space (only the first entry on one
/// channel). Returns the report line.
#[expect(clippy::too_many_arguments)]
pub fn halation(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    op: &Halation,
    colour: [f32; 3],
    luma: [f32; 3],
    tones: Option<&[f32]>,
    threads: usize,
) -> Result<String, PixlError> {
    let r = box_radius(op.radius, window.shorter_side());
    let describe = |what: &str| halation_line(op, colour, window, what);
    let add = colour.map(|c| op.amount * c);
    if op.amount == 0.0 || add[..ch].iter().all(|&a| a == 0.0) {
        return Ok(describe("; nothing to add"));
    }
    let (w, h) = geometry("halation", buf, ch, window)?;

    let mut e = vec![0f32; w * h];
    {
        let src: &[f32] = buf;
        let (t0, t1) = (op.threshold, op.threshold + op.softness);
        crate::par::for_each_run(&mut e, 1, threads, |first, run| {
            for (k, o) in run.iter_mut().enumerate() {
                let p = first + k;
                let lum = luminance(&src[p * ch..p * ch + ch], luma);
                let l = match tones {
                    Some(t) => t[p],
                    None => lum.clamp(0.0, 1.0),
                };
                let knee = smoothstep(t0, t1, l);
                *o = if knee > 0.0 { knee * lum.max(0.0) } else { 0.0 };
            }
        });
    }
    let mut glow = vec![0f32; w * h];
    spread(&e, &mut glow, w, h, r, threads);
    drop(e);

    let g = &glow;
    let lit: u64 = crate::par::map_runs(buf, ch, threads, |first, run| {
        let mut lit = 0u64;
        for (k, px) in run.chunks_exact_mut(ch).enumerate() {
            let gv = g[first + k];
            if gv == 0.0 {
                continue;
            }
            let mut moved = false;
            for (v, &a) in px.iter_mut().zip(&add) {
                let d = a * gv;
                if d != 0.0 {
                    *v += d;
                    moved = true;
                }
            }
            lit += u64::from(moved);
        }
        lit
    })
    .into_iter()
    .sum();
    Ok(describe(&format!("; {lit} pixel(s) lit")))
}

/// Bloom — the maths is stated on [`Bloom`]. `colour` as for
/// [`halation`]. Returns the report line.
#[expect(clippy::too_many_arguments)]
pub fn bloom(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    op: &Bloom,
    colour: [f32; 3],
    luma: [f32; 3],
    tones: Option<&[f32]>,
    threads: usize,
) -> Result<String, PixlError> {
    let r = box_radius(op.radius, window.shorter_side());
    let line = bloom_line(op, colour, window);
    if op.amount == 0.0 {
        return Ok(format!("{line}; amount 0, nothing to do"));
    }
    let (w, h) = geometry("bloom", buf, ch, window)?;

    // The knee per pixel, read before any channel moves.
    let knee = match op.source {
        BloomSource::All => None,
        BloomSource::Highlights {
            threshold,
            softness,
        } => {
            let mut k = vec![0f32; w * h];
            let src: &[f32] = buf;
            crate::par::for_each_run(&mut k, 1, threads, |first, run| {
                for (i, o) in run.iter_mut().enumerate() {
                    let p = first + i;
                    let l = match tones {
                        Some(t) => t[p],
                        None => luminance(&src[p * ch..p * ch + ch], luma).clamp(0.0, 1.0),
                    };
                    *o = smoothstep(threshold, threshold + softness, l);
                }
            });
            Some(k)
        }
    };
    let mix = matches!(op.source, BloomSource::All);
    let keep = 1.0 - op.amount;

    let mut plane = vec![0f32; w * h];
    let mut glow = vec![0f32; w * h];
    for c in 0..ch {
        {
            let src: &[f32] = buf;
            let knee = knee.as_deref();
            crate::par::for_each_run(&mut plane, 1, threads, |first, run| {
                for (i, o) in run.iter_mut().enumerate() {
                    let p = first + i;
                    let v = src[p * ch + c];
                    *o = match knee {
                        None => v,
                        Some(k) if k[p] > 0.0 => k[p] * v,
                        Some(_) => 0.0,
                    };
                }
            });
        }
        spread(&plane, &mut glow, w, h, r, threads);
        let a = op.amount * colour[c];
        let b = &glow;
        crate::par::for_each_run(buf, ch, threads, |first, run| {
            for (i, px) in run.chunks_exact_mut(ch).enumerate() {
                let v = &mut px[c];
                let d = a * b[first + i];
                if mix {
                    *v = keep * *v + d;
                } else if d != 0.0 {
                    *v += d;
                }
            }
        });
    }
    Ok(line)
}

pub(crate) fn halation_line(
    op: &Halation,
    colour: [f32; 3],
    window: &Window,
    what: &str,
) -> String {
    let r = box_radius(op.radius, window.shorter_side());
    format!(
        "halation: amount {:.2}, threshold {:.2}, softness {:.2}, radius {:.4} of {} px = 3 boxes of {r} px (σ {:.2} px, reach {} px), colour ({:.4}, {:.4}, {:.4}) in the stage's space{what}",
        op.amount,
        op.threshold,
        op.softness,
        op.radius,
        window.shorter_side(),
        ((r * (r + 1)) as f64).sqrt(),
        reach(r),
        colour[0],
        colour[1],
        colour[2],
    )
}

pub(crate) fn bloom_line(op: &Bloom, colour: [f32; 3], window: &Window) -> String {
    let r = box_radius(op.radius, window.shorter_side());
    let source = match op.source {
        BloomSource::All => "all, mixed".to_string(),
        BloomSource::Highlights {
            threshold,
            softness,
        } => format!("highlights from {threshold:.2} (softness {softness:.2}), added"),
    };
    format!(
        "bloom: amount {:.2}, {source}, radius {:.4} of {} px = 3 boxes of {r} px (σ {:.2} px, reach {} px), colour ({:.4}, {:.4}, {:.4}) in the stage's space",
        op.amount,
        op.radius,
        window.shorter_side(),
        ((r * (r + 1)) as f64).sqrt(),
        reach(r),
        colour[0],
        colour[1],
        colour[2],
    )
}

/// The buffer's width and height, after checking it is the window's size.
fn geometry(
    stage: &str,
    buf: &[f32],
    ch: usize,
    window: &Window,
) -> Result<(usize, usize), PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    if !(ch == 1 || ch == 3) || buf.len() != w * h * ch {
        return Err(PixlError::grade(
            stage,
            format!(
                "a {w}x{h} buffer of {ch} channel(s) needs {} samples, it holds {}",
                w * h * ch,
                buf.len()
            ),
        ));
    }
    Ok((w, h))
}

#[inline]
fn luminance(px: &[f32], luma: [f32; 3]) -> f32 {
    if px.len() == 1 {
        px[0]
    } else {
        luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::ColourSpaceRef;
    use crate::color::grade::Rgb;
    use crate::color::mask::MaskBounds;

    const REC709: [f32; 3] = [0.2126, 0.7152, 0.0722];
    const RED: [f32; 3] = [1.0, 0.3, 0.05];

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn halation_op(amount: f32) -> Halation {
        Halation {
            amount,
            threshold: 0.7,
            softness: 0.1,
            radius: 0.02,
            colour: Rgb {
                r: RED[0],
                g: RED[1],
                b: RED[2],
            },
            space: ColourSpaceRef::LinearSrgb,
        }
    }

    fn bloom_op(amount: f32, source: BloomSource) -> Bloom {
        Bloom {
            amount,
            radius: 0.03,
            source,
            colour: Rgb {
                r: 1.0,
                g: 1.0,
                b: 1.0,
            },
            space: ColourSpaceRef::LinearSrgb,
        }
    }

    /// A dark ramp with a few bright spots and a bright bar.
    fn scene(w: usize, h: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let base = 0.05 + 0.3 * x as f32 / w as f32;
                let spot = (x % 37 == 5 && y % 29 == 7) || (y > h / 2 && y < h / 2 + 3);
                let v = if spot { 3.0 } else { base };
                out.extend_from_slice(&[v, 0.9 * v, 0.8 * v + 0.01 * (y % 5) as f32]);
            }
        }
        out
    }

    #[test]
    fn three_boxes_take_the_sigma_nearest_the_stated_one() {
        // σ = 0.02 × 500 = 10 px: r(r+1) = 90 at r = 9 (σ 9.49), 110 at 10
        // (σ 10.49); √(100.25) − ½ = 9.51, so 10.
        assert_eq!(box_radius(0.02, 500), 10);
        assert_eq!(box_radius(0.001, 100), 1, "never below one pixel");
        assert_eq!(reach(10), 30);
    }

    /// [`spread`] is three [`crate::color::detail::box_mean`]s, on planes it
    /// cuts into runs and on ones narrower than its window.
    #[test]
    fn the_spread_is_three_box_means() {
        for (w, h) in [(1usize, 9usize), (9, 1), (160, 300)] {
            let mut src: Vec<f32> = scene(w, h).into_iter().step_by(3).collect();
            src[w * h / 3] = f32::INFINITY;
            for r in [1usize, 11, 400] {
                let mut want = src.clone();
                let mut scratch = vec![0f32; w * h];
                for _ in 0..3 {
                    crate::color::detail::box_mean(&mut want, &mut scratch, w, h, r, 1);
                }
                for threads in [1, 3, 8] {
                    let mut got = vec![0f32; w * h];
                    spread(&src, &mut got, w, h, r, threads);
                    assert_eq!(bits(&got), bits(&want), "{w}x{h} r {r} threads {threads}");
                }
            }
        }
    }

    #[test]
    fn at_amount_zero_nothing_is_touched() {
        let (w, h) = (64, 48);
        let src = scene(w, h);
        let window = Window::full(w as u32, h as u32);
        let mut a = src.clone();
        let line = halation(&mut a, 3, &window, &halation_op(0.0), RED, REC709, None, 2).unwrap();
        assert!(line.contains("nothing to add"), "{line}");
        assert_eq!(bits(&a), bits(&src));
        let mut b = src.clone();
        bloom(
            &mut b,
            3,
            &window,
            &bloom_op(0.0, BloomSource::All),
            [1.0; 3],
            REC709,
            None,
            2,
        )
        .unwrap();
        assert_eq!(bits(&b), bits(&src));
    }

    /// One bright dot on black: the halo is the dot's excitation, spread,
    /// in the stated colour; its sum is the excitation's (each box keeps
    /// the total away from the frame's edge).
    #[test]
    fn a_dot_glows_in_its_colour_and_the_glow_sums_to_its_excitation() {
        let (w, h) = (101, 101);
        let mut buf = vec![0f32; w * h * 3];
        let c = (50 * w + 50) * 3;
        buf[c..c + 3].copy_from_slice(&[2.0, 2.0, 2.0]);
        let window = Window::full(w as u32, h as u32);
        let op = Halation {
            threshold: 0.5,
            softness: 0.0,
            radius: 0.03,
            ..halation_op(0.5)
        };
        halation(&mut buf, 3, &window, &op, RED, REC709, None, 3).unwrap();
        // The excitation is 2 (luminance 2, fully past the knee).
        let mut sum = [0f64; 3];
        for (i, px) in buf.as_chunks::<3>().0.iter().enumerate() {
            let own = if i == 50 * w + 50 { 2.0 } else { 0.0 };
            for k in 0..3 {
                sum[k] += (px[k] - own) as f64;
            }
        }
        for k in 0..3 {
            let want = 0.5 * RED[k] as f64 * 2.0;
            assert!(
                (sum[k] - want).abs() < 1e-4,
                "channel {k}: {} vs {want}",
                sum[k]
            );
        }
        // Radial and falling: nearer is brighter, red over green over blue.
        let at = |x: usize, y: usize| buf[(y * w + x) * 3];
        assert!(at(52, 50) > at(56, 50) && at(56, 50) > at(60, 50));
        assert!((at(54, 50) - at(50, 54)).abs() < 1e-7);
        let p = (50 * w + 55) * 3;
        assert!(buf[p] > buf[p + 1] && buf[p + 1] > buf[p + 2]);
    }

    #[test]
    fn a_flat_field_under_an_all_bloom_keeps_its_level() {
        let (w, h) = (40, 30);
        let mut buf: Vec<f32> = (0..w * h).flat_map(|_| [0.4f32, 0.25, 0.1]).collect();
        let window = Window::full(w as u32, h as u32);
        bloom(
            &mut buf,
            3,
            &window,
            &bloom_op(0.7, BloomSource::All),
            [1.0; 3],
            REC709,
            None,
            4,
        )
        .unwrap();
        for px in buf.as_chunks::<3>().0 {
            for (v, want) in px.iter().zip([0.4f32, 0.25, 0.1]) {
                assert!((v - want).abs() < 1e-6, "{v} vs {want}");
            }
        }
    }

    /// A step edge: an `All` bloom spreads it into a monotone ramp, and the
    /// highlights-only glow lights the dark side and leaves pixels far from
    /// any highlight alone.
    #[test]
    fn a_step_spreads_into_a_monotone_falloff() {
        let (w, h) = (120, 20);
        let mut src = vec![0f32; w * h * 3];
        for y in 0..h {
            for x in w / 2..w {
                let p = (y * w + x) * 3;
                src[p..p + 3].copy_from_slice(&[1.0, 1.0, 1.0]);
            }
        }
        let window = Window::full(w as u32, h as u32);
        let mut all = src.clone();
        bloom(
            &mut all,
            3,
            &window,
            &bloom_op(1.0, BloomSource::All),
            [1.0; 3],
            REC709,
            None,
            2,
        )
        .unwrap();
        let row: Vec<f32> = (0..w).map(|x| all[(10 * w + x) * 3]).collect();
        assert!(row.windows(2).all(|p| p[1] >= p[0]), "{row:?}");
        assert!(row[w / 2 - 3] > 0.0 && row[w / 2 + 2] < 1.0);

        let mut glow = src.clone();
        let op = bloom_op(
            0.5,
            BloomSource::Highlights {
                threshold: 0.8,
                softness: 0.1,
            },
        );
        bloom(&mut glow, 3, &window, &op, [1.0; 3], REC709, None, 2).unwrap();
        let r = box_radius(op.radius, h as u32);
        assert!(glow[(10 * w + w / 2 - 2) * 3] > 0.0, "lit beside the edge");
        let far = (10 * w + w / 2 - 3 * r - 2) * 3;
        assert_eq!(glow[far].to_bits(), 0f32.to_bits(), "past the reach");
    }

    fn both(buf: &mut [f32], window: &Window, threads: usize) {
        halation(
            buf,
            3,
            window,
            &halation_op(0.6),
            RED,
            REC709,
            None,
            threads,
        )
        .unwrap();
        let op = bloom_op(
            0.4,
            BloomSource::Highlights {
                threshold: 0.5,
                softness: 0.2,
            },
        );
        bloom(buf, 3, window, &op, [1.0, 0.9, 0.8], REC709, None, threads).unwrap();
        bloom(
            buf,
            3,
            window,
            &bloom_op(0.3, BloomSource::All),
            [1.0; 3],
            REC709,
            None,
            threads,
        )
        .unwrap();
    }

    #[test]
    fn the_glow_is_bit_identical_whatever_the_thread_count() {
        let (w, h) = (230, 170);
        let src = scene(w, h);
        let window = Window::full(w as u32, h as u32);
        let mut one = src.clone();
        both(&mut one, &window, 1);
        assert_ne!(bits(&one), bits(&src));
        for threads in [2, 5, 16] {
            let mut many = src.clone();
            both(&mut many, &window, threads);
            assert_eq!(bits(&many), bits(&one), "threads {threads}");
        }
    }

    /// A sub-window whose margin covers the three ops' reaches, added, gets
    /// the full frame's values inside it, bit for bit.
    #[test]
    fn a_window_with_its_reach_around_it_is_the_full_frame_cut() {
        let (w, h) = (260, 200);
        let src = scene(w, h);
        let full = Window::full(w as u32, h as u32);
        let mut whole = src.clone();
        both(&mut whole, &full, 3);

        let shorter = h as u32;
        let margin = halation_reach(&halation_op(0.6), shorter)
            + 2 * bloom_reach(&bloom_op(0.4, BloomSource::All), shorter);
        let inner = MaskBounds {
            x: 90,
            y: 75,
            width: 50,
            height: 40,
        };
        let m = margin as u32;
        let rect = MaskBounds {
            x: inner.x.saturating_sub(m),
            y: inner.y.saturating_sub(m),
            width: (inner.x + inner.width + m).min(w as u32) - inner.x.saturating_sub(m),
            height: (inner.y + inner.height + m).min(h as u32) - inner.y.saturating_sub(m),
        };
        let mut part = Vec::new();
        for y in rect.y..rect.y + rect.height {
            let start = (y as usize * w + rect.x as usize) * 3;
            part.extend_from_slice(&src[start..start + rect.width as usize * 3]);
        }
        both(&mut part, &full.sub(rect), 3);
        for y in inner.y..inner.y + inner.height {
            let py = (y - rect.y) as usize;
            let px = (inner.x - rect.x) as usize;
            let got = &part[(py * rect.width as usize + px) * 3..][..inner.width as usize * 3];
            let want =
                &whole[(y as usize * w + inner.x as usize) * 3..][..inner.width as usize * 3];
            assert_eq!(bits(got), bits(want), "row {y}");
        }
    }
}
