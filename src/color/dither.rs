//! The one place `f32` becomes an integer sample when dither is asked for.
//!
//! Little CMS rounds internally when a transform lands on an integer format, so
//! there is no seam between its transform and its rounding. When the caller
//! wants dither the egress therefore stops one step short — a float-to-float
//! transform into the destination space — and this module does the rounding.
//! When the caller does not, the egress calls `cms::from_linear_f32` exactly as
//! it always has and this module is never touched: a ±1 disagreement between
//! this rounding and lcms2's must never silently move an existing output.

use crate::par;
use crate::request::{Depth, Dither};

/// SplitMix64: a small, well-distributed 64-bit hash. Index-seeded per sample
/// rather than a running stream, so the result is independent of chunking and
/// stays reproducible if the loop is ever split across threads.
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A uniform sample in `0..1` from a 64-bit hash.
fn unit(h: u64) -> f32 {
    // 24 bits is all an f32 mantissa holds; using more only rounds.
    (h >> 40) as f32 / (1u64 << 24) as f32
}

/// The noise, in output steps, `dither` adds to sample `i` before it rounds.
pub(crate) fn noise(dither: Dither, i: usize) -> f32 {
    match dither {
        Dither::None => 0.0,
        Dither::TriangularNoise { seed } => {
            let i = i as u64;
            // Two independent uniforms, subtracted: triangular in (-1, 1).
            unit(splitmix64(seed ^ (i.wrapping_mul(2))))
                - unit(splitmix64(seed ^ (i.wrapping_mul(2).wrapping_add(1))))
        }
    }
}

/// Round normalised `f32` samples (nominally `0..=1`) to `depth`, with or
/// without triangular-PDF dither. Values outside `0..=1` clip.
///
/// `Depth::F32` is not a quantisation: the samples are copied as they stand,
/// unclamped, and `dither` is ignored (a request cannot pair the two —
/// `validate` refuses it by `dither`).
///
/// Cut into runs on `threads` scoped threads; the noise is seeded by the
/// sample's index in the whole buffer, so the bytes do not depend on the cut.
pub fn quantise(src: &[f32], depth: Depth, dither: Dither, threads: usize) -> Vec<u8> {
    let max = match depth {
        Depth::Eight => 255.0f32,
        Depth::Sixteen => 65535.0f32,
        Depth::F32 => {
            let mut out = vec![0u8; src.len() * 4];
            par::for_each_run(&mut out, 4, threads, |first, run| {
                for (o, v) in run.as_chunks_mut::<4>().0.iter_mut().zip(&src[first..]) {
                    o.copy_from_slice(&v.to_ne_bytes());
                }
            });
            return out;
        }
    };
    let code = |i: usize, v: f32| -> f32 {
        (v.clamp(0.0, 1.0) * max + noise(dither, i))
            .round()
            .clamp(0.0, max)
    };
    let bytes = depth.bytes();
    let mut out = vec![0u8; src.len() * bytes];
    par::for_each_run(&mut out, bytes, threads, |first, run| {
        if depth == Depth::Eight {
            for (i, (o, &v)) in run.iter_mut().zip(&src[first..]).enumerate() {
                *o = code(first + i, v) as u8;
            }
        } else {
            for (i, (o, &v)) in run
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&src[first..])
                .enumerate()
            {
                o.copy_from_slice(&(code(first + i, v) as u16).to_ne_bytes());
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::{ColourSpaceRef, RenderingIntent, cms};

    #[test]
    fn no_dither_rounds_exactly_as_the_colour_engine_does() {
        // The guard that the dithered egress is a refactor and not a change:
        // over a full ramp, PIXL's own rounding of an sRGB-encoded float must
        // land on the same code value lcms2 produces from the same linear input.
        let srgb = cms::profile_for(&ColourSpaceRef::Srgb).unwrap();
        let lin: Vec<f32> = (0..=4095u32)
            .flat_map(|i| {
                let v = i as f32 / 4095.0;
                [v, v * 0.5, 1.0 - v]
            })
            .collect();
        let engine = cms::from_linear_f32(
            &lin,
            3,
            Depth::Eight,
            &srgb,
            None,
            RenderingIntent::RelativeColorimetric,
            false,
            1,
        )
        .unwrap();
        let encoded = cms::linear_f32_to_space(
            &lin,
            3,
            &srgb,
            RenderingIntent::RelativeColorimetric,
            false,
            1,
        )
        .unwrap();
        let ours = quantise(&encoded, Depth::Eight, Dither::None, 1);
        let mut off_by_one = 0;
        for (a, b) in engine.iter().zip(ours.iter()) {
            assert!(a.abs_diff(*b) <= 1, "engine {a} vs quantise {b}");
            off_by_one += usize::from(a != b);
        }
        // lcms2 rounds its own way inside a 16-bit intermediate; a handful of
        // half-way cases may fall the other side, but never more.
        assert!(
            off_by_one * 1000 < engine.len(),
            "{off_by_one} of {} samples disagreed",
            engine.len()
        );
    }

    #[test]
    fn triangular_dither_is_reproducible_for_a_given_seed() {
        let src: Vec<f32> = (0..1000).map(|i| i as f32 / 999.0).collect();
        let a = quantise(&src, Depth::Eight, Dither::TriangularNoise { seed: 7 }, 1);
        let b = quantise(&src, Depth::Eight, Dither::TriangularNoise { seed: 7 }, 1);
        let c = quantise(&src, Depth::Eight, Dither::TriangularNoise { seed: 8 }, 1);
        assert_eq!(a, b);
        // …and for a thread count, which cuts the buffer differently.
        let big: Vec<f32> = (0..50_000).map(|i| (i % 997) as f32 / 996.0).collect();
        for depth in [Depth::Eight, Depth::Sixteen] {
            let dither = Dither::TriangularNoise { seed: 7 };
            assert_eq!(
                quantise(&big, depth, dither, 1),
                quantise(&big, depth, dither, 6)
            );
        }
        assert_ne!(a, c, "a different seed must give different noise");
    }

    #[test]
    fn triangular_dither_never_moves_a_sample_more_than_one_step() {
        let src: Vec<f32> = (0..10_000).map(|i| i as f32 / 9_999.0).collect();
        let plain = quantise(&src, Depth::Sixteen, Dither::None, 1);
        let noisy = quantise(&src, Depth::Sixteen, Dither::TriangularNoise { seed: 1 }, 2);
        for (p, n) in plain
            .as_chunks::<2>()
            .0
            .iter()
            .zip(noisy.as_chunks::<2>().0)
        {
            let p = u16::from_ne_bytes([p[0], p[1]]);
            let n = u16::from_ne_bytes([n[0], n[1]]);
            assert!(p.abs_diff(n) <= 1, "{p} moved to {n}");
        }
    }

    #[test]
    fn dither_preserves_the_mean_of_a_flat_field() {
        // 24.3 / 255 rounds to 24 everywhere without dither; with it the mean
        // must come back to 24.3, which is the point of dithering.
        let v = 24.3f32 / 255.0;
        let src = vec![v; 200_000];
        let out = quantise(&src, Depth::Eight, Dither::TriangularNoise { seed: 42 }, 3);
        let mean = out.iter().map(|&c| c as f64).sum::<f64>() / out.len() as f64;
        assert!((mean - 24.3).abs() < 0.02, "mean {mean}");
        let plain = quantise(&src, Depth::Eight, Dither::None, 1);
        assert!(plain.iter().all(|&c| c == 24));
    }
}
