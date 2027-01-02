//! Measures for culling: how sharp a picture is, which way and how far it
//! moved, and a hash that finds its look-alikes. Each is a stated number of
//! one luma plane; none holds a threshold, so what is sharp, blurred or alike
//! is the caller's to say. All read the frame as a display shows it: BT.709's
//! weights on the sRGB-encoded values (the grey's own value), as `analyze`'s
//! `Encoded` domain. `threads` never changes a bit.

use std::f64::consts::PI;
use std::ops::Range;

use crate::analysis_frame::LinearFrame;
use crate::color::detail;
use crate::error::PixlError;
use crate::par;

/// The widest Gaussian a focus band may name, in pixels.
const MAX_SIGMA: f32 = 100.0;
/// The longest motion a blur estimate looks for, in pixels.
const MAX_LENGTH: u32 = 500;
/// The side of the picture a hash is made from, and of its block of
/// frequencies.
const HASH_SIDE: usize = 32;
const HASH_BLOCK: usize = 8;

/// How sharp a picture is. Both numbers grow with contrast and noise as well
/// as with focus: they rank frames of one scene, not pictures of different
/// ones.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FocusReport {
    /// The variance of the 4-neighbour Laplacian `left + right + up + down −
    /// 4·centre` over the pixels that have all four.
    pub laplacian_variance: f32,
    /// The mean square of `G_fine − G_coarse`, the two Gaussians of the
    /// stated band (mirrored edges), over every pixel.
    pub band_energy: f32,
}

/// The length of a straight motion, from the autocorrelation of the picture's
/// derivative along its direction (Yitzhaky and Kopeika): a box blur of `L`
/// pixels leaves a negative dip at lag `L`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MotionLength {
    /// The lag, in `1..=max_length` pixels, where the autocorrelation is
    /// lowest.
    pub length_px: u32,
    /// How deep that dip is: minus the autocorrelation there over the one at
    /// lag 0. At or below 0 there is no dip, and nothing says the picture is
    /// blurred.
    pub depth: f32,
}

/// Which way a picture's detail is weakest, which is the way it moved if it
/// moved.
///
/// **Limits.** One straight, even motion of the whole frame, on a picture with
/// fine detail in every direction. A scene whose own edges all run one way
/// reads as motion along them; a repeating pattern puts its period in the
/// length; a motion under 2 pixels cannot be told from none.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MotionEstimate {
    /// The direction of least gradient energy, degrees in `0..180`, as the
    /// grade's `MotionBlur` states its angle (x right, y down).
    pub angle_degrees: f32,
    /// How much one direction stands out, `0..=1`: `(λ₁ − λ₂) / (λ₁ + λ₂)` of
    /// the gradients' structure tensor. At 0 the angle means nothing.
    pub coherence: f32,
    /// `None` where the picture does not change at all along the direction.
    pub length: Option<MotionLength>,
}

/// The motion blur measured.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MotionBlurReport {
    /// `None` for a flat picture, which has no gradient to read.
    pub estimate: Option<MotionEstimate>,
}

/// A 64-bit DCT hash of a picture's look: the picture averaged by area to
/// 32 × 32, each mean rounded to 2⁻²⁴ and their own mean taken away, the 8 × 8
/// lowest frequencies of its DCT-II, a bit set where a coefficient is above
/// the median of the 64. Alike pictures differ in few bits; a flat one is all
/// zeros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LookAlikeReport {
    /// Bit `u + 8·v` (frequency `u` across, `v` down) is bit `i % 32` of word
    /// `i / 32`: two words, which every JSON reader holds exactly.
    pub hash: [u32; 2],
}

impl LookAlikeReport {
    /// The Hamming distance: how many of the 64 bits differ.
    pub fn distance(&self, other: &LookAlikeReport) -> u32 {
        let pairs = self.hash.iter().zip(other.hash);
        pairs.map(|(a, b)| (a ^ b).count_ones()).sum()
    }
}

/// A luma plane and its size.
pub(crate) struct Luma {
    pub data: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

impl Luma {
    /// `frame`'s luma as a display shows it.
    pub(crate) fn of(frame: &LinearFrame, threads: usize) -> Result<Luma, PixlError> {
        let encoded = frame.srgb(threads)?;
        let data = match frame.channels {
            1 => encoded,
            _ => encoded
                .as_chunks::<3>()
                .0
                .iter()
                .map(|&[r, g, b]| 0.2126 * r + 0.7152 * g + 0.0722 * b)
                .collect(),
        };
        Ok(Luma {
            data,
            width: frame.width as usize,
            height: frame.height as usize,
        })
    }

    /// Refused where no pixel has all four neighbours.
    fn with_neighbours(&self, what: &str) -> Result<(), PixlError> {
        if self.width < 3 || self.height < 3 {
            return Err(PixlError::invalid(
                "inputs",
                format!(
                    "{what} needs a picture of 3 × 3 pixels or more, got {} × {}",
                    self.width, self.height
                ),
            ));
        }
        Ok(())
    }

    /// The bilinear sample at a point inside the frame.
    fn at(&self, x: f64, y: f64) -> f64 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as usize, y0 as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let get = |x: usize, y: usize| f64::from(self.data[y * self.width + x]);
        let top = get(x0, y0) * (1.0 - fx) + get(x1, y0) * fx;
        let bottom = get(x0, y1) * (1.0 - fx) + get(x1, y1) * fx;
        top * (1.0 - fy) + bottom * fy
    }
}

/// What `row` adds to `n` sums over `rows`, each row summed apart and the rows
/// added in order, so the thread count changes no bit.
fn row_sums(
    rows: Range<usize>,
    n: usize,
    threads: usize,
    row: impl Fn(usize, &mut [f64]) + Sync,
) -> Vec<f64> {
    let parts = par::map_ranges_min(
        rows.len(),
        1,
        &par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut out = vec![0f64; count * n];
            for (k, sums) in out.chunks_exact_mut(n).enumerate() {
                row(rows.start + first + k, sums);
            }
            out
        },
    );
    let mut total = vec![0f64; n];
    for part in &parts {
        for sums in part.chunks_exact(n) {
            for (t, s) in total.iter_mut().zip(sums) {
                *t += s;
            }
        }
    }
    total
}

/// A focus band: `0 < fine < coarse <= 100` pixels, refused by `band`.
pub(crate) fn check_band([fine, coarse]: [f32; 2]) -> Result<(), PixlError> {
    if !(fine > 0.0 && fine < coarse && coarse <= MAX_SIGMA) {
        return Err(PixlError::invalid(
            "band",
            format!(
                "two Gaussian sigmas in pixels, 0 < fine < coarse <= {MAX_SIGMA}, got {fine} and {coarse}"
            ),
        ));
    }
    Ok(())
}

/// A longest motion to look for: `2..=500` pixels, refused by `max_length`.
pub(crate) fn check_length(max_length: u32) -> Result<(), PixlError> {
    if !(2..=MAX_LENGTH).contains(&max_length) {
        return Err(PixlError::invalid(
            "max_length",
            format!("must be 2..={MAX_LENGTH} pixels, got {max_length}"),
        ));
    }
    Ok(())
}

/// [`FocusReport`] of `luma` over the stated band.
pub(crate) fn focus(luma: &Luma, band: [f32; 2], threads: usize) -> Result<FocusReport, PixlError> {
    luma.with_neighbours("focus")?;
    let (l, w, h) = (&luma.data, luma.width, luma.height);
    let lap = row_sums(1..h - 1, 2, threads, |y, sums| {
        for i in y * w + 1..y * w + w - 1 {
            let v = f64::from(l[i - 1])
                + f64::from(l[i + 1])
                + f64::from(l[i - w])
                + f64::from(l[i + w])
                - 4.0 * f64::from(l[i]);
            sums[0] += v;
            sums[1] += v * v;
        }
    });
    let n = ((w - 2) * (h - 2)) as f64;
    let mean = lap[0] / n;
    let [fine, coarse] = band.map(|sigma| detail::blurred(l, 1, w, h, sigma, threads));
    let energy = row_sums(0..h, 1, threads, |y, sums| {
        for i in y * w..(y + 1) * w {
            let v = f64::from(fine[i]) - f64::from(coarse[i]);
            sums[0] += v * v;
        }
    });
    Ok(FocusReport {
        laplacian_variance: (lap[1] / n - mean * mean).max(0.0) as f32,
        band_energy: (energy[0] / (w * h) as f64) as f32,
    })
}

/// [`MotionBlurReport`] of `luma`, looking for motions up to `max_length`
/// pixels; refused by `max_length` where the frame is too small for it.
pub(crate) fn motion(
    luma: &Luma,
    max_length: u32,
    threads: usize,
) -> Result<MotionBlurReport, PixlError> {
    luma.with_neighbours("motion blur")?;
    let (l, w, h) = (&luma.data, luma.width, luma.height);
    let tensor = row_sums(1..h - 1, 3, threads, |y, sums| {
        for i in y * w + 1..y * w + w - 1 {
            let gx = (f64::from(l[i + 1]) - f64::from(l[i - 1])) / 2.0;
            let gy = (f64::from(l[i + w]) - f64::from(l[i - w])) / 2.0;
            sums[0] += gx * gx;
            sums[1] += gx * gy;
            sums[2] += gy * gy;
        }
    });
    let (a, b, c) = (tensor[0], tensor[1], tensor[2]);
    if a + c <= 0.0 {
        return Ok(MotionBlurReport { estimate: None });
    }
    // The larger eigenvalue's direction, turned a quarter.
    let angle = (0.5 * (2.0 * b).atan2(a - c) + PI / 2.0).rem_euclid(PI);
    let (dx, dy) = (angle.cos(), angle.sin());
    // The pixels whose every sample, out to the longest lag, is in the frame.
    let lags = max_length as usize;
    let inside = |d: f64, side: usize| {
        let far = d * lags as f64;
        let first = (d.abs() - far.min(0.0)).ceil() as usize;
        let last = (side - 1) as f64 - d.abs() - far.max(0.0);
        (last >= first as f64).then(|| first..last as usize + 1)
    };
    let (Some(xs), Some(ys)) = (inside(dx, w), inside(dy, h)) else {
        return Err(PixlError::invalid(
            "max_length",
            format!("{max_length} pixels does not fit a {w} × {h} picture along {angle:.3} rad"),
        ));
    };
    // The derivative along the direction, wherever both its samples are inside.
    let mut along = vec![0f32; w * h];
    par::for_each_run(&mut along, 1, threads, |first, run| {
        for (i, v) in run.iter_mut().enumerate() {
            let p = first + i;
            let (x, y) = ((p % w) as f64, (p / w) as f64);
            let within = |x: f64, y: f64| {
                (0.0..=(w - 1) as f64).contains(&x) && (0.0..=(h - 1) as f64).contains(&y)
            };
            if within(x + dx, y + dy) && within(x - dx, y - dy) {
                *v = ((luma.at(x + dx, y + dy) - luma.at(x - dx, y - dy)) / 2.0) as f32;
            }
        }
    });
    let along = Luma {
        data: along,
        width: w,
        height: h,
    };
    let sums = row_sums(ys, lags + 1, threads, |y, sums| {
        for x in xs.clone() {
            let here = f64::from(along.data[y * w + x]);
            for (k, sum) in sums.iter_mut().enumerate() {
                let (u, v) = (x as f64 + k as f64 * dx, y as f64 + k as f64 * dy);
                *sum += here * along.at(u, v);
            }
        }
    });
    let lower = |best: usize, k: usize| if sums[k] < sums[best] { k } else { best };
    let lowest = (2..=lags).fold(1, lower);
    let length = (sums[0] > 0.0).then(|| MotionLength {
        length_px: lowest as u32,
        depth: (-sums[lowest] / sums[0]) as f32,
    });
    // A hair under 180° rounds to it in f32.
    let degrees = (angle.to_degrees() as f32).rem_euclid(180.0);
    Ok(MotionBlurReport {
        estimate: Some(MotionEstimate {
            angle_degrees: degrees,
            coherence: ((a - c).hypot(2.0 * b) / (a + c)).min(1.0) as f32,
            length,
        }),
    })
}

/// Each of [`HASH_SIDE`] cells across `n` samples: the samples it covers and
/// the share of the cell each is.
fn cells(n: usize) -> Vec<Vec<(usize, f64)>> {
    let width = n as f64 / HASH_SIDE as f64;
    (0..HASH_SIDE)
        .map(|i| {
            let (from, to) = (i as f64 * width, (i + 1) as f64 * width);
            (from as usize..(to.ceil() as usize).min(n))
                .map(|j| (j, (to.min(j as f64 + 1.0) - from.max(j as f64)) / width))
                .collect()
        })
        .collect()
}

/// [`LookAlikeReport`] of `luma`.
pub(crate) fn look_alike(luma: &Luma) -> LookAlikeReport {
    let (across, down) = (cells(luma.width), cells(luma.height));
    let mut small = [0f64; HASH_SIDE * HASH_SIDE];
    for (cy, rows) in down.iter().enumerate() {
        for (cx, columns) in across.iter().enumerate() {
            let mut sum = 0.0;
            for &(y, wy) in rows {
                for &(x, wx) in columns {
                    sum += wy * wx * f64::from(luma.data[y * luma.width + x]);
                }
            }
            small[cy * HASH_SIDE + cx] = (sum * f64::from(1u32 << 24)).round();
        }
    }
    // Whole numbers: a flat picture leaves exact zeros.
    let mean = small.iter().sum::<f64>() / small.len() as f64;
    let wave = |u: usize, x: usize| (PI * ((2 * x + 1) * u) as f64 / (2 * HASH_SIDE) as f64).cos();
    let coefficients: Vec<f64> = (0..HASH_BLOCK * HASH_BLOCK)
        .map(|i| {
            let (u, v) = (i % HASH_BLOCK, i / HASH_BLOCK);
            let mut sum = 0.0;
            for (k, s) in small.iter().enumerate() {
                sum += (s - mean) * wave(u, k % HASH_SIDE) * wave(v, k / HASH_SIDE);
            }
            sum
        })
        .collect();
    let mut sorted = coefficients.clone();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = (sorted[middle - 1] + sorted[middle]) / 2.0;
    let mut hash = [0u32; 2];
    for (i, c) in coefficients.iter().enumerate() {
        hash[i / 32] |= u32::from(*c > median) << (i % 32);
    }
    LookAlikeReport { hash }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane(width: usize, height: usize, f: impl Fn(usize, usize) -> f32) -> Luma {
        Luma {
            data: (0..width * height)
                .map(|p| f(p % width, p / width))
                .collect(),
            width,
            height,
        }
    }

    /// White noise in `0..1`, the same on every run.
    fn noise(x: usize, y: usize) -> f32 {
        let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77);
        h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
        h = (h ^ (h >> 12)).wrapping_mul(0x297A_2D39);
        ((h ^ (h >> 15)) >> 8) as f32 / (1u32 << 24) as f32
    }

    #[test]
    fn focus_reads_the_laplacian_and_the_stated_band() {
        // A checkerboard's Laplacian is ±4, as many of each: variance 16.
        let checks = plane(8, 8, |x, y| ((x + y) % 2) as f32);
        let f = focus(&checks, [0.5, 2.0], 3).unwrap();
        assert!((f.laplacian_variance - 16.0).abs() < 1e-5, "{f:?}");
        // Columns of 0 and 1 are all at Nyquist: a Gaussian of 0.1 px passes
        // them, one of 8 px leaves their mean 0.5, so the band holds 0.5².
        let stripes = plane(256, 64, |x, _| (x % 2) as f32);
        let f = focus(&stripes, [0.1, 8.0], 3).unwrap();
        assert!((f.band_energy - 0.25).abs() < 0.01, "{f:?}");
        let flat = focus(&plane(16, 16, |_, _| 0.3), [1.0, 4.0], 3).unwrap();
        assert_eq!((flat.laplacian_variance, flat.band_energy), (0.0, 0.0));
        assert!(focus(&plane(2, 8, |_, _| 0.0), [1.0, 4.0], 1).is_err());
    }

    /// Noise averaged over 9 pixels along a line: the derivative along it
    /// correlates most negatively with itself 9 pixels on.
    #[test]
    fn a_box_blurs_direction_and_length_are_read_back() {
        let along_x = plane(160, 160, |x, y| {
            (0..9).map(|i| noise(x + i, y)).sum::<f32>() / 9.0
        });
        let along_y = plane(160, 160, |x, y| {
            (0..9).map(|i| noise(x, y + i)).sum::<f32>() / 9.0
        });
        for (name, luma, angle) in [("x", along_x, 0.0f32), ("y", along_y, 90.0)] {
            let got = motion(&luma, 20, 3).unwrap();
            let e = got.estimate.unwrap();
            let off = (e.angle_degrees - angle).rem_euclid(180.0);
            assert!(off.min(180.0 - off) < 3.0, "{name}: {e:?}");
            assert!(e.coherence > 0.5, "{name}: {e:?}");
            let length = e.length.unwrap();
            assert_eq!(length.length_px, 9, "{name}: {e:?}");
            assert!(length.depth > 0.0, "{name}: {e:?}");
            assert_eq!(motion(&luma, 20, 1).unwrap(), got, "{name}");
        }
        // Stripes down the frame change nowhere along y.
        let stripes = plane(64, 64, |x, _| ((x / 4) % 2) as f32);
        let e = motion(&stripes, 8, 2).unwrap().estimate.unwrap();
        assert!((e.angle_degrees - 90.0).abs() < 1e-3, "{e:?}");
        assert!(
            (e.coherence - 1.0).abs() < 1e-6 && e.length.is_none(),
            "{e:?}"
        );
        let flat = plane(64, 64, |_, _| 0.5);
        assert_eq!(motion(&flat, 8, 2).unwrap().estimate, None);
    }

    #[test]
    fn the_hash_sets_the_bit_of_the_frequency_a_picture_is() {
        // The DCT's own wave, three half-cycles across: coefficient (3, 0).
        let wave = |sign: f32| {
            plane(32, 32, move |x, _| {
                0.5 + sign * 0.25 * (std::f32::consts::PI * (2 * x + 1) as f32 * 3.0 / 64.0).cos()
            })
        };
        assert_eq!(look_alike(&wave(1.0)).hash[0] >> 3 & 1, 1);
        assert_eq!(look_alike(&wave(-1.0)).hash[0] >> 3 & 1, 0);
        assert_eq!(look_alike(&plane(100, 7, |_, _| 0.7)).hash, [0, 0]);
        // Light added everywhere moves no frequency; a mirror moves the odd ones.
        let picture = |add: f32, flip: bool| {
            plane(64, 64, move |x, y| {
                let x = if flip { 63 - x } else { x };
                (noise(x / 8, y / 8) * 128.0).floor() / 256.0 + add
            })
        };
        let (a, lit, mirrored) = (
            look_alike(&picture(0.0, false)),
            look_alike(&picture(0.25, false)),
            look_alike(&picture(0.0, true)),
        );
        assert_eq!(a.distance(&lit), 0);
        assert!(a.distance(&mirrored) > 8, "{}", a.distance(&mirrored));
        let x = LookAlikeReport { hash: [0b1011, 0] };
        let y = LookAlikeReport {
            hash: [0b0001, 1 << 31],
        };
        assert_eq!(x.distance(&y), 3);
    }
}
