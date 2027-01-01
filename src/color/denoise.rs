//! Wavelet noise reduction: the code for the statements on [`Denoise`].
//!
//! Each plane goes through the à trous transform with the B3-spline kernel,
//! as many levels as the caller's `reach` takes on this frame; each band's own
//! median absolute deviation gives that band's noise level, every band is
//! shrunk at a multiple of its level, and the plane is rebuilt. Nothing here
//! is a decision: the reach, the multiple (`detail`) and the blend (the
//! strength) are the caller's, and the noise levels are measurements that the
//! report prints.

use crate::cancel::Cancel;
use crate::color::grade::Denoise;
use crate::error::PixlError;
use crate::par;
use crate::request::{NoiseBin, PlaneNoise};

/// `[1 4 6 4 1] / 16`: the B3 spline, the kernel of the à trous transform.
pub(crate) const B3: [f32; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

/// `Φ⁻¹(3/4)`: the median absolute deviation of a Gaussian is this times its
/// standard deviation.
const MAD_TO_SIGMA: f32 = 0.674_49;

/// The noise estimate's tile edge, the percentile of tile medians it takes,
/// and the smallest tile it counts. See [`noise_median`].
const TILE: usize = 32;
const TILE_PERCENTILE: usize = 10;
const MIN_TILE_SAMPLES: usize = 256;

/// The low percentile's bias correction. A tile median of `n` absolute
/// Gaussian samples scatters with relative standard deviation
/// `1 / (4 · Φ⁻¹(3/4) · φ(Φ⁻¹(3/4)) · √n)` ≈ 3.65 % at `n = TILE²`, so the
/// 10th percentile of tile medians sits at `1 − 1.2816 · 3.65 %` ≈ 0.953 of
/// the true median: multiply it back (`1 / 0.953` ≈ 1.049; measured −4.4 %
/// on white noise before the correction). Full tiles dominate the count;
/// partial edge tiles scatter more and lean the percentile a little lower,
/// which the correction does not chase.
const TILE_PERCENTILE_BIAS: f32 = 1.049;

/// The most à trous levels a reach takes: the blurs then reach
/// `2 × (2¹⁰ − 1) = 2046` pixels.
pub const MAX_LEVELS: usize = 10;

/// A plane's noise is read per brightness: its tiles split into at most
/// `BINS` bins of equal tile count by their mean signal, each bin holding at
/// least `MIN_BIN_TILES` (one bin on a frame with fewer).
const BINS: usize = 8;
const MIN_BIN_TILES: usize = 16;

/// The fewest flat tiles a bin's noise is read on (all of a smaller bin's).
const MIN_FLAT_TILES: usize = 8;

/// The textured-bin guard: a bin's finest band may read at most this times
/// its neighbours' (their mean, or the one neighbour's at an end); above it
/// the bin's every band is held down by the same factor.
const NEIGHBOUR_LIMIT: f32 = 1.5;

/// The fewest of the frame's flattest tiles the noise's shape across bands
/// is read on.
const MIN_SHAPE_TILES: usize = 16;

/// The radius of the box mean of a plane's key that places a pixel among
/// the bins.
pub(crate) const KEY_RADIUS: usize = 8;

/// A run of σ never rising: `σ_0`, then `min(σ_k, used σ_{k−1})` — the
/// shape across bands a plane's noise is thresholded at. Noise does not grow with scale — for a
/// band to hold more than the finer one, the noise's spectrum would have to
/// rise fourfold per octave downwards, steeper than 1/f², which is a slow
/// gradient or shading inside the flat tiles, not sensor noise, white or
/// correlated by a demosaic. Without the cap a coarse band thresholds that
/// shading away.
pub fn capped(read: &[f32]) -> Vec<f32> {
    let mut out: Vec<f32> = Vec::with_capacity(read.len());
    for &s in read {
        out.push(out.last().map_or(s, |&prev: &f32| s.min(prev)));
    }
    out
}

/// The number of levels `reach` (a fraction of the shorter side) takes on a
/// `w × h` frame: the fewest whose blurs reach `reach × min(w, h)` pixels, at
/// least one and at most [`MAX_LEVELS`]. A thousandth of a pixel is allowed,
/// so a reach sent as a pixel count over the side (`62 / 1707`) is not
/// pushed a level further by the `f32` it is carried in.
pub fn levels(reach: f32, w: usize, h: usize) -> usize {
    let want = f64::from(reach) * w.min(h) as f64 - 1e-3;
    (1..=MAX_LEVELS)
        .find(|&l| reach_px(l) as f64 >= want)
        .unwrap_or(MAX_LEVELS)
}

/// How far a sample's denoised value reads with `levels` levels: each blur
/// reaches `2 × hole` pixels, `2 × (1 + 2 + … + 2^(levels − 1))`.
pub fn reach_px(levels: usize) -> usize {
    2 * ((1usize << levels) - 1)
}

/// How far a denoised sample reads on a `w × h` frame, in its pixels: the
/// bands `reach` takes there, or the noise key's box if that is wider, as a
/// band reads (Pass 129). The noise it estimates is of whatever buffer it is
/// shown, which no margin makes local.
pub fn window(d: &Denoise, w: usize, h: usize) -> usize {
    reach_px(levels(d.reach, w, h)).max(KEY_RADIUS)
}

/// The noise of a run's planes (luminance, then the two chroma planes),
/// each `None` where the plane wasn't denoised: what a held measurement
/// keeps (Pass 116e).
pub(crate) type Curves = [Option<Curve>; 3];

/// What one run measured, for the report line.
pub struct Outcome {
    /// The levels the reach took on this frame.
    pub levels: usize,
    /// The luminance plane's noise (its shape and its bins); `None` when
    /// `luminance` was `0.0` and the plane was not touched.
    pub luma: Option<PlaneNoise>,
    /// The two chroma planes', `None` when `colour` was `0.0` or the image has
    /// one channel.
    pub chroma: Option<[PlaneNoise; 2]>,
    /// The curves the run used, measured or held.
    pub(crate) curves: Curves,
}

/// Scratch for one plane: the current approximation, its blur, the
/// row-blurred plane the column pass reads, each pixel's noise amplitude,
/// and the key's row sums. Allocated once and reused across the planes of a
/// run.
struct Workspace {
    a: Vec<f32>,
    next: Vec<f32>,
    rows: Vec<f32>,
    amp: Vec<f32>,
    sums: Vec<i64>,
}

impl Workspace {
    fn new(w: usize, h: usize) -> Self {
        let n = w * h;
        Workspace {
            a: vec![0.0; n],
            next: vec![0.0; n],
            rows: vec![0.0; n],
            amp: vec![0.0; n],
            sums: Vec::new(),
        }
    }
}

/// [`apply`] over a `w × h` buffer that is a window of a
/// `frame_w × frame_h` frame (a region's context, a masked group's crop):
/// the level count is the frame's, as `reach` states it (Pass 129), so the
/// filter is the full render's; only the noise it measures is the buffer's.
/// With `held` (Pass 116e) nothing is measured: the held curves are used.
#[expect(clippy::too_many_arguments)]
pub(crate) fn apply_in(
    buf: &mut [f32],
    ch: usize,
    (w, h): (usize, usize),
    (frame_w, frame_h): (usize, usize),
    d: &Denoise,
    luma: [f32; 3],
    held: Option<&Curves>,
    threads: usize,
    cancel: Cancel,
    stage: &str,
) -> Result<Outcome, PixlError> {
    let levels = levels(d.reach, frame_w, frame_h);
    let mut frame = Slice { buf, row: w * ch };
    apply_banded(
        &mut frame,
        ch,
        w,
        h,
        d,
        levels,
        luma,
        held,
        threads,
        band_rows(w, levels),
        cancel,
        stage,
    )
}

/// The curves [`apply_in`] measures on `buf`, a `w × h` RGB window of a
/// frame, over `levels` levels, and nothing denoised: what a device's
/// measurement ([`curves_of`]) is held to.
#[cfg(test)]
pub(crate) fn measure(
    buf: &mut [f32],
    (w, h): (usize, usize),
    levels: usize,
    d: &Denoise,
    luma: [f32; 3],
    threads: usize,
) -> Result<Curves, PixlError> {
    measure_bands(
        &Slice { buf, row: w * 3 },
        3,
        Geometry { w, h, levels },
        d,
        luma,
        threads,
        band_rows(w, levels),
        Cancel::NONE,
        "grade",
    )
}

/// The rectangles a device takes a plane's statistics over, on a `w × h`
/// window: the [`TILE`]-square tiles, `cols` a row, or the whole window as
/// one when no tile counts (the first is the largest).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tiling {
    /// A rectangle's width and height, before the window clips it.
    pub tile: (usize, usize),
    pub cols: usize,
    pub count: usize,
    whole: bool,
}

impl Tiling {
    pub(crate) fn of(w: usize, h: usize) -> Tiling {
        if w.min(TILE) * h.min(TILE) < MIN_TILE_SAMPLES {
            Tiling {
                tile: (w, h),
                cols: 1,
                count: 1,
                whole: true,
            }
        } else {
            let cols = w.div_ceil(TILE);
            Tiling {
                tile: (TILE, TILE),
                cols,
                count: cols * h.div_ceil(TILE),
                whole: false,
            }
        }
    }
}

/// The curves of `d` over a `w × h` RGB window and `levels` levels, from what
/// a device read of each plane `d` denoises, in the order luminance, first
/// chroma, second chroma: a mean of the key for every rectangle of
/// [`Tiling`], then for every level the median `|band|` of every rectangle,
/// all as `f32` bits. The choosing is the CPU's own ([`Tally::curve`]).
pub(crate) fn curves_of(
    stats: &[u32],
    (w, h): (usize, usize),
    levels: usize,
    d: &Denoise,
) -> Curves {
    let grid = Tiling::of(w, h);
    // A tile clipped to too few samples takes no part.
    let counted: Vec<usize> = (0..grid.count)
        .filter(|&t| {
            let (x, y) = (t % grid.cols * TILE, t / grid.cols * TILE);
            !grid.whole && TILE.min(w - x) * TILE.min(h - y) >= MIN_TILE_SAMPLES
        })
        .collect();
    let take = |run: &[u32]| -> Vec<f32> {
        if grid.whole {
            vec![f32::from_bits(run[0])]
        } else {
            counted.iter().map(|&t| f32::from_bits(run[t])).collect()
        }
    };
    let mut planes = stats.chunks_exact(grid.count * (1 + levels));
    [d.luminance > 0.0, d.colour > 0.0, d.colour > 0.0].map(|wanted| {
        let run = wanted.then(|| planes.next()).flatten()?;
        let (means, medians) = run.split_at(grid.count);
        let medians = medians.chunks_exact(grid.count).map(take).collect();
        let mut tally = Tally::new(levels);
        if grid.whole {
            // No tile: the one median a level is the plane's.
            tally.whole = medians;
            tally.whole_key = (f64::from(f32::from_bits(means[0])), 1);
        } else {
            tally.medians = medians;
            tally.means = take(means);
        }
        Some(tally.curve())
    })
}

/// A frame the denoiser reads and writes a band of rows at a time, as
/// interleaved `f32` samples — so a frame held some other way (`f32` bytes,
/// with a transform on the way in and out) is denoised without a second
/// copy of it.
pub(crate) trait Rows {
    /// Rows `y0..y0 + rows` into `out` (`rows × w × ch` samples).
    fn read(&self, y0: usize, rows: usize, out: &mut [f32]);
    /// `data` (`rows × w × ch` samples) over rows `y0..y0 + rows`.
    fn write(&mut self, y0: usize, rows: usize, data: &[f32]);
}

struct Slice<'a> {
    buf: &'a mut [f32],
    row: usize,
}

impl Rows for Slice<'_> {
    fn read(&self, y0: usize, rows: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.buf[y0 * self.row..(y0 + rows) * self.row]);
    }
    fn write(&mut self, y0: usize, rows: usize, data: &[f32]) {
        self.buf[y0 * self.row..(y0 + rows) * self.row].copy_from_slice(data);
    }
}

/// The band height for a frame `w` wide denoised with `levels` levels:
/// about four million pixels, at least four times the reach, and a multiple
/// of the noise estimate's tile, so a band's tiles are the whole frame's.
fn band_rows(w: usize, levels: usize) -> usize {
    let base = ((4 << 20) / w.max(1)).div_ceil(TILE).clamp(8, 64) * TILE;
    base.max(4 * reach_px(levels)).div_ceil(TILE) * TILE
}

/// [`apply`] over a frame read and written in bands of rows. A frame no
/// taller than one band and its margins is denoised whole, as it always
/// was; a taller one band by band, each with the reach's rows of context
/// either side, its result held until the next band has read its margin —
/// every sample is the whole-frame computation's, bit for bit, and the
/// memory is a band's instead of five planes of the frame. The noise level
/// is measured first, over the whole frame, on the same tiles. `cancel` as
/// in [`apply`].
#[expect(clippy::too_many_arguments)]
pub(crate) fn apply_rows(
    frame: &mut dyn Rows,
    ch: usize,
    w: usize,
    h: usize,
    d: &Denoise,
    luma: [f32; 3],
    threads: usize,
    cancel: Cancel,
    stage: &str,
) -> Result<Outcome, PixlError> {
    let levels = levels(d.reach, w, h);
    apply_banded(
        frame,
        ch,
        w,
        h,
        d,
        levels,
        luma,
        None,
        threads,
        band_rows(w, levels),
        cancel,
        stage,
    )
}

#[expect(clippy::too_many_arguments)]
fn apply_banded(
    frame: &mut dyn Rows,
    ch: usize,
    w: usize,
    h: usize,
    d: &Denoise,
    levels: usize,
    luma: [f32; 3],
    given: Option<&Curves>,
    threads: usize,
    band: usize,
    cancel: Cancel,
    stage: &str,
) -> Result<Outcome, PixlError> {
    // A band reads the wavelet's reach, and the key's box mean, beyond itself.
    let reach = reach_px(levels).max(KEY_RADIUS);
    let geometry = Geometry { w, h, levels };
    if h <= band + 2 * reach {
        let mut buf = vec![0f32; w * h * ch];
        frame.read(0, h, &mut buf);
        let out = denoise_pixels(
            &mut buf,
            ch,
            geometry,
            0,
            h,
            d,
            luma,
            given.unwrap_or(&[None, None, None]),
            threads,
            cancel,
            stage,
        )?;
        frame.write(0, h, &buf);
        return Ok(out);
    }
    let sigmas = match given {
        Some(curves) => curves.clone(),
        None => measure_bands(frame, ch, geometry, d, luma, threads, band, cancel, stage)?,
    };
    let mut outcome = Outcome {
        levels,
        luma: None,
        chroma: None,
        curves: [None, None, None],
    };
    let mut held: Option<(usize, usize, Vec<f32>)> = None;
    for y0 in (0..h).step_by(band) {
        cancel.check(stage)?;
        let y1 = (y0 + band).min(h);
        let s0 = y0.saturating_sub(reach);
        let s1 = (y1 + reach).min(h);
        let mut buf = vec![0f32; (s1 - s0) * w * ch];
        frame.read(s0, s1 - s0, &mut buf);
        outcome = denoise_pixels(
            &mut buf, ch, geometry, s0, s1, d, luma, &sigmas, threads, cancel, stage,
        )?;
        let row = w * ch;
        let out = buf[(y0 - s0) * row..(y1 - s0) * row].to_vec();
        drop(buf);
        // The band before is written only now: this one has read its last
        // rows as they were.
        if let Some((hy, hr, data)) = held.take() {
            frame.write(hy, hr, &data);
        }
        held = Some((y0, y1 - y0, out));
    }
    if let Some((hy, hr, data)) = held {
        frame.write(hy, hr, &data);
    }
    outcome.curves = sigmas;
    Ok(outcome)
}

/// A frame's size and the levels its reach took.
#[derive(Clone, Copy)]
struct Geometry {
    w: usize,
    h: usize,
    levels: usize,
}

/// A plane's noise, gathered over the frame a run of rows at a time: every
/// band's tile medians and every tile's mean key, in the frame's tile order,
/// and, for a frame too small for any tile, every band's `|d|` and the key's
/// sum.
struct Tally {
    medians: Vec<Vec<f32>>,
    whole: Vec<Vec<f32>>,
    means: Vec<f32>,
    whole_key: (f64, usize),
}

/// One brightness bin as chosen on the finest band: its level, its tile
/// count and its flat tiles (indices into the tally's tile order).
struct Bin {
    level: f32,
    tiles: usize,
    flat: Vec<usize>,
}

impl Tally {
    fn new(levels: usize) -> Tally {
        Tally {
            medians: vec![Vec::new(); levels],
            whole: vec![Vec::new(); levels],
            means: Vec::new(),
            whole_key: (0.0, 0),
        }
    }

    /// Band `level`'s tiles in frame rows `y0..y1`, `d = a − b`, the planes
    /// holding frame rows from `s0`. `y0` is a multiple of [`TILE`], so the
    /// tiles are the whole frame's.
    #[expect(clippy::too_many_arguments)]
    fn add(
        &mut self,
        a: &[f32],
        b: &[f32],
        g: Geometry,
        level: usize,
        s0: usize,
        y0: usize,
        y1: usize,
        threads: usize,
    ) {
        let found = tile_medians(a, b, g.w, s0, y0, y1, g.h, threads);
        if found.is_empty() {
            for y in y0..y1 {
                let row = (y - s0) * g.w;
                for x in 0..g.w {
                    self.whole[level].push((a[row + x] - b[row + x]).abs());
                }
            }
        }
        self.medians[level].extend(found);
    }

    /// The key's tile means over the same tiles as [`Tally::add`].
    fn add_means(
        &mut self,
        key: &[f32],
        g: Geometry,
        s0: usize,
        y0: usize,
        y1: usize,
        threads: usize,
    ) {
        let found = tile_means(key, g.w, s0, y0, y1, g.h, threads);
        if found.is_empty() {
            for y in y0..y1 {
                let row = (y - s0) * g.w;
                for &v in &key[row..row + g.w] {
                    self.whole_key.0 += f64::from(v);
                }
                self.whole_key.1 += g.w;
            }
        }
        self.means.extend(found);
    }

    /// The bins, chosen once the finest band and the means are in: the tiles
    /// in order of mean (ties by position) cut into equal counts; in each,
    /// the `TILE_PERCENTILE` per cent (at least [`MIN_FLAT_TILES`]) with the
    /// smallest finest-band median are the flat ones, and the bin's level is
    /// the median of their means. Sorted by level. A frame with no tile is
    /// one bin, its level the whole key's mean.
    fn bins(&self) -> Vec<Bin> {
        let fine = &self.medians[0];
        let n = fine.len();
        if n == 0 {
            let (sum, count) = self.whole_key;
            return vec![Bin {
                level: if count == 0 {
                    0.0
                } else {
                    (sum / count as f64) as f32
                },
                tiles: 0,
                flat: Vec::new(),
            }];
        }
        let means = &self.means;
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| means[i].total_cmp(&means[j]).then(i.cmp(&j)));
        let count = (n / MIN_BIN_TILES).clamp(1, BINS);
        let mut bins: Vec<Bin> = (0..count)
            .map(|b| {
                let mut part = order[b * n / count..(b + 1) * n / count].to_vec();
                part.sort_by(|&i, &j| fine[i].total_cmp(&fine[j]).then(i.cmp(&j)));
                let tiles = part.len();
                let keep = (tiles * TILE_PERCENTILE / 100)
                    .max(MIN_FLAT_TILES)
                    .min(tiles);
                part.truncate(keep);
                let mut levels: Vec<f32> = part.iter().map(|&i| means[i]).collect();
                let mid = (levels.len() - 1) / 2;
                let level = *levels.select_nth_unstable_by(mid, f32::total_cmp).1;
                Bin {
                    level,
                    tiles,
                    flat: part,
                }
            })
            .collect();
        bins.sort_by(|a, b| a.level.total_cmp(&b.level));
        bins
    }

    /// The frame's flattest tiles overall, the noise's shape is read on: the
    /// `TILE_PERCENTILE` per cent (at least [`MIN_SHAPE_TILES`]) with the
    /// smallest finest-band median, ties by position.
    fn global_flat(&self) -> Vec<usize> {
        let fine = &self.medians[0];
        let mut order: Vec<usize> = (0..fine.len()).collect();
        order.sort_by(|&i, &j| fine[i].total_cmp(&fine[j]).then(i.cmp(&j)));
        let keep = (fine.len() * TILE_PERCENTILE / 100)
            .max(MIN_SHAPE_TILES)
            .min(fine.len());
        order.truncate(keep);
        order
    }

    /// The plane's curve, once every tile of every band is in.
    fn curve(&self) -> Curve {
        let mut curve = Curve::new(self.bins(), self.global_flat());
        let read = curve.flat.iter().map(|f| self.sigma(0, f)).collect();
        curve.set_amplitude(read);
        for k in 0..self.medians.len() {
            curve.push_shape(self.sigma(k, &curve.global));
        }
        curve
    }

    /// Band `level`'s noise standard deviation in a bin: the median of its
    /// flat tiles' medians over the Gaussian MAD constant, or the median of
    /// every `|d|` when no tile counted.
    fn sigma(&self, level: usize, flat: &[usize]) -> f32 {
        let mut v: Vec<f32> = if self.medians[0].is_empty() {
            self.whole[level].clone()
        } else {
            flat.iter().map(|&i| self.medians[level][i]).collect()
        };
        if v.is_empty() {
            return 0.0;
        }
        let mid = (v.len() - 1) / 2;
        *v.select_nth_unstable_by(mid, f32::total_cmp).1 / MAD_TO_SIGMA
    }
}

/// A plane's noise, separable: `σ'_k(x) = A(x) × r_k`. The amplitude `A`
/// is the finest band's σ per brightness bin, held to the neighbour guard
/// ([`NEIGHBOUR_LIMIT`]); the shape `r_k` is each band's σ over the finest
/// band's on the frame's flattest tiles overall, never rising across bands
/// (the scale cap, [`capped`]), `r_0 = 1`. Noise changes its amplitude with
/// the signal but not its shape (a demosaic correlates dark and bright
/// noise alike), and a coarse band read per bin is where a textured bin's
/// texture got in, so coarse bands are read once, on the flattest tiles.
/// Built a level at a time, so a plane measured as it is denoised needs no
/// second pass.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Curve {
    levels: Vec<f32>,
    tiles: Vec<usize>,
    flat: Vec<Vec<usize>>,
    /// The frame's flattest tiles overall, the shape is read on.
    global: Vec<usize>,
    /// Per bin: the finest band's σ as read, and as used.
    amplitude_read: Vec<f32>,
    amplitude: Vec<f32>,
    /// Per band: σ on the flattest tiles over the finest band's, as read,
    /// and capped.
    shape_read: Vec<f32>,
    shape: Vec<f32>,
    global0: f32,
}

impl Curve {
    fn new(bins: Vec<Bin>, global: Vec<usize>) -> Curve {
        Curve {
            levels: bins.iter().map(|b| b.level).collect(),
            tiles: bins.iter().map(|b| b.tiles).collect(),
            flat: bins.into_iter().map(|b| b.flat).collect(),
            global,
            amplitude_read: Vec::new(),
            amplitude: Vec::new(),
            shape_read: Vec::new(),
            shape: Vec::new(),
            global0: 0.0,
        }
    }

    /// The bins' finest-band σ, held to the guard: at most 1.5 × the mean
    /// of the neighbours' reads (the one neighbour's at an end).
    fn set_amplitude(&mut self, read: Vec<f32>) {
        let nb = read.len();
        self.amplitude = (0..nb)
            .map(|b| {
                let near: Vec<f32> = [b.checked_sub(1), Some(b + 1)]
                    .into_iter()
                    .flatten()
                    .filter(|&j| j < nb)
                    .map(|j| read[j])
                    .collect();
                if near.is_empty() {
                    return read[b];
                }
                let limit = NEIGHBOUR_LIMIT * near.iter().sum::<f32>() / near.len() as f32;
                read[b].min(limit)
            })
            .collect();
        self.amplitude_read = read;
    }

    /// The next band's σ on the frame's flattest tiles.
    fn push_shape(&mut self, global: f32) {
        let read = match self.shape_read.len() {
            0 => {
                self.global0 = global;
                1.0
            }
            _ if self.global0 > 0.0 => global / self.global0,
            _ => 1.0,
        };
        self.shape_read.push(read);
        self.shape = capped(&self.shape_read);
    }

    /// What a pixel is shrunk by: the bins' levels, their amplitudes, and the
    /// shape a band at a time.
    pub(crate) fn thresholds(&self) -> (&[f32], &[f32], &[f32]) {
        (&self.levels, &self.amplitude, &self.shape)
    }

    pub(crate) fn report(&self) -> PlaneNoise {
        PlaneNoise {
            shape: self.shape.clone(),
            shape_read: self.shape_read.clone(),
            bins: (0..self.levels.len())
                .map(|b| NoiseBin {
                    level: self.levels[b],
                    tiles: self.tiles[b] as u32,
                    flat_tiles: self.flat[b].len() as u32,
                    amplitude: self.amplitude[b],
                    amplitude_read: self.amplitude_read[b],
                })
                .collect(),
        }
    }
}

/// The planes' noise curves, every band measured on the whole frame's
/// tiles a run of rows at a time: `[luminance (or the one channel), first
/// chroma, second chroma]`, `None` where that plane is not denoised.
#[expect(clippy::too_many_arguments)]
fn measure_bands(
    frame: &dyn Rows,
    ch: usize,
    g: Geometry,
    d: &Denoise,
    luma: [f32; 3],
    threads: usize,
    band: usize,
    cancel: Cancel,
    stage: &str,
) -> Result<[Option<Curve>; 3], PixlError> {
    let (w, h) = (g.w, g.h);
    let reach = reach_px(g.levels);
    let chroma = chroma_planes(luma);
    let wanted = [
        d.luminance > 0.0,
        ch == 3 && d.colour > 0.0,
        ch == 3 && d.colour > 0.0,
    ];
    let mut tallies: [Tally; 3] = std::array::from_fn(|_| Tally::new(g.levels));
    for y0 in (0..h).step_by(band) {
        cancel.check(stage)?;
        let y1 = (y0 + band).min(h);
        // Every level's blur reaches into the margin; the rows y0..y1 are
        // then the whole frame's.
        let s0 = y0.saturating_sub(reach);
        let s1 = (y1 + reach).min(h);
        let bh = s1 - s0;
        let mut buf = vec![0f32; bh * w * ch];
        frame.read(s0, bh, &mut buf);
        let mut ws = Workspace::new(w, bh);
        let mut key = vec![0f32; bh * w];
        for p in 0..3 {
            if !wanted[p] {
                continue;
            }
            // The plane and its key as `denoise_pixels` builds them.
            if ch == 1 {
                ws.a.copy_from_slice(&buf);
                key.copy_from_slice(&buf);
            } else {
                let src: &[f32] = &buf;
                let i = chroma.1[p.max(1) - 1];
                par::for_each_run(&mut ws.a, 1, threads, |first, run| {
                    for (v, px) in run.iter_mut().zip(src[first * 3..].as_chunks::<3>().0) {
                        let l = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
                        *v = if p == 0 { l } else { px[i] - l };
                    }
                });
                par::for_each_run(&mut key, 1, threads, |first, run| {
                    for (v, px) in run.iter_mut().zip(src[first * 3..].as_chunks::<3>().0) {
                        *v = if p == 0 {
                            luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2]
                        } else {
                            px[i]
                        };
                    }
                });
            }
            tallies[p].add_means(&key, g, s0, y0, y1, threads);
            for level in 0..g.levels {
                cancel.check(stage)?;
                blur_b3(
                    &ws.a,
                    &mut ws.next,
                    &mut ws.rows,
                    w,
                    bh,
                    1 << level,
                    threads,
                );
                tallies[p].add(&ws.a, &ws.next, g, level, s0, y0, y1, threads);
                std::mem::swap(&mut ws.a, &mut ws.next);
            }
        }
    }
    let mut out: [Option<Curve>; 3] = [None, None, None];
    for (p, t) in tallies.into_iter().enumerate() {
        if wanted[p] {
            out[p] = Some(t.curve());
        }
    }
    Ok(out)
}

/// The medians of `|a − b|` over the [`TILE`]-square tiles of frame rows
/// `y0..y1` of a frame `h` tall (`a` and `b` hold frame rows from `s0`); a
/// tile clipped by the frame to fewer than `MIN_TILE_SAMPLES` is left out.
#[expect(clippy::too_many_arguments)]
fn tile_medians(
    a: &[f32],
    b: &[f32],
    w: usize,
    s0: usize,
    y0: usize,
    y1: usize,
    h: usize,
    threads: usize,
) -> Vec<f32> {
    let t = TILE;
    let first_tile = y0 / t;
    let tiles = (y1 - y0).div_ceil(t);
    let min_samples = MIN_TILE_SAMPLES;
    par::map_ranges_min(
        tiles,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut scratch = Vec::with_capacity(t * t);
            let mut out = Vec::new();
            for ty in first_tile + first..first_tile + first + count {
                let ty0 = ty * t;
                for x0 in (0..w).step_by(t) {
                    let (x1, ty1) = ((x0 + t).min(w), (ty0 + t).min(h));
                    if (x1 - x0) * (ty1 - ty0) < min_samples {
                        continue;
                    }
                    scratch.clear();
                    for y in ty0..ty1 {
                        let row = (y - s0) * w;
                        for x in x0..x1 {
                            scratch.push((a[row + x] - b[row + x]).abs());
                        }
                    }
                    let mid = (scratch.len() - 1) / 2;
                    let (_, m, _) = scratch.select_nth_unstable_by(mid, f32::total_cmp);
                    out.push(*m);
                }
            }
            out
        },
    )
    .into_iter()
    .flatten()
    .collect()
}

/// The means of `key` over the tiles [`tile_medians`] takes (the same tiles,
/// in the same order), summed in `f64`.
fn tile_means(
    key: &[f32],
    w: usize,
    s0: usize,
    y0: usize,
    y1: usize,
    h: usize,
    threads: usize,
) -> Vec<f32> {
    let t = TILE;
    let first_tile = y0 / t;
    let tiles = (y1 - y0).div_ceil(t);
    par::map_ranges_min(
        tiles,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut out = Vec::new();
            for ty in first_tile + first..first_tile + first + count {
                let ty0 = ty * t;
                for x0 in (0..w).step_by(t) {
                    let (x1, ty1) = ((x0 + t).min(w), (ty0 + t).min(h));
                    if (x1 - x0) * (ty1 - ty0) < MIN_TILE_SAMPLES {
                        continue;
                    }
                    let mut sum = 0.0f64;
                    for y in ty0..ty1 {
                        let row = (y - s0) * w;
                        for &v in &key[row + x0..row + x1] {
                            sum += f64::from(v);
                        }
                    }
                    out.push((sum / ((x1 - x0) * (ty1 - ty0)) as f64) as f32);
                }
            }
            out
        },
    )
    .into_iter()
    .flatten()
    .collect()
}

/// The key's reach on the fixed-point grid (Pass 98): `2^14` (as the box
/// mean's, past any luminance a stage holds), so 289 keys of `2^34` each
/// sum inside an `i64`. A key past it is taken at it; a grade's line counts
/// the pixels that reach it.
pub(crate) const KEY_LIMIT: f32 = 16_384.0;

/// Each pixel's noise amplitude: the box mean of `key` over `(2 ×
/// KEY_RADIUS + 1)²` (edges mirrored) placed among the bins' `levels`
/// (sorted), and the bins' `amplitude` interpolated linearly there, held at
/// the end bins' values beyond them. The key is summed as integers (in units
/// of 2⁻²⁰), so the running sums are exact and the result does not depend
/// on where a thread's run of rows starts.
#[expect(clippy::too_many_arguments)]
fn amplitudes(
    key: &[f32],
    w: usize,
    h: usize,
    levels: &[f32],
    amplitude: &[f32],
    sums: &mut Vec<i64>,
    out: &mut [f32],
    threads: usize,
) {
    const SCALE: f64 = (1u64 << 20) as f64;
    let r = KEY_RADIUS as isize;
    let n = ((2 * KEY_RADIUS + 1) * (2 * KEY_RADIUS + 1)) as f64;
    let min = par::min_rows(w);
    let q = |v: f32| (f64::from(v.clamp(-KEY_LIMIT, KEY_LIMIT)) * SCALE).round() as i64;
    sums.clear();
    sums.resize(w * h, 0);
    // Rows: a running sum along each row.
    par::for_each_run_min(
        sums,
        w.max(1),
        min,
        &crate::par::Threads::Scoped(threads as u32),
        |first, out| {
            for (k, d) in out.chunks_exact_mut(w.max(1)).enumerate() {
                let s = &key[(first + k) * w..(first + k + 1) * w];
                let mut acc: i64 = (-r..=r).map(|dx| q(s[reflect(dx, w)])).sum();
                for x in 0..w {
                    d[x] = acc;
                    acc += q(s[reflect(x as isize + r + 1, w)]) - q(s[reflect(x as isize - r, w)]);
                }
            }
        },
    );
    let sums: &[i64] = sums;
    let nb = levels.len();
    par::for_each_run_min(
        out,
        w.max(1),
        min,
        &crate::par::Threads::Scoped(threads as u32),
        |first, out| {
            // Columns: each run starts its window afresh; integers make the
            // running sum exact either way.
            let mut acc: Vec<i64> = vec![0; w];
            for dy in -r..=r {
                let row = &sums[reflect(first as isize + dy, h) * w..][..w];
                for (a, &v) in acc.iter_mut().zip(row) {
                    *a += v;
                }
            }
            for (k, d) in out.chunks_exact_mut(w.max(1)).enumerate() {
                let y = (first + k) as isize;
                for x in 0..w {
                    let m = (acc[x] as f64 / (n * SCALE)) as f32;
                    let j = levels.partition_point(|&l| l <= m);
                    d[x] = if nb == 0 {
                        0.0
                    } else if j == 0 {
                        amplitude[0]
                    } else if j >= nb {
                        amplitude[nb - 1]
                    } else {
                        let (lo, hi) = (levels[j - 1], levels[j]);
                        let f = if hi > lo { (m - lo) / (hi - lo) } else { 0.0 };
                        amplitude[j - 1] + f * (amplitude[j] - amplitude[j - 1])
                    };
                }
                let (add, sub) = (reflect(y + r + 1, h), reflect(y - r, h));
                for (a, (&p, &m)) in acc
                    .iter_mut()
                    .zip(sums[add * w..][..w].iter().zip(&sums[sub * w..][..w]))
                {
                    *a += p - m;
                }
            }
        },
    );
}

/// The channel derived from the other two (the largest luminance weight),
/// and the two chroma planes' channels.
pub(crate) fn chroma_planes(luma: [f32; 3]) -> (usize, [usize; 2]) {
    let derived = (0..3)
        .max_by(|&a, &b| luma[a].total_cmp(&luma[b]))
        .unwrap_or(1);
    let mut planes = [0usize; 2];
    let mut k = 0;
    for i in 0..3 {
        if i != derived {
            planes[k] = i;
            k += 1;
        }
    }
    (derived, planes)
}

/// The denoise of `buf`, frame rows `s0..s1` of the frame `g` describes:
/// `curves` are the planes' noise curves when they were measured already
/// ([`measure_bands`]), `None` to measure them here (on the whole frame
/// only: `s0..s1` is then `0..h`).
#[expect(clippy::too_many_arguments)]
fn denoise_pixels(
    buf: &mut [f32],
    ch: usize,
    g: Geometry,
    s0: usize,
    s1: usize,
    d: &Denoise,
    luma: [f32; 3],
    curves: &[Option<Curve>; 3],
    threads: usize,
    cancel: Cancel,
    stage: &str,
) -> Result<Outcome, PixlError> {
    let (w, h) = (g.w, s1 - s0);
    let n = w * h;
    let mut ws = Workspace::new(w, h);
    let rows = (g, s0, s1);
    let mut used: Curves = [None, None, None];

    if ch == 1 {
        let noise = if d.luminance > 0.0 {
            // The plane is its own key.
            let key = buf.to_vec();
            let mut plane = buf.to_vec();
            let curve = denoise_plane_at(
                &mut plane,
                &key,
                rows,
                d.luminance_detail,
                curves[0].as_ref(),
                &mut ws,
                threads,
                cancel,
                stage,
            )?;
            blend(buf, &plane, d.luminance, threads);
            let report = curve.report();
            used[0] = Some(curve);
            Some(report)
        } else {
            None
        };
        return Ok(Outcome {
            levels: g.levels,
            luma: noise,
            chroma: None,
            curves: used,
        });
    }

    // The luminance of every pixel, before anything moves: the chroma
    // differences are taken against it.
    let mut l = vec![0.0f32; n];
    {
        let src: &[f32] = buf;
        par::for_each_run(&mut l, 1, threads, |first, run| {
            for (y, px) in run.iter_mut().zip(src[first * 3..].as_chunks::<3>().0) {
                *y = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
            }
        });
    }
    let l = &l;

    let mut plane = vec![0.0f32; n];

    let chroma = if d.colour > 0.0 {
        // The channel with the largest luminance weight is derived from the
        // other two through Σ w_i c_i = 0; the other two are the chroma planes.
        let (derived, planes) = chroma_planes(luma);
        let mut found: [PlaneNoise; 2] = Default::default();
        let mut key = vec![0.0f32; n];
        for (k, (&i, noise)) in planes.iter().zip(found.iter_mut()).enumerate() {
            {
                // The chroma plane, keyed by its own channel's signal (still
                // the original here).
                let src: &[f32] = buf;
                par::for_each_run(&mut plane, 1, threads, |first, run| {
                    let pixels = src[first * 3..].as_chunks::<3>().0;
                    for (p, (px, &l)) in run.iter_mut().zip(pixels.iter().zip(l[first..].iter())) {
                        *p = px[i] - l;
                    }
                });
                par::for_each_run(&mut key, 1, threads, |first, run| {
                    for (v, px) in run.iter_mut().zip(src[first * 3..].as_chunks::<3>().0) {
                        *v = px[i];
                    }
                });
            }
            let curve = denoise_plane_at(
                &mut plane,
                &key,
                rows,
                d.colour_detail,
                curves[k + 1].as_ref(),
                &mut ws,
                threads,
                cancel,
                stage,
            )?;
            *noise = curve.report();
            used[k + 1] = Some(curve);
            // v_i = L + (c_i + colour × (c_i' − c_i)); channel i is still the
            // original here, so c_i is read back from it.
            let denoised = &plane;
            par::for_each_run(buf, 3, threads, |first, run| {
                let lc = l[first..].iter().zip(denoised[first..].iter());
                for (px, (&l, &c2)) in run.as_chunks_mut::<3>().0.iter_mut().zip(lc) {
                    let c = px[i] - l;
                    px[i] = l + mix(c, c2, d.colour);
                }
            });
        }
        let (a, b) = (planes[0], planes[1]);
        par::for_each_run(buf, 3, threads, |first, run| {
            for (px, &l) in run.as_chunks_mut::<3>().0.iter_mut().zip(l[first..].iter()) {
                px[derived] = l - (luma[a] * (px[a] - l) + luma[b] * (px[b] - l)) / luma[derived];
            }
        });
        Some(found)
    } else {
        None
    };

    let luma_noise = if d.luminance > 0.0 {
        plane.copy_from_slice(l);
        let curve = denoise_plane_at(
            &mut plane,
            l,
            rows,
            d.luminance_detail,
            curves[0].as_ref(),
            &mut ws,
            threads,
            cancel,
            stage,
        )?;
        // Every channel moves by the same amount, so the chroma differences
        // do not.
        let denoised = &plane;
        par::for_each_run(buf, 3, threads, |first, run| {
            let ll = l[first..].iter().zip(denoised[first..].iter());
            for (px, (&l, &l2)) in run.as_chunks_mut::<3>().0.iter_mut().zip(ll) {
                let delta = mix(l, l2, d.luminance) - l;
                if delta != 0.0 {
                    for c in px.iter_mut() {
                        *c += delta;
                    }
                }
            }
        });
        let report = curve.report();
        used[0] = Some(curve);
        Some(report)
    } else {
        None
    };

    Ok(Outcome {
        levels: g.levels,
        luma: luma_noise,
        chroma,
        curves: used,
    })
}

#[inline]
fn mix(src: f32, out: f32, amount: f32) -> f32 {
    if amount >= 1.0 {
        out
    } else {
        src + amount * (out - src)
    }
}

fn blend(dst: &mut [f32], out: &[f32], amount: f32, threads: usize) {
    par::for_each_run(dst, 1, threads, |first, run| {
        for (d, &o) in run.iter_mut().zip(out[first..].iter()) {
            *d = mix(*d, o, amount);
        }
    });
}

/// The noise standard deviation of one `w × h` plane, measured the way the
/// denoiser measures it before it changes anything (see [`noise_median`]):
/// the finest à trous band, its per-tile median absolute value, the
/// low percentile of those, over the Gaussian MAD constant and the band's
/// gain. The number the report line prints as σ̂, for a caller that wants
/// the measurement without the denoise (`analyze`'s `noise`).
///
/// `counted`, when given, is one flag per sample: a tile takes part only if
/// at least one of its samples is flagged, so a caller can leave out the
/// parts of a frame it is not measuring. `None` counts every tile, as the
/// denoiser does.
pub fn noise_sigma(
    plane: &[f32],
    w: usize,
    h: usize,
    counted: Option<&[bool]>,
    threads: usize,
) -> f32 {
    let mut ws = Workspace::new(w, h);
    blur_b3(plane, &mut ws.next, &mut ws.rows, w, h, 1, threads);
    sigma_of(plane, &ws.next, w, h, counted, threads)
}

/// σ̂ from a plane and its first blur.
fn sigma_of(
    a: &[f32],
    blurred: &[f32],
    w: usize,
    h: usize,
    counted: Option<&[bool]>,
    threads: usize,
) -> f32 {
    let mad = noise_median(a, blurred, w, h, counted, threads);
    mad / (MAD_TO_SIGMA * Denoise::BAND_GAIN[0])
}

/// Denoise one whole `w × h` plane in place with the levels `reach` takes,
/// the plane its own key; returns the noise curve it measured.
#[cfg(test)]
fn denoise_plane(
    plane: &mut [f32],
    w: usize,
    h: usize,
    detail: f32,
    reach: f32,
    ws: &mut Workspace,
    threads: usize,
) -> Curve {
    let g = Geometry {
        w,
        h,
        levels: levels(reach, w, h),
    };
    let key = plane.to_vec();
    denoise_plane_at(
        plane,
        &key,
        (g, 0, h),
        detail,
        None,
        ws,
        threads,
        Cancel::NONE,
        "grade",
    )
    .expect("never cancelled")
}

/// [`denoise_plane`] on frame rows `s0..s1` of the frame `g` describes, with
/// `key` the signal that places each pixel among the bins, at a noise curve
/// measured already, or measured here on the plane (`None`, the whole frame
/// only); returns the curve used. Each band is thresholded per pixel at
/// `factor × σ_k`, `σ_k` interpolated between the bins at the pixel's
/// place. `cancel` is looked at before each level.
#[expect(clippy::too_many_arguments)]
fn denoise_plane_at(
    plane: &mut [f32],
    key: &[f32],
    (g, s0, s1): (Geometry, usize, usize),
    detail: f32,
    measured: Option<&Curve>,
    ws: &mut Workspace,
    threads: usize,
    cancel: Cancel,
    stage: &str,
) -> Result<Curve, PixlError> {
    let (w, h) = (g.w, s1 - s0);
    debug_assert!(measured.is_some() || (s0 == 0 && s1 == g.h));
    let factor = Denoise::threshold_factor(detail);
    ws.a.copy_from_slice(plane);
    // The plane becomes the accumulator of the thresholded bands.
    plane.iter_mut().for_each(|v| *v = 0.0);

    // Measured here: the whole frame, each band as it is made; the bins,
    // their flat tiles and the frame's flattest tiles are chosen on the
    // first, the amplitudes read there, the shape a band at a time.
    let mut tally = Tally::new(g.levels);
    let mut curve = measured.cloned();
    if let Some(c) = &curve {
        amplitudes(
            key,
            w,
            h,
            &c.levels,
            &c.amplitude,
            &mut ws.sums,
            &mut ws.amp,
            threads,
        );
    }
    for level in 0..g.levels {
        cancel.check(stage)?;
        let hole = 1usize << level;
        blur_b3(&ws.a, &mut ws.next, &mut ws.rows, w, h, hole, threads);
        if measured.is_none() {
            tally.add(&ws.a, &ws.next, g, level, 0, 0, h, threads);
            if level == 0 {
                tally.add_means(key, g, 0, 0, h, threads);
                let mut c = Curve::new(tally.bins(), tally.global_flat());
                let read = c.flat.iter().map(|f| tally.sigma(0, f)).collect();
                c.set_amplitude(read);
                amplitudes(
                    key,
                    w,
                    h,
                    &c.levels,
                    &c.amplitude,
                    &mut ws.sums,
                    &mut ws.amp,
                    threads,
                );
                curve = Some(c);
            }
            if let Some(c) = curve.as_mut() {
                c.push_shape(tally.sigma(level, &c.global));
            }
        }
        // t_k(x) = factor × r_k × A(x).
        let scale = factor * curve.as_ref().map_or(0.0, |c| c.shape[level]);
        let (a, next, amp) = (&ws.a, &ws.next, &ws.amp);
        par::for_each_run(plane, 1, threads, |first, run| {
            let an = a[first..].iter().zip(next[first..].iter());
            for (acc, ((&a, &next), &amp)) in run.iter_mut().zip(an.zip(amp[first..].iter())) {
                let t = scale * amp;
                *acc += garrote(a - next, t * t);
            }
        });
        std::mem::swap(&mut ws.a, &mut ws.next);
    }
    // The residual approximation.
    let a = &ws.a;
    par::for_each_run(plane, 1, threads, |first, run| {
        for (acc, &a) in run.iter_mut().zip(a[first..].iter()) {
            *acc += a;
        }
    });
    Ok(curve.unwrap_or_else(|| Curve::new(Vec::new(), Vec::new())))
}

/// The non-negative garrote: `d × max(1 − t²/d², 0)`. Zero up to the
/// threshold like a soft threshold, but the shrinkage fades as `t²/d`, so a
/// strong coefficient — real structure — is left almost exactly alone rather
/// than moved by `t` as soft thresholding would.
#[inline]
fn garrote(d: f32, t2: f32) -> f32 {
    let d2 = d * d;
    if d2 > t2 { d - t2 / d } else { 0.0 }
}

/// The noise level of a plane from its finest band `d = a − b`: the median
/// absolute value of `d` inside each `TILE × TILE` tile, and the
/// `TILE_PERCENTILE`-th percentile of those tile medians. A tile that holds
/// only noise measures the noise; a tile with texture measures more, and the
/// low percentile ignores it. Tiles are clipped to the frame, and ones with
/// fewer than `MIN_TILE_SAMPLES` samples are left out; a plane too small to
/// have any is measured as one tile.
///
/// Rows of tiles are measured on their own threads; the percentile is of the
/// same set of medians whatever the split. With `counted`, a tile none of
/// whose samples is flagged is left out too.
fn noise_median(
    a: &[f32],
    b: &[f32],
    w: usize,
    h: usize,
    counted: Option<&[bool]>,
    threads: usize,
) -> f32 {
    let takes_part = |x0: usize, y0: usize, x1: usize, y1: usize| match counted {
        None => true,
        Some(flags) => (y0..y1).any(|y| flags[y * w + x0..y * w + x1].iter().any(|&f| f)),
    };
    let tile_median = |x0: usize, y0: usize, x1: usize, y1: usize, scratch: &mut Vec<f32>| {
        scratch.clear();
        for y in y0..y1 {
            let row = y * w;
            for x in x0..x1 {
                scratch.push((a[row + x] - b[row + x]).abs());
            }
        }
        if scratch.is_empty() {
            return None;
        }
        let mid = (scratch.len() - 1) / 2;
        let (_, m, _) = scratch.select_nth_unstable_by(mid, f32::total_cmp);
        Some(*m)
    };
    let tile_rows = h.div_ceil(TILE);
    let mut medians: Vec<f32> = par::map_ranges_min(
        tile_rows,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut scratch = Vec::with_capacity(TILE * TILE);
            let mut out = Vec::new();
            for ty in first..first + count {
                let y0 = ty * TILE;
                for x0 in (0..w).step_by(TILE) {
                    let (x1, y1) = ((x0 + TILE).min(w), (y0 + TILE).min(h));
                    if (x1 - x0) * (y1 - y0) < MIN_TILE_SAMPLES || !takes_part(x0, y0, x1, y1) {
                        continue;
                    }
                    if let Some(m) = tile_median(x0, y0, x1, y1, &mut scratch) {
                        out.push(m);
                    }
                }
            }
            out
        },
    )
    .into_iter()
    .flatten()
    .collect();
    if medians.is_empty() {
        return tile_median(0, 0, w, h, &mut Vec::new()).unwrap_or(0.0);
    }
    let k = ((medians.len() - 1) * TILE_PERCENTILE) / 100;
    let (_, m, _) = medians.select_nth_unstable_by(k, f32::total_cmp);
    *m * TILE_PERCENTILE_BIAS
}

/// Mirror an index into `0..len` (`-1 → 1`, `len → len − 2`), for any
/// distance.
#[inline]
fn reflect(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut r = i.rem_euclid(period);
    if r >= len as isize {
        r = period - r;
    }
    r as usize
}

/// `dst = src ⊛ B3` with the taps `hole` apart, separably: rows from `src`
/// into `rows`, then columns from `rows` into `dst`. Both passes are cut into
/// runs of whole output rows on `threads` scoped threads; every output sample
/// is the same five-tap sum whoever computes it.
fn blur_b3(
    src: &[f32],
    dst: &mut [f32],
    rows: &mut [f32],
    w: usize,
    h: usize,
    hole: usize,
    threads: usize,
) {
    let min = par::min_rows(w);
    // Rows.
    par::for_each_run_min(
        rows,
        w.max(1),
        min,
        &crate::par::Threads::Scoped(threads as u32),
        |first, out| {
            for (r, d) in out.chunks_exact_mut(w.max(1)).enumerate() {
                let y = first + r;
                let s = &src[y * w..(y + 1) * w];
                let inner = 2 * hole;
                for x in 0..w {
                    if x >= inner && x + inner < w {
                        d[x] = B3[0] * s[x - inner]
                            + B3[1] * s[x - hole]
                            + B3[2] * s[x]
                            + B3[3] * s[x + hole]
                            + B3[4] * s[x + inner];
                    } else {
                        let mut acc = 0.0;
                        for (j, k) in B3.iter().enumerate() {
                            let xi = x as isize + (j as isize - 2) * hole as isize;
                            acc += k * s[reflect(xi, w)];
                        }
                        d[x] = acc;
                    }
                }
            }
        },
    );

    // Columns, reading the row-blurred plane.
    let rows: &[f32] = rows;
    par::for_each_run_min(
        dst,
        w.max(1),
        min,
        &crate::par::Threads::Scoped(threads as u32),
        |first, out| {
            let hi = hole as isize;
            for (r, d) in out.chunks_exact_mut(w.max(1)).enumerate() {
                let y = (first + r) as isize;
                let fetch = |i: isize| -> &[f32] {
                    let r = reflect(i, h);
                    &rows[r * w..(r + 1) * w]
                };
                let taps = [
                    fetch(y - 2 * hi),
                    fetch(y - hi),
                    fetch(y),
                    fetch(y + hi),
                    fetch(y + 2 * hi),
                ];
                for x in 0..w {
                    d[x] = B3[0] * taps[0][x]
                        + B3[1] * taps[1][x]
                        + B3[2] * taps[2][x]
                        + B3[3] * taps[3][x]
                        + B3[4] * taps[4][x];
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic Gaussian source (Box–Muller over an LCG).
    struct Noise(u64);
    impl Noise {
        fn uniform(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
        }
        fn gaussian(&mut self) -> f32 {
            let u1 = self.uniform().max(1e-7);
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    /// Band `level`'s σ as thresholded, the bins' mean amplitude times the
    /// shape.
    fn across_bins(c: &Curve, level: usize) -> f32 {
        c.amplitude.iter().sum::<f32>() / c.amplitude.len() as f32 * c.shape[level]
    }

    fn std_dev(v: &[f32]) -> f32 {
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        (v.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
    }

    #[test]
    fn the_band_gains_are_what_white_noise_measures() {
        let (w, h) = (512, 512);
        let mut rng = Noise(7);
        let mut a: Vec<f32> = (0..w * h).map(|_| rng.gaussian()).collect();
        let mut ws = Workspace::new(w, h);
        for (level, &gain) in Denoise::BAND_GAIN.iter().enumerate() {
            blur_b3(&a, &mut ws.next, &mut ws.rows, w, h, 1 << level, 3);
            // Measure away from the mirrored edges.
            let margin = 4 << level;
            let mut band = Vec::new();
            for y in margin..h - margin {
                for x in margin..w - margin {
                    band.push(a[y * w + x] - ws.next[y * w + x]);
                }
            }
            let measured = std_dev(&band);
            // Coarse bands have few independent samples even on 512², so the
            // bound is loose; the constants themselves are exact to four
            // places (computed from the equivalent filter).
            assert!(
                (measured - gain).abs() / gain < 0.10,
                "level {level}: measured {measured}, stated {gain}"
            );
            a.copy_from_slice(&ws.next);
        }
    }

    #[test]
    fn noise_sigma_measures_white_noise_at_its_named_sigma() {
        // Pure white noise of known σ: the estimate must land on it. The
        // 10th percentile of tile medians sits ~4.7 % low by construction
        // (a 1024-sample median scatters ~3.6 %), which the estimator
        // corrects; partial edge tiles scatter more, hence 3 %.
        for (w, h, sigma) in [
            (1024usize, 1024usize, 0.05f32),
            (500, 333, 0.2),
            (1024, 1024, 0.01),
        ] {
            let mut rng = Noise(11);
            let plane: Vec<f32> = (0..w * h).map(|_| 0.4 + sigma * rng.gaussian()).collect();
            for threads in [1usize, 7] {
                let got = noise_sigma(&plane, w, h, None, threads);
                assert!(
                    (got - sigma).abs() / sigma < 0.03,
                    "{w}x{h} σ={sigma} threads={threads}: measured {got}"
                );
            }
        }
    }

    #[test]
    fn the_blur_is_the_identity_on_a_constant_and_preserves_a_mean() {
        let (w, h) = (37, 23);
        let a = vec![0.25f32; w * h];
        let mut ws = Workspace::new(w, h);
        blur_b3(&a, &mut ws.next, &mut ws.rows, w, h, 4, 2);
        assert!(ws.next.iter().all(|&v| (v - 0.25).abs() < 1e-6));
        // A ramp is preserved in the interior (B3 reproduces linear functions).
        let ramp: Vec<f32> = (0..w * h).map(|i| (i % w) as f32 / w as f32).collect();
        blur_b3(&ramp, &mut ws.next, &mut ws.rows, w, h, 2, 1);
        for y in 0..h {
            for x in 4..w - 4 {
                assert!((ws.next[y * w + x] - ramp[y * w + x]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn a_frame_denoised_in_bands_is_the_frame_denoised_whole_bit_for_bit() {
        let (w, h) = (97, 700);
        let mut rng = Noise(21);
        for ch in [1usize, 3] {
            let frame: Vec<f32> = (0..w * h * ch)
                .map(|i| {
                    let (x, y) = ((i / ch) % w, (i / ch) / w);
                    0.3 + 0.2 * ((x as f32 * 0.07).sin() * (y as f32 * 0.05).cos())
                        + 0.04 * rng.gaussian()
                })
                .collect();
            for d in [
                Denoise {
                    luminance: 0.7,
                    luminance_detail: 0.4,
                    colour: 0.9,
                    colour_detail: 0.6,
                    reach: 0.25,
                },
                Denoise {
                    luminance: 0.0,
                    luminance_detail: 0.5,
                    colour: 1.0,
                    colour_detail: 0.5,
                    reach: 0.25,
                },
            ] {
                let luma = [0.2627, 0.6780, 0.0593];
                let mut whole = frame.clone();
                let a = {
                    let mut f = Slice {
                        buf: &mut whole,
                        row: w * ch,
                    };
                    let l = levels(d.reach, w, h);
                    apply_banded(
                        &mut f,
                        ch,
                        w,
                        h,
                        &d,
                        l,
                        luma,
                        None,
                        3,
                        h,
                        Cancel::NONE,
                        "grade",
                    )
                    .unwrap()
                };
                // Bands of 64 rows (a multiple of the tile), so three of
                // them hold every row with no band reading another's result.
                let mut banded = frame.clone();
                let b = {
                    let mut f = Slice {
                        buf: &mut banded,
                        row: w * ch,
                    };
                    let l = levels(d.reach, w, h);
                    apply_banded(
                        &mut f,
                        ch,
                        w,
                        h,
                        &d,
                        l,
                        luma,
                        None,
                        5,
                        64,
                        Cancel::NONE,
                        "grade",
                    )
                    .unwrap()
                };
                assert_eq!(a.luma, b.luma, "{ch} channel(s)");
                assert_eq!(a.chroma, b.chroma, "{ch} channel(s)");
                assert!(
                    whole
                        .iter()
                        .zip(&banded)
                        .all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{ch} channel(s), {d:?}"
                );
                if ch == 3 || d.luminance > 0.0 {
                    assert!(whole != frame, "the frame was denoised");
                }
            }
        }
    }

    #[test]
    fn reflection_mirrors_without_repeating_the_edge() {
        assert_eq!(reflect(-1, 10), 1);
        assert_eq!(reflect(-2, 10), 2);
        assert_eq!(reflect(10, 10), 8);
        assert_eq!(reflect(11, 10), 7);
        assert_eq!(reflect(-40, 3), 0);
        assert_eq!(reflect(5, 1), 0);
        assert_eq!(reflect(3, 2), 1);
    }

    #[test]
    fn the_noise_estimate_is_the_noise_that_was_added() {
        let (w, h) = (200, 150);
        let mut rng = Noise(3);
        let sigma = 0.05f32;
        // A step image so there is real structure to be robust against.
        let mut plane: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.3 } else { 0.7 } + sigma * rng.gaussian())
            .collect();
        let mut ws = Workspace::new(w, h);
        let curve = denoise_plane(&mut plane, w, h, 0.5, 0.25, &mut ws, 4);
        // The finest band holds white noise of σ at its gain, in every bin.
        let white = across_bins(&curve, 0) / Denoise::BAND_GAIN[0];
        assert!(
            (white - sigma).abs() / sigma < 0.1,
            "measured {white}, added {sigma}"
        );
    }

    /// Every band's σ against the band's own standard deviation on a frame
    /// that is only noise: white noise, and the same noise correlated by a
    /// `[1 2 1] / 4` blur (as a demosaic correlates it), whose coarse bands
    /// hold more noise than the finest band's white-noise gain says.
    #[test]
    fn every_band_measures_its_own_noise_white_or_correlated() {
        let (w, h) = (640, 640);
        let mut rng = Noise(17);
        let white: Vec<f32> = (0..w * h).map(|_| 0.05 * rng.gaussian()).collect();
        let mut correlated = white.clone();
        let k = [0.25f32, 0.5, 0.25];
        for pass in 0..2 {
            let src = correlated.clone();
            for y in 0..h {
                for x in 0..w {
                    let at = |i: isize| {
                        let (xi, yi) = if pass == 0 {
                            (i, y as isize)
                        } else {
                            (x as isize, i)
                        };
                        src[reflect(yi, h) * w + reflect(xi, w)]
                    };
                    let c = if pass == 0 { x as isize } else { y as isize };
                    correlated[y * w + x] = k[0] * at(c - 1) + k[1] * at(c) + k[2] * at(c + 1);
                }
            }
        }
        let reach = 0.05; // 32 px of 640: five levels
        assert_eq!(levels(reach, w, h), 5);
        let mut ratios = Vec::new();
        for (name, plane) in [("white", white), ("correlated", correlated)] {
            // The truth: each band's standard deviation away from the edges.
            let mut a = plane.clone();
            let mut ws = Workspace::new(w, h);
            let mut truth = Vec::new();
            for level in 0..5 {
                blur_b3(&a, &mut ws.next, &mut ws.rows, w, h, 1 << level, 3);
                let m = 4 << level;
                let band: Vec<f32> = (m..h - m)
                    .flat_map(|y| (m..w - m).map(move |x| (y, x)))
                    .map(|(y, x)| a[y * w + x] - ws.next[y * w + x])
                    .collect();
                truth.push(std_dev(&band));
                a.copy_from_slice(&ws.next);
            }
            let mut p = plane.clone();
            let curve = denoise_plane(&mut p, w, h, 0.5, reach, &mut ws, 4);
            // The noise is the same at every level of the signal: the bins'
            // mean is the plane's.
            let measured: Vec<f32> = (0..5).map(|k| across_bins(&curve, k)).collect();
            for (level, (m, t)) in measured.iter().zip(&truth).enumerate() {
                // A coarse band has few independent samples per tile; the
                // bound widens with it.
                let tol = if level < 3 { 0.10 } else { 0.20 };
                assert!(
                    (m - t).abs() / t < tol,
                    "{name}, band {level}: measured {m}, the band's σ {t}"
                );
            }
            ratios.push(measured[2] / measured[0]);
        }
        // The point of measuring per band: correlated noise is coarser.
        assert!(ratios[1] > 1.5 * ratios[0], "band 2 / band 0: {ratios:?}");
    }

    /// Slow shading inside the flat tiles (a vignette, a sky's ramp) lifts
    /// a coarse band's reading above the finer band's; the cap thresholds it
    /// at the finer band's instead, so the shading is not taken for noise.
    #[test]
    fn slow_shading_lifts_a_coarse_band_and_the_cap_holds_it() {
        let (w, h) = (512, 512);
        let mut rng = Noise(31);
        let tau = 2.0 * std::f32::consts::PI;
        let shading = |x: usize, y: usize| {
            0.05 * (tau * x as f32 / 384.0).cos() * (tau * y as f32 / 384.0).cos()
        };
        let noisy: Vec<f32> = (0..w * h)
            .map(|i| 0.4 + shading(i % w, i / w) + 0.02 * rng.gaussian())
            .collect();
        let reach = 0.12; // 61 px of 512: five levels
        let mut ws = Workspace::new(w, h);
        let mut plane = noisy.clone();
        let curve = denoise_plane(&mut plane, w, h, 0.5, reach, &mut ws, 3);
        assert_eq!(curve.shape.len(), 5);
        // White noise puts half as much in band 4 as in band 3 (0.0204 /
        // 0.0412); the flattest tiles reading more there is the shading.
        assert!(
            curve.shape_read[4] > curve.shape_read[3],
            "the shading lifts band 4: {:?}",
            curve.shape_read
        );
        assert!(curve.shape[4] <= curve.shape[3], "{:?}", curve.shape);
        // How much of the shading is left: its projection on the cosine.
        let kept = |plane: &[f32]| {
            let (mut num, mut den) = (0.0f64, 0.0f64);
            for y in 0..h {
                for x in 0..w {
                    let c = f64::from(shading(x, y));
                    num += f64::from(plane[y * w + x] - 0.4) * c;
                    den += c * c;
                }
            }
            num / den
        };
        // The same measured curve with the cap and the guard taken off: the
        // bands thresholded at what they read.
        let uncapped = Curve {
            shape: curve.shape_read.clone(),
            ..curve.clone()
        };
        let key = noisy.clone();
        let mut bare = noisy.clone();
        let g = Geometry { w, h, levels: 5 };
        denoise_plane_at(
            &mut bare,
            &key,
            (g, 0, h),
            0.5,
            Some(&uncapped),
            &mut ws,
            3,
            Cancel::NONE,
            "grade",
        )
        .unwrap();
        let (with_cap, without) = (kept(&plane), kept(&bare));
        println!("the shading kept: {with_cap:.3} with the cap, {without:.3} without");
        assert!(
            with_cap > without,
            "the cap kept {with_cap:.3} of the shading, without it {without:.3}"
        );
    }

    /// Noise that grows with the signal, `σ² = a v + b` (shot and read
    /// noise) on a ramp: every bin reads the noise at its own level, and the
    /// dark and bright ends are denoised alike — a single σ, read where the
    /// frame is flattest, would leave the bright end noisy (Pass 94c).
    #[test]
    fn noise_that_grows_with_the_signal_is_read_and_removed_per_brightness() {
        let (w, h) = (1024, 256);
        let mut rng = Noise(37);
        let (a, b) = (0.0004f32, 0.00001f32);
        let sigma = |v: f32| (a * v + b).sqrt();
        let ramp = |x: usize| 0.05 + 0.75 * x as f32 / (w - 1) as f32;
        let clean: Vec<f32> = (0..w * h).map(|i| ramp(i % w)).collect();
        let mut plane: Vec<f32> = clean
            .iter()
            .map(|&v| v + sigma(v) * rng.gaussian())
            .collect();
        let noisy = plane.clone();
        let mut ws = Workspace::new(w, h);
        let curve = denoise_plane(&mut plane, w, h, 0.5, 0.12, &mut ws, 4);
        assert_eq!(curve.levels.len(), BINS);
        for (bin, (&level, read)) in curve.levels.iter().zip(&curve.amplitude_read).enumerate() {
            let white = read / Denoise::BAND_GAIN[0];
            assert!(
                (white - sigma(level)).abs() / sigma(level) < 0.10,
                "bin {bin} at {level:.3}: read {white:.5}, σ there {:.5}",
                sigma(level)
            );
        }
        // The noise left at the dark end and at the bright end, as a share
        // of the noise there.
        let share = |x0: usize, x1: usize| {
            let (mut before, mut after) = (Vec::new(), Vec::new());
            for y in 8..h - 8 {
                for x in x0..x1 {
                    let i = y * w + x;
                    before.push(noisy[i] - clean[i]);
                    after.push(plane[i] - clean[i]);
                }
            }
            std_dev(&after) / std_dev(&before)
        };
        let (dark, bright) = (share(16, 144), share(w - 144, w - 16));
        assert!(
            dark < 0.6 && bright < 0.6 && (dark - bright).abs() < 0.1,
            "left: dark {dark:.3}, bright {bright:.3}"
        );
    }

    /// A bin whose flattest tiles still hold texture reads high; the guard
    /// holds it to 1.5 times its neighbours' and says so.
    #[test]
    fn a_textured_bin_is_held_to_its_neighbours() {
        let mut c = Curve::new(
            [0.1f32, 0.2, 0.3, 0.4]
                .iter()
                .map(|&level| Bin {
                    level,
                    tiles: 20,
                    flat: Vec::new(),
                })
                .collect(),
            Vec::new(),
        );
        c.set_amplitude(vec![0.010, 0.011, 0.040, 0.012]);
        c.push_shape(0.010);
        c.push_shape(0.006);
        c.push_shape(0.007);
        // Bin 2's neighbours read 0.0115 on average: held to 0.01725.
        assert!((c.amplitude[2] - 0.01725).abs() < 1e-6, "{:?}", c.amplitude);
        assert_eq!(c.amplitude[..2], c.amplitude_read[..2]);
        assert_eq!(c.amplitude[3], c.amplitude_read[3]);
        // The shape never rises: band 2 read 0.7, held at band 1's 0.6.
        let near = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        assert!(near(&c.shape_read, &[1.0, 0.6, 0.7]), "{:?}", c.shape_read);
        assert!(near(&c.shape, &[1.0, 0.6, 0.6]), "{:?}", c.shape);
        assert_eq!(c.shape[2], c.shape[1], "held at band 1's");
        let report = c.report();
        assert_eq!(report.bins[2].amplitude_read, 0.040);
        assert_eq!(report.bins[2].tiles, 20);
        assert_eq!(report.shape, c.shape);
    }

    #[test]
    fn the_reach_takes_the_fewest_levels_that_cover_it() {
        assert_eq!(reach_px(5), 62);
        // Playroom's preview: 62 px of 1707 is five levels, a pixel more six.
        assert_eq!(levels(62.0 / 1707.0, 2560, 1707), 5);
        assert_eq!(levels(63.0 / 1707.0, 2560, 1707), 6);
        // The same fraction on the 6000 × 4000 frame it stands for.
        assert_eq!(levels(62.0 / 1707.0, 6000, 4000), 7);
        assert_eq!(levels(0.25, 1, 1), 1);
        assert_eq!(levels(0.25, 100_000, 100_000), MAX_LEVELS);
    }

    #[test]
    fn denoising_removes_most_of_the_noise_and_keeps_the_edge() {
        let (w, h) = (200, 150);
        let mut rng = Noise(11);
        let sigma = 0.05f32;
        let clean: Vec<f32> = (0..w * h)
            .map(|i| if i % w < w / 2 { 0.3 } else { 0.7 })
            .collect();
        let mut plane: Vec<f32> = clean.iter().map(|c| c + sigma * rng.gaussian()).collect();
        let mut ws = Workspace::new(w, h);
        denoise_plane(&mut plane, w, h, 0.5, 0.25, &mut ws, 1);
        let residual: Vec<f32> = plane.iter().zip(&clean).map(|(a, b)| a - b).collect();
        // The garrote passes more of the near-threshold noise than a soft
        // threshold would, in exchange for not shrinking real structure.
        let left = std_dev(&residual[..w / 2 - 8]);
        assert!(
            left < sigma * 0.45,
            "residual noise {left} vs added {sigma}"
        );
        // The step itself is still there: means either side within a code value.
        let mean = |xs: std::ops::Range<usize>| {
            let mut s = 0.0;
            let mut c = 0.0;
            for y in 0..h {
                for x in xs.clone() {
                    s += plane[y * w + x];
                    c += 1.0;
                }
            }
            s / c
        };
        assert!((mean(10..w / 2 - 10) - 0.3).abs() < 0.004);
        assert!((mean(w / 2 + 10..w - 10) - 0.7).abs() < 0.004);
        assert!(plane[h / 2 * w + w / 2 - 1] < 0.5 && plane[h / 2 * w + w / 2] > 0.5);
    }

    /// The denoiser over a whole `w × h` frame.
    #[allow(clippy::too_many_arguments)]
    fn apply(
        buf: &mut [f32],
        ch: usize,
        (w, h): (usize, usize),
        d: &Denoise,
        luma: [f32; 3],
        threads: usize,
        cancel: Cancel,
    ) -> Result<Outcome, PixlError> {
        apply_in(
            buf,
            ch,
            (w, h),
            (w, h),
            d,
            luma,
            None,
            threads,
            cancel,
            "grade",
        )
    }

    #[test]
    fn the_same_reach_denoises_a_picture_alike_at_full_and_half_size() {
        let (w, h) = (768, 512);
        let mut rng = Noise(29);
        let luma = [0.2126, 0.7152, 0.0722];
        // A smooth scene, and per-channel noise correlated over two pixels.
        let mut full: Vec<f32> = (0..w * h * 3)
            .map(|i| {
                let (x, y) = ((i / 3) % w, (i / 3) / w);
                0.3 + 0.15 * (x as f32 / w as f32) + 0.05 * (y as f32 / h as f32)
            })
            .collect();
        let noise: Vec<f32> = (0..(w / 2 + 1) * (h / 2 + 1) * 3)
            .map(|_| 0.03 * rng.gaussian())
            .collect();
        for (i, v) in full.iter_mut().enumerate() {
            let (c, x, y) = (i % 3, (i / 3) % w, (i / 3) / w);
            *v += noise[((y / 2) * (w / 2 + 1) + x / 2) * 3 + c];
        }
        let half_of = |src: &[f32]| -> Vec<f32> {
            let (hw, hh) = (w / 2, h / 2);
            (0..hw * hh * 3)
                .map(|i| {
                    let (c, x, y) = (i % 3, (i / 3) % hw, (i / 3) / hw);
                    let at = |dx: usize, dy: usize| src[((2 * y + dy) * w + 2 * x + dx) * 3 + c];
                    0.25 * (at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1))
                })
                .collect()
        };
        // The noise a 3 × 3 box mean leaves, of luma and of chroma.
        let left = |px: &[f32], w: usize, h: usize| -> [f32; 2] {
            let mut out = [Vec::new(), Vec::new()];
            let l = |x: usize, y: usize, ch: Option<usize>| {
                let p = &px[(y * w + x) * 3..][..3];
                let y_ = luma[0] * p[0] + luma[1] * p[1] + luma[2] * p[2];
                ch.map_or(y_, |c| p[c] - y_)
            };
            for (k, ch) in [None, Some(2)].into_iter().enumerate() {
                for y in 8..h - 8 {
                    for x in 8..w - 8 {
                        let mut box_ = 0.0;
                        for dy in 0..3 {
                            for dx in 0..3 {
                                box_ += l(x + dx - 1, y + dy - 1, ch);
                            }
                        }
                        out[k].push(l(x, y, ch) - box_ / 9.0);
                    }
                }
            }
            [std_dev(&out[0]), std_dev(&out[1])]
        };
        let d = Denoise {
            luminance: 0.8,
            luminance_detail: 0.5,
            colour: 0.8,
            colour_detail: 0.5,
            reach: 0.06,
        };
        let mut half = half_of(&full);
        let before = left(&half, w / 2, h / 2);
        let a = apply(&mut full, 3, (w, h), &d, luma, 4, Cancel::NONE).unwrap();
        let b = apply(&mut half, 3, (w / 2, h / 2), &d, luma, 4, Cancel::NONE).unwrap();
        assert_eq!((a.levels, b.levels), (5, 4));
        let (big, small) = (
            left(&half_of(&full), w / 2, h / 2),
            left(&half, w / 2, h / 2),
        );
        for k in 0..2 {
            assert!(
                small[k] < 0.6 * before[k],
                "denoised: {small:?} from {before:?}"
            );
            assert!(
                (big[k] - small[k]).abs() / small[k] < 0.25,
                "{}: full size then down {}, half size {}",
                ["luma", "chroma"][k],
                big[k],
                small[k]
            );
        }
    }

    #[test]
    fn luminance_only_keeps_chroma_and_colour_only_keeps_luminance() {
        let (w, h) = (64, 48);
        let mut rng = Noise(5);
        let luma = [0.2627, 0.6780, 0.0593];
        let src: Vec<f32> = (0..w * h * 3)
            .map(|i| 0.4 + 0.1 * (i % 3) as f32 + 0.03 * rng.gaussian())
            .collect();
        let l_of = |px: &[f32]| luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
        let only = |luminance, colour| Denoise {
            luminance,
            luminance_detail: 0.5,
            colour,
            colour_detail: 0.5,
            reach: 0.25,
        };

        let mut a = src.clone();
        apply(&mut a, 3, (w, h), &only(1.0, 0.0), luma, 1, Cancel::NONE).unwrap();
        let mut moved = false;
        for (p, q) in a.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
            let (lp, lq) = (l_of(p), l_of(q));
            moved |= (lp - lq).abs() > 1e-4;
            for i in 0..3 {
                assert!(((p[i] - lp) - (q[i] - lq)).abs() < 1e-5, "chroma moved");
            }
        }
        assert!(moved, "luminance denoise did nothing");

        let mut b = src.clone();
        let out = apply(&mut b, 3, (w, h), &only(0.0, 1.0), luma, 1, Cancel::NONE).unwrap();
        assert!(out.luma.is_none() && out.chroma.is_some());
        let mut moved = false;
        for (p, q) in b.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
            assert!((l_of(p) - l_of(q)).abs() < 1e-5, "luminance moved");
            moved |= (p[0] - q[0]).abs() > 1e-4;
        }
        assert!(moved, "colour denoise did nothing");
    }

    #[test]
    fn a_tiny_image_and_a_key_of_1e12_survive_every_level() {
        // Pass 98 C8: 289 keys of 1e12 · 2^20 overflowed the i64 sums.
        let huge: Vec<f32> = (0..40 * 40)
            .map(|i| 1e12 * (1.0 + 0.01 * ((i * 7919) % 13) as f32))
            .collect();
        let tiny = [(1, 1), (3, 2), (2, 7), (5, 5)].map(|(w, h)| {
            let ramp = (0..w * h).map(|i| i as f32 * 0.1).collect();
            ((w, h), 0.25, ramp)
        });
        for ((w, h), reach, mut buf) in tiny.into_iter().chain([((40, 40), 0.1, huge)]) {
            let d = Denoise {
                luminance: 1.0,
                luminance_detail: 0.5,
                colour: 0.0,
                colour_detail: 0.0,
                reach,
            };
            let out = apply(&mut buf, 1, (w, h), &d, [1.0, 0.0, 0.0], 2, Cancel::NONE).unwrap();
            assert!(out.luma.is_some(), "{w}×{h}");
            assert!(buf.iter().all(|v| v.is_finite()), "{w}×{h}");
        }
    }

    #[test]
    fn a_cancelled_denoise_stops_by_its_stage_and_an_open_token_changes_nothing() {
        let (w, h) = (97, 700);
        let mut rng = Noise(5);
        let src: Vec<f32> = (0..w * h * 3)
            .map(|_| 0.4 + 0.05 * rng.gaussian())
            .collect();
        let d = Denoise {
            luminance: 0.8,
            luminance_detail: 0.4,
            colour: 0.6,
            colour_detail: 0.5,
            reach: 0.25,
        };
        let luma = [0.2126, 0.7152, 0.0722];
        let token = crate::cancel::CancelToken::new();
        let watched = Cancel::of(Some(&token));
        // Whole, and in bands (a frame taller than one band and its reach).
        for band in [h, 64] {
            let run = |cancel: Cancel| {
                let mut buf = src.clone();
                let mut f = Slice {
                    buf: &mut buf,
                    row: w * 3,
                };
                let l = levels(d.reach, w, h);
                apply_banded(
                    &mut f, 3, w, h, &d, l, luma, None, 3, band, cancel, "decode",
                )
                .map(|_| buf)
            };
            assert_eq!(
                run(watched).unwrap(),
                run(Cancel::NONE).unwrap(),
                "band {band}"
            );
        }
        token.cancel();
        assert_eq!(
            apply(&mut src.clone(), 3, (w, h), &d, luma, 3, watched).map(|_| ()),
            Err(PixlError::Cancelled {
                stage: "grade".into()
            })
        );
    }
}
