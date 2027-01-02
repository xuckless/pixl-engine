//! Resampling through an inverse map: every output pixel names the point of
//! the picture it shows, per colour channel, and a kernel is placed there.
//!
//! This is the sampler straighten has always used (the geometry is written
//! out on [`crate::framing::Framing`]), taken out of `framing` so a lens
//! correction can use it too, and generalised twice:
//!
//! * **A position per channel.** Lateral chromatic aberration reads red and
//!   blue from slightly different places than green. Each colour channel is
//!   sampled at its own point, with its own taps. With alpha, colour is
//!   premultiplied before the warp; each channel gathers `(C·α, α)` at its
//!   own point and is divided by the alpha *it* gathered, so a channel never
//!   mixes two positions' coverage. The output's alpha is green's (the only
//!   channel's, for grey).
//! * **Taps widened where the map shrinks.** A point interpolator placed on a
//!   map that squeezes the picture (the far edge of a keystone, the rim of a
//!   pincushion correction) skips source pixels and aliases. Per source axis
//!   the map's local minification is `f = ‖∇p‖` — how far the source point
//!   moves along that axis for one output pixel, over both output axes — and
//!   where `f > 1 + 10⁻⁶` the kernel is stretched by `f`: taps reach
//!   `⌈support × f⌉` pixels either side and weigh `K(d / f)`, normalised to
//!   sum to 1. At `f ≤ 1 + 10⁻⁶` the taps are exactly the unstretched ones,
//!   bit for bit, so a rotation alone (for which `f` is 1) samples exactly as
//!   it always has. `Nearest` is never widened: it is a point sample by name.
//!
//! **One axis to one axis.** Where each source axis moves along one output
//! axis alone (scales, shifts, flips and quarter turns), the taps and weights
//! are made once a column and once a row ([`warp_axes`]): the same sums in the
//! same order, so the same bits.
//!
//! Every output pixel is computed from its own taps alone, so the result is
//! the same whatever the thread count, and whatever rectangle of the output
//! is asked for: a region of a warp is the full warp cut, sample for sample.

use crate::color::mask::MaskBounds;
use crate::par;
use crate::request::Resampler;

/// Where one output pixel reads: a picture point per colour channel (in
/// canvas pixels, pixel `k`'s centre at `k + ½`), and the local minification
/// along each source axis that widens the kernel, per channel — channels
/// read different points and squeeze differently (a lens's red plane is
/// not green's), so one shared scale widened the wrong channels by green's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Sample {
    /// Only the first `ch` entries are read.
    pub at: [(f64, f64); 3],
    /// Only the first `ch` entries are read.
    pub scale: [(f64, f64); 3],
}

/// The buffer a warp reads: `colour` (premultiplied by `alpha` when there is
/// one) and `alpha`, covering `rect` of a canvas of `canvas` pixels. Taps are
/// clamped to the canvas's edges, then read from the buffer.
pub(crate) struct WarpSource<'a> {
    pub colour: &'a [f32],
    pub alpha: Option<&'a [f32]>,
    /// Colour channels: 1 or 3.
    pub ch: usize,
    pub rect: MaskBounds,
    pub canvas: (u32, u32),
}

/// How many pixels either side of the sample point a kernel reaches, or
/// `None` for `Nearest` (a point sample) — `Ai` is no kernel and is refused
/// by the callers first.
pub(crate) fn support_of(kernel: Resampler) -> Option<usize> {
    match kernel {
        Resampler::Nearest | Resampler::Ai => None,
        Resampler::Bilinear => Some(1),
        Resampler::CatmullRom => Some(2),
        Resampler::Lanczos3 => Some(3),
    }
}

/// The widening no warp goes past: a map that shrinks the picture more than
/// this is refused by the caller, naming its field.
pub(crate) const MAX_MINIFICATION: f64 = 8.0;

/// Below this, a kernel is not widened (see the module documentation).
const WIDEN_ABOVE: f64 = 1.0 + 1e-6;

/// The source pixel range a sample at `p` (canvas pixels) reads along an
/// axis of `len` pixels, widened by `factor`, clamped to the canvas: the
/// first and last index. What a caller sizes a source rectangle with.
pub(crate) fn tap_span(p: f64, kernel: Resampler, factor: f64, len: u32) -> (u32, u32) {
    let last = len as i64 - 1;
    let s = p - 0.5;
    let (lo, hi) = match support_of(kernel) {
        None => {
            let k = p.floor() as i64;
            (k, k)
        }
        Some(support) => {
            let reach = reach(support, factor);
            let base = s.floor() as i64;
            (base - reach + 1, base + reach)
        }
    };
    (lo.clamp(0, last) as u32, hi.clamp(0, last) as u32)
}

/// Taps either side for a kernel of `support`, widened by `factor`.
fn reach(support: usize, factor: f64) -> i64 {
    if factor <= WIDEN_ABOVE {
        support as i64
    } else {
        (support as f64 * factor.min(MAX_MINIFICATION)).ceil() as i64
    }
}

/// One axis of a kernel placed at an arbitrary position: which pixels it
/// reads (clamped to the picture) and with what weights (summing to 1).
#[derive(Default)]
pub(crate) struct Taps {
    pub(crate) n: usize,
    pub(crate) index: [usize; 6],
    pub(crate) weight: [f32; 6],
}

impl Taps {
    /// The taps for sample position `s` (in pixel indices: pixel `k`'s
    /// centre is at `k`) on an axis of `len` pixels, for a kernel reaching
    /// `support` pixels either side: indices `floor(s) − support + 1 ..=
    /// floor(s) + support`.
    pub(crate) fn fill(&mut self, s: f64, support: usize, len: usize, kernel: Resampler) {
        let base = s.floor();
        let first = base as i64 - support as i64 + 1;
        self.n = 2 * support;
        let mut weights = match kernel {
            Resampler::Lanczos3 => lanczos3_weights(s - base),
            _ => [0f64; 6],
        };
        let mut sum = 0f64;
        for (t, w) in weights[..self.n].iter_mut().enumerate() {
            let pos = first + t as i64;
            if kernel != Resampler::Lanczos3 {
                *w = kernel_weight(kernel, s - pos as f64);
            }
            sum += *w;
            self.index[t] = pos.clamp(0, len as i64 - 1) as usize;
        }
        for (t, &w) in weights[..self.n].iter().enumerate() {
            self.weight[t] = if sum != 0.0 { (w / sum) as f32 } else { 0.0 };
        }
    }
}

/// One axis's taps, possibly widened: [`Taps`] exactly at `factor ≤ 1 +
/// 10⁻⁶`, the stretched kernel above it. Reused across a run's pixels.
#[derive(Default)]
struct AxisTaps {
    index: Vec<usize>,
    weight: Vec<f32>,
    unit: Taps,
    /// The widened kernel's weights before they are normalised; kept so a
    /// run allocates it once.
    raw: Vec<f64>,
}

impl AxisTaps {
    fn fill(&mut self, s: f64, support: usize, factor: f64, len: usize, kernel: Resampler) {
        self.index.clear();
        self.weight.clear();
        if factor <= WIDEN_ABOVE {
            self.unit.fill(s, support, len, kernel);
            self.index
                .extend_from_slice(&self.unit.index[..self.unit.n]);
            self.weight
                .extend_from_slice(&self.unit.weight[..self.unit.n]);
            return;
        }
        let f = factor.min(MAX_MINIFICATION);
        let reach = reach(support, f);
        let first = s.floor() as i64 - reach + 1;
        self.raw.clear();
        let mut sum = 0f64;
        for t in 0..2 * reach {
            let pos = first + t;
            let w = kernel_weight(kernel, (s - pos as f64) / f);
            sum += w;
            self.raw.push(w);
            self.index.push(pos.clamp(0, len as i64 - 1) as usize);
        }
        self.weight.extend(
            self.raw
                .iter()
                .map(|&w| if sum != 0.0 { (w / sum) as f32 } else { 0.0 }),
        );
    }
}

/// Lanczos3's six weights for a sample `f` (`0 ≤ f < 1`) past the tap at
/// index 2, i.e. at distances `x_t = f + 2 − t`: the formula of
/// [`kernel_weight`], with the six sines taken from three by angle addition
/// (`sin π x_t = (−1)^t sin π f`, and `sin(π x_t / 3)` from `sin`/`cos` of
/// `π f / 3` and the constants of `k π / 3`). A rotation evaluates this
/// twice per output pixel, so the trigonometry is most of its cost.
pub(crate) fn lanczos3_weights(f: f64) -> [f64; 6] {
    use std::f64::consts::PI;
    let (a, b, c) = ((PI * f).sin(), (PI * f / 3.0).sin(), (PI * f / 3.0).cos());
    let half_root3 = 3f64.sqrt() / 2.0;
    // cos and sin of (2 − t)·π/3 for t = 0..=5.
    const COS: [f64; 6] = [-0.5, 0.5, 1.0, 0.5, -0.5, -1.0];
    let sin = [half_root3, half_root3, 0.0, -half_root3, -half_root3, 0.0];
    let mut w = [0f64; 6];
    for (t, w) in w.iter_mut().enumerate() {
        let x = f + 2.0 - t as f64;
        if x.abs() < 1e-12 {
            *w = 1.0;
            continue;
        }
        let sin_pi_x = if t.is_multiple_of(2) { a } else { -a };
        let sin_pi_x_3 = b * COS[t] + c * sin[t];
        *w = 3.0 * sin_pi_x * sin_pi_x_3 / (PI * PI * x * x);
    }
    w
}

/// The kernel's weight at distance `x` from the sample position.
pub(crate) fn kernel_weight(kernel: Resampler, x: f64) -> f64 {
    let x = x.abs();
    match kernel {
        Resampler::Bilinear => (1.0 - x).max(0.0),
        Resampler::CatmullRom => {
            // Keys' cubic with a = −½.
            if x < 1.0 {
                1.5 * x * x * x - 2.5 * x * x + 1.0
            } else if x < 2.0 {
                -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0
            } else {
                0.0
            }
        }
        Resampler::Lanczos3 => {
            if x < 1e-12 {
                1.0
            } else if x < 3.0 {
                let px = std::f64::consts::PI * x;
                3.0 * px.sin() * (px / 3.0).sin() / (px * px)
            } else {
                0.0
            }
        }
        // Nearest never reaches here, and Ai is refused before it could.
        Resampler::Nearest | Resampler::Ai => 0.0,
    }
}

/// One sample's taps on both axes, reused across a run.
#[derive(Default)]
struct Placed {
    xs: AxisTaps,
    ys: AxisTaps,
    /// `xs.index` as columns of the source buffer.
    columns: Vec<usize>,
}

impl Placed {
    fn place(
        &mut self,
        (px, py): (f64, f64),
        scale: (f64, f64),
        support: usize,
        kernel: Resampler,
        (cw, ch): (usize, usize),
    ) {
        self.xs.fill(px - 0.5, support, scale.0, cw, kernel);
        self.ys.fill(py - 0.5, support, scale.1, ch, kernel);
    }
}

/// The kernel at one sample: the per-pixel body of [`warp`], for callers
/// that sample scattered points rather than a grid (a rasteriser's texture
/// fetch). Keeps its taps between samples; each answer is what it would be
/// alone.
pub(crate) struct PointSampler {
    placed: Placed,
    kernel: Resampler,
    support: Option<usize>,
}

impl PointSampler {
    pub(crate) fn new(kernel: Resampler) -> PointSampler {
        PointSampler {
            placed: Placed::default(),
            kernel,
            support: support_of(kernel),
        }
    }

    /// Sample `src` where `s` says into `px`: `src.ch` colour samples
    /// (straight, no longer premultiplied) and then, when the source has
    /// alpha, the alpha.
    pub(crate) fn sample(&mut self, src: &WarpSource, s: &Sample, px: &mut [f32]) {
        let (kernel, placed) = (self.kernel, &mut self.placed);
        let ch = src.ch;
        let has_alpha = src.alpha.is_some();
        let (cw, chh) = (src.canvas.0 as usize, src.canvas.1 as usize);
        let (rx, ry) = (src.rect.x as usize, src.rect.y as usize);
        let (rw, rh) = (src.rect.width as usize, src.rect.height as usize);
        // A canvas index → an index into the buffer. A tap outside the
        // rectangle would be a caller's bug; it is held to the rectangle's
        // edge rather than read out of bounds.
        let local = move |ix: usize, iy: usize| -> usize {
            debug_assert!(ix >= rx && ix < rx + rw && iy >= ry && iy < ry + rh);
            let x = ix.saturating_sub(rx).min(rw - 1);
            let y = iy.saturating_sub(ry).min(rh - 1);
            y * rw + x
        };
        let green = if ch == 3 { 1 } else { 0 };
        let Some(support) = self.support else {
            // Nearest: the pixel containing each channel's point.
            for c in 0..ch {
                let (x, y) = s.at[c];
                let ix = (x.floor().max(0.0) as usize).min(cw - 1);
                let iy = (y.floor().max(0.0) as usize).min(chh - 1);
                let at = local(ix, iy);
                px[c] = src.colour[at * ch + c];
                if let Some(a) = src.alpha {
                    let alpha = a[at];
                    if c == green {
                        px[ch] = alpha;
                    }
                    if alpha > f32::EPSILON {
                        px[c] /= alpha;
                    }
                }
            }
            return;
        };
        // Channels that read the same point share one set of taps.
        let shared = (1..ch).all(|c| {
            s.at[c].0.to_bits() == s.at[0].0.to_bits() && s.at[c].1.to_bits() == s.at[0].1.to_bits()
        });
        // Channel ranges gathered together: all at once, or one by one.
        let (groups, count) = if shared || ch == 1 {
            ([0..ch, 0..0, 0..0], 1)
        } else {
            ([0..1, 1..2, 2..3], 3)
        };
        for g in &groups[..count] {
            placed.place(s.at[g.start], s.scale[g.start], support, kernel, (cw, chh));
            // The taps' columns and rows in the buffer, found once per
            // sample; the sums below are the same sums in the same
            // order as reading each tap through `local`.
            placed.columns.clear();
            placed.columns.extend(placed.xs.index.iter().map(|&ix| {
                debug_assert!(ix >= rx && ix < rx + rw);
                ix.saturating_sub(rx).min(rw - 1)
            }));
            let mut acc = [0f32; 3];
            let mut alpha_acc = 0f32;
            let taps = || placed.columns.iter().zip(&placed.xs.weight);
            for (&iy, &wy) in placed.ys.index.iter().zip(&placed.ys.weight) {
                debug_assert!(iy >= ry && iy < ry + rh);
                let row = iy.saturating_sub(ry).min(rh - 1) * rw;
                let mut line = [0f32; 3];
                let mut line_a = 0f32;
                // A group is three channels or one.
                if g.len() == 3 {
                    for (&x, &wx) in taps() {
                        let at = (row + x) * 3;
                        let v = &src.colour[at..at + 3];
                        line[0] += wx * v[0];
                        line[1] += wx * v[1];
                        line[2] += wx * v[2];
                    }
                } else {
                    let mut sum = 0f32;
                    for (&x, &wx) in taps() {
                        sum += wx * src.colour[(row + x) * ch + g.start];
                    }
                    line[g.start] = sum;
                }
                if let Some(a) = src.alpha {
                    for (&x, &wx) in taps() {
                        line_a += wx * a[row + x];
                    }
                }
                for c in g.clone() {
                    acc[c] += wy * line[c];
                }
                alpha_acc += wy * line_a;
            }
            for c in g.clone() {
                px[c] = acc[c];
                // As `resize::unpremultiply` (Pass 98).
                if has_alpha {
                    px[c] = if alpha_acc >= crate::resize::UNPREMULTIPLY_FLOOR {
                        px[c] / alpha_acc
                    } else {
                        0.0
                    };
                }
            }
            if has_alpha && g.contains(&green) {
                // A kernel's lobes overshoot; an alpha past 0..=1 means
                // nothing (Pass 98: the checks hold alpha to it).
                px[ch] = alpha_acc.clamp(0.0, 1.0);
            }
        }
    }
}

/// Which output axis each source axis moves along.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Axes {
    /// Source x along output x, source y along output y.
    Straight,
    /// Source x along output y, source y along output x: a quarter turn.
    Crossed,
}

/// One source axis's taps at each place of the output axis it moves along,
/// end to end, as indices into the source buffer.
struct TapTable {
    /// Where each place's taps begin, and where the last's end.
    from: Vec<usize>,
    index: Vec<usize>,
    weight: Vec<f32>,
}

impl TapTable {
    /// `points`: the source point and minification at each place. The axis is
    /// `len` pixels.
    fn new(points: &[(f64, f64)], (support, kernel): (usize, Resampler), len: usize) -> TapTable {
        let mut table = TapTable {
            from: vec![0],
            index: Vec::new(),
            weight: Vec::new(),
        };
        let mut taps = AxisTaps::default();
        for &(p, factor) in points {
            taps.fill(p - 0.5, support, factor, len, kernel);
            table.index.extend_from_slice(&taps.index);
            table.weight.extend_from_slice(&taps.weight);
            table.from.push(table.index.len());
        }
        table
    }

    fn at(&self, place: usize) -> (&[usize], &[f32]) {
        let taps = self.from[place]..self.from[place + 1];
        (&self.index[taps.clone()], &self.weight[taps])
    }
}

/// One source row's sums under one set of x taps, of `CH` channels.
#[inline]
fn along_x<const CH: usize>(plane: &[f32], (index, weight): (&[usize], &[f32]), out: &mut [f32]) {
    let mut line = [0f32; CH];
    for (&x, &wx) in index.iter().zip(weight) {
        let v = &plane[x * CH..][..CH];
        for (sum, v) in line.iter_mut().zip(v) {
            *sum += wx * v;
        }
    }
    out[..CH].copy_from_slice(&line);
}

/// [`along_x`] under every column's taps into `out`, `unit` places a column:
/// eight columns side by side where they have as many taps, each column's sum
/// in its taps' order.
fn along_columns<const CH: usize>(plane: &[f32], tx: &TapTable, unit: usize, out: &mut [f32]) {
    const LANES: usize = 8;
    let columns = tx.from.len() - 1;
    let mut i = 0;
    while i < columns {
        let n = tx.from[i + 1] - tx.from[i];
        let together =
            i + LANES <= columns && tx.from[i..=i + LANES].windows(2).all(|w| w[1] - w[0] == n);
        if !together {
            along_x::<CH>(plane, tx.at(i), &mut out[i * unit..]);
            i += 1;
            continue;
        }
        let taps = tx.from[i]..tx.from[i + LANES];
        let (index, weight) = (&tx.index[taps.clone()], &tx.weight[taps]);
        let mut lines = [[0f32; CH]; LANES];
        for t in 0..n {
            for (l, line) in lines.iter_mut().enumerate() {
                let (x, wx) = (index[l * n + t], weight[l * n + t]);
                for (sum, v) in line.iter_mut().zip(&plane[x * CH..][..CH]) {
                    *sum += wx * v;
                }
            }
        }
        for (l, line) in lines.iter().enumerate() {
            out[(i + l) * unit..][..CH].copy_from_slice(line);
        }
        i += LANES;
    }
}

/// A pixel's gathered sums into its straight colour and alpha, as
/// [`PointSampler::sample`] ends.
#[inline]
fn straightened(px: &mut [f32]) {
    if let Some((alpha, colour)) = px.split_last_mut() {
        for v in colour {
            *v = if *alpha >= crate::resize::UNPREMULTIPLY_FLOOR {
                *v / *alpha
            } else {
                0.0
            };
        }
        *alpha = alpha.clamp(0.0, 1.0);
    }
}

/// What a row of [`warp_axes`]'s picture says of its alpha.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RowAlpha {
    /// Every pixel of the picture is opaque: a row is its colour alone.
    Opaque,
    /// A row is its alpha and its colour premultiplied by it.
    Premultiplied,
}

/// The picture [`warp_axes`] reads, a span of a row at a time, as it stands
/// inside a one-pixel clear border.
pub(crate) struct RowSource<F> {
    /// Its pixels across and down, the border not counted.
    pub size: (usize, usize),
    /// Colour channels: 1 or 3.
    pub ch: usize,
    pub alpha: RowAlpha,
    /// From pixel `(x, y)` of the picture, the colour and the alpha (empty
    /// where opaque) of as many pixels as the two hold.
    pub row: F,
}

/// One row of a [`RowSource`] over the bordered columns the taps read: a
/// thread's own. Its border columns stay clear.
struct RowBuffer<'a, F> {
    src: &'a RowSource<F>,
    /// The bordered column it begins at.
    first: usize,
    colour: Vec<f32>,
    alpha: Vec<f32>,
}

impl<'a, F: Fn((usize, usize), &mut [f32], &mut [f32])> RowBuffer<'a, F> {
    fn new(src: &'a RowSource<F>, (first, span): (usize, usize)) -> Self {
        let alpha = match src.alpha {
            RowAlpha::Opaque => 0,
            RowAlpha::Premultiplied => span,
        };
        RowBuffer {
            src,
            first,
            colour: vec![0f32; span * src.ch],
            alpha: vec![0f32; alpha],
        }
    }

    /// Make the picture's row `y` over the buffer's columns `cols`.
    fn make(&mut self, y: usize, cols: std::ops::Range<usize>) {
        // The picture's columns among them, as bordered ones.
        let from = (self.first + cols.start).max(1);
        let to = (self.first + cols.end).min(self.src.size.0 + 1).max(from);
        let inner = from - self.first..to - self.first;
        let ch = self.src.ch;
        let alpha = match self.src.alpha {
            RowAlpha::Opaque => <&mut [f32]>::default(),
            RowAlpha::Premultiplied => &mut self.alpha[inner.clone()],
        };
        let colour = &mut self.colour[inner.start * ch..inner.end * ch];
        (self.src.row)((from - 1, y), colour, alpha);
    }
}

/// [`warp`] of a picture in a clear border through a map that keeps its axes,
/// by a kernel of `support`: `xs` is the source x point and minification at
/// each place of the output axis source x moves along, `ys` the same for
/// source y, both in the bordered picture. Bit for bit what [`warp`] gives for
/// the samples `(xs, ys)` name of that picture, premultiplied.
///
/// A source row summed under a column's x taps is the same for every output
/// row that reads it, so it is made and summed once and kept while it is read.
/// An opaque picture's alpha sums are the same for every row of it.
pub(crate) fn warp_axes<F>(
    src: &RowSource<F>,
    (kernel, support): (Resampler, usize),
    threads: &crate::par::Threads,
    axes: Axes,
    xs: &[(f64, f64)],
    ys: &[(f64, f64)],
) -> (Vec<f32>, Vec<f32>)
where
    F: Fn((usize, usize), &mut [f32], &mut [f32]) + Sync,
{
    // Output rows a thread makes source rows for at once, on a quarter turn.
    const BAND: usize = 16;
    let (ch, (iw, ih)) = (src.ch, src.size);
    let mut tx = TapTable::new(xs, (support, kernel), iw + 2);
    let ty = TapTable::new(ys, (support, kernel), ih + 2);
    // The columns any tap reads, which a row buffer holds.
    let lo = tx.index.iter().copied().min().unwrap_or(0);
    let hi = tx.index.iter().copied().max().unwrap_or(0);
    tx.index.iter_mut().for_each(|x| *x -= lo);
    let span = hi - lo + 1;
    let (width, height) = match axes {
        Axes::Straight => (xs.len(), ys.len()),
        Axes::Crossed => (ys.len(), xs.len()),
    };
    let unit = ch + 1;
    let mut out = vec![0f32; width * height * unit];
    if out.is_empty() {
        return (Vec::new(), Vec::new());
    }
    // Each set of x taps' alpha, where every row of the picture has the same.
    let opaque: Vec<f32> = match src.alpha {
        RowAlpha::Opaque => {
            let inside: Vec<f32> = (lo..=hi)
                .map(|x| if (1..=iw).contains(&x) { 1.0 } else { 0.0 })
                .collect();
            (0..xs.len())
                .map(|i| {
                    let mut a = [0f32];
                    along_x::<1>(&inside, tx.at(i), &mut a);
                    a[0]
                })
                .collect()
        }
        RowAlpha::Premultiplied => Vec::new(),
    };
    let along = match ch {
        1 => along_x::<1>,
        _ => along_x::<3>,
    };
    let across = match ch {
        1 => along_columns::<1>,
        _ => along_columns::<3>,
    };
    // A made row under x taps `i`: colour, then alpha.
    let sum = |made: &RowBuffer<F>, i: usize, px: &mut [f32]| {
        along(&made.colour, tx.at(i), px);
        match src.alpha {
            RowAlpha::Opaque => px[ch] = opaque[i],
            RowAlpha::Premultiplied => along_x::<1>(&made.alpha, tx.at(i), &mut px[ch..]),
        }
    };
    // The picture's row at bordered row `iy`, `None` in the border.
    let inner = |iy: usize| iy.checked_sub(1).filter(|&y| y < ih);
    let stride = width * unit;
    par::for_each_run_min(
        &mut out,
        stride,
        par::min_rows(width),
        threads,
        |first, rows| {
            let mut made = RowBuffer::new(src, (lo, span));
            match axes {
                Axes::Straight => {
                    // The rows a pixel reads follow one another, no more of
                    // them than its taps: each has a slot of its own.
                    let slots = ty.from.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(1);
                    let mut held: Vec<Option<usize>> = vec![None; slots];
                    let mut lines = vec![0f32; slots * stride];
                    for (r, row) in rows.chunks_exact_mut(stride).enumerate() {
                        let (iys, wys) = ty.at(first + r);
                        for (&iy, &wy) in iys.iter().zip(wys) {
                            let slot = iy % slots;
                            let line = &mut lines[slot * stride..][..stride];
                            if held[slot] != Some(iy) {
                                match inner(iy) {
                                    Some(y) => {
                                        made.make(y, 0..span);
                                        across(&made.colour, &tx, unit, line);
                                        match src.alpha {
                                            RowAlpha::Opaque => {
                                                let px = line.chunks_exact_mut(unit);
                                                px.zip(&opaque).for_each(|(px, &a)| px[ch] = a);
                                            }
                                            RowAlpha::Premultiplied => {
                                                let line = &mut line[ch..];
                                                along_columns::<1>(&made.alpha, &tx, unit, line);
                                            }
                                        }
                                    }
                                    None => line.fill(0.0),
                                }
                                held[slot] = Some(iy);
                            }
                            for (acc, v) in row.iter_mut().zip(line.iter()) {
                                *acc += wy * v;
                            }
                        }
                        row.chunks_exact_mut(unit).for_each(straightened);
                    }
                }
                Axes::Crossed => {
                    // An output row has one set of x taps: every source row the
                    // columns read is summed under it. A band of output rows
                    // shares each source row made.
                    let lo = ty.index.iter().copied().min().unwrap_or(0);
                    let hi = ty.index.iter().copied().max().unwrap_or(0);
                    let deep = (hi - lo + 1) * unit;
                    let mut lines = vec![0f32; BAND * deep];
                    for (b, band) in rows.chunks_mut(BAND * stride).enumerate() {
                        let top = first + b * BAND;
                        let taps = &tx.index[tx.from[top]..tx.from[top + band.len() / stride]];
                        let from = taps.iter().copied().min().unwrap_or(0);
                        let cols = from..taps.iter().copied().max().map_or(from, |x| x + 1);
                        for k in 0..=hi - lo {
                            let y = inner(lo + k);
                            if let Some(y) = y {
                                made.make(y, cols.clone());
                            }
                            let of = lines.chunks_exact_mut(deep).take(band.len() / stride);
                            for (j, lines) in of.enumerate() {
                                let line = &mut lines[k * unit..][..unit];
                                match y {
                                    Some(_) => sum(&made, top + j, line),
                                    None => line.fill(0.0),
                                }
                            }
                        }
                        for (row, lines) in
                            band.chunks_exact_mut(stride).zip(lines.chunks_exact(deep))
                        {
                            for (i, px) in row.chunks_exact_mut(unit).enumerate() {
                                let (iys, wys) = ty.at(i);
                                for (&iy, &wy) in iys.iter().zip(wys) {
                                    for (acc, v) in px.iter_mut().zip(&lines[(iy - lo) * unit..]) {
                                        *acc += wy * v;
                                    }
                                }
                                straightened(px);
                            }
                        }
                    }
                }
            }
        },
    );
    parted(&out, ch, threads)
}

/// A buffer of `ch` colour samples and an alpha a pixel as its two planes.
fn parted(out: &[f32], ch: usize, threads: &crate::par::Threads) -> (Vec<f32>, Vec<f32>) {
    let unit = ch + 1;
    let n = out.len() / unit;
    let mut colour = vec![0f32; n * ch];
    par::for_each_run_min(
        &mut colour,
        ch,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            let from = out[first * unit..].chunks_exact(unit);
            for (px, both) in run.chunks_exact_mut(ch).zip(from) {
                px.copy_from_slice(&both[..ch]);
            }
        },
    );
    let mut alpha = vec![0f32; n];
    par::for_each_run_min(
        &mut alpha,
        1,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            for (a, both) in run.iter_mut().zip(out[first * unit..].chunks_exact(unit)) {
                *a = both[ch];
            }
        },
    );
    (colour, alpha)
}

/// Warp `src` into an `out_w × out_h` buffer: output pixel `(i, j)` reads
/// where its sampler says, with `kernel`. Returns the colour (straight, no
/// longer premultiplied) and, when the source has alpha, the alpha.
///
/// `sampler` makes one sampler per run of output pixels; a run asks it for
/// its pixels in raster order (a run may begin in the middle of a row), so
/// a sampler may keep what one pixel's answer shares with the next's — as
/// long as each answer is what it would be alone, which is what keeps the
/// output the same at any thread count.
///
/// Taps are clamped to the canvas and then read from `src.rect`, which must
/// hold every tap the samples reach (see [`tap_span`]); a caller that sizes
/// it from the same samples always has them.
pub(crate) fn warp<M, S>(
    src: &WarpSource,
    (out_w, out_h): (u32, u32),
    kernel: Resampler,
    threads: &crate::par::Threads,
    sampler: M,
) -> (Vec<f32>, Option<Vec<f32>>)
where
    M: Fn() -> S + Sync,
    S: FnMut(u32, u32) -> Sample,
{
    let ch = src.ch;
    let has_alpha = src.alpha.is_some();
    let unit = ch + usize::from(has_alpha);
    let mut out = vec![0f32; out_w as usize * out_h as usize * unit];
    if out.is_empty() {
        return (Vec::new(), has_alpha.then(Vec::new));
    }
    let width = out_w as usize;
    par::for_each_run_min(
        &mut out,
        unit,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            let mut point = PointSampler::new(kernel);
            let mut sample = sampler();
            for (k, px) in run.chunks_exact_mut(unit).enumerate() {
                let idx = first + k;
                let (i, j) = ((idx % width) as u32, (idx / width) as u32);
                point.sample(src, &sample(i, j), px);
            }
        },
    );
    if !has_alpha {
        return (out, None);
    }
    let (colour, alpha) = parted(&out, ch, threads);
    (colour, Some(alpha))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(ch: usize, w: u32, h: u32, v: &[f32]) -> Vec<f32> {
        (0..w * h).flat_map(|_| v[..ch].to_vec()).collect()
    }

    fn whole(w: u32, h: u32) -> MaskBounds {
        MaskBounds {
            x: 0,
            y: 0,
            width: w,
            height: h,
        }
    }

    #[test]
    fn the_fast_lanczos_weights_are_the_formula() {
        for i in 0..=1000 {
            let f = i as f64 / 1000.0 * 0.999_999;
            let fast = lanczos3_weights(f);
            for (t, w) in fast.iter().enumerate() {
                let direct = kernel_weight(Resampler::Lanczos3, f + 2.0 - t as f64);
                // Near a tap `sin π f` loses a few digits to cancellation
                // either way; the weights are stored as f32.
                assert!(
                    (w - direct).abs() < 1e-9,
                    "f {f} tap {t}: {w} against {direct}"
                );
            }
        }
    }

    #[test]
    fn the_identity_map_reproduces_the_picture_for_every_kernel() {
        let (w, h) = (37u32, 23u32);
        let buf: Vec<f32> = (0..w * h * 3).map(|i| (i % 97) as f32 / 97.0).collect();
        let src = WarpSource {
            colour: &buf,
            alpha: None,
            ch: 3,
            rect: whole(w, h),
            canvas: (w, h),
        };
        for kernel in [
            Resampler::Nearest,
            Resampler::Bilinear,
            Resampler::CatmullRom,
            Resampler::Lanczos3,
        ] {
            let (out, alpha) = warp(
                &src,
                (w, h),
                kernel,
                &crate::par::Threads::Scoped(3),
                || {
                    |i, j| {
                        let p = (i as f64 + 0.5, j as f64 + 0.5);
                        Sample {
                            at: [p; 3],
                            scale: [(1.0, 1.0); 3],
                        }
                    }
                },
            );
            assert!(alpha.is_none());
            for (a, b) in out.iter().zip(&buf) {
                assert!((a - b).abs() < 1e-6, "{kernel:?}: {a} for {b}");
            }
        }
    }

    #[test]
    fn a_sub_rectangle_of_the_source_reads_the_same_as_the_whole() {
        let (w, h) = (40u32, 30u32);
        let buf: Vec<f32> = (0..w * h)
            .map(|i| ((i * 7919) % 1000) as f32 / 1000.0)
            .collect();
        let map = |i: u32, j: u32| Sample {
            at: [(10.3 + i as f64 * 0.9, 5.7 + j as f64 * 1.1); 3],
            scale: [(1.0, 1.1); 3],
        };
        let full = WarpSource {
            colour: &buf,
            alpha: None,
            ch: 1,
            rect: whole(w, h),
            canvas: (w, h),
        };
        let (a, _) = warp(
            &full,
            (12, 10),
            Resampler::Lanczos3,
            &crate::par::Threads::Scoped(1),
            || map,
        );
        // The rectangle the samples reach, from the same spans.
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for j in 0..10 {
            for i in 0..12 {
                let s = map(i, j);
                let (lx, hx) = tap_span(s.at[0].0, Resampler::Lanczos3, s.scale[0].0, w);
                let (ly, hy) = tap_span(s.at[0].1, Resampler::Lanczos3, s.scale[0].1, h);
                (x0, y0, x1, y1) = (x0.min(lx), y0.min(ly), x1.max(hx), y1.max(hy));
            }
        }
        let rect = MaskBounds {
            x: x0,
            y: y0,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
        };
        let cut = crate::framing::crop_rows(&buf, 1, w, rect);
        let part = WarpSource {
            colour: &cut,
            alpha: None,
            ch: 1,
            rect,
            canvas: (w, h),
        };
        let (b, _) = warp(
            &part,
            (12, 10),
            Resampler::Lanczos3,
            &crate::par::Threads::Scoped(5),
            || map,
        );
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    #[test]
    fn a_widened_kernel_keeps_a_flat_picture_flat_and_averages_a_stripe() {
        let (w, h) = (64u32, 8u32);
        // Alternating columns 0/1: a 2× squeeze with a point interpolator
        // lands on one phase; widened, it averages both.
        let buf: Vec<f32> = (0..w * h).map(|i| (i % w % 2) as f32).collect();
        let src = WarpSource {
            colour: &buf,
            alpha: None,
            ch: 1,
            rect: whole(w, h),
            canvas: (w, h),
        };
        let squeeze = |i: u32, j: u32| Sample {
            at: [(2.0 * i as f64 + 1.0, j as f64 + 0.5); 3],
            scale: [(2.0, 1.0); 3],
        };
        let (out, _) = warp(
            &src,
            (32, 8),
            Resampler::Lanczos3,
            &crate::par::Threads::Scoped(1),
            || squeeze,
        );
        for v in &out[4..28] {
            assert!((v - 0.5).abs() < 0.02, "{v}");
        }
        let flatbuf = flat(1, w, h, &[0.25]);
        let flat_src = WarpSource {
            colour: &flatbuf,
            ..src
        };
        let (out, _) = warp(
            &flat_src,
            (32, 8),
            Resampler::CatmullRom,
            &crate::par::Threads::Scoped(2),
            || squeeze,
        );
        assert!(out.iter().all(|v| (v - 0.25).abs() < 1e-6));
    }

    #[test]
    fn each_channel_is_divided_by_the_alpha_it_gathered() {
        // A hard alpha edge at x = 10: opaque red left, transparent right.
        let (w, h) = (20u32, 4u32);
        let mut colour = Vec::new();
        let mut alpha = Vec::new();
        for _ in 0..h {
            for x in 0..w {
                let a = if x < 10 { 1.0 } else { 0.0 };
                colour.extend_from_slice(&[0.8 * a, 0.4 * a, 0.2 * a]); // premultiplied
                alpha.push(a);
            }
        }
        let src = WarpSource {
            colour: &colour,
            alpha: Some(&alpha),
            ch: 3,
            rect: whole(w, h),
            canvas: (w, h),
        };
        // Red read half a pixel left of green, blue half a pixel right.
        let (out, a) = warp(
            &src,
            (w, h),
            Resampler::Bilinear,
            &crate::par::Threads::Scoped(1),
            || {
                |i, j| {
                    let (x, y) = (i as f64 + 0.5, j as f64 + 0.5);
                    Sample {
                        at: [(x - 0.5, y), (x, y), (x + 0.5, y)],
                        scale: [(1.0, 1.0); 3],
                    }
                }
            },
        );
        let a = a.unwrap();
        // Wherever a channel gathered any coverage, its colour is the
        // opaque colour exactly: no fringe from another channel's alpha.
        for (px, al) in out.as_chunks::<3>().0.iter().zip(&a) {
            if *al > 0.0 {
                assert!((px[1] - 0.4).abs() < 1e-6, "{px:?}");
            }
            for (v, want) in px.iter().zip([0.8, 0.4, 0.2]) {
                assert!(*v == 0.0 || (v - want).abs() < 1e-6, "{px:?}");
            }
        }
    }
}
