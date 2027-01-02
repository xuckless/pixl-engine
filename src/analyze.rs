//! `analyze`: the measurements a host needs to make the decisions PIXL will not.
//!
//! Consumer photo apps have an "Auto" button — auto exposure, auto white
//! balance, auto contrast. PIXL will not press it, but it can read the pixels
//! once and report the numbers those decisions are made from: histograms,
//! percentiles, clipping fractions, per-channel means, the grey-world gains,
//! saturation and the hue distribution. Nothing here is interpreted, and every
//! knob on the measurement (the domain, the bin counts, the clip thresholds,
//! the sampling stride, what to do with transparent pixels) is the caller's.

use std::time::Instant;

use crate::cancel::Cancel;
use crate::color::{HdrSignal, denoise};
use crate::error::PixlError;
use crate::par;
use crate::request::Depth;

pub(crate) mod cull;
pub(crate) mod scopes;
pub use scopes::{ScopeReport, ScopeSpec};

/// The values the statistics are computed on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AnalysisDomain {
    /// The file's own encoded sample values, normalised to `0..=1` — what a
    /// histogram panel in an editor shows. Luma is BT.709-weighted on those
    /// encoded values, as editors do it.
    Encoded,
    /// Scene-linear light through the colour engine: the source's profile into
    /// the working space, linear PixlRGB, for RGB, linear grey for grey. What
    /// exposure maths wants. A PQ/HLG source enters it as `convert` does with
    /// `hdr`: decoded to nits, into PixlRGB, divided by `hdr`'s reference white
    /// — so 1.0 is that white — and measured up to its peak
    /// (`ImageStats::range_max`). Without `hdr` such a source is refused by
    /// name.
    Linear,
}

/// What to do with pixels whose alpha is zero, when the image has alpha.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TransparentPixels {
    /// Measure them like any other pixel.
    Include,
    /// Leave them out of every statistic and out of `pixels_measured`.
    Exclude,
}

/// Where in a conversion [`Measure`] reads the pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MeasureAt {
    /// The picture's own values as they go to the encoder, in the output's
    /// signal, before they are rounded to its depth: what a histogram panel
    /// shows. What a lossy codec then changes is not in it. Needs `domain:
    /// Encoded`.
    Output,
    /// The float working buffer just before the egress: after the grade,
    /// framing, the resize, the output sharpening and the overlays, before
    /// the SDR egress clips or the HDR egress limits — unrounded, and above
    /// 1.0 where the grade put values there. Linear PixlRGB (linear grey for
    /// grey), where 1.0 is the SDR white or, in an HDR pipeline, the working
    /// white; `range_max` is the pipeline's peak over its white (1.0 for SDR,
    /// where anything brighter counts in the top bin and as clipped).
    /// Needs `domain: Linear` and a conversion that takes the float pass.
    Working,
}

/// A measurement of pixels: the `Measure` node's, or a conversion's own
/// (`ConvertRequest::measure`, lowered to that node), returned as the
/// render's measurement output, `ImageStats`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Measure {
    /// Which buffer is measured.
    pub at: MeasureAt,
    /// `Encoded` or `Linear` ([`AnalysisDomain`]). At `Output` an
    /// HDR output is measured in `Linear` with the conversion's own working
    /// white and peak, which needs a conversion that states them (`hdr`,
    /// `ToneMap`, `Expand`). At `Working` it must be `Linear`.
    pub domain: AnalysisDomain,
    /// Histogram bins over `0..=range_max`, 2..=65536.
    pub bins: u32,
    /// Luma percentiles to report, each 0.0..=100.0.
    pub percentiles: Vec<f32>,
    /// A channel at or below this counts as clipped low, as a fraction of
    /// `range_max`; at least 0 and below `clip_high`.
    pub clip_low: f32,
    /// A channel at or above this counts as clipped high, as a fraction of
    /// `range_max`; at most 1.
    pub clip_high: f32,
    /// Slices of the hue circle in the hue histogram, 1..=360.
    pub hue_bins: u32,
    /// Measure every `stride`-th pixel each way; at least 1.
    pub stride: u32,
    /// Whether fully transparent pixels are measured.
    pub transparent: TransparentPixels,
    /// Also estimate the noise.
    pub noise: bool,
    /// E76: the scopes of the buffer measured. `None` measures none.
    pub scopes: Option<ScopeSpec>,
}

/// The measuring knobs of a [`Measure`].
struct Knobs<'a> {
    domain: AnalysisDomain,
    bins: u32,
    percentiles: &'a [f32],
    clip_low: f32,
    clip_high: f32,
    hue_bins: u32,
    stride: u32,
    transparent: TransparentPixels,
    noise: bool,
    threads: usize,
    /// E76's scopes.
    scopes: Option<&'a ScopeSpec>,
    /// Where the knobs live in the request: `""` or `"measure."`.
    prefix: &'static str,
}

impl Knobs<'_> {
    /// Every knob in its range, errors naming `{prefix}{knob}`.
    fn validate(&self, prefix: &str) -> Result<(), PixlError> {
        let field = |f: &str| format!("{prefix}{f}");
        if !(2..=65536).contains(&self.bins) {
            return Err(PixlError::invalid(
                &field("bins"),
                format!("histogram bins must be 2..=65536, got {}", self.bins),
            ));
        }
        for (i, p) in self.percentiles.iter().enumerate() {
            if !p.is_finite() || !(0.0..=100.0).contains(p) {
                return Err(PixlError::invalid(
                    &field(&format!("percentiles[{i}]")),
                    format!("a percentile must be 0.0..=100.0, got {p}"),
                ));
            }
        }
        if !self.clip_low.is_finite() || self.clip_low < 0.0 {
            return Err(PixlError::invalid(
                &field("clip_low"),
                format!("clip_low must be 0.0 or above, got {}", self.clip_low),
            ));
        }
        if !self.clip_high.is_finite() || self.clip_high > 1.0 {
            return Err(PixlError::invalid(
                &field("clip_high"),
                format!("clip_high must be 1.0 or below, got {}", self.clip_high),
            ));
        }
        if self.clip_low >= self.clip_high {
            return Err(PixlError::invalid(
                &field("clip_low"),
                format!(
                    "clip_low must be below clip_high, got {} and {}",
                    self.clip_low, self.clip_high
                ),
            ));
        }
        if !(1..=360).contains(&self.hue_bins) {
            return Err(PixlError::invalid(
                &field("hue_bins"),
                format!("hue bins must be 1..=360, got {}", self.hue_bins),
            ));
        }
        if self.stride == 0 {
            return Err(PixlError::invalid(
                &field("stride"),
                "stride must be 1 or more (1 examines every pixel)",
            ));
        }
        if let Some(scopes) = self.scopes {
            scopes.validate(prefix, self.domain)?;
        }
        Ok(())
    }
}

impl Measure {
    fn knobs(&self, threads: usize) -> Knobs<'_> {
        Knobs {
            domain: self.domain,
            bins: self.bins,
            percentiles: &self.percentiles,
            clip_low: self.clip_low,
            clip_high: self.clip_high,
            hue_bins: self.hue_bins,
            stride: self.stride,
            transparent: self.transparent,
            noise: self.noise,
            threads,
            scopes: self.scopes.as_ref(),
            prefix: "measure.",
        }
    }

    /// Every knob in its range, and `at` with the one domain its values are
    /// in; errors name `measure.…`. What depends on the conversion (a float pass, an
    /// HDR output's white) is checked where the conversion knows it.
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        self.knobs(1).validate("measure.")?;
        match (self.at, self.domain) {
            (MeasureAt::Working, AnalysisDomain::Linear)
            | (MeasureAt::Output, AnalysisDomain::Encoded) => Ok(()),
            (MeasureAt::Working, AnalysisDomain::Encoded) => Err(PixlError::invalid(
                "measure.domain",
                "the working buffer is linear light and has no encoding of its own — set domain to AnalysisDomain::Linear, or at to MeasureAt::Output",
            )),
            (MeasureAt::Output, AnalysisDomain::Linear) => Err(PixlError::invalid(
                "measure.domain",
                "the output's values are encoded — set domain to AnalysisDomain::Encoded, or at to MeasureAt::Working",
            )),
        }
    }
}

/// The noise the denoiser's estimator measures, per plane, as the standard
/// deviation of white noise on that plane in the analysed domain's units
/// (`0..=range_max`): the finest à trous band's per-tile medians, their 10th percentile,
/// over the Gaussian MAD constant and the band's gain (see
/// `color::grade::Denoise`). A frame with no flat area overstates it.
///
/// The planes are the stride-sampled grid (skipped pixels leave white noise
/// white, so the estimate stands; texture looks finer, so it can read
/// higher). Luma is the one the histogram uses — BT.709 on encoded values,
/// PixlRGB's Y in `Linear`. The estimator is spatial, so a weight cannot scale
/// a sample: with `weights`, or with transparent pixels left out, a 32×32
/// tile takes part only if at least one of its pixels is measured with a
/// weight above 0.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NoiseEstimate {
    /// The luminance plane.
    pub luminance: f32,
    /// The two chroma-difference planes (red − L and blue − L). Empty for grey.
    pub colour: Vec<f32>,
}

/// Counts per bin over `0..=range_max` (`ImageStats::range_max`, 1 unless an
/// HDR source is measured in `Linear`): bin `i` covers
/// `[i/bins, (i+1)/bins)` of that range and the last bin is closed at its top.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Histogram {
    /// The pixels (their weight, with `weights`) in each bin.
    pub counts: Vec<u64>,
}

/// One luma percentile: `value` is the luma, in `0..=range_max`, at
/// `percentile`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Percentile {
    /// The percentile asked for, 0.0..=100.0.
    pub percentile: f32,
    /// The luma at it, `0..=range_max`.
    pub value: f32,
}

/// One slice of the hue circle: `[hue_start, hue_end)` in degrees, how many
/// measured pixels have a hue inside it, and their mean HSV saturation.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct HueBin {
    /// Where the slice starts, in degrees, inclusive.
    pub hue_start: f32,
    /// Where the slice ends, in degrees, exclusive.
    pub hue_end: f32,
    /// Measured pixels whose hue falls in the slice.
    pub count: u64,
    /// Mean HSV saturation of the pixels in this bin; 0 when the bin is empty.
    pub mean_saturation: f32,
}

/// The measurements. Numbers only — nothing in here is a recommendation.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ImageStats {
    /// Width in pixels of the frame measured.
    pub width: u32,
    /// Height in pixels of the frame measured.
    pub height: u32,
    /// Channels of the frame measured, alpha included.
    pub channels: u8,
    /// The sample depth of the frame measured.
    pub depth: Depth,
    /// Whether the values are encoded or linear light.
    pub domain: AnalysisDomain,
    /// A description of the space the values were measured in, e.g.
    /// `"sRGB (encoded)"`, `"linear PixlRGB"` or, for an HDR source,
    /// `"linear PixlRGB, 1.0 = 203 cd/m², range 0..4.926"`.
    pub space: String,
    /// The value the top of every histogram stands for, in the domain's
    /// units, and what `clip_low`/`clip_high` are fractions of: 1.0 in
    /// `Encoded` and for an SDR source in `Linear`; `peak_nits /
    /// reference_white_nits` for a PQ/HLG source measured with `hdr`, whose
    /// highlights above the reference white are what lies between 1.0 and
    /// this; for a RAW `Scene` frame in `Linear` (refused in `Encoded`,
    /// having no encoded values), the peak actually present, at least 1.0.
    /// Anything brighter than the peak counts in the top bin and as
    /// clipped.
    pub range_max: f32,
    /// How many pixels went into every statistic: the stride-sampled grid,
    /// minus the transparent pixels when `transparent` is `Exclude` — with
    /// `weights`, the sum of their weights, rounded.
    pub pixels_measured: u64,
    /// One per colour channel (1 for grey, 3 for RGB; alpha is never measured),
    /// `bins` counts each.
    pub histograms: Vec<Histogram>,
    /// `bins` counts of luma: BT.709 on encoded values in the `Encoded` domain,
    /// the working space's Y weights (PixlRGB's) in the `Linear` domain, the
    /// sample itself for grey.
    pub luma_histogram: Histogram,
    /// In request order. `value` is the luma at that percentile, `0..=range_max`,
    /// interpolated linearly within the histogram bin the cumulative count
    /// crosses — so its resolution is the caller's `bins`.
    pub luma_percentiles: Vec<Percentile>,
    /// Mean luma over the measured pixels, `0..=range_max`.
    pub luma_mean: f32,
    /// Standard deviation of luma, in the same units.
    pub luma_stddev: f32,
    /// Mean of each colour channel, `0..=range_max`.
    pub channel_mean: Vec<f32>,
    /// Fraction of measured pixels with the channel at or below `clip_low`,
    /// one per colour channel.
    pub clipped_low: Vec<f32>,
    /// Fraction of measured pixels with the channel at or above `clip_high`,
    /// one per colour channel.
    pub clipped_high: Vec<f32>,
    /// The per-channel gains that would make the image's mean neutral
    /// (`luma_mean / channel_mean`, the grey-world estimate) — what an auto
    /// white balance would multiply by. PIXL does not apply it. `None` for a
    /// channel whose mean is 0 (the gain would be infinite). Empty for grey.
    pub grey_world_gain: Vec<Option<f32>>,
    /// HSV saturation, mean over measured pixels (0 for grey).
    pub mean_saturation: f32,
    /// `hue_bins` entries around `0..360°`. A neutral pixel (chroma 0) has no
    /// hue and is counted in `neutral_pixels` instead. Empty for grey.
    pub hue_histogram: Vec<HueBin>,
    /// Measured pixels with zero chroma. For grey this is every measured pixel.
    pub neutral_pixels: u64,
    /// Present when `noise` was asked for.
    pub noise: Option<NoiseEstimate>,
    /// Present when `scopes` was asked for: the grids it names.
    pub scopes: Option<ScopeReport>,
    /// Time spent measuring, including the move to linear light when the
    /// domain is `Linear`.
    pub analyze_ms: u64,
}

// ── Sample access ───────────────────────────────────────────────────────────

/// A normalised view over the colour samples, whatever they are stored as.
///
/// Integer samples are read in place — `Encoded` never allocates a float copy
/// of the image. `Linear` holds the buffer the colour engine produced.
trait Samples: Sync {
    /// Sample `i` in `0..=1`.
    fn at(&self, i: usize) -> f64;

    /// What `at`'s 1 stands for in the domain's units.
    fn range(&self) -> f64 {
        1.0
    }
}

/// Linear values and the range they are measured over: `at` is the value as
/// a fraction of `range`, so every histogram, clip and percentile works on
/// `0..=1` whatever the range (and a range of 1 divides nothing).
struct Float<'a> {
    values: &'a [f32],
    range: f64,
}

impl Samples for Float<'_> {
    #[inline]
    fn at(&self, i: usize) -> f64 {
        // A profile transform can land a hair outside 0..=1, and an HDR value
        // past the peak far outside it; the statistics are defined on the
        // range, so it is closed here.
        (self.values[i] as f64 / self.range).clamp(0.0, 1.0)
    }

    fn range(&self) -> f64 {
        self.range
    }
}

/// Where the measured pixels' alpha is, for leaving transparent ones out.
enum Alpha<'a> {
    None,
    /// A plane of straight alpha, one value per pixel.
    Float(&'a [f32]),
}

/// The pixel grid a measurement walks: its size and its alpha.
struct Grid<'a> {
    width: usize,
    height: usize,
    alpha: Alpha<'a>,
}

impl<'a> Grid<'a> {
    /// Whether transparent pixels are left out: there is alpha, and the
    /// caller asked.
    fn excludes(&self, k: &Knobs) -> bool {
        !matches!(self.alpha, Alpha::None) && k.transparent == TransparentPixels::Exclude
    }

    /// Whether pixel `p`'s alpha is zero.
    #[inline]
    fn transparent(&self, p: usize) -> bool {
        match self.alpha {
            Alpha::None => false,
            Alpha::Float(a) => a[p] <= 0.0,
        }
    }
}

// ── Weights ─────────────────────────────────────────────────────────────────

/// Weights are summed as fixed-point integers with this many fractional bits,
/// so a weighted count is exact and does not depend on how the frame is cut
/// into threads. `2⁻²⁴` is the resolution of an `f32` weight near 1; a count
/// holds `2⁴⁰` pixels of weight 1 before a `u64` runs out.
const WEIGHT_BITS: u32 = 24;
const WEIGHT_ONE: u64 = 1 << WEIGHT_BITS;

/// A weight in `0..=1` as fixed-point units.
#[inline]
pub(crate) fn weight_units(w: f32) -> u64 {
    (w.clamp(0.0, 1.0) as f64 * WEIGHT_ONE as f64).round() as u64
}

/// A sum of weight units as the nearest whole count.
#[inline]
fn whole(units: u64) -> u64 {
    (units + WEIGHT_ONE / 2) >> WEIGHT_BITS
}

// ── The measurement ─────────────────────────────────────────────────────────

/// Rows of the sampled grid whose float sums are added up together before
/// they join the total, block after block in order. Fixed, so `luma_mean` and
/// every other float statistic is the same number whatever `threads` is.
const BLOCK_ROWS: usize = 64;

/// The integer half of the measurement, in weight units: histograms, clip and
/// hue counts, the total. Integers add up the same in any order, so each
/// thread keeps one and they are summed at the end.
struct Counts {
    histograms: Vec<Vec<u64>>,
    luma_histogram: Vec<u64>,
    clipped_low: Vec<u64>,
    clipped_high: Vec<u64>,
    hue: Vec<u64>,
    neutral: u64,
    /// Σ weight over the measured pixels.
    total: u64,
    /// Pixels visited on the grid (transparent ones left out when asked),
    /// whatever their weight.
    visited: u64,
}

impl Counts {
    fn new(bins: usize, colour: usize, hue_bins: usize) -> Self {
        Counts {
            histograms: vec![vec![0; bins]; colour],
            luma_histogram: vec![0; bins],
            clipped_low: vec![0; colour],
            clipped_high: vec![0; colour],
            hue: vec![0; hue_bins],
            neutral: 0,
            total: 0,
            visited: 0,
        }
    }

    fn add(&mut self, other: &Counts) {
        let add = |a: &mut [u64], b: &[u64]| a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
        for (a, b) in self.histograms.iter_mut().zip(&other.histograms) {
            add(a, b);
        }
        add(&mut self.luma_histogram, &other.luma_histogram);
        add(&mut self.clipped_low, &other.clipped_low);
        add(&mut self.clipped_high, &other.clipped_high);
        add(&mut self.hue, &other.hue);
        self.neutral += other.neutral;
        self.total += other.total;
        self.visited += other.visited;
    }
}

/// The float half: weighted sums over one block of rows (or, once the blocks
/// are added in order, the frame).
#[derive(Clone)]
struct Sums {
    luma: f64,
    luma_sq: f64,
    channel: Vec<f64>,
    saturation: f64,
    hue_saturation: Vec<f64>,
}

impl Sums {
    fn new(colour: usize, hue_bins: usize) -> Self {
        Sums {
            luma: 0.0,
            luma_sq: 0.0,
            channel: vec![0.0; colour],
            saturation: 0.0,
            hue_saturation: vec![0.0; hue_bins],
        }
    }

    fn add(&mut self, other: &Sums) {
        self.luma += other.luma;
        self.luma_sq += other.luma_sq;
        for (a, b) in self.channel.iter_mut().zip(&other.channel) {
            *a += b;
        }
        self.saturation += other.saturation;
        for (a, b) in self.hue_saturation.iter_mut().zip(&other.hue_saturation) {
            *a += b;
        }
    }
}

/// One thread's share: its counts, the block being summed, and the blocks it
/// has finished, in order.
struct Accumulator {
    bins: usize,
    hue_bins: usize,
    clip_low: f32,
    clip_high: f32,
    weights: [f64; 3],
    counts: Counts,
    block: Sums,
    blocks: Vec<Sums>,
}

impl Accumulator {
    fn new(k: &Knobs, colour: usize, weights: [f64; 3]) -> Self {
        let bins = k.bins as usize;
        let hue_bins = hue_bins(k, colour);
        Accumulator {
            bins,
            hue_bins,
            clip_low: k.clip_low,
            clip_high: k.clip_high,
            weights,
            counts: Counts::new(bins, colour, hue_bins),
            block: Sums::new(colour, hue_bins),
            blocks: Vec::new(),
        }
    }

    fn end_block(&mut self) {
        let fresh = Sums::new(self.block.channel.len(), self.hue_bins);
        self.blocks.push(std::mem::replace(&mut self.block, fresh));
    }

    #[inline]
    fn bin(&self, v: f64) -> usize {
        ((v * self.bins as f64) as usize).min(self.bins - 1)
    }

    // `q` is the pixel's weight in units and `w` the same weight as a float
    // (exactly `q / 2^24`); a weight of 1 multiplies nothing.

    #[inline]
    fn channel(&mut self, c: usize, v: f64, q: u64, w: f64) {
        let b = self.bin(v);
        self.counts.histograms[c][b] += q;
        self.block.channel[c] += w * v;
        // Compared at the caller's `f32` precision, so a threshold written as a
        // code value (`5.0 / 255.0`) matches that code value exactly instead of
        // missing it by the last bit of a wider sample.
        let v = v as f32;
        if v <= self.clip_low {
            self.counts.clipped_low[c] += q;
        }
        if v >= self.clip_high {
            self.counts.clipped_high[c] += q;
        }
    }

    #[inline]
    fn luma(&mut self, y: f64, q: u64, w: f64) {
        let b = self.bin(y);
        self.counts.luma_histogram[b] += q;
        self.block.luma += w * y;
        self.block.luma_sq += w * (y * y);
        self.counts.total += q;
    }

    #[inline]
    fn grey(&mut self, v: f64, q: u64, w: f64) {
        self.channel(0, v, q, w);
        self.luma(v, q, w);
        self.counts.neutral += q;
    }

    #[inline]
    fn rgb(&mut self, r: f64, g: f64, b: f64, q: u64, w: f64) {
        self.channel(0, r, q, w);
        self.channel(1, g, q, w);
        self.channel(2, b, q, w);
        self.luma(
            self.weights[0] * r + self.weights[1] * g + self.weights[2] * b,
            q,
            w,
        );

        // HSV on the measured triple.
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let chroma = max - min;
        if chroma <= 0.0 {
            self.counts.neutral += q;
            return;
        }
        let saturation = chroma / max;
        self.block.saturation += w * saturation;
        let mut hue = if max == r {
            (g - b) / chroma
        } else if max == g {
            2.0 + (b - r) / chroma
        } else {
            4.0 + (r - g) / chroma
        } * 60.0;
        if hue < 0.0 {
            hue += 360.0;
        }
        let hb = ((hue / 360.0 * self.hue_bins as f64) as usize).min(self.hue_bins - 1);
        self.counts.hue[hb] += q;
        self.block.hue_saturation[hb] += w * saturation;
    }
}

fn hue_bins(k: &Knobs, colour: usize) -> usize {
    if colour == 3 { k.hue_bins as usize } else { 0 }
}

/// The weight of grid pixel `p`: zero for a transparent pixel being left
/// out, else the caller's plane, else 1. `None` when the pixel is not
/// measured at all.
#[inline]
fn weight_of(
    p: usize,
    grid: &Grid,
    exclude_transparent: bool,
    weights: Option<&[f32]>,
) -> Option<u64> {
    if exclude_transparent && grid.transparent(p) {
        return None;
    }
    Some(weights.map_or(WEIGHT_ONE, |plane| weight_units(plane[p])))
}

/// Everything the grid's pixels add up to: blocks of [`BLOCK_ROWS`] grid rows
/// shared out over `threads` scoped threads, counts summed, float sums added
/// block by block in order. A cancel stops every thread at its next block;
/// what was summed by then is discarded by the caller's check.
#[expect(clippy::too_many_arguments)]
fn accumulate<S: Samples>(
    samples: &S,
    pixel_stride: usize,
    colour: usize,
    luma: [f64; 3],
    grid: &Grid,
    k: &Knobs,
    weights: Option<&[f32]>,
    cancel: Cancel,
) -> (Counts, Sums) {
    let stride = k.stride as usize;
    let width = grid.width;
    let exclude_transparent = grid.excludes(k);
    let grid_rows = grid.height.div_ceil(stride);
    let blocks = grid_rows.div_ceil(BLOCK_ROWS);

    let parts = par::map_ranges_min(
        blocks,
        1,
        &crate::par::Threads::Scoped(k.threads as u32),
        |first, count| {
            let mut acc = Accumulator::new(k, colour, luma);
            for block in first..first + count {
                if cancel.requested() {
                    break;
                }
                let rows = block * BLOCK_ROWS..((block + 1) * BLOCK_ROWS).min(grid_rows);
                for gy in rows {
                    let y = gy * stride;
                    for x in (0..width).step_by(stride) {
                        let p = y * width + x;
                        let Some(q) = weight_of(p, grid, exclude_transparent, weights) else {
                            continue;
                        };
                        acc.counts.visited += 1;
                        if q == 0 {
                            // Weighs nothing: every sum and count would add zero.
                            continue;
                        }
                        let w = q as f64 / WEIGHT_ONE as f64;
                        let base = p * pixel_stride;
                        if colour == 1 {
                            acc.grey(samples.at(base), q, w);
                        } else {
                            acc.rgb(
                                samples.at(base),
                                samples.at(base + 1),
                                samples.at(base + 2),
                                q,
                                w,
                            );
                        }
                    }
                }
                acc.end_block();
            }
            (acc.counts, acc.blocks)
        },
    );

    let hue_bins = hue_bins(k, colour);
    let mut counts = Counts::new(k.bins as usize, colour, hue_bins);
    let mut sums = Sums::new(colour, hue_bins);
    for (part_counts, part_blocks) in &parts {
        counts.add(part_counts);
        for block in part_blocks {
            sums.add(block);
        }
    }
    (counts, sums)
}

/// The noise estimate on the sampled grid: the luma plane and, for colour,
/// red − luma and blue − luma, each through the denoiser's own estimator.
/// Only tiles holding at least one measured pixel of non-zero weight take
/// part — the estimator is spatial, so a weight cannot scale a sample, but it
/// can say which parts of the frame are being measured.
#[allow(clippy::too_many_arguments)]
fn noise<S: Samples>(
    samples: &S,
    pixel_stride: usize,
    colour: usize,
    luma: [f64; 3],
    grid: &Grid,
    k: &Knobs,
    weights: Option<&[f32]>,
) -> NoiseEstimate {
    let threads = k.threads;
    let stride = k.stride as usize;
    let width = grid.width;
    let (gw, gh) = (width.div_ceil(stride), grid.height.div_ceil(stride));
    let exclude_transparent = grid.excludes(k);
    let flagged = weights.is_some() || exclude_transparent;

    // One pass over the grid, in row runs: the luma, the two differences and
    // whether each pixel is measured.
    let parts = par::map_ranges_min(
        gh,
        par::min_rows(gw),
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let n = count * gw;
            let mut l = Vec::with_capacity(n);
            let mut red = Vec::with_capacity(if colour == 3 { n } else { 0 });
            let mut blue = Vec::with_capacity(if colour == 3 { n } else { 0 });
            let mut counted = Vec::with_capacity(if flagged { n } else { 0 });
            for gy in first..first + count {
                let y = gy * stride;
                for x in (0..width).step_by(stride) {
                    let p = y * width + x;
                    let base = p * pixel_stride;
                    if colour == 1 {
                        l.push(samples.at(base) as f32);
                    } else {
                        let (r, g, b) =
                            (samples.at(base), samples.at(base + 1), samples.at(base + 2));
                        let y = luma[0] * r + luma[1] * g + luma[2] * b;
                        l.push(y as f32);
                        red.push((r - y) as f32);
                        blue.push((b - y) as f32);
                    }
                    if flagged {
                        counted.push(
                            weight_of(p, grid, exclude_transparent, weights).is_some_and(|q| q > 0),
                        );
                    }
                }
            }
            (l, red, blue, counted)
        },
    );
    let mut l = Vec::with_capacity(gw * gh);
    let mut red = Vec::new();
    let mut blue = Vec::new();
    let mut counted = Vec::new();
    for (pl, pr, pb, pc) in parts {
        l.extend(pl);
        red.extend(pr);
        blue.extend(pb);
        counted.extend(pc);
    }
    let counted = flagged.then_some(counted.as_slice());
    NoiseEstimate {
        luminance: denoise::noise_sigma(&l, gw, gh, counted, threads),
        colour: if colour == 3 {
            vec![
                denoise::noise_sigma(&red, gw, gh, counted, threads),
                denoise::noise_sigma(&blue, gw, gh, counted, threads),
            ]
        } else {
            Vec::new()
        },
    }
}

/// The luma at `percentile` of a histogram over `total` (both in the same
/// units — weight units here), interpolated linearly inside the bin the
/// cumulative count crosses. 0 lands on the lower edge of the first occupied
/// bin, 100 on the upper edge of the last.
fn percentile_of(hist: &[u64], total: u64, percentile: f64) -> f64 {
    let bins = hist.len() as f64;
    let target = percentile / 100.0 * total as f64;
    let mut before = 0u64;
    let mut last_occupied = 0usize;
    for (b, &count) in hist.iter().enumerate() {
        if count == 0 {
            continue;
        }
        last_occupied = b;
        if (before + count) as f64 >= target {
            let within = (target - before as f64) / count as f64;
            return (b as f64 + within.clamp(0.0, 1.0)) / bins;
        }
        before += count;
    }
    // Rounding can leave `target` a hair above the total; that is the top edge.
    (last_occupied as f64 + 1.0) / bins
}

/// Measure a conversion's float working buffer (`MeasureAt::Working`):
/// `colour` channels of linear light per pixel, `alpha` beside them, values
/// measured as fractions of `range` (the pipeline's peak over its white, 1
/// for SDR). `depth` is what `ImageStats::depth` reports: the depth the
/// buffer is rounded to on its way out. `weights`, one per pixel in `0..=1`,
/// says how much of each pixel counts; `None` counts every pixel whole.
#[expect(clippy::too_many_arguments)]
pub(crate) fn measure_working(
    lin: &[f32],
    colour: usize,
    alpha: Option<&[f32]>,
    weights: Option<&[f32]>,
    (width, height): (u32, u32),
    depth: Depth,
    m: &Measure,
    threads: usize,
    hdr: Option<HdrSignal>,
    cancel: Cancel,
) -> Result<ImageStats, PixlError> {
    let range = hdr.map_or(1.0, |h| (h.peak_nits / h.reference_white_nits) as f64);
    let of = (
        linear_luma(colour)?,
        range,
        linear_space(colour, hdr, range),
    );
    measure_values(
        lin,
        colour,
        alpha,
        weights,
        (width, height),
        depth,
        m,
        threads,
        of,
        cancel,
    )
}

/// [`measure_working`] of encoded values in `0..=1`: luma by BT.709's weights
/// on them, as editors do it.
#[expect(clippy::too_many_arguments)]
pub(crate) fn measure_encoded(
    values: &[f32],
    colour: usize,
    alpha: Option<&[f32]>,
    weights: Option<&[f32]>,
    size: (u32, u32),
    m: &Measure,
    threads: usize,
    cancel: Cancel,
) -> Result<ImageStats, PixlError> {
    let (luma, space) = match colour {
        1 => ([1.0, 0.0, 0.0], "the output's encoded grey"),
        _ => ([0.2126, 0.7152, 0.0722], "the output's encoded values"),
    };
    let of = (luma, 1.0, space.to_string());
    measure_values(
        values,
        colour,
        alpha,
        weights,
        size,
        Depth::F32,
        m,
        threads,
        of,
        cancel,
    )
}

/// `values` measured: `luma` weighs their channels, `range` is what the top
/// of a histogram stands for and `space` describes them.
#[expect(clippy::too_many_arguments)]
fn measure_values(
    values: &[f32],
    colour: usize,
    alpha: Option<&[f32]>,
    weights: Option<&[f32]>,
    (width, height): (u32, u32),
    depth: Depth,
    m: &Measure,
    threads: usize,
    (luma, range, space): ([f64; 3], f64, String),
    cancel: Cancel,
) -> Result<ImageStats, PixlError> {
    let start = Instant::now();
    let k = m.knobs(threads);
    let grid = Grid {
        width: width as usize,
        height: height as usize,
        alpha: alpha.map_or(Alpha::None, Alpha::Float),
    };
    let measured = Float { values, range }.run(colour, colour, luma, &grid, &k, weights, cancel);
    cancel.check("measure")?;
    let mut stats = finish(
        measured,
        &k,
        range,
        space,
        (
            width,
            height,
            (colour + usize::from(alpha.is_some())) as u8,
            depth,
        ),
        "measure.",
    )?;
    stats.analyze_ms = start.elapsed().as_millis() as u64;
    Ok(stats)
}

/// The luminance weights of the linear working space: PixlRGB's Y, or the
/// sample itself for grey.
fn linear_luma(colour: usize) -> Result<[f64; 3], PixlError> {
    if colour == 1 {
        return Ok([1.0, 0.0, 0.0]);
    }
    Ok(crate::color::pixlrgb::luma().map(f64::from))
}

/// How the linear working space is described in `ImageStats::space`.
fn linear_space(colour: usize, hdr: Option<HdrSignal>, range: f64) -> String {
    let base = if colour == 1 {
        "linear grey"
    } else {
        crate::color::pixlrgb::LINEAR_NAME
    };
    match hdr {
        Some(h) => format!(
            "{base}, 1.0 = {} cd/m², range 0..{range:.3}",
            h.reference_white_nits
        ),
        None => base.to_string(),
    }
}

/// The statistics from what the grid added up to. `range` is what the sums'
/// fractions are of; `(width, height, channels, depth)` describe what was
/// measured; `prefix` is where the knobs live in the request.
fn finish(
    (counts, sums, noise_estimate, scoped): Measured,
    k: &Knobs,
    range: f64,
    space: String,
    (width, height, channels, depth): (u32, u32, u8, Depth),
    prefix: &str,
) -> Result<ImageStats, PixlError> {
    let operation = if prefix.is_empty() {
        "analyze"
    } else {
        "measure"
    };
    if counts.visited == 0 {
        return Err(PixlError::unsupported(
            operation,
            format!(
                "no pixels were measured: every sampled pixel is fully transparent and `transparent` is Exclude — set {prefix}transparent to TransparentPixels::Include"
            ),
        ));
    }
    if counts.total == 0 {
        return Err(PixlError::unsupported(
            "weighted measure",
            "the plane on port `weights` is zero at every measured pixel, so there is nothing to weigh — connect a plane that selects something, or leave the port open",
        ));
    }
    let colour = sums.channel.len();
    // Σ weight, exactly: the pixel count when there are no weights.
    let n = counts.total as f64 / WEIGHT_ONE as f64;
    let luma_mean = sums.luma / n;
    let variance = (sums.luma_sq / n - luma_mean * luma_mean).max(0.0);
    let channel_mean: Vec<f64> = sums.channel.iter().map(|s| s / n).collect();
    let grey_world_gain = if colour == 3 {
        channel_mean
            .iter()
            .map(|&m| {
                if m > 0.0 {
                    Some((luma_mean / m) as f32)
                } else {
                    None
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    // The sums were taken on values as fractions of the range; the values
    // are reported in the domain's own units. A range of 1 multiplies
    // nothing. Ratios (the grey-world gains, saturation) and fractions are
    // the same either way and are left alone.
    let in_units = |v: f64| (v * range) as f32;
    let luma_percentiles = k
        .percentiles
        .iter()
        .map(|&p| Percentile {
            percentile: p,
            value: in_units(percentile_of(
                &counts.luma_histogram,
                counts.total,
                p as f64,
            )),
        })
        .collect();
    let hue_count = counts.hue.len();
    let hue_histogram = (0..hue_count)
        .map(|i| {
            let units = counts.hue[i];
            HueBin {
                hue_start: (i as f64 * 360.0 / hue_count as f64) as f32,
                hue_end: ((i + 1) as f64 * 360.0 / hue_count as f64) as f32,
                count: whole(units),
                mean_saturation: if units == 0 {
                    0.0
                } else {
                    (sums.hue_saturation[i] / (units as f64 / WEIGHT_ONE as f64)) as f32
                },
            }
        })
        .collect();
    let fraction = |units: &[u64]| -> Vec<f32> {
        units
            .iter()
            .map(|&c| (c as f64 / counts.total as f64) as f32)
            .collect()
    };

    let stats = ImageStats {
        width,
        height,
        channels,
        depth,
        domain: k.domain,
        space,
        range_max: range as f32,
        pixels_measured: whole(counts.total),
        histograms: counts
            .histograms
            .iter()
            .map(|h| Histogram {
                counts: h.iter().map(|&u| whole(u)).collect(),
            })
            .collect(),
        luma_histogram: Histogram {
            counts: counts.luma_histogram.iter().map(|&u| whole(u)).collect(),
        },
        luma_percentiles,
        luma_mean: in_units(luma_mean),
        luma_stddev: in_units(variance.sqrt()),
        channel_mean: channel_mean.iter().map(|&m| in_units(m)).collect(),
        clipped_low: fraction(&counts.clipped_low),
        clipped_high: fraction(&counts.clipped_high),
        grey_world_gain,
        mean_saturation: (sums.saturation / n) as f32,
        hue_histogram,
        neutral_pixels: whole(counts.neutral),
        noise: noise_estimate.map(|n| NoiseEstimate {
            luminance: in_units(n.luminance as f64),
            colour: n.colour.iter().map(|&c| in_units(c as f64)).collect(),
        }),
        scopes: scoped.transpose()?,
        analyze_ms: 0,
    };
    Ok(stats)
}

/// The measurement and, when asked, the noise, over one kind of samples.
trait SamplesDyn {
    #[expect(clippy::too_many_arguments)]
    fn run(
        &self,
        pixel_stride: usize,
        colour: usize,
        luma: [f64; 3],
        grid: &Grid,
        k: &Knobs,
        weights: Option<&[f32]>,
        cancel: Cancel,
    ) -> Measured;
}

/// What one pass over the samples gives: the counts, the float sums, the
/// noise, Pass 97's measurements and E76's scopes when asked.
type Measured = (
    Counts,
    Sums,
    Option<NoiseEstimate>,
    Option<Result<ScopeReport, PixlError>>,
);

impl<S: Samples> SamplesDyn for S {
    fn run(
        &self,
        pixel_stride: usize,
        colour: usize,
        luma: [f64; 3],
        grid: &Grid,
        k: &Knobs,
        weights: Option<&[f32]>,
        cancel: Cancel,
    ) -> Measured {
        let (counts, sums) = accumulate(self, pixel_stride, colour, luma, grid, k, weights, cancel);
        // A cancelled measurement skips the estimate; its caller's check
        // discards the rest.
        let estimate = (k.noise && !cancel.requested())
            .then(|| noise(self, pixel_stride, colour, luma, grid, k, weights));
        let scoped = k.scopes.filter(|_| !cancel.requested()).map(|spec| {
            scopes::measure(
                self,
                spec,
                &scopes::ScopeInput {
                    pixel_stride,
                    colour,
                    luma,
                    grid,
                    weights,
                    range: self.range(),
                },
                k,
                cancel,
            )
        });
        (counts, sums, estimate, scoped)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn knobs() -> Measure {
        Measure {
            at: MeasureAt::Working,
            domain: AnalysisDomain::Linear,
            bins: 256,
            percentiles: vec![0.0, 50.0, 100.0],
            clip_low: 0.0,
            clip_high: 1.0,
            hue_bins: 12,
            stride: 1,
            transparent: TransparentPixels::Exclude,
            noise: false,
            scopes: None,
        }
    }

    /// An SDR frame of linear samples, measured as a `Measure` node does.
    fn stats(
        (width, height): (u32, u32),
        colour: usize,
        lin: &[f32],
        alpha: Option<&[f32]>,
        m: &Measure,
    ) -> Result<ImageStats, PixlError> {
        assert_eq!(lin.len(), (width * height) as usize * colour);
        measure_working(
            lin,
            colour,
            alpha,
            None,
            (width, height),
            Depth::F32,
            m,
            4,
            None,
            Cancel::NONE,
        )
    }

    fn codes(samples: &[u8]) -> Vec<f32> {
        samples.iter().map(|&v| f32::from(v) / 255.0).collect()
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn a_flat_grey_field_has_one_occupied_bin_and_zero_stddev() {
        let s = stats((4, 4), 1, &codes(&[100; 16]), None, &knobs()).unwrap();
        assert_eq!((s.channels, s.pixels_measured), (1, 16));
        assert_eq!(s.histograms.len(), 1);
        let occupied: Vec<(usize, u64)> = s.histograms[0]
            .counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(i, &c)| (i, c))
            .collect();
        assert_eq!(occupied, vec![(100, 16)]);
        assert_eq!(s.luma_histogram, s.histograms[0]);
        assert!(close(s.luma_mean, 100.0 / 255.0));
        assert_eq!(s.luma_stddev, 0.0);
        assert_eq!(s.space, "linear grey");
        assert!(s.grey_world_gain.is_empty());
        assert!(s.hue_histogram.is_empty());
        assert_eq!(s.neutral_pixels, 16);
        assert_eq!(s.mean_saturation, 0.0);
    }

    #[test]
    fn percentiles_are_interpolated_within_a_bin() {
        // Four bins over 0..=1: 64/255 sits in bin 1, 192/255 in bin 3, four
        // pixels each. The 25th percentile is halfway through bin 1.
        let m = Measure {
            bins: 4,
            percentiles: vec![0.0, 25.0, 50.0, 75.0, 100.0],
            ..knobs()
        };
        let lin = codes(&[64, 64, 64, 64, 192, 192, 192, 192]);
        let s = stats((8, 1), 1, &lin, None, &m).unwrap();
        let values: Vec<f32> = s.luma_percentiles.iter().map(|p| p.value).collect();
        let want = [0.25, 0.375, 0.5, 0.875, 1.0];
        assert_eq!(values.len(), want.len());
        for (got, want) in values.iter().zip(want) {
            assert!(close(*got, want), "got {values:?}");
        }
        assert_eq!(s.luma_percentiles[1].percentile, 25.0);
    }

    #[test]
    fn clipping_fractions_count_only_the_extremes_the_caller_named() {
        // 10 grey pixels: two at 0, one at 5, five mid, two at 255.
        let lin = codes(&[0, 0, 5, 128, 128, 128, 128, 128, 255, 255]);
        for (name, clip_low, clip_high, low, high) in [
            ("tight", 0.0, 1.0, 0.2, 0.2),
            ("loose", 5.0 / 255.0, 128.0 / 255.0, 0.3, 0.7),
        ] {
            let m = Measure {
                clip_low,
                clip_high,
                ..knobs()
            };
            let s = stats((10, 1), 1, &lin, None, &m).unwrap();
            assert!(close(s.clipped_low[0], low), "{name}: {:?}", s.clipped_low);
            assert!(
                close(s.clipped_high[0], high),
                "{name}: {:?}",
                s.clipped_high
            );
        }
    }

    #[test]
    fn grey_world_gains_neutralise_a_colour_cast() {
        let lin = codes(&[200, 100, 100].repeat(16));
        let s = stats((4, 4), 3, &lin, None, &knobs()).unwrap();
        let gains: Vec<f32> = s
            .grey_world_gain
            .iter()
            .map(|g| g.expect("no channel mean is zero here"))
            .collect();
        assert_eq!(gains.len(), 3);
        assert!(gains[0] < 1.0 && gains[1] > 1.0 && gains[2] > 1.0);
        for (mean, gain) in s.channel_mean.iter().zip(&gains) {
            assert!(close(mean * gain, s.luma_mean), "{mean} × {gain}");
        }

        // A channel that is entirely zero has no finite gain.
        let lin = codes(&[200, 100, 0].repeat(4));
        let s = stats((2, 2), 3, &lin, None, &knobs()).unwrap();
        assert!(s.grey_world_gain[0].is_some());
        assert_eq!(s.grey_world_gain[2], None);
    }

    #[test]
    fn a_pure_hue_lands_in_the_right_bin_and_neutrals_are_counted_separately() {
        // Three pure green pixels (hue 120°), one grey.
        let lin = codes(&[0, 255, 0, 0, 255, 0, 0, 255, 0, 90, 90, 90]);
        let s = stats((4, 1), 3, &lin, None, &knobs()).unwrap();
        assert_eq!(s.hue_histogram.len(), 12);
        let green = &s.hue_histogram[4]; // 120..150
        assert_eq!((green.hue_start, green.hue_end), (120.0, 150.0));
        assert_eq!(green.count, 3);
        assert_eq!(green.mean_saturation, 1.0);
        assert_eq!(s.hue_histogram.iter().map(|b| b.count).sum::<u64>(), 3);
        assert_eq!((s.neutral_pixels, s.pixels_measured), (1, 4));
        assert!(close(s.mean_saturation, 0.75));
    }

    #[test]
    fn stride_measures_only_every_nth_pixel_on_each_axis() {
        // 4x4 grey; only the pixels on the even/even grid are white.
        let lin: Vec<f32> = (0..16)
            .map(|i| f32::from(u8::from(i % 2 == 0 && (i / 4) % 2 == 0)))
            .collect();
        // A stride longer than the image still measures the origin pixel.
        for (stride, measured, mean) in [(1, 16, 0.25), (2, 4, 1.0), (100, 1, 1.0)] {
            let m = Measure { stride, ..knobs() };
            let s = stats((4, 4), 1, &lin, None, &m).unwrap();
            assert_eq!(s.pixels_measured, measured, "stride {stride}");
            assert!(close(s.luma_mean, mean), "stride {stride}: {}", s.luma_mean);
        }
    }

    #[test]
    fn transparent_pixels_are_excluded_when_asked() {
        // Two opaque white pixels, two fully transparent black ones.
        let lin = codes(&[[255u8; 6], [0; 6]].concat());
        let alpha = [1.0, 1.0, 0.0, 0.0];
        for (transparent, measured, mean) in [
            (TransparentPixels::Exclude, 2, 1.0),
            (TransparentPixels::Include, 4, 0.5),
        ] {
            let m = Measure {
                transparent,
                ..knobs()
            };
            let s = stats((2, 2), 3, &lin, Some(&alpha), &m).unwrap();
            assert_eq!(s.pixels_measured, measured, "{transparent:?}");
            assert!(close(s.luma_mean, mean), "{transparent:?}: {}", s.luma_mean);
            assert_eq!(s.histograms.len(), 3, "alpha is never measured");
        }

        // Excluding every pixel leaves nothing to measure, and says so.
        let none = stats((1, 1), 1, &[0.2], Some(&[0.0]), &knobs());
        assert!(
            matches!(none, Err(PixlError::Unsupported { .. })),
            "{none:?}"
        );
    }

    #[test]
    fn every_measure_knob_is_checked_by_its_field() {
        type Break = fn(&mut Measure);
        let cases: [(&str, &str, Break); 13] = [
            ("one bin", "bins", |m| m.bins = 1),
            ("too many bins", "bins", |m| m.bins = 65537),
            ("over 100", "percentiles[1]", |m| {
                m.percentiles = vec![50.0, 100.5]
            }),
            ("NaN percentile", "percentiles[0]", |m| {
                m.percentiles = vec![f32::NAN]
            }),
            ("negative low", "clip_low", |m| m.clip_low = -0.1),
            ("NaN low", "clip_low", |m| m.clip_low = f32::NAN),
            ("high over 1", "clip_high", |m| m.clip_high = 1.5),
            ("NaN high", "clip_high", |m| m.clip_high = f32::NAN),
            ("low at high", "clip_low", |m| {
                (m.clip_low, m.clip_high) = (0.5, 0.5)
            }),
            ("no hue bins", "hue_bins", |m| m.hue_bins = 0),
            ("too many hue bins", "hue_bins", |m| m.hue_bins = 361),
            ("no stride", "stride", |m| m.stride = 0),
            ("encoded working", "domain", |m| {
                m.domain = AnalysisDomain::Encoded
            }),
        ];
        assert!(knobs().validate().is_ok());
        for (name, knob, broken) in cases {
            let mut m = knobs();
            broken(&mut m);
            match m.validate() {
                Err(PixlError::InvalidRequest { field, .. }) => {
                    assert_eq!(field, format!("measure.{knob}"), "{name}")
                }
                other => panic!("{name}: expected a refusal, got {other:?}"),
            }
        }
    }

    /// Two greys, 0.2 counted a quarter and 0.8 three quarters: the mean is
    /// 0.65, the variance 0.25·0.04 + 0.75·0.64 − 0.65² = 0.0675, and the
    /// median lies a third of the way through the upper value's bin (the
    /// quarter below it leaves 0.25 of that bin's 0.75 to cross).
    #[test]
    fn a_weight_plane_counts_each_pixel_by_its_weight() {
        let weighted = |weights: [f32; 2]| {
            measure_working(
                &[0.2, 0.8],
                1,
                None,
                Some(&weights),
                (2, 1),
                Depth::F32,
                &knobs(),
                4,
                None,
                Cancel::NONE,
            )
        };
        let s = weighted([0.25, 0.75]).unwrap();
        assert_eq!(s.pixels_measured, 1);
        assert!(close(s.luma_mean, 0.65), "{}", s.luma_mean);
        assert!(close(s.luma_stddev, 0.0675f32.sqrt()), "{}", s.luma_stddev);
        let median = s.luma_percentiles[1].value;
        assert!(close(median, (204.0 + 1.0 / 3.0) / 256.0), "{median}");
        let e = weighted([0.0, 0.0]).unwrap_err();
        assert!(matches!(e, PixlError::Unsupported { .. }), "{e:?}");
    }

    #[test]
    fn a_cancelled_measurement_stops_and_returns_nothing() {
        let token = crate::CancelToken::new();
        token.cancel();
        let m = Measure {
            noise: true,
            ..knobs()
        };
        let got = measure_working(
            &vec![0.35; 300 * 200 * 3],
            3,
            None,
            None,
            (300, 200),
            Depth::F32,
            &m,
            4,
            None,
            Cancel::of(Some(&token)),
        );
        assert!(
            matches!(&got, Err(PixlError::Cancelled { stage }) if stage == "measure"),
            "{got:?}"
        );
    }
}
