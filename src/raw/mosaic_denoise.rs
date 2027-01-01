//! Noise reduction on the Bayer mosaic (Pass 95b): a RAW denoiser (PMRID,
//! Wang et al., ECCV 2020) run on the four colour planes of the mosaic,
//! after the scale and before the white balance — where the noise is still
//! each photosite's own, before the demosaic spreads it into its neighbours
//! and the matrix mixes it across colours.
//!
//! The model is trained for one sensor at one noise level. The **k-Sigma
//! transform** carries another frame onto it: a photosite's noise variance
//! is `k·x + σ²` (shot noise growing with the signal `x`, read noise below
//! it), and an affine map per plane takes a frame with its own `(k, σ²)` to
//! values whose noise is the model's at its anchor. The model's answer is
//! taken back the same way. The frame's `(k, σ²)` is the caller's to state
//! ([`MosaicNoise`]): numbers, a DNG's NoiseProfile, or a reading of the
//! frame's own flat areas.
//!
//! What happens, in order, on the scaled mosaic of the area the develop
//! reads (values `(v − black) / (white − black)`):
//! 1. the photosites are packed into the planes R, Gr (the green on red's
//!    row), Gb and B, one sample per 2 × 2 cell; a last odd row or column
//!    is no whole cell and is left as it is;
//! 2. each plane is clamped into `0..=1` (the model was trained on clipped
//!    values; the samples moved are counted), put through the transform,
//!    and multiplied by the model's input scale;
//! 3. the model runs tiled ([`crate::ai::tiling`]) on the planes, which are
//!    half the frame each way;
//! 4. the answer is taken back through the transform and unpacked; a
//!    photosite at or above clip (`≥ 1`) keeps its own value, so the
//!    highlight step finds the same photosites clipped.
//!
//! The rest of the develop reads this mosaic in place of the sensor's, band
//! by band, so every band and every region is the whole frame's develop.

use crate::ai::{ModelInput, ModelRan, ModelRef};
use crate::error::PixlError;

/// A RAW denoiser on the Bayer mosaic, for [`crate::RawMode::Scene`]'s
/// `mosaic_denoise`. Bayer sensors only: an X-Trans mosaic is refused by
/// `raw.mosaic_denoise`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MosaicDenoise {
    /// The denoiser model and its noise anchor.
    pub model: RawDenoiserRef,
    /// The frame's noise, which the transform carries onto the model's.
    pub noise: MosaicNoise,
}

/// Where the frame's noise `variance = k·x + σ²` comes from, `x` the scaled
/// photosite value (`0` black, `1` white). No default: the model is only as
/// good as this. Stated for the mosaic denoiser (`raw.mosaic_denoise.noise`)
/// and for a learned demosaic's noise map (`raw.demosaic.noise.noise`, Pass
/// 138); what is refused is refused by the field it is stated in.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum MosaicNoise {
    /// Stated, the same for every plane: `k > 0`, `σ² ≥ 0`.
    Stated {
        /// Shot noise slope in sensor units (0 black, 1 white), finite and
        /// above 0.
        k: f32,
        /// Read noise variance in the same units squared, finite and at least
        /// 0.
        sigma2: f32,
    },
    /// The DNG's NoiseProfile (tag 51041: `S` and `O` per colour plane, or
    /// one pair for all, in the same units), refused by
    /// `raw.mosaic_denoise.noise` when the file carries none — a camera
    /// format never does.
    DngNoiseProfile,
    /// Read from the frame's own flat areas, plane by plane: tiles of 8 × 8
    /// plane samples (16 × 16 photosites) clear of clip, each tile's noise
    /// read from its samples less the mean of their four neighbours in the
    /// plane; in each of 32 brightness bins holding at least 16 tiles the
    /// quietest quarter's edge (its 25th percentile, corrected for where
    /// that lies in a variance read from 64 samples) stands for the bin;
    /// `(k, σ²)` is the line through the bins, weighted by their tiles;
    /// a `σ²` the line puts below 0 is held at 0
    /// ([`NoiseFit::sigma2_held_at_zero`]). Refused by the field it is
    /// stated in when a plane has fewer than three such bins, spanning
    /// less than 0.05, or reads a noise that does not grow with the
    /// signal. The report gives each plane's fit.
    ///
    /// An X-Trans mosaic (a learned demosaic's noise map) is read from its
    /// green photosites alone, Pass 143: the filter's 2 × 2 green blocks,
    /// one contrast a block (`(a − b − c + d) / 2`, which the scene's level
    /// and slope leave), tiles of 12 × 12 blocks clear of clip, 256
    /// brightness bins holding at least 100 tiles, each bin's 2nd
    /// percentile (corrected for a variance of 143 degrees of freedom), and
    /// the line through at least three bins spanning 0.01. Red and blue
    /// have no neighbour of their colour and are told green's line: the
    /// noise is in sensor units before the white balance, where the filter
    /// over a photosite does not change it. The report's G carries the
    /// fit, R and B none.
    Measured,
    /// [`MosaicNoise::Measured`]'s reading with `σ²` also read near black
    /// (Pass 143): the same tiles, the same line and **the same `k`, to
    /// the bit**; the two differ in `σ²` alone. The line is led by its
    /// bright bins and `σ²` shows only near black, so tiles under 1/32 of
    /// the range are also binned 1/1024 wide (X-Trans: 1/256), and over
    /// the four darkest such bins holding enough tiles (16; X-Trans 100)
    /// the floor is the tile-weighted mean of the bin's quiet edge less
    /// `k` times its brightness. `σ²` is the larger of the line's own and
    /// that floor, never below 0: the floor can only raise it
    /// ([`NoiseFit::floor_tiles`]). A tile the file's black level has cut
    /// (more than 1 in 16 samples at exactly 0, none below) stays out of
    /// the floor's bins. Refused as `Measured` is.
    MeasuredFloor,
    /// [`MosaicNoise::MeasuredFloor`] read from green alone (0.21.0, E64):
    /// on a Bayer mosaic Gr's and Gb's tiles are taken together (each bin
    /// holds both planes' tiles, Gr's sums then Gb's) and one line is
    /// drawn through them by `MeasuredFloor`'s rules, with its floor; R and
    /// B are told that line, as X-Trans's are: the noise is in sensor
    /// units before the white balance, where the filter over a photosite
    /// does not change it. Refused only when green has no line (`the green
    /// planes have …`), by the field it is stated in. The report's Gr and
    /// Gb carry the fit, R and B none. On an X-Trans mosaic it is
    /// `MeasuredFloor`, to the bit (green is all it reads). Stating the
    /// reported line back (`Stated { k, sigma2 }`) gives the same noise,
    /// to the bit, without the reading.
    MeasuredGreenFloor,
}

impl MosaicNoise {
    /// How a measured noise reads the frame; `None` for one that is not
    /// read from it.
    pub(crate) fn reading(self) -> Option<Read> {
        match self {
            MosaicNoise::Stated { .. } | MosaicNoise::DngNoiseProfile => None,
            MosaicNoise::Measured => Some(Read {
                floor: false,
                green: false,
            }),
            MosaicNoise::MeasuredFloor => Some(Read {
                floor: true,
                green: false,
            }),
            MosaicNoise::MeasuredGreenFloor => Some(Read {
                floor: true,
                green: true,
            }),
        }
    }
}

/// How a measured noise reads a mosaic: `floor` as [`fit_bins`]'s, and
/// `green` to read one line from a Bayer mosaic's two greens for all four
/// planes ([`MosaicNoise::MeasuredGreenFloor`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Read {
    pub floor: bool,
    pub green: bool,
}

/// A RAW denoiser model as the engine runs it: one input of the four packed
/// planes (`[1, 4, H, W]`, `f32`, R Gr Gb B) and one output the same shape.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RawDenoiserRef {
    /// The model file and how its session is made.
    pub model: ModelRef,
    /// The input tensor's name.
    pub input: String,
    /// The output tensor's name.
    pub output: String,
    /// How the planes (half the frame each way) are cut to fit.
    pub tiling: ModelInput,
    /// The noise the model was trained at, and its units.
    pub anchor: KSigmaAnchor,
}

/// A RAW denoiser's anchor for the k-Sigma transform: its training sensor's
/// noise at the anchor ISO, `variance = k·y + σ²` in that sensor's codes
/// above black (`y = x · white`), and the factor the transformed values are
/// multiplied by on the way in (divided by on the way out). PMRID's: the
/// OPPO Reno 10x at ISO 1600, `k` 0.96793, `σ²` 2.97945, `white` 959,
/// `scale` 256.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct KSigmaAnchor {
    /// Noise slope in the training sensor's codes, finite and above 0.
    pub k: f32,
    /// Read noise variance in codes squared, finite and at least 0.
    pub sigma2: f32,
    /// White level above black in codes, finite and above 0.
    pub white: f32,
    /// Factor on the transformed values going in, finite and above 0.
    pub scale: f32,
}

/// What the mosaic denoiser did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MosaicDenoiseReport {
    /// The model that ran.
    pub model: ModelRan,
    /// Where the noise came from: `"stated"`, `"the DNG's NoiseProfile"`,
    /// `"measured"`, `"measured, with the floor"` or `"measured from
    /// green, with the floor"`.
    pub noise_from: String,
    /// Each plane's noise as the transform used it: R, Gr, Gb, B.
    pub planes: Vec<MosaicPlaneNoise>,
    /// Model passes over the planes.
    pub tiles: u32,
    /// Plane samples clamped into `0..=1` on the way into the model.
    pub input_clipped: u64,
    /// Photosites at or above clip, which kept their own value.
    pub kept_at_clip: u64,
    /// Building the session; 0 on a caller's `ModelSession`.
    pub model_load_ms: u64,
    /// On a caller's `ModelSession`, how long the develop waited for it.
    pub session_wait_ms: Option<u64>,
    pub model_ms: u64,
}

/// One plane's noise, `variance = k·x + σ²` with `x` the scaled value.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MosaicPlaneNoise {
    /// `"R"`, `"Gr"`, `"Gb"` or `"B"`; for an X-Trans sensor's learned
    /// demosaic `"R"`, `"G"` or `"B"`.
    pub plane: String,
    /// The variance's slope in `x`.
    pub k: f32,
    /// The variance at `x = 0`, in scaled units squared.
    pub sigma2: f32,
    /// How a measured noise read it; `None` otherwise, and for the planes
    /// told green's line: an X-Trans sensor's R and B, and a Bayer
    /// sensor's under [`MosaicNoise::MeasuredGreenFloor`] (whose Gr and Gb
    /// carry the same fit).
    pub fit: Option<NoiseFit>,
}

/// A measured plane's line, and what it stood on.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NoiseFit {
    /// Brightness bins the line went through.
    pub bins: u32,
    /// Flat tiles in them.
    pub tiles: u32,
    /// The fit's weighted R² over the bins.
    pub r2: f32,
    /// The line's `σ²` was below 0 and it was held at 0; under
    /// [`MosaicNoise::MeasuredFloor`], the frame's darkest tiles also
    /// read no floor above it.
    pub sigma2_held_at_zero: bool,
    /// The dark tiles [`MosaicNoise::MeasuredFloor`] read `σ²` from
    /// (Pass 143), when the frame's darkest flat levels read more noise
    /// than the line gives them; 0 when the line's own `σ²` stood, and
    /// always under `Measured`.
    pub floor_tiles: u32,
}

const PLANE_NAMES: [&str; 4] = ["R", "Gr", "Gb", "B"];

impl MosaicDenoise {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let m = &self.model;
        let at = format!("{field}.model");
        m.model.validate(&format!("{at}.model"))?;
        m.tiling.validate(&format!("{at}.tiling"))?;
        if m.input.is_empty() {
            return Err(PixlError::invalid(
                &format!("{at}.input"),
                "name the model's input tensor",
            ));
        }
        if m.output.is_empty() {
            return Err(PixlError::invalid(
                &format!("{at}.output"),
                "name the model's output tensor",
            ));
        }
        let a = m.anchor;
        for (name, v, zero) in [
            ("k", a.k, false),
            ("sigma2", a.sigma2, true),
            ("white", a.white, false),
            ("scale", a.scale, false),
        ] {
            if !v.is_finite() || v < 0.0 || (!zero && v == 0.0) {
                return Err(PixlError::invalid(
                    &format!("{at}.anchor.{name}"),
                    format!(
                        "must be finite and {}, got {v}",
                        if zero { "at least 0" } else { "above 0" }
                    ),
                ));
            }
        }
        self.noise.validate(&format!("{field}.noise"))
    }
}

impl MosaicNoise {
    /// A stated noise's own numbers; `field` is this value's.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if let MosaicNoise::Stated { k, sigma2 } = *self {
            if !k.is_finite() || k <= 0.0 {
                return Err(PixlError::invalid(
                    &format!("{field}.k"),
                    format!(
                        "must be finite and above 0 (shot noise grows with the signal), got {k}"
                    ),
                ));
            }
            if !sigma2.is_finite() || sigma2 < 0.0 {
                return Err(PixlError::invalid(
                    &format!("{field}.sigma2"),
                    format!("must be finite and at least 0, got {sigma2}"),
                ));
            }
        }
        Ok(())
    }
}

/// Where each packed plane's samples sit in a Bayer cell whose top left is
/// the area's origin: `(row, column)` of R, Gr, Gb and B. `None` for a
/// filter array that is not Bayer.
pub(crate) fn bayer_offsets(cfa: &crate::demosaic::Cfa) -> Option<[(usize, usize); 4]> {
    if cfa.layout() != Some(crate::demosaic::Layout::Bayer) {
        return None;
    }
    let at = |c: usize| {
        (0..2)
            .flat_map(|y| (0..2).map(move |x| (y, x)))
            .find(|&(y, x)| cfa.colour(y, x) == c)
    };
    let (r, b) = (at(0)?, at(2)?);
    // The greens share a row with red and with blue.
    Some([r, (r.0, 1 - r.1), (b.0, 1 - b.1), b])
}

/// The `w × h` mosaic's whole cells as four interleaved planes, `(w/2) ×
/// (h/2)` samples of R, Gr, Gb, B.
pub(crate) fn pack(mosaic: &[f32], w: usize, h: usize, at: &[(usize, usize); 4]) -> Vec<f32> {
    let (pw, ph) = (w / 2, h / 2);
    let mut out = Vec::with_capacity(pw * ph * 4);
    for i in 0..ph {
        for j in 0..pw {
            for &(dy, dx) in at {
                out.push(mosaic[(2 * i + dy) * w + 2 * j + dx]);
            }
        }
    }
    out
}

/// The planes back into the mosaic's whole cells.
pub(crate) fn unpack(
    planes: &[f32],
    mosaic: &mut [f32],
    w: usize,
    h: usize,
    at: &[(usize, usize); 4],
) {
    let (pw, ph) = (w / 2, h / 2);
    for i in 0..ph {
        for j in 0..pw {
            for (p, &(dy, dx)) in at.iter().enumerate() {
                mosaic[(2 * i + dy) * w + 2 * j + dx] = planes[(i * pw + j) * 4 + p];
            }
        }
    }
}

/// The k-Sigma transform for one plane whose noise is `(k, σ²)` in scaled
/// units: `forward(x)` is what the model is fed, `inverse` takes its answer
/// back. In the model's codes (`y = x · white`) the frame's noise is
/// `(k · white, σ² · white²)`; the map is upstream's
/// `y' = y · k_a/k + (σ²/k² − σ_a²/k_a²) · k_a`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct KSigma {
    gain: f64,
    offset: f64,
    white: f64,
    scale: f64,
}

impl KSigma {
    pub(crate) fn new(anchor: KSigmaAnchor, k: f64, sigma2: f64) -> KSigma {
        let white = anchor.white as f64;
        let (k, s) = (k * white, sigma2 * white * white);
        let (ka, sa) = (anchor.k as f64, anchor.sigma2 as f64);
        KSigma {
            gain: ka / k,
            offset: (s / (k * k) - sa / (ka * ka)) * ka,
            white,
            scale: anchor.scale as f64,
        }
    }

    pub(crate) fn forward(&self, x: f32) -> f32 {
        ((x as f64 * self.white * self.gain + self.offset) / self.white * self.scale) as f32
    }

    pub(crate) fn inverse(&self, v: f32) -> f32 {
        ((v as f64 / self.scale * self.white - self.offset) / self.gain / self.white) as f32
    }
}

/// Each plane's `(k, σ²)` from a DNG's NoiseProfile, given per colour
/// (red, green, blue): the greens take green's.
pub(crate) fn from_profile(profile: &[[f64; 2]]) -> Option<[(f64, f64); 4]> {
    let of = |c: usize| {
        let [s, o] = *profile.get(c).or_else(|| profile.first())?;
        (s.is_finite() && o.is_finite() && s > 0.0).then_some((s, o.max(0.0)))
    };
    Some([of(0)?, of(1)?, of(1)?, of(2)?])
}

/// Plane samples per side of a measuring tile.
const TILE: usize = 8;
/// Brightness bins over `0..1`.
const BINS: usize = 32;
/// Tiles a bin needs to stand for its brightness.
const BIN_TILES: usize = 16;
/// A tile holding a sample at or above this is not flat noise.
const NEAR_CLIP: f32 = 0.98;

/// Below this brightness a flat tile also joins the floor's bins.
const DARK: f64 = 1.0 / 32.0;
/// A Bayer plane's floor bins over `0..DARK`: 1/1024 wide.
const DARK_BINS: usize = 32;
/// The darkest floor bins holding enough tiles that the floor is read
/// from.
const FLOOR_BINS: usize = 4;

/// A dark tile's place among `count` floor bins over `0..DARK`. None for
/// a tile at or above [`DARK`], and for one the file's black level has
/// cut: more than 1 in 16 of its `samples` at exactly 0 and none below,
/// which is a camera that stores nothing under black, where a dark tile's
/// noise reads low.
fn dark_bin(
    mean: f64,
    count: usize,
    samples: usize,
    zeros: usize,
    negative: bool,
) -> Option<usize> {
    let cut = !negative && zeros * 16 > samples;
    let bin = (mean.max(0.0) / DARK * count as f64) as usize;
    (bin < count && !cut).then_some(bin)
}

/// One plane's measured line, or why there is none.
pub(crate) type Fit = Result<(f64, f64, NoiseFit), String>;

/// One plane's flat tiles as they are read, tile row by tile row from the
/// top: per brightness bin, (Σ mean, each tile's variance). Rows added in
/// any banding give the sums of the plane read whole, in the same order.
struct PlaneTiles {
    bins: Vec<(f64, Vec<f64>)>,
    /// The same of the tiles under [`DARK`], in the floor's finer bins.
    dark: Vec<(f64, Vec<f64>)>,
}

impl PlaneTiles {
    fn new() -> PlaneTiles {
        PlaneTiles {
            bins: vec![(0.0, Vec::new()); BINS],
            dark: vec![(0.0, Vec::new()); DARK_BINS],
        }
    }

    /// Read tile rows `tiles` of plane `p`. `planes` holds rows `r0..` of the
    /// `pw × ph` planes (interleaved R Gr Gb B): the tiles' own, and one
    /// row above and below them where the plane has one.
    fn add(
        &mut self,
        planes: &[f32],
        (pw, ph): (usize, usize),
        r0: usize,
        p: usize,
        tiles: std::ops::Range<usize>,
    ) {
        let at = |i: usize, j: usize| planes[((i - r0) * pw + j) * 4 + p] as f64;
        for ti in tiles {
            for tj in 0..pw / TILE {
                let (i0, j0) = (ti * TILE, tj * TILE);
                let (mut sum, mut sq, mut n, mut clipped) = (0.0f64, 0.0f64, 0usize, false);
                let (mut zeros, mut negative) = (0usize, false);
                for i in i0..i0 + TILE {
                    for j in j0..j0 + TILE {
                        let v = at(i, j);
                        clipped |= v as f32 >= NEAR_CLIP;
                        zeros += usize::from(v == 0.0);
                        negative |= v < 0.0;
                        sum += v;
                        // The residual against the four neighbours in the
                        // plane (clamped at the plane's edge).
                        let up = at(i.saturating_sub(1), j);
                        let down = at((i + 1).min(ph - 1), j);
                        let left = at(i, j.saturating_sub(1));
                        let right = at(i, (j + 1).min(pw - 1));
                        let r = v - (up + down + left + right) / 4.0;
                        sq += r * r;
                        n += 1;
                    }
                }
                if clipped {
                    continue;
                }
                let mean = sum / n as f64;
                // For independent noise of variance v, the residual's is
                // 1.25 v.
                let var = sq / n as f64 / 1.25;
                let bin = ((mean.max(0.0) * BINS as f64) as usize).min(BINS - 1);
                self.bins[bin].0 += mean;
                self.bins[bin].1.push(var);
                if let Some(bin) = dark_bin(mean, DARK_BINS, n, zeros, negative) {
                    self.dark[bin].0 += mean;
                    self.dark[bin].1.push(var);
                }
            }
        }
    }

    /// The line through the bins, for plane `p`'s name; `floor` as
    /// [`fit_bins`]'s.
    fn fit(self, p: usize, floor: bool) -> Fit {
        fit_bins(self.bins, self.dark, &Reading::plane(p), floor)
    }

    /// Gr's tiles (`self`) and Gb's together, bin by bin: Gr's sum plus
    /// Gb's, Gr's variances then Gb's. Each plane's own were added in the
    /// same order whatever the banding, so the pair is too.
    fn with(self, gb: PlaneTiles) -> PlaneTiles {
        let join = |a: Vec<(f64, Vec<f64>)>, b: Vec<(f64, Vec<f64>)>| {
            a.into_iter()
                .zip(b)
                .map(|((sa, mut va), (sb, vb))| {
                    va.extend(vb);
                    (sa + sb, va)
                })
                .collect()
        };
        PlaneTiles {
            bins: join(self.bins, gb.bins),
            dark: join(self.dark, gb.dark),
        }
    }
}

/// The four planes' lines from four planes' tiles (R, Gr, Gb, B) as `read`
/// says: each its own, or under `green` one line from Gr's and Gb's for
/// all four (R's and B's tiles are not looked at).
fn fit_planes([r, gr, gb, b]: [PlaneTiles; 4], read: Read) -> [Fit; 4] {
    if read.green {
        let green = gr.with(gb);
        let g = fit_bins(green.bins, green.dark, &Reading::green(), read.floor);
        return [g.clone(), g.clone(), g.clone(), g];
    }
    [
        r.fit(0, read.floor),
        gr.fit(1, read.floor),
        gb.fit(2, read.floor),
        b.fit(3, read.floor),
    ]
}

/// How a set of tiles becomes a line: whose they are, and which of a
/// bin's tiles stands for the bin.
struct Reading {
    /// A refusal's subject with its verb: "the R plane has".
    has: String,
    /// "the R plane's noise".
    noise: String,
    /// Tiles a bin needs to stand for its brightness.
    bin_tiles: usize,
    /// The bin's quietest `1 / quietest` of its tiles: their edge stands
    /// for the bin.
    quietest: usize,
    /// Where that edge lies in a variance read from one tile, of the true
    /// one.
    of_true: f64,
    /// The brightness the bins must span.
    span: f64,
}

impl Reading {
    /// A Bayer plane's tiles of 8 × 8 samples: the 25th percentile, which
    /// for a variance read from n samples lies about 0.6745·√(2/n) below
    /// the true one.
    fn plane(p: usize) -> Reading {
        Reading {
            has: format!("the {} plane has", PLANE_NAMES[p]),
            noise: format!("the {} plane's noise", PLANE_NAMES[p]),
            ..Reading::green()
        }
    }

    /// Gr's and Gb's tiles together ([`MosaicNoise::MeasuredGreenFloor`]):
    /// a plane's rules.
    fn green() -> Reading {
        Reading {
            has: "the green planes have".to_string(),
            noise: "the green planes' noise".to_string(),
            bin_tiles: BIN_TILES,
            quietest: 4,
            of_true: 1.0 - 0.6745 * (2.0 / (TILE * TILE) as f64).sqrt(),
            span: 0.05,
        }
    }

    /// X-Trans green's tiles of 12 × 12 blocks: the 2nd percentile (normal
    /// deviate −2.0537) of a variance with 143 degrees of freedom, by
    /// Wilson and Hilferty's cube.
    fn green_blocks() -> Reading {
        let ninth = 2.0 / (9.0 * (BLOCK_TILE * BLOCK_TILE - 1) as f64);
        Reading {
            has: "green's 2 × 2 blocks have".to_string(),
            noise: "the noise of green's 2 × 2 blocks".to_string(),
            bin_tiles: BLOCK_BIN_TILES,
            quietest: 50,
            of_true: (1.0 - ninth - 2.0537 * ninth.sqrt()).powi(3),
            span: 0.01,
        }
    }
}

/// One plane's measured line from the planes held whole; `floor` as
/// [`fit_bins`]'s.
#[cfg(test)]
pub(crate) fn measure_plane(planes: &[f32], pw: usize, ph: usize, p: usize, floor: bool) -> Fit {
    let mut tiles = PlaneTiles::new();
    tiles.add(planes, (pw, ph), 0, p, 0..ph / TILE);
    tiles.fit(p, floor)
}

/// The four planes' lines from the planes held whole, as `read` says
/// ([`fit_planes`]): with `green` false, [`measure_plane`]'s on each.
pub(crate) fn measure_planes(planes: &[f32], pw: usize, ph: usize, read: Read) -> [Fit; 4] {
    let tiles = [0, 1, 2, 3].map(|p| {
        let mut tiles = PlaneTiles::new();
        if !read.green || p == 1 || p == 2 {
            tiles.add(planes, (pw, ph), 0, p, 0..ph / TILE);
        }
        tiles
    });
    fit_planes(tiles, read)
}

/// Tile rows per band of [`measure_banded`]: 256 photosite rows.
const MEASURE_BAND: usize = 16;

/// The four planes' lines read band by band from a `w × h` mosaic nobody
/// holds whole: `rows(y, n)` hands over its scaled rows `y..y + n`, `at`
/// places the planes in a cell ([`bayer_offsets`]). The tiles, their
/// neighbours and the order of every sum are [`measure_plane`]'s on the
/// whole mosaic's planes, so the lines are the same to the bit. `read` as
/// [`measure_planes`]'s.
pub(crate) fn measure_banded(
    w: usize,
    h: usize,
    at: &[(usize, usize); 4],
    read: Read,
    rows: &mut dyn FnMut(usize, usize) -> Result<Vec<f32>, PixlError>,
) -> Result<[Fit; 4], PixlError> {
    let (pw, ph) = (w / 2, h / 2);
    let mut tiles = [(); 4].map(|_| PlaneTiles::new());
    let count = ph / TILE;
    let mut t0 = 0;
    while t0 < count {
        let t1 = (t0 + MEASURE_BAND).min(count);
        // The band's plane rows and a neighbour row each side.
        let (lo, hi) = ((t0 * TILE).saturating_sub(1), (t1 * TILE + 1).min(ph));
        let mosaic = rows(2 * lo, 2 * (hi - lo))?;
        let planes = pack(&mosaic, w, 2 * (hi - lo), at);
        drop(mosaic);
        for (p, plane) in tiles.iter_mut().enumerate() {
            if !read.green || p == 1 || p == 2 {
                plane.add(&planes, (pw, ph), lo, p, t0..t1);
            }
        }
        t0 = t1;
    }
    Ok(fit_planes(tiles, read))
}

/// The floor the darkest tiles read against a line of slope `k`: over
/// the [`FLOOR_BINS`] darkest of `dark`'s bins holding enough tiles, the
/// tile-weighted mean of each bin's quiet edge (the line's own quantile
/// and correction) less `k` times its brightness, and the tiles it stood
/// on. `None` when no bin holds enough.
fn floor(dark: &mut [(f64, Vec<f64>)], k: f64, reading: &Reading) -> Option<(f64, usize)> {
    let (mut sum, mut tiles, mut bins) = (0.0f64, 0usize, 0usize);
    for (means, vars) in dark.iter_mut() {
        if vars.len() < reading.bin_tiles {
            continue;
        }
        vars.sort_by(f64::total_cmp);
        let q = vars[vars.len() / reading.quietest] / reading.of_true;
        let n = vars.len() as f64;
        sum += n * (q - k * (*means / n));
        tiles += vars.len();
        bins += 1;
        if bins == FLOOR_BINS {
            break;
        }
    }
    (bins > 0).then_some((sum / tiles as f64, tiles))
}

/// The line through `reading`'s bins, or why there is none. Its `σ²` is
/// the line's own, held at 0 ([`MosaicNoise::Measured`]); with `with_floor`
/// it is what `dark`'s tiles read where that is more ([`floor`],
/// [`MosaicNoise::MeasuredFloor`]). `k` is the line's either way.
fn fit_bins(
    mut bins: Vec<(f64, Vec<f64>)>,
    mut dark: Vec<(f64, Vec<f64>)>,
    reading: &Reading,
    with_floor: bool,
) -> Fit {
    let mut points: Vec<(f64, f64, f64)> = Vec::new();
    let mut tiles = 0usize;
    for (sum, vars) in &mut bins {
        if vars.len() < reading.bin_tiles {
            continue;
        }
        vars.sort_by(f64::total_cmp);
        let q = vars[vars.len() / reading.quietest] / reading.of_true;
        points.push((*sum / vars.len() as f64, q, vars.len() as f64));
        tiles += vars.len();
    }
    let span = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max)
        - points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    if points.len() < 3 || span < reading.span {
        return Err(format!(
            "{} {} brightness levels with enough flat area (3 are needed, spanning {} of the range; these span {:.3})",
            reading.has,
            points.len(),
            reading.span,
            span.max(0.0)
        ));
    }
    let wsum: f64 = points.iter().map(|p| p.2).sum();
    let mx = points.iter().map(|p| p.2 * p.0).sum::<f64>() / wsum;
    let my = points.iter().map(|p| p.2 * p.1).sum::<f64>() / wsum;
    let sxx: f64 = points.iter().map(|p| p.2 * (p.0 - mx).powi(2)).sum();
    let sxy: f64 = points.iter().map(|p| p.2 * (p.0 - mx) * (p.1 - my)).sum();
    let syy: f64 = points.iter().map(|p| p.2 * (p.1 - my).powi(2)).sum();
    let k = sxy / sxx;
    if !(k.is_finite() && k > 0.0) {
        return Err(format!(
            "{} does not grow with the signal (slope {k:.3e})",
            reading.noise
        ));
    }
    let line = my - k * mx;
    // The line is led by its bright bins and σ² shows only near black:
    // where the darkest tiles read more than the line gives them, theirs
    // is the floor. It can only raise σ²; `k` is the line's.
    let read = if with_floor {
        floor(&mut dark, k, reading)
    } else {
        None
    };
    let (sigma2, floor_tiles) = match read {
        Some((read, tiles)) if read > line.max(0.0) => (read, tiles),
        _ => (line.max(0.0), 0),
    };
    let r2 = if syy > 0.0 {
        sxy * sxy / (sxx * syy)
    } else {
        1.0
    };
    Ok((
        k,
        sigma2,
        NoiseFit {
            bins: points.len() as u32,
            tiles: tiles as u32,
            r2: r2 as f32,
            sigma2_held_at_zero: line < 0.0 && floor_tiles == 0,
            floor_tiles: floor_tiles as u32,
        },
    ))
}

/// Photosites from one of an X-Trans filter's green blocks to the next.
const BLOCK_STEP: usize = 3;
/// Blocks per side of a measuring tile: 36 × 36 photosites.
const BLOCK_TILE: usize = 12;
/// Brightness bins over `0..1` for green's blocks.
const BLOCK_BINS: usize = 256;
/// Tiles of blocks a bin needs to stand for its brightness.
const BLOCK_BIN_TILES: usize = 100;
/// Tile rows per band of [`measure_blocks`]: 288 photosite rows.
const BLOCK_BAND: usize = 8;
/// Green's floor bins over `0..DARK`: the line's own width, 1/256.
const BLOCK_DARK_BINS: usize = 8;

/// Where a filter's 2 × 2 green blocks start, from its origin: the first
/// block's row and column, the others every third photosite each way.
/// `None` unless the tile is X-Trans's 6 × 6 with its four blocks so.
pub(crate) fn green_blocks(cfa: &crate::demosaic::Cfa) -> Option<(usize, usize)> {
    if cfa.size() != (6, 6) {
        return None;
    }
    let green = |y: usize, x: usize| cfa.colour(y, x) == 1;
    let starts: Vec<(usize, usize)> = (0..6)
        .flat_map(|y| (0..6).map(move |x| (y, x)))
        .filter(|&(y, x)| green(y, x) && green(y, x + 1) && green(y + 1, x) && green(y + 1, x + 1))
        .collect();
    let &(y, x) = starts.first()?;
    let first = (y % BLOCK_STEP, x % BLOCK_STEP);
    (starts.len() == 4
        && starts
            .iter()
            .all(|&(y, x)| (y % BLOCK_STEP, x % BLOCK_STEP) == first))
    .then_some(first)
}

/// Green's line read from a `w × h` X-Trans mosaic nobody holds whole,
/// whose green blocks start at `first` ([`green_blocks`]): `rows(y, n)`
/// hands over its scaled rows `y..y + n`.
///
/// A block `a b / c d` gives one contrast, `(a − b − c + d) / 2`: the
/// scene's level and its slope across the block cancel, and independent
/// noise of variance `v` leaves variance `v`. A tile is 12 × 12 blocks
/// clear of clip; its variance is its contrasts' about their own mean (a
/// fixed difference between a block's places is not noise), its brightness
/// the mean of its photosites. Tiles are read row by row from the top,
/// whatever the banding, so the line is the whole mosaic's to the bit.
pub(crate) fn measure_blocks(
    w: usize,
    h: usize,
    first: (usize, usize),
    floor: bool,
    rows: &mut dyn FnMut(usize, usize) -> Result<Vec<f32>, PixlError>,
) -> Result<Fit, PixlError> {
    let (y0, x0) = first;
    let blocks = |photosites: usize, first: usize| {
        if photosites < first + 2 {
            0
        } else {
            (photosites - first - 2) / BLOCK_STEP + 1
        }
    };
    let (across, down) = (blocks(w, x0) / BLOCK_TILE, blocks(h, y0) / BLOCK_TILE);
    let side = BLOCK_STEP * BLOCK_TILE;
    let n = (BLOCK_TILE * BLOCK_TILE) as f64;
    let mut bins = vec![(0.0f64, Vec::new()); BLOCK_BINS];
    let mut dark = vec![(0.0f64, Vec::new()); BLOCK_DARK_BINS];
    let mut t0 = 0;
    while t0 < down {
        let t1 = (t0 + BLOCK_BAND).min(down);
        let top = y0 + t0 * side;
        // The last tile row's blocks end a row short of its 36.
        let band = rows(top, ((t1 - t0) * side).min(h - top))?;
        let at = |y: usize, x: usize| f64::from(band[(y - top) * w + x]);
        for ti in t0..t1 {
            for tj in 0..across {
                let (mut sum, mut c1, mut c2, mut clipped) = (0.0f64, 0.0f64, 0.0f64, false);
                let (mut zeros, mut negative) = (0usize, false);
                for i in ti * BLOCK_TILE..(ti + 1) * BLOCK_TILE {
                    for j in tj * BLOCK_TILE..(tj + 1) * BLOCK_TILE {
                        let (y, x) = (y0 + BLOCK_STEP * i, x0 + BLOCK_STEP * j);
                        let (a, b) = (at(y, x), at(y, x + 1));
                        let (c, d) = (at(y + 1, x), at(y + 1, x + 1));
                        clipped |= a.max(b).max(c).max(d) as f32 >= NEAR_CLIP;
                        zeros += [a, b, c, d].iter().filter(|&&v| v == 0.0).count();
                        negative |= a.min(b).min(c).min(d) < 0.0;
                        sum += a + b + c + d;
                        let contrast = (a - b - c + d) / 2.0;
                        c1 += contrast;
                        c2 += contrast * contrast;
                    }
                }
                if clipped {
                    continue;
                }
                let mean = sum / (4.0 * n);
                let bin = ((mean.max(0.0) * BLOCK_BINS as f64) as usize).min(BLOCK_BINS - 1);
                let var = (c2 - c1 * c1 / n) / (n - 1.0);
                bins[bin].0 += mean;
                bins[bin].1.push(var);
                let photosites = 4 * BLOCK_TILE * BLOCK_TILE;
                if let Some(bin) = dark_bin(mean, BLOCK_DARK_BINS, photosites, zeros, negative) {
                    dark[bin].0 += mean;
                    dark[bin].1.push(var);
                }
            }
        }
        t0 = t1;
    }
    Ok(fit_bins(bins, dark, &Reading::green_blocks(), floor))
}

/// Each plane's noise (R, Gr, Gb, B) as `noise` states it, for a sensor
/// whose NoiseProfile is `profile`; `measure(read)` reads the four planes'
/// lines when `noise` is measured ([`MosaicNoise::reading`]):
/// [`measure_planes`] on planes held whole, [`measure_banded`] otherwise.
/// `field` holds the `noise` value refused. Any plane without a line
/// refuses the frame ([`plane_readings`] says each plane's).
pub(crate) fn plane_noise(
    noise: MosaicNoise,
    profile: Option<&[[f64; 2]]>,
    measure: &mut dyn FnMut(Read) -> Result<[Fit; 4], PixlError>,
    field: &str,
) -> Result<(String, Vec<MosaicPlaneNoise>), PixlError> {
    let (from, planes) = plane_readings(noise, profile, measure, &format!("{field}.noise"))?;
    let planes = planes
        .into_iter()
        .map(|plane| {
            plane.map_err(|(_, why)| {
                PixlError::invalid(
                    &format!("{field}.noise"),
                    format!("the frame's noise cannot be read: {why} — state it with MosaicNoise::Stated"),
                )
            })
        })
        .collect::<Result<_, _>>()?;
    Ok((from, planes))
}

/// One plane's noise, or its name and why it has none.
pub(crate) type PlaneReading = Result<MosaicPlaneNoise, (String, String)>;

/// [`plane_noise`], each plane's line or why there is none, the frame
/// refused only by `noise` itself (a NoiseProfile the file lacks), by
/// `noise_field`, the field that holds it.
pub(crate) fn plane_readings(
    noise: MosaicNoise,
    profile: Option<&[[f64; 2]]>,
    measure: &mut dyn FnMut(Read) -> Result<[Fit; 4], PixlError>,
    noise_field: &str,
) -> Result<(String, Vec<PlaneReading>), PixlError> {
    let named = |p: usize, k: f64, s: f64, fit: Option<NoiseFit>| MosaicPlaneNoise {
        plane: PLANE_NAMES[p].to_string(),
        k: k as f32,
        sigma2: s as f32,
        fit,
    };
    match (noise, noise.reading()) {
        (MosaicNoise::Stated { k, sigma2 }, _) => Ok((
            "stated".into(),
            (0..4)
                .map(|p| Ok(named(p, k as f64, sigma2 as f64, None)))
                .collect(),
        )),
        (_, None) => {
            let pairs = profile.and_then(from_profile).ok_or_else(|| {
                PixlError::invalid(
                    noise_field,
                    "this file carries no usable NoiseProfile (a camera format never does) — use MosaicNoise::Measured, or state it",
                )
            })?;
            Ok((
                "the DNG's NoiseProfile".into(),
                pairs
                    .iter()
                    .enumerate()
                    .map(|(p, &(k, s))| Ok(named(p, k, s, None)))
                    .collect(),
            ))
        }
        (_, Some(read)) => {
            let out = measure(read)?
                .into_iter()
                .enumerate()
                .map(|(p, fit)| match fit {
                    // Under `green`, R and B are told the greens' line and
                    // carry no fit of their own.
                    Ok((k, s, fit)) => Ok(named(
                        p,
                        k,
                        s,
                        (!read.green || p == 1 || p == 2).then_some(fit),
                    )),
                    Err(why) => Err((PLANE_NAMES[p].to_string(), why)),
                })
                .collect();
            let from = match (read.green, read.floor) {
                (true, _) => "measured from green, with the floor",
                (false, true) => "measured, with the floor",
                (false, false) => "measured",
            };
            Ok((from.into(), out))
        }
    }
}

/// Denoise the scaled mosaic `mosaic` (`w × h`, the area the develop
/// reads, whose filter array from its origin is `cfa`) in place.
#[expect(clippy::too_many_arguments)]
pub(crate) fn run(
    md: &MosaicDenoise,
    mosaic: &mut [f32],
    w: usize,
    h: usize,
    cfa: &crate::demosaic::Cfa,
    profile: Option<&[[f64; 2]]>,
    sessions: crate::ai::session::Sessions<'_>,
    cancel: crate::cancel::Cancel,
) -> Result<MosaicDenoiseReport, PixlError> {
    use crate::ai::runtime::PlanesModel;
    use crate::ai::tiling::run_tiled_with;

    const FIELD: &str = "raw.mosaic_denoise";
    let at = bayer_offsets(cfa).ok_or_else(|| {
        PixlError::invalid(
            FIELD,
            format!(
                "the `{}` colour filter array is not Bayer, and the mosaic denoiser takes Bayer planes — set mosaic_denoise to None",
                cfa.name()
            ),
        )
    })?;
    let (pw, ph) = (w / 2, h / 2);
    if pw == 0 || ph == 0 {
        return Err(PixlError::invalid(
            FIELD,
            format!("a {w}×{h} area holds no whole Bayer cell"),
        ));
    }
    let mut planes = pack(mosaic, w, h, &at);
    let (noise_from, noise) = plane_noise(
        md.noise,
        profile,
        &mut |read| Ok(measure_planes(&planes, pw, ph, read)),
        FIELD,
    )?;
    let maps: Vec<KSigma> = noise
        .iter()
        .map(|n| KSigma::new(md.model.anchor, n.k as f64, n.sigma2 as f64))
        .collect();
    let mut input_clipped = 0u64;
    for px in planes.as_chunks_mut::<4>().0 {
        for (v, map) in px.iter_mut().zip(&maps) {
            let c = v.clamp(0.0, 1.0);
            input_clipped += u64::from(c != *v);
            *v = map.forward(c);
        }
    }
    let (mut model, loaded) = PlanesModel::load(
        &md.model.model,
        &md.model.input,
        &md.model.output,
        &md.model.tiling,
        4,
        &format!("{FIELD}.model"),
        sessions,
        cancel,
    )?;
    let start = std::time::Instant::now();
    let (mut out, tiles) = run_tiled_with(
        &mut model,
        &planes,
        pw as u32,
        ph as u32,
        &md.model.tiling,
        &format!("{FIELD}.model"),
        (cancel, "decode"),
    )?;
    let model_ms = start.elapsed().as_millis() as u64;
    drop(model);
    for px in out.as_chunks_mut::<4>().0 {
        for (v, map) in px.iter_mut().zip(&maps) {
            *v = map.inverse(*v);
        }
    }
    // Clip stays where it was: those photosites keep their own value.
    let before: Vec<f32> = mosaic.to_vec();
    unpack(&out, mosaic, w, h, &at);
    let mut kept_at_clip = 0u64;
    for (v, &b) in mosaic.iter_mut().zip(&before) {
        if b >= 1.0 {
            kept_at_clip += 1;
            *v = b;
        }
    }
    Ok(MosaicDenoiseReport {
        model: loaded.ran,
        noise_from,
        planes: noise,
        tiles,
        input_clipped,
        kept_at_clip,
        model_load_ms: loaded.load_ms,
        session_wait_ms: loaded.wait_ms,
        model_ms,
    })
}

/// For tests: a deterministic `w × h` mosaic of eight flat bands of
/// brightness across the frame (each the middle of a 1/256 bin), every
/// photosite `level × tint` of its colour plus noise `k·x + σ² + bend·x²`.
#[cfg(test)]
pub(crate) fn test_noisy_mosaic(
    cfa: &crate::demosaic::Cfa,
    (k, s, bend): (f64, f64, f64),
    w: usize,
    h: usize,
) -> Vec<f32> {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut normal = || {
        let mut u = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let (a, b) = (u().max(1e-300), u());
        (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    };
    let tint = [0.5, 1.0, 0.7];
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let band = (x / 36 * 8 / (w / 36)).min(7);
            let level = (2.5 + 8.0 * band as f64) / 256.0;
            let v = level * tint[cfa.colour(y, x)];
            out[y * w + x] = (v + (k * v + s + bend * v * v).sqrt() * normal()) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PMRID: KSigmaAnchor = KSigmaAnchor {
        k: 0.967_931_3,
        sigma2: 2.979_452_9,
        white: 959.0,
        scale: 256.0,
    };

    #[test]
    fn the_transform_is_upstreams_and_undoes_itself() {
        // At the anchor's own noise the map is the identity times the scale.
        let w = PMRID.white as f64;
        let same = KSigma::new(PMRID, PMRID.k as f64 / w, PMRID.sigma2 as f64 / (w * w));
        assert!((same.forward(0.25) - 64.0).abs() < 1e-3);
        // Upstream's numbers at ISO 6400 (export_pmrid.py's poly1d).
        let iso = 6400.0f64;
        let k = 0.0005995267 * iso + 0.00868861;
        let s = 7.11772e-7 * iso * iso + 6.514934e-4 * iso + 0.11492713;
        let map = KSigma::new(PMRID, k / w, s / (w * w));
        let (ka, sa) = (PMRID.k as f64, PMRID.sigma2 as f64);
        let x = 0.3f64;
        let up = ((x * w) * (ka / k) + (s / (k * k) - sa / (ka * ka)) * ka) / w * 256.0;
        assert!((map.forward(x as f32) as f64 - up).abs() < 1e-3 * up.abs().max(1.0));
        for x in [-0.01f32, 0.0, 0.001, 0.2, 0.75, 1.0] {
            assert!((map.inverse(map.forward(x)) - x).abs() < 1e-5, "{x}");
        }
    }

    #[test]
    fn every_bayer_phase_packs_red_first_and_unpacks_exactly() {
        for name in ["RGGB", "GRBG", "GBRG", "BGGR"] {
            let colours = name
                .bytes()
                .map(|c| match c {
                    b'R' => 0,
                    b'G' => 1,
                    _ => 2,
                })
                .collect();
            let cfa = crate::demosaic::Cfa::new(2, 2, colours).unwrap();
            let at = bayer_offsets(&cfa).unwrap();
            assert_eq!(cfa.colour(at[0].0, at[0].1), 0, "{name}");
            assert_eq!(cfa.colour(at[1].0, at[1].1), 1, "{name}");
            assert_eq!(at[1].0, at[0].0, "{name}: Gr shares red's row");
            assert_eq!(cfa.colour(at[2].0, at[2].1), 1, "{name}");
            assert_eq!(cfa.colour(at[3].0, at[3].1), 2, "{name}");
            let (w, h) = (7, 5);
            let mosaic: Vec<f32> = (0..w * h).map(|i| i as f32).collect();
            let planes = pack(&mosaic, w, h, &at);
            assert_eq!(planes.len(), 3 * 2 * 4);
            let mut back = vec![-1.0; w * h];
            unpack(&planes, &mut back, w, h, &at);
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let whole = x < 6 && y < 4;
                    assert_eq!(back[i] == mosaic[i], whole, "{name} ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn a_noise_profile_gives_each_plane_its_colour() {
        let per = [[1e-4, 2e-6], [2e-4, 3e-6], [3e-4, 4e-6]];
        let p = from_profile(&per).unwrap();
        assert_eq!(p[0], (1e-4, 2e-6));
        assert_eq!(p[1], p[2]);
        assert_eq!(p[3], (3e-4, 4e-6));
        let one = from_profile(&[[5e-4, -1e-7]]).unwrap();
        assert!(one.iter().all(|&q| q == (5e-4, 0.0)));
        assert_eq!(from_profile(&[[0.0, 1e-6]]), None);
    }

    /// A deterministic Poisson-Gaussian mosaic plane set: a ramp of flat
    /// patches, noise `k·x + σ²` drawn from a SplitMix64 sequence.
    fn noisy_planes(k: f64, s: f64, pw: usize, ph: usize) -> Vec<f32> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut normal = || {
            let mut u = || {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
            };
            let (a, b) = (u().max(1e-300), u());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        };
        let mut out = vec![0f32; pw * ph * 4];
        for i in 0..ph {
            for j in 0..pw {
                // Patches of 8 × 8, brightness rising across the frame.
                let level = 0.02 + 0.85 * ((j / TILE) as f64 / (pw / TILE) as f64);
                for p in 0..4 {
                    let sd = (k * level + s).sqrt();
                    out[(i * pw + j) * 4 + p] = (level + sd * normal()) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn measured_noise_reads_a_known_line() {
        let (k, s) = (4e-4, 2e-6);
        let (pw, ph) = (512, 256);
        let planes = noisy_planes(k, s, pw, ph);
        for p in 0..4 {
            let (mk, ms, fit) = measure_plane(&planes, pw, ph, p, false).unwrap();
            assert!(
                (mk / k - 1.0).abs() < 0.15,
                "plane {p}: k {mk:.3e} against {k:.3e}"
            );
            assert!(ms < 2e-5, "plane {p}: σ² {ms:.3e}");
            assert!(fit.bins >= 3 && fit.r2 > 0.9, "{fit:?}");
        }
    }

    #[test]
    fn a_frame_without_flat_levels_is_refused_by_its_field() {
        // One brightness only: no line to draw.
        let planes = vec![0.5f32; 64 * 64 * 4];
        let mut measure = |read| Ok(measure_planes(&planes, 64, 64, read));
        for noise in [
            MosaicNoise::Measured,
            MosaicNoise::MeasuredFloor,
            MosaicNoise::MeasuredGreenFloor,
            MosaicNoise::DngNoiseProfile,
        ] {
            let err = plane_noise(noise, None, &mut measure, "raw.mosaic_denoise").unwrap_err();
            assert!(
                matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "raw.mosaic_denoise.noise"),
                "{noise:?}: {err:?}"
            );
        }
        // A stated noise's own numbers, by the field it is stated in.
        for (noise, want) in [
            (
                MosaicNoise::Stated {
                    k: 0.0,
                    sigma2: 0.0,
                },
                "at.noise.k",
            ),
            (
                MosaicNoise::Stated {
                    k: f32::NAN,
                    sigma2: 0.0,
                },
                "at.noise.k",
            ),
            (
                MosaicNoise::Stated {
                    k: 1e-4,
                    sigma2: -1e-9,
                },
                "at.noise.sigma2",
            ),
            (
                MosaicNoise::Stated {
                    k: 1e-4,
                    sigma2: f32::INFINITY,
                },
                "at.noise.sigma2",
            ),
        ] {
            match noise.validate("at.noise") {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
                other => panic!("{noise:?}: {other:?}"),
            }
        }
        for noise in [
            MosaicNoise::Stated {
                k: 1e-4,
                sigma2: 0.0,
            },
            MosaicNoise::Measured,
            MosaicNoise::MeasuredFloor,
            MosaicNoise::MeasuredGreenFloor,
            MosaicNoise::DngNoiseProfile,
        ] {
            assert!(noise.validate("at.noise").is_ok());
        }
    }

    /// The noise read band by band from a mosaic nobody holds whole is the
    /// noise read from its planes held whole, to the bit: an odd width and
    /// height (a last column and row in no cell), more tile rows than one
    /// band, and every band asked for its own rows and a neighbour row each
    /// side, never the frame.
    #[test]
    fn measuring_in_bands_is_measuring_the_planes_whole() {
        let (k, s) = (4e-4, 2e-6);
        let (pw, ph) = (160, 8 * (2 * MEASURE_BAND + 3) + 5);
        let planes = noisy_planes(k, s, pw, ph);
        // The planes as a mosaic (RGGB: R, Gr, Gb, B at these cell places),
        // one more column and row than its whole cells.
        let at = [(0, 0), (0, 1), (1, 0), (1, 1)];
        let (w, h) = (2 * pw + 1, 2 * ph + 1);
        let mut mosaic = vec![0.25f32; w * h];
        unpack(&planes, &mut mosaic, w, h, &at);
        for (floor, green) in [(false, false), (true, false), (true, true)] {
            let mut asked = Vec::new();
            let read = Read { floor, green };
            let banded = measure_banded(w, h, &at, read, &mut |y, n| {
                asked.push((y, n));
                Ok(mosaic[y * w..(y + n) * w].to_vec())
            })
            .unwrap();
            assert_eq!(asked.len(), 3, "{asked:?}");
            assert!(
                asked
                    .iter()
                    .all(|&(_, n)| n <= 2 * (MEASURE_BAND * TILE + 2))
            );
            let whole = measure_planes(&planes, pw, ph, read);
            for (p, (fit, whole)) in banded.into_iter().zip(whole).enumerate() {
                let (bk, bs, bfit) = fit.unwrap();
                let (wk, ws, wfit) = whole.unwrap();
                assert_eq!((bk.to_bits(), bs.to_bits()), (wk.to_bits(), ws.to_bits()));
                assert_eq!(bfit, wfit, "plane {p}");
                assert!((bk / k - 1.0).abs() < 0.2, "plane {p}: k {bk:.3e}");
            }
        }
    }

    /// X-Trans's tile as LibRaw states the X-T1's, and the same seen from
    /// one photosite right and two down.
    fn xtrans(shift: (usize, usize)) -> crate::demosaic::Cfa {
        let letters = b"GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG";
        let colours = letters
            .iter()
            .map(|l| match l {
                b'R' => 0,
                b'G' => 1,
                _ => 2,
            })
            .collect();
        crate::demosaic::Cfa::new(6, 6, colours)
            .unwrap()
            .shifted(shift.0, shift.1)
    }

    #[test]
    fn x_trans_green_blocks_are_found_from_any_origin() {
        assert_eq!(green_blocks(&xtrans((0, 0))), Some((0, 0)));
        for (x, y) in [(1, 0), (0, 1), (2, 2), (4, 5), (3, 3)] {
            let cfa = xtrans((x, y));
            let (y0, x0) = green_blocks(&cfa).unwrap();
            assert!(y0 < 3 && x0 < 3);
            for (by, bx) in [(0, 0), (0, 3), (3, 0), (3, 3)] {
                for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    assert_eq!(cfa.colour(y0 + by + dy, x0 + bx + dx), 1, "({x}, {y})");
                }
            }
        }
        // A Bayer tile has no such block.
        let bayer = crate::demosaic::Cfa::new(2, 2, vec![0, 1, 1, 2]).unwrap();
        assert_eq!(green_blocks(&bayer), None);
    }

    #[test]
    fn x_trans_noise_is_read_from_greens_blocks_and_in_bands_as_whole() {
        let (k, s) = (3e-4, 1e-6);
        let cfa = xtrans((1, 2));
        // More than two bands of tile rows, and a ragged edge each way.
        let (w, h) = (36 * 72 + 7, 36 * (2 * BLOCK_BAND + 3) + 20);
        let mosaic = test_noisy_mosaic(&cfa, (k, s, 0.0), w, h);
        let first = green_blocks(&cfa).unwrap();
        let mut asked = Vec::new();
        let (bk, bs, bfit) = measure_blocks(w, h, first, false, &mut |y, n| {
            asked.push((y, n));
            Ok(mosaic[y * w..(y + n) * w].to_vec())
        })
        .unwrap()
        .unwrap();
        assert_eq!(asked.len(), 3, "{asked:?}");
        assert!(
            asked
                .iter()
                .all(|&(y, n)| n <= 36 * BLOCK_BAND && y + n <= h)
        );
        assert!((bk / k - 1.0).abs() < 0.15, "k {bk:.3e} against {k:.3e}");
        assert!(bs < 1e-5, "σ² {bs:.3e}");
        assert!(bfit.bins >= 3 && bfit.r2 > 0.9, "{bfit:?}");
        // The whole mosaic handed over at once reads the same line.
        let whole = measure_blocks(w, h, first, false, &mut |y, n| {
            Ok(mosaic[y * w..(y + n) * w].to_vec())
        })
        .unwrap()
        .unwrap();
        assert_eq!(
            (bk.to_bits(), bs.to_bits()),
            (whole.0.to_bits(), whole.1.to_bits())
        );
        // One brightness: no line, and the refusal says whose.
        let flat = measure_blocks(w, h, first, true, &mut |_, n| Ok(vec![0.25; w * n])).unwrap();
        assert!(flat.unwrap_err().starts_with("green's 2 × 2 blocks have "));
    }

    /// Planes whose noise bends upward, `k·x + σ² + bend·x²`, so the line
    /// through the bright bins runs under the dark ones: the first eight
    /// tile columns are dark (four levels under 0.01, each the middle of a
    /// 1/1024 bin, side by side so a tile's neighbours are near its own
    /// level), the others rise from 0.15. `cut`: nothing is stored under
    /// black.
    fn bent_planes((k, s, bend): (f64, f64, f64), pw: usize, ph: usize, cut: bool) -> Vec<f32> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut normal = || {
            let mut u = || {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
            };
            let (a, b) = (u().max(1e-300), u());
            (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
        };
        let columns = pw / TILE;
        let mut out = vec![0f32; pw * ph * 4];
        for i in 0..ph {
            for j in 0..pw {
                let t = j / TILE;
                let level = if t < 8 {
                    (2.5 + 2.0 * (t / 2) as f64) / 1024.0
                } else {
                    0.05 + 0.8 * (t as f64 / columns as f64)
                };
                for p in 0..4 {
                    let sd = (k * level + s + bend * level * level).sqrt();
                    let v = level + sd * normal();
                    out[(i * pw + j) * 4 + p] = if cut { v.max(0.0) } else { v } as f32;
                }
            }
        }
        out
    }

    #[test]
    fn the_floor_is_read_from_the_darkest_tiles_when_the_line_runs_under_them() {
        let (k, s, bend) = (4e-4, 4e-6, 2e-4);
        let (pw, ph) = (512, 256);
        let planes = bent_planes((k, s, bend), pw, ph, false);
        for p in 0..4 {
            let (mk, ms, fit) = measure_plane(&planes, pw, ph, p, true).unwrap();
            // The bend steepens the line and its own σ² falls under 0; the
            // dark tiles still read the floor they hold.
            assert!(mk > k, "plane {p}: k {mk:.3e}");
            assert!(
                ms > 0.5 * s && ms < 1.3 * s,
                "plane {p}: σ² {ms:.3e} against {s:.3e}"
            );
            assert!(fit.floor_tiles >= 64 && !fit.sigma2_held_at_zero, "{fit:?}");
            // `Measured` reads the same line and holds its σ² at 0: the
            // two readings part in σ² and in what they say of it, alone.
            let (lk, ls, line) = measure_plane(&planes, pw, ph, p, false).unwrap();
            assert_eq!(lk.to_bits(), mk.to_bits(), "plane {p}");
            assert_eq!(ls, 0.0, "plane {p}");
            assert!(line.sigma2_held_at_zero && line.floor_tiles == 0);
            assert_eq!(
                (line.bins, line.tiles, line.r2.to_bits()),
                (fit.bins, fit.tiles, fit.r2.to_bits())
            );
        }
        // Without the bend the line's own σ² stands where it is the
        // larger (these planes' steps between levels lift it): never less
        // than the dark tiles hold.
        let straight = bent_planes((k, s, 0.0), pw, ph, false);
        for p in 0..4 {
            let (mk, ms, _) = measure_plane(&straight, pw, ph, p, true).unwrap();
            assert!((mk / k - 1.0).abs() < 0.15, "plane {p}: k {mk:.3e}");
            assert!(ms > 0.5 * s && ms < 2e-5, "plane {p}: σ² {ms:.3e}");
        }
    }

    #[test]
    fn tiles_cut_at_black_stay_out_of_the_floor() {
        let (pw, ph) = (512, 256);
        let whole = bent_planes((4e-4, 4e-6, 2e-4), pw, ph, false);
        let cut = bent_planes((4e-4, 4e-6, 2e-4), pw, ph, true);
        for p in 0..4 {
            let (_, _, all) = measure_plane(&whole, pw, ph, p, true).unwrap();
            let (_, cs, kept) = measure_plane(&cut, pw, ph, p, true).unwrap();
            // The darkest level's tiles hold a visible share of zeros and
            // nothing below: they are left out, and the floor is read from
            // the levels above them.
            assert!(
                kept.floor_tiles > 0 && kept.floor_tiles < all.floor_tiles,
                "plane {p}: {} of {}",
                kept.floor_tiles,
                all.floor_tiles
            );
            assert!(cs > 0.0, "plane {p}");
        }
        // The rule, tile by tile: a share of zeros with nothing below is a
        // cut; zeros among negatives are a sensor's own noise about black.
        assert_eq!(dark_bin(0.002, DARK_BINS, 64, 5, false), None);
        assert_eq!(dark_bin(0.002, DARK_BINS, 64, 4, false), Some(2));
        assert_eq!(dark_bin(0.002, DARK_BINS, 64, 9, true), Some(2));
        assert_eq!(dark_bin(-0.001, DARK_BINS, 64, 0, true), Some(0));
        assert_eq!(dark_bin(DARK, DARK_BINS, 64, 0, true), None);
        assert_eq!(dark_bin(0.03, BLOCK_DARK_BINS, 576, 0, false), Some(7));
    }

    #[test]
    fn x_trans_greens_floor_is_read_from_its_darkest_tiles() {
        let (k, s, bend) = (3e-4, 4e-6, 5e-4);
        let cfa = xtrans((0, 0));
        let (w, h) = (36 * 72, 36 * 20);
        let mosaic = test_noisy_mosaic(&cfa, (k, s, bend), w, h);
        let first = green_blocks(&cfa).unwrap();
        let read = |floor| {
            measure_blocks(w, h, first, floor, &mut |y, n| {
                Ok(mosaic[y * w..(y + n) * w].to_vec())
            })
            .unwrap()
            .unwrap()
        };
        let (mk, ms, fit) = read(true);
        assert!(mk > k, "k {mk:.3e}");
        assert!(ms > 0.4 * s && ms < 1.3 * s, "σ² {ms:.3e} against {s:.3e}");
        assert!(
            fit.floor_tiles >= 100 && !fit.sigma2_held_at_zero,
            "{fit:?}"
        );
        // `Measured`: the same line, its σ² the line's own.
        let (lk, ls, line) = read(false);
        assert_eq!(lk.to_bits(), mk.to_bits());
        assert!(ls < ms && line.floor_tiles == 0, "σ² {ls:.3e}, {line:?}");
    }

    /// The two measured readings as a request states them: `Measured` is
    /// the line alone, `MeasuredFloor` the same `k` and the floor, and the
    /// report says which was read.
    #[test]
    fn the_floor_is_read_only_when_it_is_asked_for() {
        let (pw, ph) = (512, 256);
        let planes = bent_planes((4e-4, 4e-6, 2e-4), pw, ph, false);
        let mut asked = Vec::new();
        let mut measure = |read: Read| {
            asked.push(read.floor);
            Ok(measure_planes(&planes, pw, ph, read))
        };
        let (from, line) = plane_noise(MosaicNoise::Measured, None, &mut measure, "at").unwrap();
        let (with, floored) =
            plane_noise(MosaicNoise::MeasuredFloor, None, &mut measure, "at").unwrap();
        assert_eq!(asked, [false, true]);
        assert_eq!(
            (from.as_str(), with.as_str()),
            ("measured", "measured, with the floor")
        );
        for (l, f) in line.iter().zip(&floored) {
            assert_eq!(l.k.to_bits(), f.k.to_bits(), "{}", l.plane);
            assert!(l.sigma2 == 0.0 && f.sigma2 > 2e-6, "{l:?} {f:?}");
            let (lf, ff) = (l.fit.as_ref().unwrap(), f.fit.as_ref().unwrap());
            assert!(lf.floor_tiles == 0 && ff.floor_tiles > 0);
        }
    }

    /// E64: a frame whose blue plane has one brightness is refused under
    /// `Measured` and `MeasuredFloor`, and under `MeasuredGreenFloor` reads
    /// one line from both greens' tiles for all four planes; the greens
    /// carry the fit, R and B none, and stating that line back is the same
    /// noise to the bit. A frame whose greens have one brightness is
    /// refused by `MeasuredGreenFloor` too, naming the greens.
    #[test]
    fn measured_green_tells_red_and_blue_the_greens_line() {
        let (k, s) = (4e-4, 2e-6);
        let (pw, ph) = (512, 256);
        let mut planes = bent_planes((k, s, 0.0), pw, ph, false);
        for px in planes.as_chunks_mut::<4>().0 {
            px[3] = 0.5;
        }
        let mut measure = |read| Ok(measure_planes(&planes, pw, ph, read));
        for noise in [MosaicNoise::Measured, MosaicNoise::MeasuredFloor] {
            let err = plane_noise(noise, None, &mut measure, "at").unwrap_err();
            assert!(
                matches!(err, PixlError::InvalidRequest { ref field, ref detail } if field == "at.noise" && detail.contains("the B plane has")),
                "{noise:?}: {err:?}"
            );
        }
        let (from, green) =
            plane_noise(MosaicNoise::MeasuredGreenFloor, None, &mut measure, "at").unwrap();
        assert_eq!(from, "measured from green, with the floor");
        let names: Vec<&str> = green.iter().map(|p| p.plane.as_str()).collect();
        assert_eq!(names, ["R", "Gr", "Gb", "B"]);
        for p in &green {
            assert_eq!(
                (p.k.to_bits(), p.sigma2.to_bits()),
                (green[1].k.to_bits(), green[1].sigma2.to_bits())
            );
            assert_eq!(p.fit.is_some(), p.plane == "Gr" || p.plane == "Gb", "{p:?}");
        }
        assert!((green[1].k as f64 / k - 1.0).abs() < 0.2, "{:?}", green[1]);
        // The two greens' tiles together: twice one plane's.
        let one = measure_plane(&planes, pw, ph, 1, true).unwrap().2;
        assert_eq!(green[1].fit.as_ref().unwrap().tiles, 2 * one.tiles);
        let stated = MosaicNoise::Stated {
            k: green[1].k,
            sigma2: green[1].sigma2,
        };
        let (_, again) = plane_noise(stated, None, &mut measure, "at").unwrap();
        for (a, g) in again.iter().zip(&green) {
            assert_eq!(
                (a.k.to_bits(), a.sigma2.to_bits()),
                (g.k.to_bits(), g.sigma2.to_bits())
            );
        }
        // Every plane but R flat: green has no line, and the frame is
        // refused by the field, naming the greens; each plane's reading
        // says why.
        let flat = bent_planes((k, s, 0.0), pw, ph, false)
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|px| [px[0], 0.5, 0.5, 0.5])
            .collect::<Vec<f32>>();
        let mut measure = |read| Ok(measure_planes(&flat, pw, ph, read));
        let err =
            plane_noise(MosaicNoise::MeasuredGreenFloor, None, &mut measure, "at").unwrap_err();
        assert!(
            matches!(err, PixlError::InvalidRequest { ref field, ref detail } if field == "at.noise" && detail.contains("the green planes have")),
            "{err:?}"
        );
        let (_, read) =
            plane_readings(MosaicNoise::MeasuredFloor, None, &mut measure, "at.noise").unwrap();
        let unread: Vec<&str> = read
            .iter()
            .filter_map(|r| r.as_ref().err().map(|(plane, _)| plane.as_str()))
            .collect();
        assert_eq!(unread, ["Gr", "Gb", "B"]);
        assert!(read[0].is_ok());
    }
}
