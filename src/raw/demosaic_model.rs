//! A learned demosaic for `RawMode::Scene` (Pass 95's rest): demosaicnet
//! (Gharbi et al., SIGGRAPH Asia 2016, MIT), Bayer or X-Trans, in place of
//! PPG or Markesteijn ([`SceneDemosaic::Model`]).
//!
//! It runs on the mosaic every demosaic reads: the area's photosites after
//! the scale, the mosaic denoiser if any, the white balance and the
//! highlight step (each band's own arithmetic). The answer is made in
//! bands of the whole frame's tile grid ([`Learned`]), each band asking for
//! the mosaic rows its windows read. In order:
//! 1. **scale-to-fit:** the area's samples are divided by
//!    `k = min(4, max(1, the area's largest sample after the band steps))`
//!    (one constant for the area, so any banding and thread count gives the
//!    same `k`): white balance and a reconstructed highlight take samples
//!    past 1, and the model, trained on images, reads `0..=1`. It was
//!    chosen by eye on a red sofa (2026-10-07); the cap at 4 is a
//!    guard (a sun would make `k` 10–50 and darken every pixel
//!    the model sees). Its measured cost on Kodak: ÷ 2.2 −0.07 dB, ÷ 4
//!    −0.31 dB CPSNR against 42.08 at `k` = 1;
//! 2. what still lies outside `0..=1` is clamped (negatives, and past the
//!    cap the samples above `4`; counted), and the samples go through the
//!    sRGB curve, as the model's training images were;
//! 3. the mosaic is extended on every side by [`MARGIN`] photosites, each
//!    the mirror image's nearest photosite of the same filter colour
//!    position, and on the top and left by up to one period more, so the
//!    model reads its own pattern from its origin (Bayer `G R / B G`,
//!    upstream's X-Trans cell);
//! 4. three planes are made, each the samples of its colour and 0
//!    elsewhere, and the model runs on them tiled ([`crate::ai::tiling`]):
//!    every window starts on the filter's period, so each window sees the
//!    pattern from its origin too (refused by `raw.demosaic.tiling`
//!    otherwise);
//! 5. the answer, cut back to the area, is taken back through the sRGB
//!    curve to linear light and multiplied by `k`;
//! 6. **past the cap only:** a pixel whose neighbourhood (3 × 3 photosites
//!    for Bayer, 7 × 7 for X-Trans) holds a sample above 4 (blown, flat:
//!    past four times white) takes the classic demosaic's value, PPG's or
//!    Markesteijn's, exactly; the report counts them
//!    ([`DemosaicModelReport::above_scale_cap_pixels`]). One bit a
//!    photosite ([`AboveCap`]) is all the area keeps of it.
//!
//! The rest of the develop (the clip after the demosaic, camera → the
//! working space) is the classic path's, pixel for pixel.
//!
//! Steps 1, 2 and 5 are [`MosaicEncoding::Demosaicnet`]'s: what the model
//! reads is stated (`DemosaicModel::encoding`, Pass 137), and a model
//! trained on linear light states a curve instead
//! ([`MosaicEncoding::Curve`]). Under a curve nothing is measured from the
//! frame: there is no `k`; each sample goes through the curve as it stands
//! (a negative kept by the curve's odd symmetry, a sample past its peak
//! clamped and counted), the answer is clamped into `−1..=1` by the curve's
//! way back, and step 6's cap is the curve's peak.
//!
//! A model trained with a noise map is told the frame's noise
//! ([`DemosaicNoise::Map`], Pass 138): step 4 makes a fourth plane, each
//! photosite's noise standard deviation in the curve's units
//! ([`NoiseMap::sigma`]), from the sample the model reads and the noise the
//! request states for the sensor before the white balance. It is the
//! photosite's own value (the mirrored margin's photosites are told their
//! own), so bands, regions and threads change nothing; a measured noise is
//! read once from the whole area before any band runs
//! ([`NoiseMap::resolve`]).

use crate::ai::session::Loaded;
use crate::ai::{ModelInput, ModelRan, ModelRef};
use crate::demosaic::{Cfa, Layout};
use crate::error::PixlError;
use crate::raw::mosaic_denoise::{MosaicNoise, MosaicPlaneNoise};

/// The most the mosaic is divided by on the way into the model: past it,
/// samples above 4 are clamped and their neighbours take the classic value.
pub(crate) const SCALE_CAP: f32 = 4.0;

/// Photosites added on every side before the model runs, a multiple of
/// both filters' periods (2 and 6): context for the frame's edge pixels.
pub(crate) const MARGIN: usize = 48;

/// How `RawMode::Scene` demosaics. No default: the classic demosaic is a
/// stated choice like the model.
// `Model` carries a whole model description; a request holds one, so it
// stays unboxed (as `RawMode`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SceneDemosaic {
    /// PIXL's own: Lin's PPG for a Bayer sensor, Markesteijn's one-pass
    /// for X-Trans (0.18.0's develop, byte for byte).
    Classic,
    /// A learned demosaic ([`DemosaicModel`]): `resolution` must be `Full`.
    Model(DemosaicModel),
    /// AHD (Hirakawa & Parks, 2005) with the paper's median refinement, for
    /// a Bayer sensor (Pass 107b): CPSNR 40.03 dB on Kodak against PPG's
    /// 33.76 (R2, sRGB-encoded mosaics). Its homogeneity reads the camera's
    /// own CIELAB. An X-Trans sensor is refused by `raw.demosaic` (Classic
    /// gives it Markesteijn), and so is any `resolution` but `Full`.
    Ahd,
}

/// The colour filter arrays a model can be made for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RawCfa {
    /// 2 × 2, red and blue once, green on a diagonal, any phase.
    Bayer,
    /// Fuji's 6 × 6.
    XTrans,
}

impl RawCfa {
    /// The filter's period, in photosites.
    pub(crate) fn period(self) -> usize {
        match self {
            RawCfa::Bayer => 2,
            RawCfa::XTrans => 6,
        }
    }

    pub(crate) fn of(layout: Layout) -> RawCfa {
        match layout {
            Layout::Bayer => RawCfa::Bayer,
            Layout::XTrans => RawCfa::XTrans,
        }
    }

    /// The pattern the model reads from its origin, row by row (0 red,
    /// 1 green, 2 blue): demosaicnet's `G R / B G`, and its X-Trans cell
    /// (dcraw's `xtrans_abs` moved by one row and one column).
    fn model_pattern(self) -> &'static [u8] {
        match self {
            RawCfa::Bayer => &[1, 0, 2, 1],
            RawCfa::XTrans => &[
                1, 2, 1, 1, 0, 1, //
                0, 1, 0, 2, 1, 2, //
                1, 2, 1, 1, 0, 1, //
                1, 0, 1, 1, 2, 1, //
                2, 1, 2, 0, 1, 0, //
                1, 0, 1, 1, 2, 1,
            ],
        }
    }
}

/// What a learned demosaic reads and answers: how the white-balanced
/// mosaic (1.0 = clip) becomes the model's samples, and back. A mosaic has
/// no colour space, so this is not a [`crate::ai::ModelSpace`]. No default:
/// a model run through another encoding still answers a picture.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum MosaicEncoding {
    /// demosaicnet's, as PIXL has run it since 0.19.0, byte for byte: the
    /// mosaic ÷ `k = min(4, max(1, the area's largest sample))`, clamped
    /// into `0..=1`, through the sRGB curve; the answer back through the
    /// curve, unclamped, × `k`. A pixel near a sample above 4 takes the
    /// classic demosaic's value.
    Demosaicnet,
    /// Each sample through `encoding` as it stands, into `−1..=1`, and the
    /// answer back through it: nothing is measured from the frame. A
    /// sample past the curve's peak (either sign) is clamped and counted
    /// (`DemosaicModelReport::input_clamped`), and a pixel near one takes
    /// the classic demosaic's value, as past demosaicnet's cap. The graph
    /// must state the same encoding in its metadata
    /// (`pixl.mosaic_encoding`: the request's own JSON for this field),
    /// which PIXL's exporter writes; refused by `raw.demosaic.encoding`
    /// otherwise.
    Curve {
        /// The curve each sample goes through into the model and back.
        encoding: crate::ai::ModelEncoding,
    },
}

impl MosaicEncoding {
    /// The encoding as a graph's metadata states it (`pixl.mosaic_encoding`):
    /// the request's own JSON for the field.
    pub(crate) fn json(&self) -> String {
        match self {
            MosaicEncoding::Demosaicnet => "\"Demosaicnet\"".to_string(),
            MosaicEncoding::Curve { encoding } => {
                format!("{{\"Curve\":{{\"encoding\":{}}}}}", encoding.json())
            }
        }
    }

    /// [`json`](Self::json), read back; `None` for anything else.
    pub(crate) fn from_json(text: &str) -> Option<MosaicEncoding> {
        match serde_json::from_str::<serde_json::Value>(text).ok()? {
            serde_json::Value::String(s) if s == "Demosaicnet" => Some(MosaicEncoding::Demosaicnet),
            serde_json::Value::Object(map) if map.len() == 1 => {
                let inner = map.get("Curve")?.as_object().filter(|m| m.len() == 1)?;
                Some(MosaicEncoding::Curve {
                    encoding: crate::ai::ModelEncoding::from_json(inner.get("encoding")?)?,
                })
            }
            _ => None,
        }
    }
}

/// Which samples are past what the model reads, so their neighbours take
/// the classic demosaic's value: above [`SCALE_CAP`] for demosaicnet, past
/// a curve's peak on either side of zero.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PastCap {
    at: f32,
    odd: bool,
}

impl PastCap {
    pub(crate) fn of(encoding: MosaicEncoding) -> PastCap {
        match encoding {
            MosaicEncoding::Demosaicnet => PastCap {
                at: SCALE_CAP,
                odd: false,
            },
            MosaicEncoding::Curve { encoding } => PastCap {
                at: encoding.curve().peak(),
                odd: true,
            },
        }
    }

    #[inline]
    pub(crate) fn past(self, v: f32) -> bool {
        v > self.at || (self.odd && v < -self.at)
    }
}

/// The key a learned demosaic's graph states its mosaic encoding under, in
/// its custom metadata (`metadata_props`): the request's own JSON for
/// `raw.demosaic.encoding`, written by PIXL's exporter (Pass 137).
pub(crate) const MOSAIC_KEY: &str = "pixl.mosaic_encoding";

/// The pin (Pass 137): a graph that states its mosaic encoding
/// ([`MOSAIC_KEY`] in its metadata) runs through no other, and
/// `MosaicEncoding::Curve` needs a graph that states it. A graph that states
/// nothing is taken at the request's word for `Demosaicnet`, as demosaicnet's
/// own export is. `field` is the request's `raw.demosaic.encoding`.
pub(crate) fn check_pinned(
    pin: Option<&str>,
    stated: MosaicEncoding,
    field: &str,
) -> Result<(), PixlError> {
    const KEY: &str = MOSAIC_KEY;
    match pin {
        None => match stated {
            MosaicEncoding::Demosaicnet => Ok(()),
            MosaicEncoding::Curve { .. } => Err(PixlError::invalid(
                field,
                format!(
                    "the graph states no mosaic encoding (`{KEY}` in its metadata), and MosaicEncoding::Curve needs one that states {}: only a graph exported for this curve reads it — state the encoding the model was trained in",
                    stated.json()
                ),
            )),
        },
        Some(text) => match MosaicEncoding::from_json(text) {
            Some(graph) if graph == stated => Ok(()),
            _ => Err(PixlError::invalid(
                field,
                format!(
                    "the graph states `{text}` (`{KEY}` in its metadata) and the request {}: a model reads the encoding it was trained in — state the graph's",
                    stated.json()
                ),
            )),
        },
    }
}

/// Whether a learned demosaic is told the frame's noise (Pass 138). No
/// default: a model trained with a noise map answers a picture without one,
/// and a wrong one.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DemosaicNoise {
    /// The three colour planes alone (`[1, 3, H, W]`): 0.19.0's input, byte
    /// for byte.
    None,
    /// A fourth plane (`[1, 4, H, W]`): each photosite's noise standard
    /// deviation in the encoding's units. For a photosite of colour `c`
    /// the model reads at `x` (white-balanced, before the curve), with the
    /// white balance's multiplier `g` for `c` (`RawReport::multipliers`) and
    /// its plane's `(k, σ²)` from `noise` (sensor units before the balance:
    /// 0 black, 1 white):
    /// `g · √(k · max(x / g, 0) + σ²) · slope(x)`, `slope` the curve's
    /// derivative at `x`, `gain / ((1 + gain·|x|) · ln(1 + gain·peak))`, and
    /// 0 from the peak on. `MosaicNoise::Measured`, `MeasuredFloor` (the
    /// same line, `σ²` also read from the darkest tiles) and
    /// `MeasuredGreenFloor` (that, from green alone) read the whole area's
    /// mosaic as the model's samples are made from it (scaled, after the
    /// mosaic denoiser if there is one, before the balance), whatever region
    /// is rendered: a Bayer mosaic's four planes (its two greens under
    /// `MeasuredGreenFloor`, whose line red and blue are told), or an
    /// X-Trans mosaic's green, whose line red and blue are told too.
    ///
    /// `MosaicEncoding::Curve` only (demosaicnet takes no noise input:
    /// refused by `raw.demosaic.noise`), and the graph must state
    /// `pixl.mosaic_noise` = `"Map"` in its metadata, which PIXL's exporter
    /// writes; a graph that states nothing reads no noise.
    Map {
        /// Where the frame's noise comes from.
        noise: MosaicNoise,
    },
}

/// The key a learned demosaic's graph states its noise input under, in its
/// custom metadata: `"Map"` (a fourth plane) or `"None"`, the variant's name
/// as the request's JSON writes it (Pass 138).
pub(crate) const NOISE_KEY: &str = "pixl.mosaic_noise";

/// The pin on the noise input: a graph that states it reads a noise map
/// ([`NOISE_KEY`]) is fed one, and no other graph is; a graph that states
/// nothing reads none. `field` is the request's `raw.demosaic.noise`.
pub(crate) fn check_pinned_noise(
    pin: Option<&str>,
    map: bool,
    field: &str,
) -> Result<(), PixlError> {
    const KEY: &str = NOISE_KEY;
    let stated = if map { "\"Map\"" } else { "\"None\"" };
    let graph = match pin {
        None | Some("\"None\"") => false,
        Some("\"Map\"") => true,
        Some(text) => {
            return Err(PixlError::invalid(
                field,
                format!(
                    "the graph states `{text}` (`{KEY}` in its metadata), which this engine does not read: a graph states \"Map\" or \"None\""
                ),
            ));
        }
    };
    if graph == map {
        return Ok(());
    }
    Err(PixlError::invalid(
        field,
        match pin {
            None => format!(
                "the graph states no noise input (`{KEY}` in its metadata), so it reads none, and the request states {stated}: only a graph exported with a noise map reads one — state DemosaicNoise::None"
            ),
            Some(text) => format!(
                "the graph states `{text}` (`{KEY}` in its metadata) and the request {stated}: a model reads the input it was trained with — state the graph's"
            ),
        },
    ))
}

/// The noise plane's arithmetic for one area ([`DemosaicNoise::Map`]): the
/// white balance's multipliers and each photosite's `(k, σ²)`.
#[derive(Debug, Clone)]
pub(crate) struct NoiseMap {
    /// The white balance's multiplier per colour.
    gains: [f32; 3],
    /// The filter's period.
    p: usize,
    /// `(k, σ²)` at each place of the period, from the area's origin.
    sites: Vec<(f32, f32)>,
    /// Where the noise came from, as `MosaicDenoiseReport::noise_from`
    /// says it.
    pub(crate) from: String,
    /// Each plane's noise: R, Gr, Gb, B for Bayer; R, G, B for X-Trans.
    pub(crate) planes: Vec<MosaicPlaneNoise>,
}

impl NoiseMap {
    /// Each photosite's noise as `noise` states it, for a `w × h` area
    /// whose filter from its origin is `cfa` and whose white balance
    /// multiplies colour `c` by `gains[c]`. `scaled(y, n)` hands over the
    /// area's scaled mosaic rows before the balance, which
    /// a measured `noise` reads band by band (the whole area, never a
    /// part). `field` is the request's `raw.demosaic.noise`.
    pub(crate) fn resolve(
        noise: MosaicNoise,
        profile: Option<&[[f64; 2]]>,
        cfa: &Cfa,
        gains: &[f32],
        (w, h): (usize, usize),
        scaled: &mut MosaicRows<'_>,
        field: &str,
    ) -> Result<NoiseMap, PixlError> {
        use crate::raw::mosaic_denoise::{
            bayer_offsets, green_blocks, measure_banded, measure_blocks, plane_noise,
        };
        let (p, _) = cfa.size();
        let gains = [0, 1, 2].map(|c| gains.get(c).copied().unwrap_or(1.0));
        let pair = |n: &MosaicPlaneNoise| (n.k, n.sigma2);
        let (from, planes, sites) = match bayer_offsets(cfa) {
            Some(at) => {
                let (from, planes) = plane_noise(
                    noise,
                    profile,
                    &mut |read| measure_banded(w, h, &at, read, &mut *scaled),
                    field,
                )?;
                let mut sites = vec![(0.0, 0.0); 4];
                for (plane, &(y, x)) in planes.iter().zip(&at) {
                    sites[y * 2 + x] = pair(plane);
                }
                (from, planes, sites)
            }
            None => {
                // Three colours and no green of red's row: the profile's
                // pair per colour, the stated one, or the line read from
                // X-Trans green's blocks for all three.
                let (from, four) = plane_noise(
                    noise,
                    profile,
                    &mut |read| match green_blocks(cfa) {
                        Some(first) => {
                            let green = measure_blocks(w, h, first, read.floor, &mut *scaled)?;
                            Ok([green.clone(), green.clone(), green.clone(), green])
                        }
                        None => Err(PixlError::invalid(
                            &format!("{field}.noise"),
                            format!(
                                "a measured noise (MosaicNoise::Measured, MeasuredFloor, MeasuredGreenFloor) reads a Bayer mosaic's four planes or an X-Trans mosaic's green blocks, and this sensor's filter is `{}` — state the noise (MosaicNoise::Stated), or use a DNG's NoiseProfile",
                                cfa.name()
                            ),
                        )),
                    },
                    field,
                )?;
                // Only green was read: red and blue are told its line and
                // carry no fit of their own.
                let planes: Vec<MosaicPlaneNoise> = [(0, "R"), (1, "G"), (3, "B")]
                    .iter()
                    .map(|&(i, name)| MosaicPlaneNoise {
                        plane: name.to_string(),
                        fit: four[i].fit.clone().filter(|_| name == "G"),
                        ..four[i].clone()
                    })
                    .collect();
                let sites = (0..p * p)
                    .map(|i| pair(&planes[cfa.colour(i / p, i % p)]))
                    .collect();
                (from, planes, sites)
            }
        };
        Ok(NoiseMap {
            gains,
            p,
            sites,
            from,
            planes,
        })
    }

    /// The noise plane's sample for the photosite at `(y, x)` of the area,
    /// of colour `colour`, which the model reads at `v` before `curve`.
    #[inline]
    pub(crate) fn sigma(
        &self,
        (y, x): (usize, usize),
        colour: usize,
        v: f32,
        curve: &crate::ai::Curve,
    ) -> f32 {
        let g = self.gains[colour];
        let (k, sigma2) = self.sites[(y % self.p) * self.p + x % self.p];
        g * (k * (v / g).max(0.0) + sigma2).sqrt() * curve.slope(v)
    }
}

/// A learned demosaic as the engine runs it: one input of three planes
/// (`[1, 3, H, W]`, `f32`, R G B, each the samples of its colour through
/// `encoding` and 0 elsewhere), or four with `noise`'s plane after them, and
/// one output, RGB through `encoding`, the same size.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DemosaicModel {
    /// The model file and how its session is made.
    pub model: ModelRef,
    /// The filter the model was made for; refused by `raw.demosaic.cfa`
    /// on a file with another.
    pub cfa: RawCfa,
    /// The input tensor's name.
    pub input: String,
    /// The output tensor's name.
    pub output: String,
    /// How the frame is cut to fit. Every window must start on the
    /// filter's period: `Dynamic`'s `tile` and `overlap`, and `Fixed`'s
    /// `overlap` and its sides less twice the overlap, multiples of 2
    /// (Bayer) or 6 (X-Trans). So the roster's X-Trans ref is `Fixed` 516
    /// with overlap 36 (a 444 core, a multiple of 6, plus twice the
    /// overlap), where Bayer's is 512 / 32.
    pub tiling: ModelInput,
    /// What the model reads and answers (Pass 137): demosaicnet's own
    /// arithmetic, or a stated curve.
    pub encoding: MosaicEncoding,
    /// Whether the model is told the frame's noise (Pass 138): a fourth
    /// plane, or none.
    pub noise: DemosaicNoise,
}

/// What the learned demosaic did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DemosaicModelReport {
    /// The model that ran.
    pub model: ModelRan,
    /// Model passes made.
    pub tiles: u32,
    /// The passes a develop of the whole frame makes (0.21.0, E66):
    /// `tiles` unless a region was developed alone, when only the windows
    /// under what the region reads ran and `tiles` counts those.
    pub frame_tiles: u32,
    /// Photosites clamped on the way into the model: into `0..=1` under
    /// `MosaicEncoding::Demosaicnet`, at a curve's peak under `Curve`.
    pub input_clamped: u64,
    /// `k`: what the mosaic was divided by on the way into the model, and
    /// the answer multiplied by after: the area's largest sample after the
    /// band steps, held to `1..=4` ([`SCALE_CAP`]). 1 under
    /// `MosaicEncoding::Curve`, which measures nothing.
    pub input_scale: f32,
    /// Pixels near a sample above the cap (4; a curve's peak under
    /// `MosaicEncoding::Curve`), which take the classic demosaic's value; 0
    /// unless the area holds such a sample.
    pub above_scale_cap_pixels: u64,
    /// Where the noise map's noise came from, as
    /// `MosaicDenoiseReport::noise_from` says it (`"stated"`, `"the DNG's
    /// NoiseProfile"`, `"measured"`, `"measured, with the floor"` or
    /// `"measured from green, with the floor"`); `None` under
    /// `DemosaicNoise::None`.
    pub noise_from: Option<String>,
    /// Each plane's noise as the map used it: R, Gr, Gb, B for a Bayer
    /// sensor, R, G, B for X-Trans; empty under `DemosaicNoise::None`.
    pub noise_planes: Vec<MosaicPlaneNoise>,
    /// Building the session; 0 on a caller's `ModelSession`.
    pub model_load_ms: u64,
    /// On a caller's `ModelSession`, how long the develop waited for it.
    pub session_wait_ms: Option<u64>,
    pub model_ms: u64,
}

impl DemosaicModel {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.model.validate(&format!("{field}.model"))?;
        self.tiling.validate(&format!("{field}.tiling"))?;
        if let MosaicEncoding::Curve { encoding } = self.encoding {
            encoding.validate(&format!("{field}.encoding.encoding"))?;
        }
        if let DemosaicNoise::Map { noise } = self.noise {
            if self.encoding == MosaicEncoding::Demosaicnet {
                return Err(PixlError::invalid(
                    &format!("{field}.noise"),
                    "demosaicnet takes no noise input: MosaicEncoding::Demosaicnet feeds the three colour planes alone — state DemosaicNoise::None, or a model trained with a noise map and its MosaicEncoding::Curve",
                ));
            }
            noise.validate(&format!("{field}.noise.noise"))?;
        }
        if self.input.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.input"),
                "name the model's input tensor",
            ));
        }
        if self.output.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.output"),
                "name the model's output tensor",
            ));
        }
        let p = self.cfa.period() as u32;
        let (what, steps): (&str, Vec<u32>) = match self.tiling {
            ModelInput::Dynamic { tile, overlap, .. } => ("tile and overlap", vec![tile, overlap]),
            ModelInput::Fixed {
                width,
                height,
                overlap,
            } => (
                "overlap, and each side less twice the overlap,",
                vec![
                    overlap,
                    width.saturating_sub(2 * overlap),
                    height.saturating_sub(2 * overlap),
                ],
            ),
        };
        if steps.iter().any(|s| !s.is_multiple_of(p)) {
            return Err(PixlError::invalid(
                &format!("{field}.tiling"),
                format!(
                    "{:?} starts windows off the {cfa:?} filter's period: the {what} must be multiples of {p}, so every window reads the model's pattern from its origin",
                    self.tiling,
                    cfa = self.cfa
                ),
            ));
        }
        Ok(())
    }
}

/// Where the model's pattern starts in `cfa` (the area's filter from its
/// origin): `(row, column)` with `cfa.colour(row + i, column + j)` the
/// model's colour at `(i, j)`. `None` when no shift makes it (another
/// filter).
pub(crate) fn alignment(cfa: &Cfa, want: RawCfa) -> Option<(usize, usize)> {
    let p = want.period();
    if cfa.size() != (p, p) {
        return None;
    }
    let pattern = want.model_pattern();
    (0..p)
        .flat_map(|y| (0..p).map(move |x| (y, x)))
        .find(|&(sy, sx)| {
            (0..p)
                .all(|i| (0..p).all(|j| cfa.colour(i + sy, j + sx) == pattern[i * p + j] as usize))
        })
}

/// The photosite of an `n`-long axis that stands for position `i` (which
/// may lie outside it): the mirror image's (`−i`, or `2(n − 1) − i`),
/// moved to the nearest photosite with `i`'s phase on a period of `p`.
/// `n ≥ MARGIN + 2p` (checked by the caller).
pub(crate) fn mirrored(i: isize, n: usize, p: usize) -> usize {
    let (n, p) = (n as isize, p as isize);
    if (0..n).contains(&i) {
        return i as usize;
    }
    let m = if i < 0 { -i } else { 2 * (n - 1) - i };
    // The nearest photosite to the mirror point with `i`'s phase, inside
    // the axis: the largest such at or below `m` (lifted into range),
    // against the next one up when it is inside and nearer. Rounding
    // always one way (as this used to) lands up to `p - 1` photosites
    // farther from the mirror than the nearest same-phase one.
    let phase = i.rem_euclid(p);
    let mut lo = m - (m - phase).rem_euclid(p);
    while lo < 0 {
        lo += p;
    }
    let hi = lo + p;
    if hi < n && hi - m < m - lo {
        hi as usize
    } else {
        lo as usize
    }
}

/// The cap's reach: a pixel takes the classic demosaic's value when its
/// `(2r + 1)²` neighbourhood holds a sample past the cap ([`PastCap`]) —
/// `r` 1 for Bayer (3 × 3), 3 for X-Trans (7 × 7).
pub(crate) fn reach(cfa: RawCfa) -> usize {
    match cfa {
        RawCfa::Bayer => 1,
        RawCfa::XTrans => 3,
    }
}

/// Which photosites of the area are past the cap ([`PastCap`]) after the
/// band steps, one bit each (13 MB at 100 MP, where the mosaic itself would
/// be 400).
pub(crate) struct AboveCap {
    w: usize,
    h: usize,
    cap: PastCap,
    bits: Vec<u64>,
}

impl AboveCap {
    pub(crate) fn new(w: usize, h: usize, cap: PastCap) -> AboveCap {
        AboveCap {
            w,
            h,
            cap,
            bits: vec![0; (w * h).div_ceil(64)],
        }
    }

    /// Mark row `y`'s photosites from its samples (`w` of them).
    pub(crate) fn mark_row(&mut self, y: usize, row: &[f32]) {
        for (x, &v) in row.iter().enumerate() {
            if self.cap.past(v) {
                let i = y * self.w + x;
                self.bits[i / 64] |= 1 << (i % 64);
            }
        }
    }

    fn get(&self, y: usize, x: usize) -> bool {
        let i = y * self.w + x;
        self.bits[i / 64] >> (i % 64) & 1 == 1
    }

    /// Row `y` at reach `r`: which of its pixels take the classic value.
    pub(crate) fn classic_row(&self, r: usize, y: usize) -> Vec<bool> {
        let (w, h) = (self.w, self.h);
        let (a, b) = (y.saturating_sub(r), (y + r + 1).min(h));
        let column: Vec<bool> = (0..w).map(|x| (a..b).any(|yy| self.get(yy, x))).collect();
        (0..w)
            .map(|x| {
                column[x.saturating_sub(r)..(x + r + 1).min(w)]
                    .iter()
                    .any(|&c| c)
            })
            .collect()
    }

    /// How many pixels of the area take the classic value.
    pub(crate) fn classic_count(&self, r: usize) -> u64 {
        (0..self.h)
            .map(|y| self.classic_row(r, y).iter().filter(|&&c| c).count() as u64)
            .sum()
    }
}

/// The cap's count over the whole area's mosaic held at once (`w × h`
/// samples): what [`AboveCap`] must equal.
#[cfg(test)]
pub(crate) fn whole_area_count(mosaic: &[f32], w: usize, h: usize, r: usize, cap: PastCap) -> u64 {
    let mut n = 0;
    for y in 0..h {
        for x in 0..w {
            let near = (y.saturating_sub(r)..(y + r + 1).min(h)).any(|yy| {
                (x.saturating_sub(r)..(x + r + 1).min(w)).any(|xx| cap.past(mosaic[yy * w + xx]))
            });
            n += u64::from(near);
        }
    }
    n
}

#[cfg(test)]
thread_local! {
    static TEST_WHOLE_COUNT: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The tests' record of [`whole_area_count`] on this thread's last learned
/// demosaic.
#[cfg(test)]
pub(crate) fn test_record_whole_count(n: u64) {
    TEST_WHOLE_COUNT.with(|c| c.set(Some(n)));
}

/// The sRGB curve (IEC 61966-2-1), on `0..=1`.
fn encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Its inverse, extended past both ends as it runs (the model's answer is
/// not clamped).
fn decode(e: f32) -> f32 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// A band of the model's answer is this many of the tiling's cores of
/// padded rows (Bayer's 448: 1792 rows). Its edges lie mid-core, where one
/// window row reaches across (at a core's boundary, two would): each edge
/// runs one window row twice, a quarter more passes than one band; the
/// answer is the whole run's, bit for bit, wherever the edges lie.
const BAND_CORES: usize = 4;

/// The area's mosaic after the band steps, rows `y..y + n` (`w` samples
/// each), as `bands::run_in_order` makes them; each band asks for the rows its
/// windows read.
pub(crate) type MosaicRows<'a> = dyn FnMut(usize, usize) -> Result<Vec<f32>, PixlError> + 'a;

#[cfg(test)]
thread_local! {
    /// The tests' band height in padded rows, in place of `BAND_CORES`
    /// cores ([`test_band_rows`]).
    static TEST_BAND_ROWS: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Bands of `rows` padded rows on this thread's learned demosaics (`None`:
/// the engine's own), so a test can show any banding gives the same bytes.
#[cfg(all(test, feature = "enhance"))]
pub(crate) fn test_band_rows(rows: Option<usize>) {
    TEST_BAND_ROWS.with(|b| b.set(rows));
}

/// The model's answer, made band by band as the develop asks for rows: the
/// area's RGB in linear light, before the cap's classic pixels. Holds one band
/// of the mosaic, of its planes and of the answer.
pub(crate) struct Learned<'a> {
    model: crate::ai::runtime::PlanesModel<'a>,
    tiling: ModelInput,
    field: String,
    mosaic: Box<MosaicRows<'a>>,
    cfa: Cfa,
    w: usize,
    h: usize,
    p: usize,
    top: usize,
    left: usize,
    padded: (usize, usize),
    /// The mosaic is divided by it on the way in, the answer multiplied
    /// (demosaicnet's `k`; 1 under a curve).
    scale: f32,
    /// `MosaicEncoding::Curve`'s curve; `None` is demosaicnet's arithmetic.
    curve: Option<crate::ai::Curve>,
    /// The noise plane's arithmetic and the curve it is scaled through
    /// (`DemosaicNoise::Map`): the planes are then four.
    noise: Option<(NoiseMap, crate::ai::Curve)>,
    core: usize,
    band: usize,
    /// The area's columns and rows the answer is made for ([`Learned::cut`]):
    /// the whole area unless a region asked for less.
    cols: std::ops::Range<usize>,
    wanted: std::ops::Range<usize>,
    /// Area rows `start..start + rows` of the answer, `cols` wide, 3
    /// samples a pixel.
    start: usize,
    rows: usize,
    rgb: Vec<f32>,
    /// Bands whose windows [`plan_rows`](Learned::plan_rows) has added to
    /// the token's progress and that have not been made yet: each band's
    /// index and its area rows `y0`, `rows` ([`Learned::part_of`]).
    planned: std::collections::BTreeSet<(usize, usize, usize)>,
    pub tiles: u32,
    pub loaded: Loaded,
    pub model_ms: u64,
}

impl<'a> Learned<'a> {
    /// Check the filter and the area, build the session (or take the
    /// caller's) and check the graph. The area is `w × h`, its filter from
    /// the origin `cfa`; `mosaic` hands over its rows, which the model
    /// reads as `dm.encoding` says: divided by `scale` (demosaicnet's `k`),
    /// or through a curve as they are (`scale` is then 1). `noise` is
    /// `dm.noise` resolved for the area ([`NoiseMap::resolve`]): with it the
    /// model is fed a fourth plane.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn open(
        dm: &DemosaicModel,
        mosaic: Box<MosaicRows<'a>>,
        w: usize,
        h: usize,
        cfa: &Cfa,
        scale: f32,
        noise: Option<NoiseMap>,
        field: &str,
        sessions: crate::ai::session::Sessions<'a>,
        cancel: crate::cancel::Cancel<'a>,
    ) -> Result<Learned<'a>, PixlError> {
        let p = dm.cfa.period();
        let (sy, sx) = alignment(cfa, dm.cfa).ok_or_else(|| {
            PixlError::invalid(
                &format!("{field}.cfa"),
                format!(
                    "the model is made for {:?}, and this sensor's filter is `{}` — state its own (probe's `raw_cfa`)",
                    dm.cfa,
                    cfa.name()
                ),
            )
        })?;
        if w < MARGIN + 2 * p || h < MARGIN + 2 * p {
            return Err(PixlError::invalid(
                field,
                format!(
                    "a {w}×{h} area is too small for the learned demosaic, which needs {n}×{n} at least",
                    n = MARGIN + 2 * p
                ),
            ));
        }
        // The model's pattern at the padded frame's origin: `top ≡ −sy`.
        let (top, left) = (MARGIN + (p - sy) % p, MARGIN + (p - sx) % p);
        let padded = (left + w + MARGIN, top + h + MARGIN);
        let curve = match dm.encoding {
            MosaicEncoding::Demosaicnet => None,
            MosaicEncoding::Curve { encoding } => Some(encoding.curve()),
        };
        // A noise map is in a curve's units (`DemosaicModel::validate`).
        let noise_field = format!("{field}.noise");
        let noise = match (noise, curve) {
            (Some(map), Some(curve)) => Some((map, curve)),
            (Some(_), None) => {
                return Err(PixlError::invalid(
                    &noise_field,
                    "demosaicnet takes no noise input — state DemosaicNoise::None",
                ));
            }
            (None, _) => None,
        };
        let planes = if noise.is_some() { 4 } else { 3 };
        let (opened, loaded) = crate::ai::runtime::PlanesModel::open(
            &dm.model, &dm.input, &dm.output, &dm.tiling, field, sessions, cancel,
        )?;
        check_pinned(
            opened.statement(MOSAIC_KEY),
            dm.encoding,
            &format!("{field}.encoding"),
        )?;
        check_pinned_noise(opened.statement(NOISE_KEY), noise.is_some(), &noise_field)?;
        // Three planes or four is what `noise` states; any other count is
        // another kind of model.
        if let Some(n @ (3 | 4)) = opened.declared_planes().filter(|&n| n != planes) {
            return Err(PixlError::invalid(
                &noise_field,
                format!(
                    "`{}` is shaped {:?}: the graph reads {n} planes, {}, and the request states {} — state the graph's",
                    dm.input,
                    opened.declared(),
                    if n == 4 {
                        "the colours and a noise map"
                    } else {
                        "the colours alone"
                    },
                    if planes == 4 {
                        "DemosaicNoise::Map"
                    } else {
                        "DemosaicNoise::None"
                    },
                ),
            ));
        }
        let model = opened.feed(planes, 3, &format!("{field}.input"))?;
        let core = match dm.tiling {
            ModelInput::Dynamic { tile, .. } => tile as usize,
            ModelInput::Fixed {
                height, overlap, ..
            } => (height - 2 * overlap) as usize,
        }
        .max(1);
        let band = BAND_CORES * core;
        #[cfg(test)]
        let band = TEST_BAND_ROWS.with(|b| b.get()).unwrap_or(band);
        Ok(Learned {
            model,
            tiling: dm.tiling,
            field: format!("{field}.model"),
            mosaic,
            cfa: cfa.clone(),
            w,
            h,
            p,
            top,
            left,
            padded,
            scale,
            curve,
            noise,
            core,
            band,
            cols: 0..w,
            wanted: 0..h,
            start: 0,
            rows: 0,
            rgb: Vec::new(),
            planned: std::collections::BTreeSet::new(),
            tiles: 0,
            loaded,
            model_ms: 0,
        })
    }

    /// Make the answer for area columns `cols` and rows `rows` only (a
    /// region, E66): the windows of the whole area's grid that reach them,
    /// each summed as the whole run sums it, so every sample is the whole
    /// run's, to the bit. Rows outside `rows` are not asked for.
    pub(crate) fn cut(&mut self, cols: std::ops::Range<usize>, rows: std::ops::Range<usize>) {
        self.cols = cols.start.min(self.w)..cols.end.min(self.w);
        self.wanted = rows.start.min(self.h)..rows.end.min(self.h);
        self.start = 0;
        self.rows = 0;
        self.rgb = Vec::new();
    }

    /// The area's columns each row of the answer holds.
    pub(crate) fn cols(&self) -> std::ops::Range<usize> {
        self.cols.clone()
    }

    /// Padded band `k`'s area rows: `[c/2 + k·band, c/2 + (k + 1)·band)`
    /// of the padded frame, the first from 0, so its edges lie mid-core.
    fn band_rows(&self, k: usize) -> std::ops::Range<usize> {
        let (half, band) = (self.core / 2, self.band);
        let lo = if k == 0 { 0 } else { half + k * band };
        let hi = half + (k + 1) * band;
        let y0 = lo.max(self.top).min(self.top + self.h) - self.top;
        let y1 = hi.min(self.top + self.h).max(self.top) - self.top;
        y0..y1
    }

    /// The band holding area row `y`.
    fn band_of(&self, y: usize) -> usize {
        let (half, band, at) = (self.core / 2, self.band, self.top + y);
        if at < half + band {
            0
        } else {
            (at - half) / band
        }
    }

    /// The passes a develop of the whole area's rows `rows`, every column,
    /// makes: [`Learned::tiles`]'s count when nothing is cut.
    pub(crate) fn whole_passes(&self, rows: std::ops::Range<usize>) -> u32 {
        if rows.is_empty() {
            return 0;
        }
        let (pw, ph) = self.padded;
        (self.band_of(rows.start)..=self.band_of(rows.end - 1))
            .map(|k| {
                let b = self.band_rows(k);
                crate::ai::tiling::tiled_passes(
                    (pw as u32, ph as u32),
                    &self.tiling,
                    crate::color::mask::MaskBounds {
                        x: self.left as u32,
                        y: (self.top + b.start) as u32,
                        width: self.w as u32,
                        height: b.len() as u32,
                    },
                )
            })
            .sum()
    }

    /// Area row `y` of the answer, [`Learned::cols`] wide, 3 linear samples
    /// a pixel: from the band held, or the band that holds it (its rows
    /// that [`Learned::cut`] asks for).
    pub(crate) fn row(
        &mut self,
        y: usize,
        cancel: crate::cancel::Cancel,
    ) -> Result<&[f32], PixlError> {
        if !(self.start..self.start + self.rows).contains(&y) {
            let (k, y0, rows) = self.part_of(y);
            // A band `plan_rows` laid out counts its windows without
            // planning them again; any other plans its own.
            let cancel = if self.planned.remove(&(k, y0, rows)) {
                cancel.planned()
            } else {
                cancel
            };
            self.make_band(y0, rows, cancel)?;
        }
        let width = self.cols.len() * 3;
        let at = (y - self.start) * width;
        Ok(&self.rgb[at..at + width])
    }

    /// The rows [`Learned::row`] makes for area row `y`: its band's index
    /// and the band's area rows `y0..y0 + rows` that [`Learned::cut`] asks
    /// for (with `y` itself always among them).
    fn part_of(&self, y: usize) -> (usize, usize, usize) {
        let k = self.band_of(y);
        let b = self.band_rows(k);
        let y0 = b.start.max(self.wanted.start).min(y);
        let y1 = b.end.min(self.wanted.end).max(y + 1);
        (k, y0, y1 - y0)
    }

    /// Add the windows of every band part that area rows `rows` fall in to
    /// the token's progress, before the first is made: the whole develop's
    /// model work as one total (E68). Each of those parts then counts its
    /// windows as it runs them; a part made again plans its own.
    pub(crate) fn plan_rows(
        &mut self,
        rows: std::ops::Range<usize>,
        cancel: crate::cancel::Cancel,
    ) {
        use crate::ai::tiling::tiles_of;
        use crate::color::mask::MaskBounds;
        let (pw, ph) = self.padded;
        let mut y = rows.start;
        let mut steps = 0u64;
        while y < rows.end.min(self.h) {
            let (k, y0, n) = self.part_of(y);
            if self.planned.insert((k, y0, n)) {
                let want = MaskBounds {
                    x: (self.left + self.cols.start) as u32,
                    y: (self.top + y0) as u32,
                    width: self.cols.len() as u32,
                    height: n as u32,
                };
                steps += tiles_of((pw as u32, ph as u32), &self.tiling, 1, want);
            }
            y = y0 + n.max(1);
        }
        cancel.plan(steps);
    }

    fn make_band(
        &mut self,
        y0: usize,
        rows: usize,
        cancel: crate::cancel::Cancel,
    ) -> Result<(), PixlError> {
        use crate::ai::tiling::{TilePart, run_tiled_part, tiled_reads};
        use crate::color::mask::MaskBounds;
        let (w, h, p) = (self.w, self.h, self.p);
        let (pw, ph) = self.padded;
        // Free the last band before the next is made.
        self.rgb = Vec::new();
        self.rows = 0;
        let want = MaskBounds {
            x: (self.left + self.cols.start) as u32,
            y: (self.top + y0) as u32,
            width: self.cols.len() as u32,
            height: rows as u32,
        };
        let placed = tiled_reads((pw as u32, ph as u32), &self.tiling, 1, want);
        let (rx, ry, rw, rh) = (
            placed.x as usize,
            placed.y as usize,
            placed.width as usize,
            placed.height as usize,
        );
        // The area rows those padded rows stand for, and the mosaic's.
        let source: Vec<usize> = (0..rh)
            .map(|y| mirrored((ry + y) as isize - self.top as isize, h, p))
            .collect();
        let (m0, m1) = (
            *source.iter().min().unwrap_or(&0),
            source.iter().max().map_or(0, |m| m + 1),
        );
        let mosaic = (self.mosaic)(m0, m1 - m0)?;
        // The planes the windows read: each photosite through the model's
        // encoding (demosaicnet's sRGB curve, or the stated one) in its
        // colour's plane, the frame's edges mirrored on phase; and with a
        // noise map a fourth plane, each photosite's noise in the curve's
        // units (the mirrored photosite's own, so reach 0).
        let ch = if self.noise.is_some() { 4 } else { 3 };
        let mut planes = vec![0f32; rw * rh * ch];
        for (y, &my) in source.iter().enumerate() {
            for x in 0..rw {
                let mx = mirrored((rx + x) as isize - self.left as isize, w, p);
                let c = self.cfa.colour(my, mx);
                let v = mosaic[(my - m0) * w + mx];
                let at = (y * rw + x) * ch;
                planes[at + c] = match &self.curve {
                    None => encode((v / self.scale).clamp(0.0, 1.0)),
                    Some(curve) => curve.encode(v),
                };
                if let Some((map, curve)) = &self.noise {
                    planes[at + 3] = map.sigma((my, mx), c, v, curve);
                }
            }
        }
        drop(mosaic);
        let start = std::time::Instant::now();
        let (out, tiles) = run_tiled_part(
            &mut self.model,
            &planes,
            TilePart {
                full: (pw as u32, ph as u32),
                placed,
                want,
            },
            &self.tiling,
            &self.field,
            (cancel, "decode"),
        )?;
        self.model_ms += start.elapsed().as_millis() as u64;
        self.tiles += tiles;
        drop(planes);
        let scale = self.scale;
        self.rgb = match &self.curve {
            None => out.into_iter().map(|e| decode(e) * scale).collect(),
            // The curve's way back holds the answer to `−1..=1` itself; a
            // NaN stays one, for the check after the develop to refuse.
            Some(curve) => out.into_iter().map(|e| curve.decode(e)).collect(),
        };
        self.start = y0;
        self.rows = rows;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::OnnxModel;
    use crate::request::ExecutionProvider;

    fn cfa(letters: &str) -> Cfa {
        let side = if letters.len() == 4 { 2 } else { 6 };
        let colours = letters
            .bytes()
            .map(|b| match b {
                b'R' => 0,
                b'G' => 1,
                _ => 2,
            })
            .collect();
        Cfa::new(side, side, colours).unwrap()
    }

    #[test]
    fn every_bayer_phase_and_x_trans_shift_finds_the_models_pattern() {
        for (letters, at) in [
            ("GRBG", (0, 0)),
            ("RGGB", (0, 1)),
            ("BGGR", (1, 0)),
            ("GBRG", (1, 1)),
        ] {
            assert_eq!(
                alignment(&cfa(letters), RawCfa::Bayer),
                Some(at),
                "{letters}"
            );
        }
        let model = "GBGGRGRGRBGBGBGGRGGRGGBGBGBRGRGRGGBG";
        let c = cfa(model);
        let pattern = RawCfa::XTrans.model_pattern();
        for sy in 0..6 {
            for sx in 0..6 {
                // The filter cut at (sx, sy). The cell repeats under a move
                // of (3, 3), so either of two shifts is the pattern: what
                // is found must reproduce it.
                let moved = c.shifted(sx, sy);
                let (ay, ax) = alignment(&moved, RawCfa::XTrans).unwrap();
                for i in 0..6 {
                    for j in 0..6 {
                        assert_eq!(moved.colour(i + ay, j + ax), pattern[i * 6 + j] as usize);
                    }
                }
                assert!(
                    [((6 - sy) % 6, (6 - sx) % 6), ((9 - sy) % 6, (9 - sx) % 6)]
                        .contains(&(ay, ax))
                );
            }
        }
        assert_eq!(alignment(&cfa("RGGB"), RawCfa::XTrans), None);
        assert_eq!(alignment(&c, RawCfa::Bayer), None);
    }

    /// The trainer's exporter places a trained pattern against this one
    /// (`engine_patterns` in its code), from one file
    /// both read.
    #[test]
    fn the_models_pattern_is_the_committed_one() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/vectors/mosaic_patterns.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        let file: serde_json::Value = serde_json::from_str(&text).unwrap();
        for (name, cfa) in [("bayer", RawCfa::Bayer), ("xtrans", RawCfa::XTrans)] {
            let stated: Vec<u8> = file[name]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|row| row.as_array().unwrap())
                .map(|v| v.as_u64().unwrap() as u8)
                .collect();
            assert_eq!(stated, cfa.model_pattern(), "{name}");
        }
    }

    #[test]
    fn the_mirror_keeps_the_phase_and_stays_inside() {
        for p in [2usize, 6] {
            let n = MARGIN + 2 * p + 5;
            for i in -(MARGIN as isize + p as isize)..(n + MARGIN) as isize {
                let m = mirrored(i, n, p);
                assert!(m < n, "{i} → {m} of {n}");
                assert_eq!(
                    (m as isize).rem_euclid(p as isize),
                    i.rem_euclid(p as isize),
                    "{i} → {m}, period {p}"
                );
                if !(0..n as isize).contains(&i) {
                    let target = if i < 0 { -i } else { 2 * (n as isize - 1) - i };
                    for j in 0..n as isize {
                        if j.rem_euclid(p as isize) == i.rem_euclid(p as isize) {
                            assert!(
                                (j - target).abs() >= (m as isize - target).abs(),
                                "{i} → {m} not nearest to {target} (period {p}, rival {j})"
                            );
                        }
                    }
                }
            }
        }
        // Bayer's is the plain mirror (row −1 is row 1).
        assert_eq!(mirrored(-1, 100, 2), 1);
        assert_eq!(mirrored(100, 100, 2), 98);
        // X-Trans, period 6: the nearest same-phase photosite to the
        // mirror point, not the next one up (left) or down (right).
        assert_eq!(mirrored(-4, 100, 6), 2);
        assert_eq!(mirrored(103, 100, 6), 97);
    }

    #[test]
    fn the_tiling_must_start_windows_on_the_period() {
        let model = ModelRef::Onnx(OnnxModel {
            model_path: "m.onnx".into(),
            runtime_library: "ort".into(),
            provider: ExecutionProvider::Cpu,
            session: crate::ai::SessionSpec {
                threads: 1,
                optimisation: crate::ai::GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        });
        let dm = |cfa, tiling| DemosaicModel {
            model: model.clone(),
            cfa,
            input: "mosaic".into(),
            output: "rgb".into(),
            tiling,
            encoding: MosaicEncoding::Demosaicnet,
            noise: DemosaicNoise::None,
        };
        let fixed = |side, overlap| ModelInput::Fixed {
            width: side,
            height: side,
            overlap,
        };
        assert!(
            dm(RawCfa::Bayer, fixed(512, 32))
                .validate("raw.demosaic")
                .is_ok()
        );
        assert!(
            dm(RawCfa::XTrans, fixed(516, 36))
                .validate("raw.demosaic")
                .is_ok()
        );
        match dm(RawCfa::XTrans, fixed(512, 32)).validate("raw.demosaic") {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "raw.demosaic.tiling")
            }
            other => panic!("{other:?}"),
        }
        let dynamic = ModelInput::Dynamic {
            tile: 255,
            overlap: 16,
            multiple: 1,
        };
        match dm(RawCfa::Bayer, dynamic).validate("raw.demosaic") {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "raw.demosaic.tiling")
            }
            other => panic!("{other:?}"),
        }
    }

    fn above_cap(mosaic: &[f32], w: usize, h: usize) -> AboveCap {
        let mut a = AboveCap::new(w, h, PastCap::of(MosaicEncoding::Demosaicnet));
        for y in 0..h {
            a.mark_row(y, &mosaic[y * w..(y + 1) * w]);
        }
        a
    }

    #[test]
    fn the_cap_reaches_its_stated_neighbourhood() {
        let (w, h) = (16, 16);
        // Samples at the cap stay the model's; above it they do not.
        let mut mosaic = vec![SCALE_CAP; w * h];
        mosaic[8 * w + 8] = 4.5;
        let r = reach(RawCfa::Bayer);
        let a = above_cap(&mosaic, w, h);
        assert_eq!(a.classic_count(r), 9);
        assert!(a.classic_row(r, 7)[7] && a.classic_row(r, 9)[9]);
        assert!(!a.classic_row(r, 6)[8] && !a.classic_row(r, 8)[10]);
        assert_eq!(a.classic_count(reach(RawCfa::XTrans)), 49);
        // At the frame's edge the neighbourhood is what lies inside it.
        mosaic[0] = 4.5;
        let a = above_cap(&mosaic, w, h);
        assert!(a.classic_row(r, 0)[1] && !a.classic_row(r, 0)[2]);
        // The bitmap counts as the whole mosaic held at once does, on a
        // frame whose width is no multiple of 64.
        let (w, h) = (101, 37);
        let noisy: Vec<f32> = (0..w * h)
            .map(|i| if (i * 7919) % 211 < 3 { 4.2 } else { 1.4 })
            .collect();
        for r in [1, 3] {
            assert_eq!(
                above_cap(&noisy, w, h).classic_count(r),
                whole_area_count(&noisy, w, h, r, PastCap::of(MosaicEncoding::Demosaicnet))
            );
        }
    }

    /// `dm`'s model with another file.
    #[cfg(feature = "enhance")]
    fn on_file(dm: &DemosaicModel, model_path: String) -> ModelRef {
        match &dm.model {
            ModelRef::Onnx(m) => ModelRef::Onnx(OnnxModel {
                model_path,
                ..m.clone()
            }),
            client @ ModelRef::Client { .. } => client.clone(),
        }
    }

    /// demosaicnet Bayer as the roster states it, on the CPU.
    #[cfg(feature = "enhance")]
    fn bayer() -> DemosaicModel {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/models");
        let runtime = [
            "libonnxruntime.so",
            "libonnxruntime.dylib",
            "onnxruntime.dll",
        ]
        .iter()
        .map(|n| dir.join("onnxruntime/lib").join(n))
        .find(|p| p.exists())
        .expect("ONNX Runtime: run tests/models/fetch.sh");
        let file = dir.join("demosaicnet_bayer.onnx");
        assert!(
            file.exists(),
            "missing {}: run tests/models/fetch.sh",
            file.display()
        );
        DemosaicModel {
            model: ModelRef::Onnx(OnnxModel {
                model_path: file.to_string_lossy().into_owned(),
                runtime_library: runtime.to_string_lossy().into_owned(),
                provider: ExecutionProvider::Cpu,
                session: crate::ai::SessionSpec {
                    threads: 4,
                    optimisation: crate::ai::GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    cpu_arena: true,
                    dimensions: Vec::new(),
                },
            }),
            cfa: RawCfa::Bayer,
            input: "mosaic".into(),
            output: "rgb".into(),
            tiling: ModelInput::Fixed {
                width: 512,
                height: 512,
                overlap: 32,
            },
            encoding: MosaicEncoding::Demosaicnet,
            noise: DemosaicNoise::None,
        }
    }

    /// The model's answer made in bands of 256 rows is the one-band answer,
    /// bit for bit (the tiler's whole-frame grid; a band's edge windows run
    /// for both bands, and the count says so).
    #[cfg(feature = "enhance")]
    #[test]
    fn bands_are_the_whole_run_bit_for_bit() {
        let dm = bayer();
        // An RGGB mosaic (so the alignment pads) of soft gradients and a
        // few hard edges, a sample past clip here and there.
        let (w, h) = (700usize, 900usize);
        let c = cfa("RGGB");
        let mosaic: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (y, x)))
            .map(|(y, x)| {
                let k = c.colour(y, x) as f32;
                let soft = 0.15 + 0.5 * (x as f32 / w as f32) + 0.1 * k * (y as f32 / h as f32);
                let edge = if (x / 37 + y / 53).is_multiple_of(3) {
                    0.3
                } else {
                    0.0
                };
                soft + edge
                    + if (x * 31 + y * 17).is_multiple_of(997) {
                        0.8
                    } else {
                        0.0
                    }
            })
            .collect();
        let cancel = crate::cancel::Cancel::of(None);
        let run = |band: usize| {
            let rows = |y: usize, n: usize| Ok::<_, PixlError>(mosaic[y * w..(y + n) * w].to_vec());
            let mut l = Learned::open(
                &dm,
                Box::new(rows),
                w,
                h,
                &c,
                1.0,
                None,
                "raw.demosaic",
                crate::ai::session::Sessions::NONE,
                cancel,
            )
            .unwrap();
            l.band = band;
            let rows: Vec<f32> = (0..h)
                .flat_map(|y| l.row(y, cancel).unwrap().to_vec())
                .collect();
            (rows, l.tiles)
        };
        let (whole, one) = run(10_000);
        let (banded, many) = run(256);
        assert!(
            whole
                .iter()
                .zip(&banded)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "bands of 256 rows differ from one band"
        );
        assert!(many > one, "{many} passes in bands against {one}");
        eprintln!("700 × 900: {one} passes in one band, {many} in bands of 256 rows");
    }

    /// The CR2 fixture as a DNG with its `WhiteLevel` lowered to 1/8 of
    /// itself: the old white reads 8 times white, so after the white
    /// balance the area's largest sample is past the cap.
    #[cfg(feature = "enhance")]
    fn clipped_dng() -> Vec<u8> {
        let cr2 = std::fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/images/raw_test.CR2"),
        )
        .unwrap();
        let (mut b, _) = crate::raw::to_dng(
            &cr2,
            "raw_test.CR2",
            &crate::dng::write::Options {
                compression: crate::DngCompression::Uncompressed,
                predictor: 1,
                embed_original: false,
                preview: false,
                thumbnail: false,
                crop: crate::DngCrop::Best,
                apply_scaling: false,
            },
            0,
            8,
            crate::cancel::Cancel::NONE,
            crate::limits::Cap::NONE,
        )
        .unwrap();
        assert_eq!(&b[..2], b"II", "PIXL writes little-endian DNGs");
        let u16_at = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
        let u32_at = |b: &[u8], o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let (mut todo, mut seen, mut patched) = (vec![u32_at(&b, 4) as usize], Vec::new(), 0);
        while let Some(off) = todo.pop() {
            if off == 0 || off + 2 > b.len() || seen.contains(&off) {
                continue;
            }
            seen.push(off);
            let n = u16_at(&b, off) as usize;
            for i in 0..n {
                let e = off + 2 + 12 * i;
                match (u16_at(&b, e), u16_at(&b, e + 2), u32_at(&b, e + 4)) {
                    (330, _, 1) => todo.push(u32_at(&b, e + 8) as usize),
                    (330, _, count) => {
                        let at = u32_at(&b, e + 8) as usize;
                        todo.extend((0..count as usize).map(|k| u32_at(&b, at + 4 * k) as usize));
                    }
                    (50717, 3, 1) => {
                        let new = u16_at(&b, e + 8) / 8;
                        b[e + 8..e + 10].copy_from_slice(&new.to_le_bytes());
                        patched += 1;
                    }
                    (50717, 4, 1) => {
                        let new = u32_at(&b, e + 8) / 8;
                        b[e + 8..e + 12].copy_from_slice(&new.to_le_bytes());
                        patched += 1;
                    }
                    _ => {}
                }
            }
            todo.push(u32_at(&b, off + 2 + 12 * n) as usize);
        }
        assert!(patched > 0, "no WhiteLevel to lower");
        b
    }

    #[test]
    fn a_pinned_graph_is_held_to_its_mosaic_encoding() {
        let log = |gain, peak| MosaicEncoding::Curve {
            encoding: crate::ai::ModelEncoding::Log { gain, peak },
        };
        let field =
            |pin: Option<&str>, stated| match check_pinned(pin, stated, "raw.demosaic.encoding") {
                Ok(()) => None,
                Err(PixlError::InvalidRequest { field, .. }) => Some(field),
                Err(other) => panic!("{other:?}"),
            };
        let refused = Some("raw.demosaic.encoding".to_string());
        let pin = log(16.0, 8.0).json();
        assert_eq!(
            pin,
            r#"{"Curve":{"encoding":{"Log":{"gain":16.0,"peak":8.0}}}}"#
        );
        assert_eq!(MosaicEncoding::from_json(&pin), Some(log(16.0, 8.0)));
        assert_eq!(
            MosaicEncoding::from_json("\"Demosaicnet\""),
            Some(MosaicEncoding::Demosaicnet)
        );
        // A graph that states nothing is demosaicnet's own export.
        assert_eq!(field(None, MosaicEncoding::Demosaicnet), None);
        assert_eq!(field(None, log(16.0, 8.0)), refused);
        // A graph that states its encoding runs through no other.
        assert_eq!(field(Some(&pin), log(16.0, 8.0)), None);
        assert_eq!(field(Some(&pin), log(16.0, 4.0)), refused);
        assert_eq!(field(Some(&pin), MosaicEncoding::Demosaicnet), refused);
        assert_eq!(
            field(Some("\"Demosaicnet\""), MosaicEncoding::Demosaicnet),
            None
        );
        // Nor does one whose statement this engine cannot read.
        assert_eq!(field(Some("log"), MosaicEncoding::Demosaicnet), refused);
        // The curve's own numbers, by field.
        let dm = |encoding| DemosaicModel {
            model: ModelRef::Onnx(OnnxModel {
                model_path: "m.onnx".into(),
                runtime_library: "ort".into(),
                provider: ExecutionProvider::Cpu,
                session: crate::ai::SessionSpec {
                    threads: 1,
                    optimisation: crate::ai::GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    cpu_arena: true,
                    dimensions: Vec::new(),
                },
            }),
            cfa: RawCfa::Bayer,
            input: "mosaic".into(),
            output: "rgb".into(),
            tiling: ModelInput::Fixed {
                width: 512,
                height: 512,
                overlap: 32,
            },
            encoding,
            noise: DemosaicNoise::None,
        };
        assert!(dm(log(16.0, 8.0)).validate("raw.demosaic").is_ok());
        for (encoding, want) in [
            (log(0.0, 8.0), "raw.demosaic.encoding.encoding.gain"),
            (log(f32::NAN, 8.0), "raw.demosaic.encoding.encoding.gain"),
            (log(16.0, 0.5), "raw.demosaic.encoding.encoding.peak"),
            (
                log(16.0, f32::INFINITY),
                "raw.demosaic.encoding.encoding.peak",
            ),
        ] {
            match dm(encoding).validate("raw.demosaic") {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
                other => panic!("{other:?}"),
            }
        }
    }

    /// A graph that answers its planes, stating a curve: each photosite
    /// comes back in its own colour's plane through the curve and its way
    /// back, so what lies above white and below black is kept as far as the
    /// peak, and nothing is divided by a `k`.
    #[cfg(feature = "enhance")]
    #[test]
    fn a_curve_keeps_a_mosaic_above_white_and_below_black() {
        let encoding = crate::ai::ModelEncoding::Log {
            gain: 16.0,
            peak: 8.0,
        };
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/models/synthetic/planes3_identity_curve.onnx");
        let dm = DemosaicModel {
            model: on_file(&bayer(), file.to_string_lossy().into_owned()),
            tiling: ModelInput::Dynamic {
                tile: 128,
                overlap: 8,
                multiple: 2,
            },
            encoding: MosaicEncoding::Curve { encoding },
            ..bayer()
        };
        // The model's own phase, a ramp from below black to past the peak.
        let (w, h) = (300usize, 200usize);
        let c = cfa("GRBG");
        let mosaic: Vec<f32> = (0..w * h)
            .map(|i| -0.5 + 10.5 * (i as f32 / (w * h) as f32))
            .collect();
        let cancel = crate::cancel::Cancel::of(None);
        fn open<'a>(
            dm: &DemosaicModel,
            mosaic: &'a [f32],
            (w, h): (usize, usize),
            c: &Cfa,
            cancel: crate::cancel::Cancel<'a>,
        ) -> Result<Learned<'a>, PixlError> {
            let rows =
                move |y: usize, n: usize| Ok::<_, PixlError>(mosaic[y * w..(y + n) * w].to_vec());
            Learned::open(
                dm,
                Box::new(rows),
                w,
                h,
                c,
                1.0,
                None,
                "raw.demosaic",
                crate::ai::session::Sessions::NONE,
                cancel,
            )
        }
        let open = |dm: &DemosaicModel| open(dm, &mosaic, (w, h), &c, cancel);
        let mut l = open(&dm).unwrap();
        let (mut above, mut below, mut past) = (0, 0, 0);
        for y in 0..h {
            let row = l.row(y, cancel).unwrap().to_vec();
            for x in 0..w {
                let v = mosaic[y * w + x];
                let own = c.colour(y, x);
                for (k, &got) in row[x * 3..x * 3 + 3].iter().enumerate() {
                    if k != own {
                        assert_eq!(got, 0.0, "({x}, {y}) plane {k}");
                        continue;
                    }
                    // Not to the bit: where two windows cross-fade, their
                    // equal answers sum to within a step of themselves.
                    let want = v.clamp(-8.0, 8.0);
                    assert!(
                        (got - want).abs() <= 3e-6 * (want.abs() + 0.1),
                        "({x}, {y}): {got} against {want}"
                    );
                    assert!(got.abs() <= 8.0, "({x}, {y}): {got} is past the peak");
                    above += usize::from(got > 1.0);
                    below += usize::from(got < 0.0);
                    past += usize::from(v > 8.0);
                }
            }
        }
        assert!(above > 10_000 && below > 1000 && past > 1000);
        // The graph states its curve, and runs through no other.
        for encoding in [
            MosaicEncoding::Demosaicnet,
            MosaicEncoding::Curve {
                encoding: crate::ai::ModelEncoding::Log {
                    gain: 16.0,
                    peak: 4.0,
                },
            },
        ] {
            match open(&DemosaicModel {
                encoding,
                ..dm.clone()
            }) {
                Err(PixlError::InvalidRequest { field, .. }) => {
                    assert_eq!(field, "raw.demosaic.encoding")
                }
                other => panic!("{:?}", other.map(|_| ())),
            }
        }
        // demosaicnet's graph states nothing, so no curve can be stated for it.
        match open(&DemosaicModel {
            encoding: MosaicEncoding::Curve { encoding },
            ..bayer()
        }) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "raw.demosaic.encoding")
            }
            other => panic!("{:?}", other.map(|_| ())),
        };
    }

    /// The noise plane's sample as the trainer makes it
    /// (`Demosaic._sample`), in `f64`:
    /// `g · √(k · max(x / g, 0) + σ²) · slope(x)`.
    fn told(v: f32, g: f64, (k, s2): (f64, f64), (gain, peak): (f64, f64)) -> f64 {
        let x = f64::from(v);
        let slope = if x.abs() < peak {
            gain / ((1.0 + gain * x.abs()) * (gain * peak).ln_1p())
        } else {
            0.0
        };
        g * (k * (x / g).max(0.0) + s2).sqrt() * slope
    }

    const XTRANS: &str = "GGRGGBGGBGGRBRGRBGGGBGGRGGRGGBRBGBRG";

    #[test]
    fn a_noise_map_gives_each_photosite_its_planes_noise_and_its_colours_gain() {
        let curve = crate::ai::ModelEncoding::Log {
            gain: 16.0,
            peak: 8.0,
        }
        .curve();
        let gains = [2.0f32, 1.0, 1.5];
        let profile = [[1e-4, 2e-6], [2e-4, 3e-6], [3e-4, 4e-6]];
        let never = &mut |_: usize, _: usize| -> Result<Vec<f32>, PixlError> {
            panic!("a stated noise reads no mosaic")
        };
        let field = "raw.demosaic.noise";
        let samples = [-0.2f32, 0.0, 1e-3, 0.18, 1.0, 2.5, 7.99, 8.0, 9.0];
        for letters in ["RGGB", "GRBG", "GBRG", "BGGR", XTRANS] {
            let c = cfa(letters);
            let (p, _) = c.size();
            let map = NoiseMap::resolve(
                MosaicNoise::DngNoiseProfile,
                Some(&profile),
                &c,
                &gains,
                (64, 64),
                &mut *never,
                field,
            )
            .unwrap();
            assert_eq!(map.from, "the DNG's NoiseProfile");
            let names: Vec<&str> = map.planes.iter().map(|n| n.plane.as_str()).collect();
            if p == 2 {
                assert_eq!(names, ["R", "Gr", "Gb", "B"]);
            } else {
                assert_eq!(names, ["R", "G", "B"]);
            }
            // Every place of two periods: the photosite's own colour's pair
            // (both greens take green's) and its colour's multiplier.
            for y in 0..2 * p {
                for x in 0..2 * p {
                    let colour = c.colour(y, x);
                    let [k, s2] = profile[colour];
                    for v in samples {
                        let got = f64::from(map.sigma((y, x), colour, v, &curve));
                        let want = told(v, f64::from(gains[colour]), (k, s2), (16.0, 8.0));
                        assert!(
                            (got - want).abs() <= 1e-6 * want,
                            "{letters} ({x}, {y}) at {v}: {got} against {want}"
                        );
                        assert_eq!(
                            got == 0.0,
                            v.abs() >= 8.0,
                            "past the peak the curve is flat"
                        );
                    }
                }
            }
            // Stated: one pair for every plane.
            let stated = NoiseMap::resolve(
                MosaicNoise::Stated {
                    k: 1e-3,
                    sigma2: 1e-5,
                },
                None,
                &c,
                &gains,
                (64, 64),
                &mut *never,
                field,
            )
            .unwrap();
            assert_eq!(stated.from, "stated");
            assert!(
                stated
                    .planes
                    .iter()
                    .all(|n| (n.k, n.sigma2, &n.fit) == (1e-3, 1e-5, &None))
            );
            // A file without a profile, by the noise's own field.
            match NoiseMap::resolve(
                MosaicNoise::DngNoiseProfile,
                None,
                &c,
                &gains,
                (64, 64),
                &mut *never,
                field,
            ) {
                Err(PixlError::InvalidRequest { field, .. }) => {
                    assert_eq!(field, "raw.demosaic.noise.noise")
                }
                other => panic!("{letters}: {other:?}"),
            }
        }
        // Measured on X-Trans reads green's blocks (Pass 143): red and
        // blue are told green's line, and only green carries the fit.
        let (k, s2) = (3e-4, 1e-6);
        let (w, h) = (36 * 72usize, 36 * 20usize);
        let mosaic =
            crate::raw::mosaic_denoise::test_noisy_mosaic(&cfa(XTRANS), (k, s2, 0.0), w, h);
        // Either measured reading, and the report says which.
        let neither = Cfa::new(6, 6, [0u8, 1, 2].repeat(12)).unwrap();
        let mut slopes = Vec::new();
        for (noise, from) in [
            (MosaicNoise::Measured, "measured"),
            (MosaicNoise::MeasuredFloor, "measured, with the floor"),
            (
                MosaicNoise::MeasuredGreenFloor,
                "measured from green, with the floor",
            ),
        ] {
            let map = NoiseMap::resolve(
                noise,
                None,
                &cfa(XTRANS),
                &gains,
                (w, h),
                &mut |y, n| Ok(mosaic[y * w..(y + n) * w].to_vec()),
                field,
            )
            .unwrap();
            assert_eq!(map.from, from);
            let names: Vec<&str> = map.planes.iter().map(|p| p.plane.as_str()).collect();
            assert_eq!(names, ["R", "G", "B"]);
            let green = &map.planes[1];
            assert!((f64::from(green.k) / k - 1.0).abs() < 0.15, "{green:?}");
            assert!(green.fit.is_some());
            for other in [&map.planes[0], &map.planes[2]] {
                assert_eq!((other.k, other.sigma2), (green.k, green.sigma2));
                assert_eq!(other.fit, None);
            }
            assert!(
                map.sites
                    .iter()
                    .all(|&site| site == (green.k, green.sigma2))
            );
            slopes.push((green.k.to_bits(), green.sigma2.to_bits()));
            // A filter that is neither is refused before a row is read.
            match NoiseMap::resolve(noise, None, &neither, &gains, (64, 64), &mut *never, field) {
                Err(PixlError::InvalidRequest { field, .. }) => {
                    assert_eq!(field, "raw.demosaic.noise.noise")
                }
                other => panic!("{other:?}"),
            }
        }
        assert_eq!(slopes[0].0, slopes[1].0, "the readings share k");
        // On X-Trans, green is all a reading reads: `MeasuredGreenFloor`
        // is `MeasuredFloor`, to the bit.
        assert_eq!(slopes[1], slopes[2]);
        let (w, h) = (96usize, 80usize);
        let mut read = vec![false; h];
        let flat = NoiseMap::resolve(
            MosaicNoise::Measured,
            None,
            &cfa("RGGB"),
            &gains,
            (w, h),
            &mut |y, n| {
                read[y..y + n].iter_mut().for_each(|r| *r = true);
                Ok(vec![0.5; w * n])
            },
            field,
        );
        assert!(read.iter().all(|&r| r), "every row of the area is read");
        // One brightness only: no line to draw.
        match flat {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "raw.demosaic.noise.noise")
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_pinned_graph_is_held_to_its_noise_input() {
        let field =
            |pin: Option<&str>, map| match check_pinned_noise(pin, map, "raw.demosaic.noise") {
                Ok(()) => None,
                Err(PixlError::InvalidRequest { field, .. }) => Some(field),
                Err(other) => panic!("{other:?}"),
            };
        let refused = Some("raw.demosaic.noise".to_string());
        // A graph that states nothing reads no noise.
        assert_eq!(field(None, false), None);
        assert_eq!(field(None, true), refused);
        assert_eq!(field(Some("\"None\""), false), None);
        assert_eq!(field(Some("\"None\""), true), refused);
        assert_eq!(field(Some("\"Map\""), true), None);
        assert_eq!(field(Some("\"Map\""), false), refused);
        // Nor does one whose statement this engine cannot read run.
        for map in [false, true] {
            assert_eq!(field(Some("Map"), map), refused);
            assert_eq!(field(Some("{\"Map\":{}}"), map), refused);
        }
        // The statement is the variant's name as the request's JSON has it.
        {
            assert_eq!(
                serde_json::to_string(&DemosaicNoise::None).unwrap(),
                "\"None\""
            );
            let map = DemosaicNoise::Map {
                noise: MosaicNoise::Stated {
                    k: 1e-5,
                    sigma2: 1e-7,
                },
            };
            let json = serde_json::to_value(map).unwrap();
            assert!(json.as_object().unwrap().contains_key("Map"), "{json}");
        }

        // What the request states without a graph: demosaicnet takes no
        // noise, and a stated noise's own numbers.
        let curve = MosaicEncoding::Curve {
            encoding: crate::ai::ModelEncoding::Log {
                gain: 16.0,
                peak: 8.0,
            },
        };
        let dm = |encoding, noise| DemosaicModel {
            model: ModelRef::Onnx(OnnxModel {
                model_path: "m.onnx".into(),
                runtime_library: "ort".into(),
                provider: ExecutionProvider::Cpu,
                session: crate::ai::SessionSpec {
                    threads: 1,
                    optimisation: crate::ai::GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    cpu_arena: true,
                    dimensions: Vec::new(),
                },
            }),
            cfa: RawCfa::Bayer,
            input: "mosaic".into(),
            output: "rgb".into(),
            tiling: ModelInput::Fixed {
                width: 512,
                height: 512,
                overlap: 32,
            },
            encoding,
            noise,
        };
        let stated = |k, sigma2| DemosaicNoise::Map {
            noise: MosaicNoise::Stated { k, sigma2 },
        };
        let measured = DemosaicNoise::Map {
            noise: MosaicNoise::Measured,
        };
        for noise in [DemosaicNoise::None, stated(1e-4, 0.0), measured] {
            assert!(dm(curve, noise).validate("raw.demosaic").is_ok());
        }
        for (encoding, noise, want) in [
            (
                MosaicEncoding::Demosaicnet,
                stated(1e-4, 1e-6),
                "raw.demosaic.noise",
            ),
            (MosaicEncoding::Demosaicnet, measured, "raw.demosaic.noise"),
            (curve, stated(0.0, 1e-6), "raw.demosaic.noise.noise.k"),
            (curve, stated(f32::NAN, 1e-6), "raw.demosaic.noise.noise.k"),
            (
                curve,
                stated(1e-4, -1e-6),
                "raw.demosaic.noise.noise.sigma2",
            ),
        ] {
            match dm(encoding, noise).validate("raw.demosaic") {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
                other => panic!("{noise:?}: {other:?}"),
            }
        }
    }

    /// A graph that reads four planes and answers the mosaic (the three
    /// colour planes' sum), the noise plane and the noise plane's 3 × 3
    /// mean, stating a curve and a noise map: what the model is told comes
    /// back in green, so each photosite's noise is checked against the
    /// trainer's arithmetic through a real session; any banding gives the
    /// same bytes; and the graph is held to its statement.
    #[cfg(feature = "enhance")]
    #[test]
    fn a_noise_map_reaches_the_model_as_the_trainer_makes_it() {
        let encoding = crate::ai::ModelEncoding::Log {
            gain: 16.0,
            peak: 8.0,
        };
        let synthetic = |name: &str| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/models/synthetic")
                .join(name)
                .to_string_lossy()
                .into_owned()
        };
        let dm = DemosaicModel {
            model: on_file(&bayer(), synthetic("planes4_noise_curve.onnx")),
            tiling: ModelInput::Dynamic {
                tile: 128,
                overlap: 8,
                multiple: 2,
            },
            encoding: MosaicEncoding::Curve { encoding },
            noise: DemosaicNoise::Map {
                noise: MosaicNoise::Stated {
                    k: 1e-3,
                    sigma2: 1e-5,
                },
            },
            ..bayer()
        };
        // An RGGB frame (so the alignment pads), a ramp from below black to
        // past the peak.
        let (w, h) = (300usize, 200usize);
        let c = cfa("RGGB");
        let mosaic: Vec<f32> = (0..w * h)
            .map(|i| -0.5 + 10.5 * (i as f32 / (w * h) as f32))
            .collect();
        let gains = [2.0f32, 1.0, 1.5];
        let cancel = crate::cancel::Cancel::of(None);
        let map = || {
            NoiseMap::resolve(
                MosaicNoise::Stated {
                    k: 1e-3,
                    sigma2: 1e-5,
                },
                None,
                &c,
                &gains,
                (w, h),
                &mut |_, _| panic!("a stated noise reads no mosaic"),
                "raw.demosaic.noise",
            )
            .unwrap()
        };
        let open = |dm: &DemosaicModel, noise: Option<NoiseMap>| {
            let mosaic = &mosaic;
            let rows =
                move |y: usize, n: usize| Ok::<_, PixlError>(mosaic[y * w..(y + n) * w].to_vec());
            Learned::open(
                dm,
                Box::new(rows),
                w,
                h,
                &c,
                1.0,
                noise,
                "raw.demosaic",
                crate::ai::session::Sessions::NONE,
                cancel,
            )
        };
        let run = |band: usize| {
            let mut l = open(&dm, Some(map())).unwrap();
            l.band = band;
            let rows: Vec<f32> = (0..h)
                .flat_map(|y| l.row(y, cancel).unwrap().to_vec())
                .collect();
            (rows, l.tiles)
        };
        let (whole, one) = run(10_000);
        let (banded, many) = run(64);
        assert!(
            whole
                .iter()
                .zip(&banded)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "bands of 64 rows differ from one band"
        );
        assert!(many > one, "{many} passes in bands against {one}");
        let curve = encoding.curve();
        let (mut lit, mut flat) = (0, 0);
        for y in 0..h {
            for x in 0..w {
                let v = mosaic[y * w + x];
                let px = &whole[(y * w + x) * 3..(y * w + x) * 3 + 3];
                assert!(px.iter().all(|s| s.is_finite()), "({x}, {y}): {px:?}");
                // Red: the photosite itself, through the curve and back.
                let want = v.clamp(-8.0, 8.0);
                assert!(
                    (px[0] - want).abs() <= 3e-6 * (want.abs() + 0.1),
                    "({x}, {y}): {} against {want}",
                    px[0]
                );
                // Green: what the model was told, in the curve's units.
                let colour = c.colour(y, x);
                let got = f64::from(curve.encode(px[1]));
                let want = told(v, f64::from(gains[colour]), (1e-3, 1e-5), (16.0, 8.0));
                assert!(
                    (got - want).abs() <= 1e-7 + 2e-5 * want,
                    "({x}, {y}) at {v}: told {got}, the trainer's {want}"
                );
                lit += usize::from(want > 1e-3);
                flat += usize::from(v.abs() >= 8.0 && got == 0.0);
            }
        }
        assert!(lit > 10_000 && flat > 1000, "{lit} lit, {flat} flat");

        // The graph states its noise map and its planes, and runs no other
        // way; a graph that states none reads none.
        let refused = |dm: &DemosaicModel, noise: Option<NoiseMap>| match open(dm, noise) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{:?}", other.map(|_| ())),
        };
        let none = DemosaicModel {
            noise: DemosaicNoise::None,
            ..dm.clone()
        };
        assert_eq!(refused(&none, None), "raw.demosaic.noise");
        let three = DemosaicModel {
            model: on_file(&dm, synthetic("planes3_identity_curve.onnx")),
            ..dm.clone()
        };
        assert_eq!(refused(&three, Some(map())), "raw.demosaic.noise");
        // Four planes that state no noise map are not a learned demosaic's.
        let unstated = DemosaicModel {
            model: on_file(&dm, synthetic("planes4_unstated_curve.onnx")),
            ..dm.clone()
        };
        assert_eq!(refused(&unstated, Some(map())), "raw.demosaic.noise");
        assert_eq!(refused(&unstated, None), "raw.demosaic.noise");
        // The graph's tensors are named by the demosaic's own fields.
        for (input, output, want) in [
            ("planes", "rgb", "raw.demosaic.input"),
            ("mosaic", "answer", "raw.demosaic.output"),
        ] {
            let renamed = DemosaicModel {
                input: input.into(),
                output: output.into(),
                ..dm.clone()
            };
            assert_eq!(refused(&renamed, Some(map())), want);
        }
    }

    #[test]
    fn the_curve_undoes_itself() {
        for v in [0.0f32, 0.001, 0.003_130_8, 0.05, 0.2, 0.5, 0.9, 1.0] {
            assert!((decode(encode(v)) - v).abs() < 1e-6, "{v}");
        }
    }

    /// A Scene develop of `dng` with its report.
    #[cfg(feature = "enhance")]
    fn developed(
        dng: &[u8],
        mode: &crate::RawMode,
        threads: usize,
    ) -> (crate::image::Image, crate::request::RawReport) {
        let cancel = crate::cancel::Cancel::NONE;
        let (image, report) = crate::raw::with_sensor(
            dng,
            crate::DngOpcodes::APPLY,
            threads,
            cancel,
            crate::limits::Cap::NONE,
            |sensor| {
                crate::raw::develop_sensor(
                    sensor,
                    mode.clone(),
                    None,
                    crate::framing::Orientation::Normal,
                    threads,
                    cancel,
                    crate::ai::session::Sessions::NONE,
                    None,
                )
            },
        )
        .unwrap();
        (image, report.unwrap())
    }

    /// Condition 1 of the approval (2026-10-07): with the
    /// opposed inpaint, each band runs the band steps again for its rows
    /// (the whole frame's sums each time); on a frame past the scale cap,
    /// the develop in bands of 256 padded rows is the one-band develop, bit
    /// for bit, and the cap's bitmap counts what the whole area's mosaic
    /// held at once does.
    #[cfg(feature = "enhance")]
    #[test]
    fn bands_are_the_whole_run_under_the_opposed_inpaint() {
        let dng = clipped_dng();
        let mode = crate::RawMode::Scene {
            white_balance: crate::RawWhiteBalance::AsShot,
            highlights: crate::Highlights::InpaintOpposed,
            crop: crate::DngCrop::Best,
            denoise: None,
            resolution: crate::RawResolution::Full,
            colour: crate::CameraColour::Container,
            dng_opcodes: crate::DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: SceneDemosaic::Model(bayer()),
        };
        let develop = |rows: usize| {
            test_band_rows(Some(rows));
            TEST_WHOLE_COUNT.with(|c| c.set(None));
            let (img, report) = developed(&dng, &mode, 8);
            test_band_rows(None);
            let whole = TEST_WHOLE_COUNT
                .with(|c| c.get())
                .expect("the whole-area count");
            (img, report, whole)
        };
        let (one, r1, whole1) = develop(1 << 20);
        let (banded, r2, whole2) = develop(256);
        let (m1, m2) = (
            r1.demosaic_model.clone().unwrap(),
            r2.demosaic_model.clone().unwrap(),
        );
        assert!(
            r1.clipped_photosites > 100_000,
            "{} at clip",
            r1.clipped_photosites
        );
        assert_eq!(whole1, whole2);
        // Past the cap: k is 4 and the bitmap counts as the whole area
        // held at once does.
        assert_eq!((m1.input_scale, m2.input_scale), (SCALE_CAP, SCALE_CAP));
        assert!(m1.above_scale_cap_pixels > 0);
        assert_eq!(
            m1.above_scale_cap_pixels, whole1,
            "the bitmap against the whole area"
        );
        assert_eq!(m2.above_scale_cap_pixels, whole1);
        assert_eq!(r1.clipped_photosites, r2.clipped_photosites);
        assert_eq!(r1.highlight_changes, r2.highlight_changes);
        assert_eq!(
            one.data, banded.data,
            "bands of 256 rows differ from one band"
        );
        assert!(
            m2.tiles > m1.tiles,
            "{} passes in bands against {}",
            m2.tiles,
            m1.tiles
        );
        eprintln!(
            "the CR2 with its white at 1/8, opposed: {} at clip, input ÷ {}, {} pixels above the cap, {} passes in one band, {} in bands of 256 rows",
            r1.clipped_photosites, m1.input_scale, m1.above_scale_cap_pixels, m1.tiles, m2.tiles
        );
    }

    /// Items 55 and 56 with a noise map: the develop of a frame past the
    /// curve's peak (the opposed inpaint, the classic pixels near the cap)
    /// in bands of 256 padded rows is the one-band develop, bit for bit:
    /// the noise plane is each photosite's own, made from the rows each
    /// band asks for.
    #[cfg(feature = "enhance")]
    #[test]
    fn bands_are_the_whole_run_with_a_noise_map() {
        let dng = clipped_dng();
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/models/synthetic/planes4_noise_curve.onnx");
        let dm = DemosaicModel {
            model: match bayer().model {
                ModelRef::Onnx(m) => ModelRef::Onnx(OnnxModel {
                    model_path: file.to_string_lossy().into_owned(),
                    ..m
                }),
                client @ ModelRef::Client { .. } => client,
            },
            tiling: ModelInput::Dynamic {
                tile: 512,
                overlap: 32,
                multiple: 2,
            },
            // The synthetic graph's curve: a peak of 8, which the frame's
            // white at 1/8 passes after the white balance.
            encoding: MosaicEncoding::Curve {
                encoding: crate::ai::ModelEncoding::Log {
                    gain: 16.0,
                    peak: 8.0,
                },
            },
            noise: DemosaicNoise::Map {
                noise: MosaicNoise::Stated {
                    k: 2e-4,
                    sigma2: 1e-6,
                },
            },
            ..bayer()
        };
        let mode = crate::RawMode::Scene {
            white_balance: crate::RawWhiteBalance::AsShot,
            highlights: crate::Highlights::InpaintOpposed,
            crop: crate::DngCrop::Best,
            denoise: None,
            resolution: crate::RawResolution::Full,
            colour: crate::CameraColour::Container,
            dng_opcodes: crate::DngOpcodes::APPLY,
            mosaic_denoise: None,
            demosaic: SceneDemosaic::Model(dm),
        };
        let develop = |rows: usize, threads: usize| {
            test_band_rows(Some(rows));
            let (img, report) = developed(&dng, &mode, threads);
            test_band_rows(None);
            (img, report.demosaic_model.unwrap())
        };
        let (one, m1) = develop(1 << 20, 8);
        let (banded, m2) = develop(256, 8);
        let (single, _) = develop(256, 1);
        assert_eq!(m1.noise_from.as_deref(), Some("stated"));
        assert_eq!(m1.noise_planes, m2.noise_planes);
        assert_eq!(m1.above_scale_cap_pixels, m2.above_scale_cap_pixels);
        assert_eq!(
            one.data, banded.data,
            "bands of 256 rows differ from one band"
        );
        assert_eq!(banded.data, single.data, "1 thread and 8 differ");
        assert!(
            m2.tiles > m1.tiles,
            "{} passes in bands against {}",
            m2.tiles,
            m1.tiles
        );
        eprintln!(
            "the CR2 with its white at 1/8, a noise map: {} pixels past the curve's peak, {} passes in one band, {} in bands of 256 rows",
            m1.above_scale_cap_pixels, m1.tiles, m2.tiles
        );
    }
}
