//! E76: the scopes — a waveform (luma and per channel, so a parade), a
//! vectorscope (Cb/Cr density) and a CIE u′v′ density, at the resolution the
//! caller states, on the same pixels and weights every other statistic of
//! [`super::Measure`] reads.
//!
//! Every cell is a sum of weight units (`2⁻²⁴`, as the histograms are)
//! rounded once at the end, so a grid is the same at any thread count: the
//! waveform is cut into runs of columns, each run's cells owned by one
//! thread; the two density grids are summed per run of rows and the
//! integer grids added.
//!
//! Every grid is row-major with row 0 at the *bottom* of its vertical axis
//! (level 0 is black, Cr's −extent, v′ = 0): `counts[row · width + column]`.
//! A display that draws row 0 at the top flips the rows.

use super::{BLOCK_ROWS, Grid, Knobs, Samples, weight_of, whole};
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::par;
use crate::request::YCbCrMatrix;

/// The span of both axes of [`ChromaticityReport`]: u′ and v′ each over
/// `0..=0.65`, which holds the whole spectral locus (u′ reaches about 0.623,
/// v′ about 0.587).
pub const CHROMATICITY_SPAN: f64 = 0.65;

/// The largest waveform, `columns · levels` cells per plane (`2²⁴`: a
/// 8192 × 2048 grid). The runs sum straight into the reported grids, so a
/// waveform's whole memory is `planes · columns · levels · 8` bytes: 128 MiB
/// per plane at the cap, 512 MiB for `LumaAndChannels` on colour.
pub const WAVEFORM_MAX_CELLS: u64 = 1 << 24;

/// The largest side of a density grid (8 MiB of `u64` at 1024).
pub const DENSITY_MAX_SIZE: u32 = 1024;

/// What the density grids' runs may hold at once. Each run of rows sums its
/// own grids (`(vectorscope.size² + chromaticity.size²) · 8` bytes), and
/// the frame is cut into at most as many runs as fit in this, whatever
/// `threads` is: at both sizes 1024 (16 MiB a run) that is 16 runs, so the
/// densities never hold more than 256 MiB of runs plus their 16 MiB total.
/// Fewer runs than threads changes no count (the runs' sums are integers).
pub const DENSITY_RUN_BYTES: usize = 256 << 20;

/// What scopes to measure (E76). Each is `None` or its stated grid; at least
/// one is asked for. `stride`, `weights` and `transparent` apply as they do
/// to every statistic: a pixel adds its weight to the cells it lands in.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ScopeSpec {
    /// A waveform to measure, if any.
    pub waveform: Option<WaveformSpec>,
    /// A vectorscope to measure, if any.
    pub vectorscope: Option<VectorscopeSpec>,
    /// A u′v′ density to measure, if any.
    pub chromaticity: Option<ChromaticitySpec>,
}

/// A waveform: for each of `columns` vertical strips of the frame, a
/// histogram of `levels` bins over `0..=range_max` (the histograms' bins,
/// the last closed at its top). Pixel column `x` of the stride-sampled grid
/// (`gx = x / stride`, `gw` grid columns) falls in strip
/// `⌊gx · columns / gw⌋`; `columns` is at most `gw` (so no strip is
/// empty by construction) — `columns = width` with `stride: 1` is the
/// full-resolution waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WaveformSpec {
    /// `1..=65536`, and at most the sampled frame's width (checked when the
    /// frame is known).
    pub columns: u32,
    /// `2..=65536`; `columns · levels ≤ 2²⁴`.
    pub levels: u32,
    /// Which values are binned.
    pub planes: WaveformPlanes,
}

/// Which values a waveform bins.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum WaveformPlanes {
    /// The luma `luma_histogram` bins (BT.709 on encoded values in
    /// `Encoded`, PixlRGB's Y in `Linear`, the sample for grey).
    Luma,
    /// One grid per colour channel (R, G, B; one for grey): a parade is
    /// these side by side.
    Channels,
    /// Both.
    LumaAndChannels,
}

/// A vectorscope: the density of the measured values' Cb and Cr through a
/// stated luma matrix, on a `size × size` grid spanning `−extent..=extent`
/// on each axis (Cb across, Cr up). With `Kr`, `Kb` the matrix's
/// coefficients and R, G, B the measured values in the domain's units
/// (encoded values in `Encoded`, linear PixlRGB over its white in `Linear`):
/// `Y = Kr·R + (1 − Kr − Kb)·G + Kb·B`, `Cb = (B − Y) / (2(1 − Kb))`,
/// `Cr = (R − Y) / (2(1 − Kr))` — so an encoded primary reaches 0.5 on
/// its own axis. A pixel outside the span counts in
/// [`VectorscopeReport::outside`], never on the border. A grey frame lands
/// at the centre.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorscopeSpec {
    /// `2..=1024`.
    pub size: u32,
    /// `Bt601`, `Bt709` or `Bt2020Ncl` (`Identity` has no chroma axes and is
    /// refused).
    pub matrix: YCbCrMatrix,
    /// The half-width of each axis, in the domain's units: finite, above 0
    /// (0.5 holds every encoded colour).
    pub extent: f32,
}

/// A CIE 1976 u′v′ density on a `size × size` grid, u′ across and v′ up,
/// each over `0..=`[`CHROMATICITY_SPAN`]. The measured linear PixlRGB values
/// go to XYZ by PixlRGB's own matrix (D65), and `u′ = 4X / (X + 15Y + 3Z)`,
/// `v′ = 9Y / (X + 15Y + 3Z)`. Needs `domain: Linear` (an encoded value is
/// no colorimetric quantity). A grey frame lands on D65's white
/// (0.1978, 0.4683).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ChromaticitySpec {
    /// `2..=1024`.
    pub size: u32,
}

/// The scopes asked for, each `None` unless asked for.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ScopeReport {
    /// Present when a waveform was asked for.
    pub waveform: Option<WaveformReport>,
    /// Present when a vectorscope was asked for.
    pub vectorscope: Option<VectorscopeReport>,
    /// Present when a u′v′ density was asked for.
    pub chromaticity: Option<ChromaticityReport>,
}

/// A waveform's grids, each `levels · columns` long, `counts[level ·
/// columns + column]`, level 0 black. A column's cells add up to the
/// weight of its pixels (rounded once per cell, as the histograms are).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WaveformReport {
    /// Vertical strips of the frame.
    pub columns: u32,
    /// Bins per strip, level 0 black.
    pub levels: u32,
    /// Present for `Luma` and `LumaAndChannels`.
    pub luma: Option<Vec<u64>>,
    /// One per colour channel for `Channels` and `LumaAndChannels`, empty
    /// for `Luma`.
    pub channels: Vec<Vec<u64>>,
}

/// A vectorscope's grid, `size · size` long, `counts[cr_row · size +
/// cb_column]`, row 0 at Cr = −extent, column 0 at Cb = −extent.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct VectorscopeReport {
    /// Cells along each side of the grid.
    pub size: u32,
    /// The weight of the pixels in each cell, `size · size` long.
    pub counts: Vec<u64>,
    /// The weight of the pixels whose Cb or Cr lies past `extent`.
    pub outside: u64,
}

/// A u′v′ density's grid, `size · size` long, `counts[v_row · size +
/// u_column]`, row 0 at v′ = 0, column 0 at u′ = 0.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ChromaticityReport {
    /// Cells along each side of the grid.
    pub size: u32,
    /// The weight of the pixels in each cell, `size · size` long.
    pub counts: Vec<u64>,
    /// The weight of the pixels whose u′ or v′ lies outside
    /// `0..=CHROMATICITY_SPAN` (PixlRGB's primaries are imaginary, so a
    /// saturated value can reach past the locus).
    pub outside: u64,
    /// The weight of the pixels with no chromaticity: `X + 15Y + 3Z ≤ 0`
    /// (black).
    pub undefined: u64,
}

impl ScopeSpec {
    /// The grid sizes and what the domain allows; errors name
    /// `{prefix}scopes.…`. The waveform's width against the frame is
    /// checked when the frame is known.
    pub(super) fn validate(
        &self,
        prefix: &str,
        domain: super::AnalysisDomain,
    ) -> Result<(), PixlError> {
        let field = |f: &str| format!("{prefix}scopes{f}");
        if self.waveform.is_none() && self.vectorscope.is_none() && self.chromaticity.is_none() {
            return Err(PixlError::invalid(
                &field(""),
                "asks for no scope — name a waveform, a vectorscope or a chromaticity grid, or set scopes to None",
            ));
        }
        if let Some(w) = &self.waveform {
            if !(1..=65536).contains(&w.columns) {
                return Err(PixlError::invalid(
                    &field(".waveform.columns"),
                    format!("must be 1..=65536, got {}", w.columns),
                ));
            }
            if !(2..=65536).contains(&w.levels) {
                return Err(PixlError::invalid(
                    &field(".waveform.levels"),
                    format!("must be 2..=65536, got {}", w.levels),
                ));
            }
            let cells = w.columns as u64 * w.levels as u64;
            if cells > WAVEFORM_MAX_CELLS {
                return Err(PixlError::invalid(
                    &field(".waveform.levels"),
                    format!(
                        "columns × levels must be at most {WAVEFORM_MAX_CELLS} (2²⁴), got {} × {} = {cells} — state fewer levels or fewer columns",
                        w.columns, w.levels
                    ),
                ));
            }
        }
        if let Some(v) = &self.vectorscope {
            if !(2..=DENSITY_MAX_SIZE).contains(&v.size) {
                return Err(PixlError::invalid(
                    &field(".vectorscope.size"),
                    format!("must be 2..={DENSITY_MAX_SIZE}, got {}", v.size),
                ));
            }
            if v.matrix == YCbCrMatrix::Identity {
                return Err(PixlError::invalid(
                    &field(".vectorscope.matrix"),
                    "Identity keeps R, G and B and has no Cb or Cr — name Bt601, Bt709 or Bt2020Ncl",
                ));
            }
            if !(v.extent.is_finite() && v.extent > 0.0) {
                return Err(PixlError::invalid(
                    &field(".vectorscope.extent"),
                    format!(
                        "must be a finite half-width above 0 (0.5 holds every encoded colour), got {}",
                        v.extent
                    ),
                ));
            }
        }
        if let Some(c) = &self.chromaticity {
            if !(2..=DENSITY_MAX_SIZE).contains(&c.size) {
                return Err(PixlError::invalid(
                    &field(".chromaticity.size"),
                    format!("must be 2..={DENSITY_MAX_SIZE}, got {}", c.size),
                ));
            }
            if domain != super::AnalysisDomain::Linear {
                return Err(PixlError::invalid(
                    &field(".chromaticity"),
                    "u′v′ is read from XYZ, and an encoded value is not light — measure in AnalysisDomain::Linear, or set chromaticity to None",
                ));
            }
        }
        Ok(())
    }
}

/// `Kr` and `Kb` of a matrix with chroma axes.
fn kr_kb(m: YCbCrMatrix) -> (f64, f64) {
    match m {
        YCbCrMatrix::Bt601 => (0.299, 0.114),
        YCbCrMatrix::Bt709 => (0.2126, 0.0722),
        YCbCrMatrix::Bt2020Ncl => (0.2627, 0.0593),
        // Refused by `validate`; no chroma, so the centre.
        YCbCrMatrix::Identity => (0.0, 0.0),
    }
}

/// The bin `t ∈ 0..=1` falls in among `n`, the last closed at its top;
/// `None` outside.
#[inline]
fn cell(t: f64, n: usize) -> Option<usize> {
    if (0.0..=1.0).contains(&t) {
        Some(((t * n as f64) as usize).min(n - 1))
    } else {
        None
    }
}

/// Level bin of a value already closed to `0..=1` (as the histograms bin).
#[inline]
fn level(v: f64, n: usize) -> usize {
    ((v * n as f64) as usize).min(n - 1)
}

/// What one pass over the samples is told: where the knobs live, the luma
/// weights and the range the samples are fractions of.
pub(super) struct ScopeInput<'a> {
    pub pixel_stride: usize,
    pub colour: usize,
    pub luma: [f64; 3],
    pub grid: &'a Grid<'a>,
    pub weights: Option<&'a [f32]>,
    pub range: f64,
}

/// The scopes `spec` asks for, over `samples`. A cancelled pass returns
/// what it had; the caller's check discards it.
pub(super) fn measure<S: Samples>(
    samples: &S,
    spec: &ScopeSpec,
    input: &ScopeInput,
    k: &Knobs,
    cancel: Cancel,
) -> Result<ScopeReport, PixlError> {
    let waveform = spec
        .waveform
        .as_ref()
        .map(|w| waveform(samples, w, input, k, cancel))
        .transpose()?;
    let (vectorscope, chromaticity) = if spec.vectorscope.is_some() || spec.chromaticity.is_some() {
        densities(samples, spec, input, k, cancel)
    } else {
        (None, None)
    };
    Ok(ScopeReport {
        waveform,
        vectorscope,
        chromaticity,
    })
}

/// The final waveform grids while the runs write into them. Each run owns
/// its own columns (`c0..c0 + n`) of every level of every plane and touches
/// no other cell.
struct Cells {
    planes: Vec<*mut u64>,
    levels: usize,
    columns: usize,
}

// SAFETY: the pointers are to the buffers of `grids` in `waveform`, which
// outlive the runs (`map_ranges_min` joins every scoped thread before it
// returns) and are neither moved nor read while the runs hold them; each run
// reads and writes only the cells of its own columns, which are disjoint
// across runs, so no cell is reached from two threads.
unsafe impl Send for Cells {}
// SAFETY: as for `Send`: shared across the runs, each touching only its own
// disjoint columns.
unsafe impl Sync for Cells {}

impl Cells {
    /// The cell of `plane` at `level`, column `column`.
    ///
    /// # Safety
    /// `plane < planes.len()`, `level < levels`, `column < columns`, and
    /// `column` is one of the calling run's own columns.
    #[inline]
    unsafe fn at(&self, plane: usize, level: usize, column: usize) -> *mut u64 {
        // SAFETY: the caller's bounds keep the offset inside the plane's
        // `levels · columns` cells.
        unsafe { self.planes[plane].add(level * self.columns + column) }
    }
}

/// The waveform's grids: runs of columns, each run summing its own columns'
/// cells over every sampled row straight into the final grids (so the
/// peak is the grids themselves, `planes · levels · columns · 8` bytes), and
/// rounding them there.
fn waveform<S: Samples>(
    samples: &S,
    spec: &WaveformSpec,
    input: &ScopeInput,
    k: &Knobs,
    cancel: Cancel,
) -> Result<WaveformReport, PixlError> {
    let grid = input.grid;
    let stride = k.stride as usize;
    let width = grid.width;
    let gw = width.div_ceil(stride);
    let gh = grid.height.div_ceil(stride);
    let columns = spec.columns as usize;
    let levels = spec.levels as usize;
    // Checked before the pass by `check_frame`; this is that check's guard.
    if columns > gw {
        return Err(waveform_too_wide(k.prefix, columns, width, stride));
    }
    let colour = input.colour;
    let with_luma = matches!(
        spec.planes,
        WaveformPlanes::Luma | WaveformPlanes::LumaAndChannels
    );
    let with_channels = matches!(
        spec.planes,
        WaveformPlanes::Channels | WaveformPlanes::LumaAndChannels
    );
    let planes = usize::from(with_luma) + if with_channels { colour } else { 0 };
    let exclude = grid.excludes(k);
    let luma = input.luma;

    let mut grids = vec![vec![0u64; levels * columns]; planes];
    let cells = Cells {
        planes: grids.iter_mut().map(|g| g.as_mut_ptr()).collect(),
        levels,
        columns,
    };
    par::map_ranges_min(
        columns,
        1,
        &crate::par::Threads::Scoped(k.threads as u32),
        |c0, n| {
            if n == 0 {
                return;
            }
            let cells = &cells;
            // The grid columns whose strip is in `c0..c0 + n`: `⌊gx·C/gw⌋ ≥ c0`
            // exactly when `gx ≥ ⌈c0·gw/C⌉`.
            let g0 = (c0 * gw).div_ceil(columns);
            let g1 = ((c0 + n) * gw).div_ceil(columns);
            for gy in 0..gh {
                if gy.is_multiple_of(BLOCK_ROWS) && cancel.requested() {
                    break;
                }
                let y = gy * stride;
                for gx in g0..g1 {
                    let p = y * width + gx * stride;
                    let Some(q) = weight_of(p, grid, exclude, input.weights) else {
                        continue;
                    };
                    if q == 0 {
                        continue;
                    }
                    // In `c0..c0 + n`, this run's own columns.
                    let column = gx * columns / gw;
                    let base = p * input.pixel_stride;
                    let mut plane = 0;
                    let add = |plane: usize, v: f64| {
                        // SAFETY: `plane < planes`, `level` is below `levels`
                        // and `column` is one of this run's columns (above).
                        unsafe { *cells.at(plane, level(v, levels), column) += q };
                    };
                    if colour == 1 {
                        let v = samples.at(base);
                        if with_luma {
                            add(plane, v);
                            plane += 1;
                        }
                        if with_channels {
                            add(plane, v);
                        }
                    } else {
                        let (r, g, b) =
                            (samples.at(base), samples.at(base + 1), samples.at(base + 2));
                        if with_luma {
                            add(plane, luma[0] * r + luma[1] * g + luma[2] * b);
                            plane += 1;
                        }
                        if with_channels {
                            add(plane, r);
                            add(plane + 1, g);
                            add(plane + 2, b);
                        }
                    }
                }
            }
            // Weight units to whole counts, each cell once, by its owner.
            for plane in 0..planes {
                for l in 0..cells.levels {
                    for column in c0..c0 + n {
                        // SAFETY: in bounds, and this run's own column.
                        unsafe {
                            let cell = cells.at(plane, l, column);
                            *cell = whole(*cell);
                        }
                    }
                }
            }
        },
    );
    drop(cells);

    let mut grids = grids.into_iter();
    let luma = if with_luma { grids.next() } else { None };
    Ok(WaveformReport {
        columns: spec.columns,
        levels: spec.levels,
        luma,
        channels: grids.collect(),
    })
}

/// `{prefix}scopes.waveform.columns` past the sampled frame's width.
fn waveform_too_wide(prefix: &str, columns: usize, width: usize, stride: usize) -> PixlError {
    let gw = width.div_ceil(stride.max(1));
    PixlError::invalid(
        &format!("{prefix}scopes.waveform.columns"),
        format!(
            "the sampled frame is {gw} columns wide (width {width}, stride {stride}), and a waveform of {columns} columns would leave some empty — state at most {gw}"
        ),
    )
}

/// One run of rows' density sums, in weight units.
struct Density {
    size: usize,
    counts: Vec<u64>,
    outside: u64,
    undefined: u64,
}

impl Density {
    fn new(size: usize) -> Self {
        Density {
            size,
            counts: vec![0; size * size],
            outside: 0,
            undefined: 0,
        }
    }

    fn add(&mut self, other: &Density) {
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
        self.outside += other.outside;
        self.undefined += other.undefined;
    }
}

/// The vectorscope and the u′v′ density in one pass: runs of row blocks,
/// each summing its own grids, added at the end (integers, so in any order).
fn densities<S: Samples>(
    samples: &S,
    spec: &ScopeSpec,
    input: &ScopeInput,
    k: &Knobs,
    cancel: Cancel,
) -> (Option<VectorscopeReport>, Option<ChromaticityReport>) {
    let grid = input.grid;
    let stride = k.stride as usize;
    let width = grid.width;
    let gh = grid.height.div_ceil(stride);
    let blocks = gh.div_ceil(BLOCK_ROWS);
    let exclude = grid.excludes(k);
    let colour = input.colour;
    let range = input.range;

    let vs = spec.vectorscope.map(|v| {
        let (kr, kb) = kr_kb(v.matrix);
        (v.size as usize, kr, kb, v.extent as f64)
    });
    let ch_size = spec.chromaticity.map(|c| c.size as usize);
    let xyz = crate::color::pixlrgb::rgb_to_xyz();

    // At most as many runs as `DENSITY_RUN_BYTES` holds, each of whole
    // blocks.
    let run_bytes = (vs.map_or(0, |(size, ..)| size * size) + ch_size.map_or(0, |s| s * s)) * 8;
    let max_runs = (DENSITY_RUN_BYTES / run_bytes.max(1)).max(1);
    let min_blocks = blocks.div_ceil(max_runs).max(1);
    let parts = par::map_ranges_min(
        blocks,
        min_blocks,
        &crate::par::Threads::Scoped(k.threads as u32),
        |first, count| {
            let mut v_grid = vs.map(|(size, ..)| Density::new(size));
            let mut c_grid = ch_size.map(Density::new);
            for block in first..first + count {
                if cancel.requested() {
                    break;
                }
                for gy in block * BLOCK_ROWS..((block + 1) * BLOCK_ROWS).min(gh) {
                    let y = gy * stride;
                    for x in (0..width).step_by(stride) {
                        let p = y * width + x;
                        let Some(q) = weight_of(p, grid, exclude, input.weights) else {
                            continue;
                        };
                        if q == 0 {
                            continue;
                        }
                        let base = p * input.pixel_stride;
                        let (r, g, b) = if colour == 1 {
                            let v = samples.at(base);
                            (v, v, v)
                        } else {
                            (samples.at(base), samples.at(base + 1), samples.at(base + 2))
                        };
                        if let (Some(d), Some((size, kr, kb, extent))) = (v_grid.as_mut(), vs) {
                            // In the domain's units: the samples are fractions
                            // of the range.
                            let (r, g, b) = (r * range, g * range, b * range);
                            let yy = kr * r + (1.0 - kr - kb) * g + kb * b;
                            let cb = (b - yy) / (2.0 * (1.0 - kb));
                            let cr = (r - yy) / (2.0 * (1.0 - kr));
                            let span = 2.0 * extent;
                            match (
                                cell((cb + extent) / span, size),
                                cell((cr + extent) / span, size),
                            ) {
                                (Some(cx), Some(cy)) => d.counts[cy * size + cx] += q,
                                _ => d.outside += q,
                            }
                        }
                        if let (Some(d), Some(size)) = (c_grid.as_mut(), ch_size) {
                            let cx = xyz[0][0] * r + xyz[0][1] * g + xyz[0][2] * b;
                            let cy = xyz[1][0] * r + xyz[1][1] * g + xyz[1][2] * b;
                            let cz = xyz[2][0] * r + xyz[2][1] * g + xyz[2][2] * b;
                            let den = cx + 15.0 * cy + 3.0 * cz;
                            if den <= 0.0 {
                                d.undefined += q;
                            } else {
                                let u = 4.0 * cx / den;
                                let v = 9.0 * cy / den;
                                match (
                                    cell(u / CHROMATICITY_SPAN, size),
                                    cell(v / CHROMATICITY_SPAN, size),
                                ) {
                                    (Some(ux), Some(vy)) => d.counts[vy * size + ux] += q,
                                    _ => d.outside += q,
                                }
                            }
                        }
                    }
                }
            }
            (v_grid, c_grid)
        },
    );

    // Summed into the first run's grids (integers, so in any order).
    let mut parts = parts.into_iter();
    let (mut v_total, mut c_total) = parts.next().unwrap_or_else(|| {
        (
            vs.map(|(size, ..)| Density::new(size)),
            ch_size.map(Density::new),
        )
    });
    for (v, c) in parts {
        if let (Some(t), Some(v)) = (v_total.as_mut(), v) {
            t.add(&v);
        }
        if let (Some(t), Some(c)) = (c_total.as_mut(), c) {
            t.add(&c);
        }
    }
    let rounded = |units: &[u64]| units.iter().map(|&u| whole(u)).collect::<Vec<u64>>();
    (
        v_total.map(|d| VectorscopeReport {
            size: d.size as u32,
            counts: rounded(&d.counts),
            outside: whole(d.outside),
        }),
        c_total.map(|d| ChromaticityReport {
            size: d.size as u32,
            counts: rounded(&d.counts),
            outside: whole(d.outside),
            undefined: whole(d.undefined),
        }),
    )
}
