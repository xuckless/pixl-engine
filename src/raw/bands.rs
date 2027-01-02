//! A RAW develop, band by band (Pass 6c): the steps that read the mosaic —
//! scaling, white balance, the mosaic's highlight step, the demosaic (or one
//! pixel per filter cell), the crop — run on bands of rows, each with the
//! rows of context its steps read, and hand each band's camera-RGB pixels to
//! the caller, who finishes them per pixel and places them in the output
//! ([`Oriented`], already turned upright). Nothing frame-sized is held but
//! the decoder's mosaic and the output: a 100 MP Scene develop peaks under
//! 2 GB where the whole-frame one took 2.65.
//!
//! One thread takes a band through every step by itself, the bands taken from
//! a queue ([`run`]): no step is joined across cores, and a band's samples
//! stay in one core's caches. A caller that needs the bands one after the
//! other has [`run_in_order`].
//!
//! Every sample is what the whole-frame steps compute, bit for bit:
//! - scaling and white balance are per photosite;
//! - a band's demosaic reads `margin` rows beyond it either way (PPG reads 4
//!   and fills a 3-photosite border, AHD reads 8 with its median passes,
//!   Markesteijn 8 more beyond its 8-photosite border, the 3 × 3 mean 3), so
//!   its own rows never see the band's edge;
//! - inpaint opposed's chrominance is summed first, over the whole active
//!   area, in its 64-row blocks in order ([`chroma`]); its rebuild reads the
//!   3 × 3 around a photosite;
//! - counts are taken on each band's own rows only.

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Mutex;

use crate::cancel::Cancel;
use crate::demosaic::{self, Cfa, Layout as CfaLayout};
use crate::error::PixlError;
use crate::framing::Orientation;
use crate::par;
use crate::raw::sensor::{Area, Layout, Sensor};
use crate::raw_scene;

/// Photosites of a band before its margins: its rows are as many as hold them,
/// within [`BAND_ROWS`], so that a band in flight takes about the same memory
/// at any width (its mosaic 3 MB, its camera RGB 9 MB).
const BAND_PHOTOSITES: usize = 3 << 18;
/// The fewest and most rows of a band. At most 128, so that a 24 MP frame has
/// more bands than a machine has cores; at least 64, because a band reads (PPG)
/// 10 rows beyond itself either side, which is then under a quarter of its work
/// again.
const BAND_ROWS: (usize, usize) = (64, 128);
/// The most bands in flight, whatever the threads: some 28 MB each, which at
/// 100 MP is what the frame leaves of 2 GB. Threads past them share a band's
/// steps.
const BANDS_AT_ONCE: usize = 8;
/// Rows of a band a thread hands on at a time, so that what is made of them
/// stays in its cache and the band's finished form never stands whole.
const HANDED_ROWS: usize = 32;
/// Rows of the active area the passes before the bands read at a time.
const GROUP_ROWS: usize = 256;
/// darktable's clip level for "inpaint opposed": a photosite at 98.7% of
/// sensor clip counts as clipped, because a sensor's response bends before
/// its stated white level.
const OPPOSED_CLIP: f32 = 0.987;
/// Photosites below this fraction of clip are too dark to say anything
/// about a highlight's colour, and take no part in the chrominance.
const OPPOSED_DARK: f32 = 0.03;
/// How far from a clipped photosite (Chebyshev distance, in photosites) the
/// chrominance is sampled.
const OPPOSED_BORDER: usize = 2;
/// Rows per block of the chrominance sums, which are added block by block in
/// order so the result does not depend on the thread count or the bands.
const BLOCK_ROWS: usize = 64;
/// Rows the chrominance reads beyond a block: the border, then the 3 × 3.
const OPPOSED_READS: usize = OPPOSED_BORDER + 1;

/// What happens on the mosaic after white balance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MosaicStep {
    /// Nothing but the white balance.
    None,
    /// Count the photosites at clip (scaled, before white balance), and
    /// with `clamp` clamp at 1.0 after it, counting what moved.
    Count { clamp: bool },
    /// darktable's inpaint opposed.
    Opposed,
}

/// How a band's mosaic becomes pixels.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Rebuild {
    /// `bayer` (PPG or AHD) for Bayer, Markesteijn for X-Trans; camera →
    /// XYZ (D65 white at 1, 1, 1) for Markesteijn's CIELAB.
    Demosaic {
        to_xyz: [[f32; 3]; 3],
        bayer: demosaic::Bayer,
    },
    /// Any tile, `colours` channels: each photosite's own colour, every
    /// other the 3 × 3 mean of its photosites.
    Bilinear { colours: usize },
    /// The samples as they are: one channel of a mosaic or a monochrome
    /// sensor, a linear frame's channels.
    AsIs,
    /// One pixel per cell of `grid` ([`cell_grid`]), each colour (each
    /// channel of a frame with no filter array) the mean of its photosites.
    Cells { grid: CellGrid },
}

/// A band develop: what is read, how, and what is kept.
pub(crate) struct Plan<'p, 's> {
    pub sensor: &'p Sensor<'s>,
    /// What is scaled and demosaiced, in stored photosites.
    pub area: Area,
    /// What is kept, relative to `area`'s corner, in output pixels: for
    /// `Rebuild::Cells`, cells counted from the first cell wholly inside
    /// `area` ([`cells`]).
    pub keep: Area,
    pub scaling: bool,
    /// Per colour of the filter array, or per channel of a linear frame.
    pub multipliers: Option<Vec<f32>>,
    pub step: MosaicStep,
    pub rebuild: Rebuild,
    /// The whole area's scaled mosaic, already denoised on the mosaic
    /// (`area.width × area.height`, one sample a photosite), read in place
    /// of the sensor's; `None` scales the sensor's band by band.
    pub mosaic: Option<&'p [f32]>,
}

/// What the mosaic step counted, over the whole area.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct Counts {
    pub at_clip: u64,
    pub changed: u64,
    /// Defective photosites repaired before the demosaic (see
    /// [`mosaic_step`]'s repair pass).
    pub repaired: u64,
}

/// How far an isolated photosite must stand from every same-colour
/// neighbour (and from their median) on the scaled mosaic — white at 1.0 —
/// to be repaired as a defect. Half of full scale: a dead photosite in a
/// bright field and a hot one in a midtone both clear it; real structure
/// (an edge, a highlight region) never stands alone by that much against
/// *every* same-colour neighbour. A genuine single-photosite feature
/// (a star, a catchlight glint) at that isolation is repaired too — the
/// count is reported so a caller can tell how much was touched.
const DEFECT_DEVIATION: f32 = 0.5;

impl Plan<'_, '_> {
    /// The scaled mosaic of `sub` (whole rows of the area): the denoised
    /// mosaic's rows when there is one, else the sensor's, scaled.
    fn scaled(&self, sub: Area, scaling: bool, threads: usize) -> Vec<f32> {
        match self.mosaic {
            Some(m) => {
                let w = self.area.width;
                let y0 = sub.y - self.area.y;
                m[y0 * w..(y0 + sub.height) * w].to_vec()
            }
            None => raw_scene::scale(self.sensor, sub, scaling, threads),
        }
    }

    /// Rows `y..y + n` of the area's scaled mosaic, before the white
    /// balance: what a noise measurement reads ([`Plan::scaled`]).
    // Without a model runtime no learned demosaic reads it.
    pub(crate) fn scaled_rows(&self, y: usize, n: usize, threads: usize) -> Vec<f32> {
        let sub = Area {
            y: self.area.y + y,
            height: n,
            ..self.area
        };
        self.scaled(sub, self.scaling, threads)
    }

    /// The pixels each emitted band holds per pixel.
    pub(crate) fn channels(&self) -> usize {
        match self.rebuild {
            Rebuild::Demosaic { .. } => 3,
            Rebuild::Bilinear { colours } => colours,
            Rebuild::AsIs => self.sensor.channels(),
            Rebuild::Cells { .. } => match &self.sensor.layout {
                Layout::Cfa(cfa) => cfa.colour_count(),
                _ => self.sensor.channels(),
            },
        }
    }

    fn cfa(&self) -> Option<&Cfa> {
        match &self.sensor.layout {
            Layout::Cfa(cfa) => Some(cfa),
            _ => None,
        }
    }

    /// Rows a band reads beyond itself.
    fn margin(&self) -> usize {
        let rebuild = match self.rebuild {
            // A tile row's tiles run 8 rows beyond the rows they write (16
            // for the first), and read 8 more.
            Rebuild::Demosaic { .. } if self.xtrans() => 16 + demosaic::XTRANS_TILE_READS,
            Rebuild::Demosaic { bayer, .. } => bayer.reach(),
            Rebuild::Bilinear { .. } => 4,
            Rebuild::AsIs | Rebuild::Cells { .. } => 0,
        };
        // The opposed rebuild reads the 3 × 3 of photosites the demosaic
        // reads.
        rebuild
            + if self.step == MosaicStep::Opposed {
                2
            } else {
                0
            }
            // The defect repair reads same-colour neighbours 2 (Bayer) or
            // 3 (X-Trans) photosites out, on every rebuild — including
            // AsIs (the pool export), whose own margin is 0.
            + if self.cfa().is_some() && self.sensor.channels() == 1 {
                self.repair_radius()
            } else {
                0
            }
    }

    /// How far the defect repair reads for a same-colour neighbour: the
    /// CFA family decides, not the rebuild (an X-Trans mosaic exported
    /// AsIs repairs with X-Trans neighbours, as its demosaic would).
    pub(crate) fn repair_radius(&self) -> usize {
        match self.cfa().and_then(|c| c.layout()) {
            Some(CfaLayout::XTrans) => 3,
            _ => 2,
        }
    }

    /// Whether the rebuild is Markesteijn's.
    fn xtrans(&self) -> bool {
        matches!(self.rebuild, Rebuild::Demosaic { .. })
            && self
                .cfa()
                .map(|c| c.shifted(self.area.x, self.area.y))
                .and_then(|c| c.layout())
                == Some(CfaLayout::XTrans)
    }

    /// The rows of a band of this area ([`BAND_PHOTOSITES`]).
    fn band_rows(&self) -> usize {
        (BAND_PHOTOSITES / self.area.width.max(1)).clamp(BAND_ROWS.0, BAND_ROWS.1)
    }

    /// The bands, as rows of the area: `band_rows` each, their edges on the
    /// cell grid for `Rebuild::Cells`, and for Markesteijn one band per row
    /// of its tiles (a tile's samples depend on where it lies, so a band
    /// must run the whole frame's tiles).
    fn bands(&self, band_rows: usize) -> Vec<Range<usize>> {
        if self.xtrans() {
            let tiles = demosaic::xtrans_tile_rows(self.area.height);
            let mut edges = vec![0];
            edges.extend(tiles.iter().skip(1).map(|(_, written)| written.start));
            edges.push(self.area.height);
            edges.dedup();
            return edges.windows(2).map(|e| e[0]..e[1]).collect();
        }
        let (k, oy) = match self.rebuild {
            Rebuild::Cells { grid } => (grid.k, grid.oy),
            _ => (1, 0),
        };
        let (y, h) = (self.area.y, self.area.height);
        let mut out = Vec::new();
        let mut y0 = 0;
        while y0 < h {
            // The next band edge on the cell grid (stored row ≡ oy, mod k).
            let want = y + y0 + band_rows;
            let edge = want + (oy % k + k - want % k) % k;
            let y1 = (edge - y).min(h);
            out.push(y0..y1);
            y0 = y1;
        }
        out
    }
}

/// A grid of square cells over the stored image: cell `(cx, cy)` covers
/// stored columns `ox + cx·k .. ox + (cx + 1)·k`, and rows likewise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CellGrid {
    pub k: usize,
    pub ox: usize,
    pub oy: usize,
}

impl CellGrid {
    /// The block grid `resolution` reads, from this cell (Pass 106): the
    /// cell itself for `Cell`, `factor × factor` photosites on the cell's
    /// origin for `Binned`, so every block holds whole cells. Refused by
    /// `raw.resolution.factor` when `factor` is not a multiple of the cell's
    /// side. `Full` reads no blocks and has no grid; it is not asked here.
    pub(crate) fn blocks(
        self,
        resolution: crate::request::RawResolution,
    ) -> Result<CellGrid, PixlError> {
        match resolution {
            crate::request::RawResolution::Binned { factor } => {
                let factor = factor as usize;
                if factor == 0 || !factor.is_multiple_of(self.k) {
                    return Err(PixlError::invalid(
                        "raw.resolution.factor",
                        format!(
                            "{factor} photosites a side is not a whole number of this sensor's {k} × {k} cells — use a multiple of {k}",
                            k = self.k
                        ),
                    ));
                }
                Ok(CellGrid { k: factor, ..self })
            }
            _ => Ok(self),
        }
    }

    /// The cells wholly inside `area`: (the first cell's column and row,
    /// columns, rows).
    pub(crate) fn cells(self, area: Area) -> (usize, usize, usize, usize) {
        let k = self.k;
        let first = |a: usize, o: usize| if a <= o { 0 } else { (a - o).div_ceil(k) };
        let end = |a: usize, o: usize| if a < o { 0 } else { (a - o) / k };
        let (cx0, cy0) = (first(area.x, self.ox), first(area.y, self.oy));
        let (cx1, cy1) = (
            end(area.x + area.width, self.ox),
            end(area.y + area.height, self.oy),
        );
        (cx0, cy0, cx1.saturating_sub(cx0), cy1.saturating_sub(cy0))
    }
}

/// The smallest square cell, `k × k` with `k` dividing both sides of the
/// filter array's tile, placed where every cell holds every colour —
/// preferring, among those placements, the first (row by row) where every
/// cell holds each colour the same number of times: 2 × 2 for Bayer and a
/// four-colour 2 × 2, 3 × 3 for X-Trans (5 greens, 2 reds and 2 blues in
/// every cell, where four of nine placements give 3 and 1). 2 × 2 from
/// `(0, 0)` for a frame with no filter array. `None` for a tile no such
/// square divides.
pub(crate) fn cell_grid(sensor: &Sensor<'_>) -> Option<CellGrid> {
    cell_grid_of(&sensor.layout)
}

/// [`cell_grid`] from the layout alone (what `probe` knows of a DNG).
pub(crate) fn cell_grid_of(layout: &Layout) -> Option<CellGrid> {
    let Layout::Cfa(cfa) = layout else {
        return Some(CellGrid { k: 2, ox: 0, oy: 0 });
    };
    let (tw, th) = cfa.size();
    let colours = cfa.colour_count();
    // Each cell's count of each colour, over one tile's worth of cells.
    let counts = |k: usize, ox: usize, oy: usize| -> Vec<[usize; 4]> {
        (0..th)
            .step_by(k)
            .flat_map(|by| (0..tw).step_by(k).map(move |bx| (bx, by)))
            .map(|(bx, by)| {
                let mut n = [0; 4];
                for r in oy + by..oy + by + k {
                    for x in ox + bx..ox + bx + k {
                        n[cfa.colour(r, x)] += 1;
                    }
                }
                n
            })
            .collect()
    };
    (2..=tw.min(th))
        .filter(|k| tw.is_multiple_of(*k) && th.is_multiple_of(*k))
        .find_map(|k| {
            let placements: Vec<(usize, usize, Vec<[usize; 4]>)> = (0..k)
                .flat_map(|oy| (0..k).map(move |ox| (ox, oy)))
                .map(|(ox, oy)| (ox, oy, counts(k, ox, oy)))
                .filter(|(_, _, n)| n.iter().all(|n| n[..colours].iter().all(|&c| c > 0)))
                .collect();
            placements
                .iter()
                .find(|(_, _, n)| n.iter().all(|c| *c == n[0]))
                .or(placements.first())
                .map(|&(ox, oy, _)| CellGrid { k, ox, oy })
        })
}

/// What [`run`] hands each band to, from several threads at once and in no
/// order: `(first output row, rows, pixels, threads)`, the threads it may use
/// for itself.
pub(crate) type Emit<'e> = dyn Fn(usize, usize, &[f32], usize) -> Result<(), PixlError> + Sync + 'e;

/// What [`run_in_order`] hands each band to: `(first output row, rows,
/// pixels)`.
pub(crate) type EmitInOrder<'e> = dyn FnMut(usize, usize, &[f32]) -> Result<(), PixlError> + 'e;

/// Run `plan`, handing each band's kept pixels to `emit` as `(first output
/// row, rows, pixels, threads)` — `rows × keep.width × channels` samples, row
/// after row. A thread takes a band through every step by itself, at most
/// [`BANDS_AT_ONCE`]; where there are fewer bands than threads a band has
/// its share of them. X-Trans's bands are whole rows of Markesteijn's tiles,
/// too large to hold several of: they run one at a time on every thread.
/// Returns what the mosaic step counted.
pub(crate) fn run(
    plan: &Plan<'_, '_>,
    threads: usize,
    cancel: Cancel,
    emit: &Emit<'_>,
) -> Result<Counts, PixlError> {
    run_with(plan, plan.band_rows(), threads, cancel, emit)
}

/// [`run`] in bands of `band_rows`.
fn run_with(
    plan: &Plan<'_, '_>,
    band_rows: usize,
    threads: usize,
    cancel: Cancel,
    emit: &Emit<'_>,
) -> Result<Counts, PixlError> {
    let (bands, opposed) = prepare(plan, band_rows, threads, cancel)?;
    let at_once = match plan.xtrans() {
        true => 1,
        false => threads.min(BANDS_AT_ONCE).min(bands.len()),
    };
    let done = par::map_shared(
        &bands,
        at_once,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |band, _: &mut (), within| {
            let within = within.max(threads / at_once.max(1));
            run_band(
                plan,
                band.clone(),
                opposed.as_ref(),
                within,
                cancel,
                |y, rows, px| emit(y, rows, px, within),
            )
        },
    );
    total(opposed.as_ref(), done)
}

/// [`run`] one band after the other, each on all of `threads`: for a caller
/// whose `emit` needs the rows in their order.
pub(crate) fn run_in_order(
    plan: &Plan<'_, '_>,
    threads: usize,
    cancel: Cancel,
    emit: &mut EmitInOrder<'_>,
) -> Result<Counts, PixlError> {
    let (bands, opposed) = prepare(plan, plan.band_rows(), threads, cancel)?;
    let done = bands
        .into_iter()
        .map(|band| run_band(plan, band, opposed.as_ref(), threads, cancel, &mut *emit));
    total(opposed.as_ref(), done)
}

/// What comes before the first band: the bands, each one step of the token's
/// progress, and inpaint opposed's chrominance.
fn prepare(
    plan: &Plan<'_, '_>,
    band_rows: usize,
    threads: usize,
    cancel: Cancel,
) -> Result<(Vec<Range<usize>>, Option<Chroma>), PixlError> {
    let opposed = match (plan.step, plan.cfa()) {
        (MosaicStep::Opposed, Some(cfa)) => Some(chroma(plan, cfa, threads, cancel)?),
        _ => None,
    };
    let bands = plan.bands(band_rows);
    cancel.plan(bands.len() as u64);
    Ok((bands, opposed))
}

/// The bands' counts added up, or the first error among them.
fn total(
    opposed: Option<&Chroma>,
    bands: impl IntoIterator<Item = Result<Counts, PixlError>>,
) -> Result<Counts, PixlError> {
    let mut sum = Counts {
        at_clip: opposed.map_or(0, |o| o.clipped),
        ..Counts::default()
    };
    for band in bands {
        let band = band?;
        sum.at_clip += band.at_clip;
        sum.changed += band.changed;
        sum.repaired += band.repaired;
    }
    Ok(sum)
}

/// Every step of one band (`band`, rows of the area) on `threads`, its kept
/// pixels handed to `emit`. Counted done on the token only when it succeeds.
fn run_band(
    plan: &Plan<'_, '_>,
    band: Range<usize>,
    opposed: Option<&Chroma>,
    threads: usize,
    cancel: Cancel,
    mut emit: impl FnMut(usize, usize, &[f32]) -> Result<(), PixlError>,
) -> Result<Counts, PixlError> {
    cancel.check("decode")?;
    let area = plan.area;
    let w = area.width;
    let margin = plan.margin();
    let ch = plan.channels();
    let keep = plan.keep;
    let mut counts = Counts::default();
    let (y0, y1) = (band.start, band.end);
    let s0 = y0.saturating_sub(margin);
    let s1 = (y1 + margin).min(area.height);
    let sub = Area {
        x: area.x,
        y: area.y + s0,
        width: w,
        height: s1 - s0,
    };
    let mut mosaic = plan.scaled(sub, plan.scaling, threads);
    let changed = mosaic_step(
        plan,
        &mut mosaic,
        sub,
        (y0 - s0)..(y1 - s0),
        opposed,
        &mut counts,
        threads,
    );
    counts.changed = changed;

    match plan.rebuild {
        Rebuild::Cells { grid } => {
            let (cx0, cy0, _, _) = grid.cells(area);
            // The cell rows wholly inside this band, kept.
            let band_rows = grid.cells(Area {
                x: area.x,
                y: area.y + y0,
                width: area.width,
                height: y1 - y0,
            });
            let kept = (cy0 + keep.y)..(cy0 + keep.y + keep.height);
            let rows = band_rows.1.max(kept.start)..(band_rows.1 + band_rows.3).min(kept.end);
            if !rows.is_empty() {
                let out = cell_means(
                    plan,
                    &mosaic,
                    sub,
                    rows.clone(),
                    cx0 + keep.x,
                    grid,
                    threads,
                );
                emit(rows.start - kept.start, rows.len(), &out)?;
            }
        }
        _ => {
            let rows = y0.max(keep.y)..y1.min(keep.y + keep.height);
            if !rows.is_empty() {
                // The demosaic gives the band's own rows, as the whole area's
                // would; the others give the sub-area's rows.
                let (pixels, first) = match plan.rebuild {
                    Rebuild::Demosaic { to_xyz, bayer } => {
                        let cfa =
                            plan.cfa()
                                .map(|c| c.shifted(area.x, area.y))
                                .ok_or_else(|| {
                                    PixlError::decode(
                                        crate::request::InputFormat::Raw,
                                        "a demosaic of a frame with no colour filter array",
                                    )
                                })?;
                        let (rgb, held) = demosaic::demosaic_rows(
                            &mosaic,
                            w,
                            s0,
                            area.height,
                            &cfa,
                            to_xyz,
                            bayer,
                            y0..y1,
                            threads,
                            cancel,
                        )?;
                        drop(mosaic);
                        (rgb, held.start)
                    }
                    Rebuild::Bilinear { colours } => {
                        let cfa = plan.cfa().map(|c| c.shifted(sub.x, sub.y)).ok_or_else(|| {
                            PixlError::decode(
                                crate::request::InputFormat::Raw,
                                "a demosaic of a frame with no colour filter array",
                            )
                        })?;
                        (
                            demosaic::bilinear(&mosaic, w, sub.height, &cfa, colours, threads),
                            s0,
                        )
                    }
                    // A cell rebuild is the outer match's own arm.
                    Rebuild::AsIs | Rebuild::Cells { .. } => (mosaic, s0),
                };
                // Rows of what the rebuild gave, the kept columns.
                let (r0, r1) = (rows.start - first, rows.end - first);
                let whole = keep.x == 0 && keep.width == w;
                for at in (r0..r1).step_by(HANDED_ROWS * threads) {
                    let to = (at + HANDED_ROWS * threads).min(r1);
                    let cut: Cow<'_, [f32]> = match whole {
                        true => Cow::Borrowed(&pixels[at * w * ch..to * w * ch]),
                        false => (at..to)
                            .flat_map(|r| &pixels[(r * w + keep.x) * ch..][..keep.width * ch])
                            .copied()
                            .collect(),
                    };
                    emit(first + at - keep.y, to - at, &cut)?;
                }
            }
        }
    }
    cancel.step();
    Ok(counts)
}

/// Defective photosites, repaired on the mosaic before anything reads it (a
/// dead or hot photosite otherwise survives every demosaic as a coloured
/// pixel): a photosite standing more than [`DEFECT_DEVIATION`] from the
/// median of its same-colour neighbours and from every one of them is
/// replaced by that median. Every read is of the mosaic as it came (the
/// replacements are gathered first and written after), so the answer is the
/// same at any thread count. `mosaic` is `sub`'s scaled rows: every row whose
/// neighbours it holds is repaired (the demosaic reads the margins, and must
/// see what the whole frame's would); returns the count on the rows `own`.
/// Same-colour neighbours sit within radius 2 on Bayer, 3 on X-Trans's 6x6
/// tile: their offsets are listed once per phase of the filter's tile. A
/// frame with no filter array is left as it is.
fn repair_defects(
    plan: &Plan<'_, '_>,
    mosaic: &mut [f32],
    sub: Area,
    own: &Range<usize>,
    threads: usize,
) -> u64 {
    let (w, h) = (sub.width, sub.height);
    let Some(cfa) = plan.cfa().filter(|_| plan.sensor.channels() == 1) else {
        return 0;
    };
    let reach = plan.repair_radius();
    let radius = reach as isize;
    let (tw, th) = cfa.size();
    // Per phase of the tile, row by row: the same-colour neighbours in raster
    // order, as (rows, columns, samples of the mosaic).
    let table: Vec<Vec<(isize, isize, isize)>> = (0..th * tw)
        .map(|phase| {
            let (pr, pc) = (phase / tw, phase % tw);
            let own = cfa.colour(pr, pc);
            (-radius..=radius)
                .flat_map(|dy| (-radius..=radius).map(move |dx| (dy, dx)))
                .filter(|&(dy, dx)| {
                    // Whole tiles added so that no position is negative.
                    let r = (pr + reach * th).wrapping_add_signed(dy);
                    let c = (pc + reach * tw).wrapping_add_signed(dx);
                    (dy, dx) != (0, 0) && cfa.colour(r, c) == own
                })
                .map(|(dy, dx)| (dy, dx, dy * w as isize + dx))
                .collect()
        })
        .collect();
    let (area, end) = (plan.area, sub.y + h);
    let held = |row: usize| {
        (row >= reach || sub.y == area.y) && (row + reach < h || end == area.y + area.height)
    };
    let src: &[f32] = mosaic;
    let found: Vec<Vec<(usize, f32)>> = par::map_ranges_min(
        h,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            let mut out = Vec::new();
            let mut near = [0f32; 48];
            for row in first..first + rows {
                if !held(row) {
                    continue;
                }
                let phases = &table[(sub.y + row) % th * tw..][..tw];
                let whole_rows = row >= reach && row + reach < h;
                for col in 0..w {
                    let at = row * w + col;
                    let offsets = &phases[(sub.x + col) % tw];
                    let median = if whole_rows && col >= reach && col + reach < w {
                        let inside = offsets
                            .iter()
                            .map(|&(_, _, o)| src[at.wrapping_add_signed(o)]);
                        defect_median(src[at], inside, &mut near)
                    } else {
                        let cut = offsets
                            .iter()
                            .filter(|&&(dy, dx, _)| {
                                let (ny, nx) = (row as isize + dy, col as isize + dx);
                                ny >= 0 && nx >= 0 && ny < h as isize && nx < w as isize
                            })
                            .map(|&(_, _, o)| src[at.wrapping_add_signed(o)]);
                        defect_median(src[at], cut, &mut near)
                    };
                    if let Some(median) = median {
                        out.push((at, median));
                    }
                }
            }
            out
        },
    );
    let mut repaired = 0u64;
    for (at, v) in found.into_iter().flatten() {
        mosaic[at] = v;
        repaired += u64::from(own.contains(&(at / w)));
    }
    repaired
}

/// What replaces a defective photosite of value `v`, given its same-colour
/// neighbours in raster order; `None` for a sound one. The first neighbour
/// within [`DEFECT_DEVIATION`] settles that it is sound. `held` is scratch:
/// the 48 neighbours a radius of 3 can reach.
#[inline]
fn defect_median(v: f32, near: impl Iterator<Item = f32>, held: &mut [f32; 48]) -> Option<f32> {
    let mut n = 0;
    for (slot, x) in held.iter_mut().zip(near) {
        if (v - x).abs() <= DEFECT_DEVIATION {
            return None;
        }
        *slot = x;
        n += 1;
    }
    if n < 3 {
        return None;
    }
    let (_, median, _) = held[..n].select_nth_unstable_by((n - 1) / 2, f32::total_cmp);
    ((v - *median).abs() > DEFECT_DEVIATION).then_some(*median)
}

/// A value per photosite of a sub-area that its colour alone decides, laid out
/// one row for each row of the filter's tile, so a loop over a row of the
/// mosaic walks a slice beside it instead of asking each photosite's colour.
struct ByColour<T> {
    width: usize,
    rows: usize,
    values: Vec<T>,
}

impl<T: Copy> ByColour<T> {
    /// `of(colour)` over `sub`; a frame with no filter array is colour 0.
    fn new(cfa: Option<&Cfa>, sub: Area, of: impl Fn(usize) -> T) -> Self {
        let rows = cfa.map_or(1, |c| c.size().1.min(sub.height).max(1));
        let values = (0..rows)
            .flat_map(|row| (0..sub.width).map(move |col| (row, col)))
            .map(|(row, col)| of(cfa.map_or(0, |c| c.colour(sub.y + row, sub.x + col))))
            .collect();
        ByColour {
            width: sub.width,
            rows,
            values,
        }
    }

    /// Row `row` of the sub-area.
    #[inline]
    fn row(&self, row: usize) -> &[T] {
        &self.values[(row % self.rows) * self.width..][..self.width]
    }
}

/// Rows `rows` of the area's scaled mosaic with its defects repaired, as
/// [`mosaic_step`] repairs them: what a pass over the whole area reads before
/// the bands.
fn repaired_rows(plan: &Plan<'_, '_>, rows: Range<usize>, threads: usize) -> Vec<f32> {
    let area = plan.area;
    let w = area.width;
    let reach = plan.repair_radius();
    let s0 = rows.start.saturating_sub(reach);
    let s1 = (rows.end + reach).min(area.height);
    let sub = Area {
        x: area.x,
        y: area.y + s0,
        width: w,
        height: s1 - s0,
    };
    let mut mosaic = plan.scaled(sub, true, threads);
    repair_defects(plan, &mut mosaic, sub, &(0..0), threads);
    mosaic.truncate((rows.end - s0) * w);
    mosaic.drain(..(rows.start - s0) * w);
    mosaic
}

/// White balance and the highlight step on a band's mosaic (`sub`, its own
/// rows `own`); adds to `counts.at_clip` and returns what it changed on its
/// own rows.
fn mosaic_step(
    plan: &Plan<'_, '_>,
    mosaic: &mut [f32],
    sub: Area,
    own: Range<usize>,
    opposed: Option<&Chroma>,
    counts: &mut Counts,
    threads: usize,
) -> u64 {
    let w = sub.width;
    let ch = plan.sensor.channels();
    let cfa = plan.cfa();
    counts.repaired += repair_defects(plan, mosaic, sub, &own, threads);
    match plan.step {
        MosaicStep::None => {
            if let Some(m) = &plan.multipliers {
                let row_len = w * ch;
                // A filter array has one channel: its gain beside each
                // photosite. Without one, a gain per channel.
                let gains = cfa.map(|c| ByColour::new(Some(c), sub, |c| m[c]));
                par::for_each_run_min(
                    mosaic,
                    row_len,
                    par::min_rows(w),
                    &crate::par::Threads::Scoped(threads as u32),
                    |first, rows| {
                        for (j, line) in rows.chunks_exact_mut(row_len).enumerate() {
                            match &gains {
                                Some(gains) => {
                                    for (v, &g) in line.iter_mut().zip(gains.row(first + j)) {
                                        *v *= g;
                                    }
                                }
                                None => {
                                    for px in line.chunks_exact_mut(ch) {
                                        for (v, m) in px.iter_mut().zip(m) {
                                            *v *= m;
                                        }
                                    }
                                }
                            }
                        }
                    },
                );
            }
            0
        }
        MosaicStep::Count { clamp } => {
            let m = plan.multipliers.as_deref().unwrap_or(&[1.0, 1.0, 1.0, 1.0]);
            let gains = ByColour::new(cfa, sub, |c| m[c]);
            let found = par::map_runs_min(
                mosaic,
                w,
                par::min_rows(w),
                &crate::par::Threads::Scoped(threads as u32),
                |first, rows| {
                    let (mut at_clip, mut clamped) = (0u64, 0u64);
                    for (j, line) in rows.chunks_exact_mut(w).enumerate() {
                        let row = first + j;
                        let (mut clip, mut moved) = (0u64, 0u64);
                        for (v, &g) in line.iter_mut().zip(gains.row(row)) {
                            clip += u64::from(*v >= 1.0);
                            let scaled = *v * g;
                            let over = clamp && scaled > 1.0;
                            *v = if over { 1.0 } else { scaled };
                            moved += u64::from(over);
                        }
                        if own.contains(&row) {
                            at_clip += clip;
                            clamped += moved;
                        }
                    }
                    (at_clip, clamped)
                },
            );
            let mut changed = 0;
            for (a, c) in found {
                counts.at_clip += a;
                changed += c;
            }
            changed
        }
        MosaicStep::Opposed => {
            let m = plan.multipliers.as_deref().unwrap_or(&[1.0, 1.0, 1.0]);
            // Which photosites clipped, judged on the sensor's own values.
            let clipped: Vec<u8> = mosaic
                .iter()
                .map(|&v| u8::from(v >= OPPOSED_CLIP))
                .collect();
            let gains = ByColour::new(cfa, sub, |c| m[c]);
            par::for_each_run_min(
                mosaic,
                w,
                par::min_rows(w),
                &crate::par::Threads::Scoped(threads as u32),
                |first, rows| {
                    for (j, line) in rows.chunks_exact_mut(w).enumerate() {
                        for (v, &g) in line.iter_mut().zip(gains.row(first + j)) {
                            *v *= g;
                        }
                    }
                },
            );
            let Some(chroma) = opposed.filter(|o| o.clipped > 0) else {
                return 0;
            };
            let h = sub.height;
            let src: &[f32] = mosaic;
            let colours = ByColour::new(cfa, sub, |c| c as u8);
            let rebuilt: Vec<(usize, f32)> = par::map_ranges_min(
                h,
                par::min_rows(w),
                &crate::par::Threads::Scoped(threads as u32),
                |first, rows| {
                    let mut out = Vec::new();
                    for row in first..first + rows {
                        for (col, &c) in colours.row(row).iter().enumerate() {
                            let i = row * w + col;
                            if clipped[i] == 1 {
                                let c = usize::from(c);
                                let candidate =
                                    opposed_at(src, w, h, &colours, row, col) + chroma.chroma[c];
                                if candidate > src[i] {
                                    out.push((i, candidate));
                                }
                            }
                        }
                    }
                    out
                },
            )
            .into_iter()
            .flatten()
            .collect();
            let mut changed = 0u64;
            for (i, v) in rebuilt {
                mosaic[i] = v;
                changed += u64::from(own.contains(&(i / w)));
            }
            changed
        }
    }
}

/// The mean of the other two colours' 3 × 3 cube roots, cubed: what a
/// clipped photosite at `(row, col)` is rebuilt from.
#[inline]
fn opposed_at(
    src: &[f32],
    w: usize,
    h: usize,
    colours: &ByColour<u8>,
    row: usize,
    col: usize,
) -> f32 {
    let c = colours.row(row)[col];
    let mut sum = [0.0f32; 3];
    let mut n = [0u32; 3];
    for y in row.saturating_sub(1)..(row + 2).min(h) {
        let line = colours.row(y);
        for x in col.saturating_sub(1)..(col + 2).min(w) {
            let k = usize::from(line[x]);
            sum[k] += src[y * w + x].max(0.0);
            n[k] += 1;
        }
    }
    let root = |k: usize| {
        if n[k] > 0 {
            (sum[k] / n[k] as f32).cbrt()
        } else {
            0.0
        }
    };
    let (a, b) = match c {
        0 => (1, 2),
        1 => (0, 2),
        _ => (0, 1),
    };
    let m = 0.5 * (root(a) + root(b));
    m * m * m
}

/// Inpaint opposed's first pass: the photosites at clip over the whole
/// area, and each colour's chrominance (its mean difference from the opposed
/// colours) over the unclipped photosites within the border of one.
struct Chroma {
    clipped: u64,
    chroma: [f32; 3],
}

fn chroma(
    plan: &Plan<'_, '_>,
    cfa: &Cfa,
    threads: usize,
    cancel: Cancel,
) -> Result<Chroma, PixlError> {
    let area = plan.area;
    let (w, h) = (area.width, area.height);
    let m = plan.multipliers.as_deref().unwrap_or(&[1.0, 1.0, 1.0]);
    let mut clipped_total = 0u64;
    let mut total = [0.0f64; 3];
    let mut count = [0u64; 3];
    // Groups of whole blocks.
    let group = GROUP_ROWS.div_ceil(BLOCK_ROWS) * BLOCK_ROWS;
    for g0 in (0..h).step_by(group) {
        cancel.check("decode")?;
        let g1 = (g0 + group).min(h);
        let s0 = g0.saturating_sub(OPPOSED_READS);
        let s1 = (g1 + OPPOSED_READS).min(h);
        let sub = Area {
            x: area.x,
            y: area.y + s0,
            width: w,
            height: s1 - s0,
        };
        let sh = sub.height;
        let mut mosaic = repaired_rows(plan, s0..s1, threads);
        let colours = ByColour::new(Some(cfa), sub, |c| c as u8);
        let clipped: Vec<u8> = mosaic
            .iter()
            .map(|&v| u8::from(v >= OPPOSED_CLIP))
            .collect();
        clipped_total += clipped[(g0 - s0) * w..(g1 - s0) * w]
            .iter()
            .filter(|&&c| c == 1)
            .count() as u64;
        for (row, line) in mosaic.chunks_exact_mut(w).enumerate() {
            for (v, &c) in line.iter_mut().zip(colours.row(row)) {
                *v *= m[usize::from(c)];
            }
        }
        let near = dilate(&clipped, w, sh, OPPOSED_BORDER, threads);
        let src: &[f32] = &mosaic;
        let blocks = (g1 - g0).div_ceil(BLOCK_ROWS);
        let sums = par::map_ranges_min(
            blocks,
            1,
            &crate::par::Threads::Scoped(threads as u32),
            |first, n| {
                let mut acc = Vec::with_capacity(n);
                for block in first..first + n {
                    let mut s = [0.0f64; 3];
                    let mut k = [0u64; 3];
                    let b0 = g0 + block * BLOCK_ROWS;
                    for row in b0..(b0 + BLOCK_ROWS).min(g1) {
                        let r = row - s0;
                        for (col, &c) in colours.row(r).iter().enumerate() {
                            let i = r * w + col;
                            if clipped[i] == 0 && near[i] == 1 {
                                let c = usize::from(c);
                                let v = src[i];
                                if v > OPPOSED_DARK * m[c] {
                                    s[c] += (v - opposed_at(src, w, sh, &colours, r, col)) as f64;
                                    k[c] += 1;
                                }
                            }
                        }
                    }
                    acc.push((s, k));
                }
                acc
            },
        );
        for (s, k) in sums.into_iter().flatten() {
            for c in 0..3 {
                total[c] += s[c];
                count[c] += k[c];
            }
        }
    }
    Ok(Chroma {
        clipped: clipped_total,
        chroma: std::array::from_fn(|c| {
            if count[c] > 0 {
                (total[c] / count[c] as f64) as f32
            } else {
                0.0
            }
        }),
    })
}

/// `Highlights::Diffused` (Pass 107a): a photosite's clip weight rises from
/// 0 at this fraction of sensor clip to 1 at [`OPPOSED_CLIP`].
const DIFFUSED_KNEE: f32 = 0.90;
/// The blocks' side, in photosites: whole cells on Bayer (3 × 3 of 2 × 2)
/// and on X-Trans (2 × 2 of 3 × 3).
const DIFFUSED_BLOCK: usize = 6;
/// Neutral, white-balanced: what a chromaticity is where nothing is known.
const NEUTRAL: [f32; 3] = [1.0 / 3.0; 3];

/// `Highlights::Diffused`'s first pass, over the whole area (a band runs the
/// whole frame's arithmetic, item 55): per block of [`DIFFUSED_BLOCK`]
/// photosites on the frame's cell grid, each colour's clip weight and the
/// filled chromaticity. Its reach is the whole area; the step it feeds is
/// pointwise, so a band reads no margin for it.
pub(crate) struct Diffused {
    /// The first block's corner, in stored photosites (on the cell grid, at
    /// or before the area's corner).
    x0: isize,
    y0: isize,
    bw: usize,
    bh: usize,
    clip: Vec<[f32; 3]>,
    chroma: Vec<[f32; 3]>,
}

impl Diffused {
    /// The clip weights and the chromaticity at stored position `(x, y)`
    /// (a pixel's centre), bilinear between block centres; the chromaticity
    /// drawn toward neutral by the smallest clip weight.
    pub(crate) fn at(&self, x: f32, y: f32) -> ([f32; 3], [f32; 3]) {
        let b = DIFFUSED_BLOCK as f32;
        let fx = ((x - self.x0 as f32) / b - 0.5).clamp(0.0, (self.bw - 1) as f32);
        let fy = ((y - self.y0 as f32) / b - 0.5).clamp(0.0, (self.bh - 1) as f32);
        let w = bilinear(&self.clip, self.bw, self.bh, fx, fy);
        let r = bilinear(&self.chroma, self.bw, self.bh, fx, fy);
        let known = 1.0 - w[0].min(w[1]).min(w[2]);
        let r = std::array::from_fn(|c| NEUTRAL[c] + (r[c] - NEUTRAL[c]) * known);
        (w, r)
    }
}

/// A `w × h` grid of triples at fractional `(fx, fy)`, inside it.
fn bilinear(v: &[[f32; 3]], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 3] {
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let at = |x: usize, y: usize| v[y * w + x];
    std::array::from_fn(|c| {
        let top = at(x0, y0)[c] + (at(x1, y0)[c] - at(x0, y0)[c]) * tx;
        let bottom = at(x0, y1)[c] + (at(x1, y1)[c] - at(x0, y1)[c]) * tx;
        top + (bottom - top) * ty
    })
}

#[inline]
fn knee(v: f32) -> f32 {
    if v <= DIFFUSED_KNEE {
        0.0
    } else if v >= OPPOSED_CLIP {
        1.0
    } else {
        let t = (v - DIFFUSED_KNEE) / (OPPOSED_CLIP - DIFFUSED_KNEE);
        t * t * (3.0 - 2.0 * t)
    }
}

/// [`Diffused`] for `plan`'s area, or `None` when no photosite reaches the
/// knee (the step would change nothing).
pub(crate) fn diffused(
    plan: &Plan<'_, '_>,
    threads: usize,
    cancel: Cancel,
) -> Result<Option<Diffused>, PixlError> {
    let (Some(cfa), Some(cell)) = (plan.cfa(), cell_grid(plan.sensor)) else {
        return Ok(None);
    };
    let area = plan.area;
    let (w, h) = (area.width, area.height);
    let m = plan.multipliers.as_deref().unwrap_or(&[1.0, 1.0, 1.0]);
    let k = DIFFUSED_BLOCK;
    // The block grid on the cell grid, from the last block corner at or
    // before the area's.
    let corner = |a: usize, o: usize| a as isize - (a as isize - o as isize).rem_euclid(k as isize);
    let (x0, y0) = (corner(area.x, cell.ox), corner(area.y, cell.oy));
    let bw = ((area.x + w) as isize - x0) as usize;
    let bh = ((area.y + h) as isize - y0) as usize;
    let (bw, bh) = (bw.div_ceil(k), bh.div_ceil(k));
    let dark = OPPOSED_DARK * (m[0] + m[1] + m[2]);

    let mut clip = vec![[0f32; 3]; bw * bh];
    let mut own = vec![NEUTRAL; bw * bh];
    let mut trust = vec![0f32; bw * bh];
    let mut any = false;
    // Groups of whole block rows, read as the bands read the mosaic.
    let group = GROUP_ROWS.div_ceil(k).max(1);
    for g0 in (0..bh).step_by(group) {
        cancel.check("decode")?;
        let g1 = (g0 + group).min(bh);
        // The area's rows these block rows cover.
        let r0 = (y0 + (g0 * k) as isize).max(area.y as isize) as usize;
        let r1 = ((y0 + (g1 * k) as isize) as usize).min(area.y + h);
        let mosaic = repaired_rows(plan, r0 - area.y..r1 - area.y, threads);
        let read = Area {
            y: r0,
            height: r1 - r0,
            ..area
        };
        let colours = ByColour::new(Some(cfa), read, |c| c as u8);
        let blocks = par::map_ranges_min(
            (g1 - g0) * bw,
            bw,
            &crate::par::Threads::Scoped(threads as u32),
            |first, n| {
                let mut out = Vec::with_capacity(n);
                for b in first..first + n {
                    let (bx, by) = (b % bw, g0 + b / bw);
                    let bx0 = (x0 + (bx * k) as isize).max(area.x as isize) as usize;
                    let bx1 = ((x0 + ((bx + 1) * k) as isize) as usize).min(area.x + w);
                    let by0 = (y0 + (by * k) as isize).max(area.y as isize) as usize;
                    let by1 = ((y0 + ((by + 1) * k) as isize) as usize).min(area.y + h);
                    let mut t = [0f64; 3];
                    let mut n = [0u32; 3];
                    let mut q = [0f64; 3];
                    let mut u = [0f64; 3];
                    for y in by0..by1 {
                        let line = colours.row(y - r0);
                        for x in bx0..bx1 {
                            let v = mosaic[(y - r0) * w + (x - area.x)];
                            let c = usize::from(line[x - area.x]);
                            let kv = knee(v);
                            t[c] += f64::from(kv);
                            n[c] += 1;
                            q[c] += f64::from((1.0 - kv) * v * m[c]);
                            u[c] += f64::from(1.0 - kv);
                        }
                    }
                    let weights: [f32; 3] = std::array::from_fn(|c| {
                        if n[c] > 0 {
                            (t[c] / f64::from(n[c])) as f32
                        } else {
                            0.0
                        }
                    });
                    let means: Option<[f32; 3]> = (0..3)
                        .all(|c| u[c] > 0.0)
                        .then(|| std::array::from_fn(|c| (q[c] / u[c]) as f32));
                    let (chroma, valid) = match means {
                        Some(q) if q[0] + q[1] + q[2] >= dark => {
                            let sum = q[0] + q[1] + q[2];
                            let chroma = q.map(|v| v.max(0.0) / sum);
                            let worst = weights[0].max(weights[1]).max(weights[2]);
                            (chroma, 1.0 - worst)
                        }
                        _ => (NEUTRAL, 0.0),
                    };
                    out.push((weights, chroma, valid));
                }
                out
            },
        );
        for (i, (weights, chroma, valid)) in blocks.into_iter().flatten().enumerate() {
            let at = g0 * bw + i;
            any |= weights.iter().any(|&v| v > 0.0);
            clip[at] = weights;
            own[at] = chroma;
            trust[at] = valid;
        }
    }
    if !any {
        return Ok(None);
    }
    let chroma = fill(own, trust, bw, bh, threads);
    Ok(Some(Diffused {
        x0,
        y0,
        bw,
        bh,
        clip,
        chroma,
    }))
}

/// The coarse-to-fine fill: a pyramid of `trust`-weighted 2 × 2 means up to
/// one block, then back down, each level `trust·own + (1 − trust)·(the
/// coarser level, bilinear)`. Every value is a function of fixed sums in a
/// fixed order, whatever the thread count.
fn fill(own: Vec<[f32; 3]>, trust: Vec<f32>, w: usize, h: usize, threads: usize) -> Vec<[f32; 3]> {
    if w * h <= 1 {
        let t = trust.first().copied().unwrap_or(0.0);
        return own
            .iter()
            .map(|v| std::array::from_fn(|c| t * v[c] + (1.0 - t) * NEUTRAL[c]))
            .collect();
    }
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let coarse = par::map_ranges_min(
        cw * ch,
        cw,
        &crate::par::Threads::Scoped(threads as u32),
        |first, n| {
            let mut out = Vec::with_capacity(n);
            for i in first..first + n {
                let (x, y) = (i % cw, i / cw);
                let (mut sum, mut weight, mut count) = ([0f32; 3], 0f32, 0f32);
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (fx, fy) = (2 * x + dx, 2 * y + dy);
                    if fx < w && fy < h {
                        let j = fy * w + fx;
                        for c in 0..3 {
                            sum[c] += trust[j] * own[j][c];
                        }
                        weight += trust[j];
                        count += 1.0;
                    }
                }
                let v = if weight > 0.0 {
                    sum.map(|s| s / weight)
                } else {
                    NEUTRAL
                };
                out.push((v, weight / count));
            }
            out
        },
    );
    let (cv, ct): (Vec<[f32; 3]>, Vec<f32>) = coarse.into_iter().flatten().unzip();
    let filled = fill(cv, ct, cw, ch, threads);
    let mut out = vec![[0f32; 3]; w * h];
    par::for_each_run_min(
        &mut out,
        1,
        w,
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (i, v) in run.iter_mut().enumerate() {
                let j = first + i;
                let (x, y) = (j % w, j / w);
                let fx = ((x as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (cw - 1) as f32);
                let fy = ((y as f32 + 0.5) / 2.0 - 0.5).clamp(0.0, (ch - 1) as f32);
                let up = bilinear(&filled, cw, ch, fx, fy);
                let t = trust[j];
                *v = std::array::from_fn(|c| t * own[j][c] + (1.0 - t) * up[c]);
            }
        },
    );
    out
}

/// A 0/1 mask grown by `r` photosites in every direction (a square of side
/// `2r + 1`): rows first, then columns.
fn dilate(mask: &[u8], w: usize, h: usize, r: usize, threads: usize) -> Vec<u8> {
    let mut rows = vec![0u8; w * h];
    par::for_each_run_min(
        &mut rows,
        w,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, out| {
            for (j, line) in out.chunks_exact_mut(w).enumerate() {
                let src = &mask[(first + j) * w..(first + j + 1) * w];
                for (x, v) in line.iter_mut().enumerate() {
                    let (a, b) = (x.saturating_sub(r), (x + r + 1).min(w));
                    *v = u8::from(src[a..b].contains(&1));
                }
            }
        },
    );
    let mut out = vec![0u8; w * h];
    let src = &rows;
    par::for_each_run_min(
        &mut out,
        w,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, lines| {
            for (j, line) in lines.chunks_exact_mut(w).enumerate() {
                let y = first + j;
                let (a, b) = (y.saturating_sub(r), (y + r + 1).min(h));
                for (x, v) in line.iter_mut().enumerate() {
                    *v = u8::from((a..b).any(|yy| src[yy * w + x] == 1));
                }
            }
        },
    );
    out
}

/// The kept cells of cell rows `rows` (on the stored grid), from the band's
/// mosaic (`sub`): `keep.width` cells from cell column `cx`, each colour (or
/// channel) the mean of its photosites in the cell.
fn cell_means(
    plan: &Plan<'_, '_>,
    mosaic: &[f32],
    sub: Area,
    rows: Range<usize>,
    cx: usize,
    grid: CellGrid,
    threads: usize,
) -> Vec<f32> {
    let k = grid.k;
    let ch = plan.channels();
    let in_ch = plan.sensor.channels();
    let width = plan.keep.width;
    let w = sub.width;
    let colours = plan.cfa().map(|c| ByColour::new(Some(c), sub, |c| c as u8));
    let mut out = vec![0f32; rows.len() * width * ch];
    par::for_each_run_min(
        &mut out,
        width * ch,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (j, line) in run.chunks_exact_mut(width * ch).enumerate() {
                let cy = rows.start + first + j;
                for (i, px) in line.chunks_exact_mut(ch).enumerate() {
                    let (x0, y0) = (grid.ox + (cx + i) * k, grid.oy + cy * k);
                    let mut sum = [0f32; 4];
                    let mut n = [0u32; 4];
                    for y in y0..y0 + k {
                        for x in x0..x0 + k {
                            let at = ((y - sub.y) * w + (x - sub.x)) * in_ch;
                            match &colours {
                                Some(colours) => {
                                    let c = usize::from(colours.row(y - sub.y)[x - sub.x]);
                                    sum[c] += mosaic[at];
                                    n[c] += 1;
                                }
                                None => {
                                    for c in 0..in_ch {
                                        sum[c] += mosaic[at + c];
                                        n[c] += 1;
                                    }
                                }
                            }
                        }
                    }
                    for c in 0..ch {
                        px[c] = sum[c] / n[c].max(1) as f32;
                    }
                }
            }
        },
    );
    out
}

/// An output frame being filled band by band, turned upright as it is
/// filled: each band's rows go straight to where `orientation` puts them,
/// so no second frame is ever made to turn it.
pub(crate) struct Oriented {
    orientation: Orientation,
    /// The frame before it is turned, and the bytes of one pixel.
    w: usize,
    h: usize,
    unit: usize,
    pub data: Vec<u8>,
}

impl Oriented {
    pub(crate) fn new(w: usize, h: usize, unit: usize, orientation: Orientation) -> Oriented {
        Oriented {
            orientation,
            w,
            h,
            unit,
            data: vec![0u8; w * h * unit],
        }
    }

    /// The turned frame's width and height.
    pub(crate) fn size(&self) -> (usize, usize) {
        if self.orientation.swaps_axes() {
            (self.h, self.w)
        } else {
            (self.w, self.h)
        }
    }

    /// The frame open to be filled, by several threads at once.
    pub(crate) fn placing(&mut self) -> Placing<'_> {
        let line = self.size().0 * self.unit;
        Placing {
            orientation: self.orientation,
            w: self.w,
            h: self.h,
            unit: self.unit,
            lines: self.data.chunks_mut(line.max(1)).map(Mutex::new).collect(),
        }
    }
}

/// An [`Oriented`] frame being filled: each of its rows under a lock of its
/// own, held only while a band's part of it is copied in. Bands do not overlap,
/// but a turned band is a run of columns of every row.
pub(crate) struct Placing<'a> {
    orientation: Orientation,
    w: usize,
    h: usize,
    unit: usize,
    lines: Vec<Mutex<&'a mut [u8]>>,
}

impl Placing<'_> {
    /// Place rows `y0..y0 + rows` of the unturned frame (`band`, `rows × w`
    /// pixels of `unit` bytes).
    pub(crate) fn place(&self, y0: usize, rows: usize, band: &[u8], threads: usize) {
        let (w, h, unit, o) = (self.w, self.h, self.unit, self.orientation);
        let all = 0..self.lines.len();
        let across = 0..if o.swaps_axes() { h } else { w };
        // The destination's rows and columns the band fills.
        let (ys, xs) = match o {
            Orientation::Normal | Orientation::FlipHorizontal => (y0..y0 + rows, across),
            Orientation::Rotate180 | Orientation::FlipVertical => (h - y0 - rows..h - y0, across),
            Orientation::Transpose | Orientation::Rotate270 => (all, y0..y0 + rows),
            Orientation::Rotate90 | Orientation::Transverse => (all, h - y0 - rows..h - y0),
        };
        par::map_ranges_min(
            ys.len(),
            par::min_rows(xs.len()),
            &crate::par::Threads::Scoped(threads as u32),
            |first, n| {
                for dy in ys.start + first..ys.start + first + n {
                    let mut dst = self.lines[dy].lock().unwrap_or_else(|e| e.into_inner());
                    if o == Orientation::Normal {
                        let line = w * unit;
                        dst.copy_from_slice(&band[(dy - y0) * line..(dy - y0 + 1) * line]);
                        continue;
                    }
                    for dx in xs.clone() {
                        let (sx, sy) = o.source_of(dx, dy, w, h);
                        let at = ((sy - y0) * w + sx) * unit;
                        dst[dx * unit..(dx + 1) * unit].copy_from_slice(&band[at..at + unit]);
                    }
                }
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raw::sensor::{Levels, SampleData, Samples};

    const XTRANS: [u8; 36] = [
        1, 1, 0, 1, 1, 2, //
        1, 1, 2, 1, 1, 0, //
        2, 0, 1, 0, 2, 1, //
        1, 1, 2, 1, 1, 0, //
        1, 1, 0, 1, 1, 2, //
        0, 2, 1, 2, 0, 1, //
    ];

    /// A `w × h` sensor of `values` (black 0, white 1) under `cfa`.
    fn sensor(w: usize, h: usize, cfa: Cfa, values: Vec<f32>) -> Sensor<'static> {
        Sensor {
            width: w,
            height: h,
            samples: Samples {
                data: SampleData::F32(values),
                per_pixel: 1,
                stride: w,
            },
            layout: Layout::Cfa(cfa),
            active: Area {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            crop: None,
            black: Levels::tile(1, 1, 1, vec![0.0]),
            white: Levels::tile(1, 1, 1, vec![1.0]),
            matrices: Vec::new(),
            analog_balance: None,
            as_shot_neutral: None,
            noise_profile: None,
            decoder: String::new(),
            camera: None,
        }
    }

    /// Everything `run_with` emits, in the rows' order, and its counts.
    fn collect(plan: &Plan<'_, '_>, band_rows: usize, threads: usize) -> (Vec<f32>, Counts) {
        let all = Mutex::new(std::collections::BTreeMap::new());
        let counts = run_with(
            plan,
            band_rows,
            threads,
            Cancel::of(None),
            &|y, _, px, _| {
                all.lock().unwrap().insert(y, px.to_vec());
                Ok(())
            },
        )
        .unwrap();
        let all: Vec<Vec<f32>> = all.into_inner().unwrap().into_values().collect();
        (all.concat(), counts)
    }

    #[test]
    fn every_band_is_one_step_of_the_tokens_progress_and_counting_changes_no_sample() {
        use crate::cancel::{CancelToken, Progress};
        let (w, h) = (64, 100);
        let values: Vec<f32> = (0..w * h)
            .map(|i| 0.3 + 0.2 * ((i % w) as f32 * 0.2).sin() + 0.1 * ((i / w) as f32 * 0.1).cos())
            .collect();
        let to_xyz = [[0.5, 0.3, 0.2], [0.25, 0.65, 0.1], [0.02, 0.1, 0.88]];
        let bayer = Cfa::with_letters(2, 2, vec![1, 0, 2, 1], *b"RGBE").unwrap();
        let s = sensor(w, h, bayer, values);
        let area = Area {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        let plan = Plan {
            sensor: &s,
            area,
            keep: Area {
                x: 2,
                y: 3,
                width: 50,
                height: 90,
            },
            scaling: true,
            multipliers: Some(vec![1.9, 1.0, 1.4]),
            step: MosaicStep::Count { clamp: true },
            rebuild: Rebuild::Demosaic {
                to_xyz,
                bayer: demosaic::Bayer::Ppg,
            },
            mosaic: None,
        };
        let bands = plan.bands(12).len() as u64;
        assert!(bands > 1);
        for threads in [1, 4] {
            let token = CancelToken::new();
            let counted = Mutex::new(std::collections::BTreeMap::new());
            let seen = Mutex::new(Vec::new());
            run_with(
                &plan,
                12,
                threads,
                Cancel::of(Some(&token)),
                &|y, _, px, _| {
                    let mut seen = seen.lock().unwrap();
                    let p = token.progress();
                    assert_eq!(p.total, bands, "every band planned before the first");
                    seen.push(p.done);
                    counted.lock().unwrap().insert(y, px.to_vec());
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(
                token.progress(),
                Progress {
                    done: bands,
                    total: bands
                }
            );
            let seen = seen.into_inner().unwrap();
            assert!(seen.windows(2).all(|d| d[0] <= d[1]));
            let counted: Vec<Vec<f32>> = counted.into_inner().unwrap().into_values().collect();
            let counted = counted.concat();
            let (bare, _) = collect(&plan, 12, threads);
            assert_eq!(counted.len(), bare.len());
            assert!(
                counted
                    .iter()
                    .zip(&bare)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        // A quiet view counts nothing.
        let token = CancelToken::new();
        run_with(
            &plan,
            12,
            2,
            Cancel::of(Some(&token)).quiet(),
            &|_, _, _, _| Ok(()),
        )
        .unwrap();
        assert_eq!(token.progress(), Progress { done: 0, total: 0 });
        // A cancel during a band stops the run at the next band.
        let token = CancelToken::new();
        let err = run_with(&plan, 12, 2, Cancel::of(Some(&token)), &|_, _, _, _| {
            token.cancel();
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(err, PixlError::Cancelled { ref stage } if stage == "decode"));
        assert!(token.progress().done < bands);
    }

    #[test]
    fn a_frame_run_in_small_bands_is_the_frame_run_whole() {
        let (w, h) = (90usize, 150);
        // Texture, and a clipped patch for inpaint opposed.
        let values: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let v = 0.4 + 0.3 * ((x as f32 * 0.31).sin() * (y as f32 * 0.17).cos());
                if (40..70).contains(&y) && (20..50).contains(&x) {
                    1.2
                } else if x == 70 && y.is_multiple_of(11) {
                    // A hot photosite, at every distance from a band's edge.
                    2.0
                } else {
                    v
                }
            })
            .collect();
        let to_xyz = [[0.5, 0.3, 0.2], [0.25, 0.65, 0.1], [0.02, 0.1, 0.88]];
        let bayer = Cfa::with_letters(2, 2, vec![1, 0, 2, 1], *b"RGBE").unwrap();
        let xtrans = Cfa::with_letters(6, 6, XTRANS.to_vec(), *b"RGBE").unwrap();
        for cfa in [bayer, xtrans] {
            let s = sensor(w, h, cfa, values.clone());
            for step in [MosaicStep::Count { clamp: true }, MosaicStep::Opposed] {
                let ahd = demosaic::Bayer::Ahd(demosaic::ahd::LabFrom {
                    m: to_xyz,
                    white: [0.95047, 1.0, 1.08883],
                });
                for (rebuild, keep) in [
                    (
                        Rebuild::Demosaic {
                            to_xyz,
                            bayer: demosaic::Bayer::Ppg,
                        },
                        (3, 5, 80, 137),
                    ),
                    (Rebuild::Demosaic { to_xyz, bayer: ahd }, (3, 5, 80, 137)),
                    (
                        Rebuild::Cells {
                            grid: cell_grid(&s).unwrap(),
                        },
                        (1, 1, 20, 30),
                    ),
                ] {
                    let area = Area {
                        x: 2,
                        y: 1,
                        width: 86,
                        height: 146,
                    };
                    let plan = Plan {
                        sensor: &s,
                        area,
                        keep: Area {
                            x: keep.0,
                            y: keep.1,
                            width: keep.2,
                            height: keep.3,
                        },
                        scaling: true,
                        multipliers: Some(vec![1.9, 1.0, 1.4]),
                        step,
                        rebuild,
                        mosaic: None,
                    };
                    let (whole, a) = collect(&plan, 1000, 3);
                    let (banded, b) = collect(&plan, 12, 5);
                    assert_eq!(
                        (a.at_clip, a.changed, a.repaired),
                        (b.at_clip, b.changed, b.repaired),
                        "{step:?} {rebuild:?}"
                    );
                    assert!(
                        whole
                            .iter()
                            .zip(&banded)
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                            && whole.len() == banded.len(),
                        "{step:?} {rebuild:?}"
                    );
                    assert!(
                        a.at_clip > 0 && a.changed > 0 && a.repaired > 0,
                        "{step:?}: something clipped and something repaired"
                    );
                }
            }
        }
    }

    #[test]
    fn bands_side_by_side_give_the_same_bits_at_any_threads_and_height() {
        let (w, h) = (96usize, 1100usize);
        // Texture, a clipped patch, and hot photosites down one column.
        let values: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                if (300..360).contains(&y) && (20..50).contains(&x) {
                    1.2
                } else if x == 70 && y.is_multiple_of(11) {
                    2.0
                } else {
                    0.4 + 0.3 * ((x as f32 * 0.31).sin() * (y as f32 * 0.17).cos())
                }
            })
            .collect();
        let to_xyz = [[0.5, 0.3, 0.2], [0.25, 0.65, 0.1], [0.02, 0.1, 0.88]];
        let bayer = Cfa::with_letters(2, 2, vec![1, 0, 2, 1], *b"RGBE").unwrap();
        let xtrans = Cfa::with_letters(6, 6, XTRANS.to_vec(), *b"RGBE").unwrap();
        let area = Area {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        let keep = Area {
            x: 3,
            y: 5,
            width: 85,
            height: 1081,
        };
        for cfa in [bayer, xtrans] {
            let s = sensor(w, h, cfa, values.clone());
            let plan = Plan {
                sensor: &s,
                area,
                keep,
                scaling: true,
                multipliers: Some(vec![1.9, 1.0, 1.4]),
                step: MosaicStep::Opposed,
                rebuild: Rebuild::Demosaic {
                    to_xyz,
                    bayer: demosaic::Bayer::Ppg,
                },
                mosaic: None,
            };
            for o in [Orientation::Normal, Orientation::from_exif(6).unwrap()] {
                let developed = |band_rows: usize, threads: usize| {
                    let mut out = Oriented::new(keep.width, keep.height, 12, o);
                    let placing = out.placing();
                    let counts = run_with(
                        &plan,
                        band_rows,
                        threads,
                        Cancel::of(None),
                        &|y, rows, px, within| {
                            let bytes: Vec<u8> = px.iter().flat_map(|v| v.to_ne_bytes()).collect();
                            placing.place(y, rows, &bytes, within);
                            Ok(())
                        },
                    )
                    .unwrap();
                    drop(placing);
                    (out.data, (counts.at_clip, counts.changed, counts.repaired))
                };
                let whole = developed(2000, 1);
                assert!(whole.1.0 > 0 && whole.1.1 > 0 && whole.1.2 > 0);
                for threads in [1, 3, 8] {
                    for band_rows in [12, 64, 300] {
                        assert!(
                            developed(band_rows, threads) == whole,
                            "{o:?} {threads} {band_rows}"
                        );
                    }
                }
            }
        }
    }

    /// A flat mosaic with one hot photosite: repaired before anything reads
    /// it, so neither highlight step finds anything at clip.
    #[test]
    fn a_hot_photosite_takes_no_part_in_highlight_reconstruction() {
        let (w, h) = (48usize, 48usize);
        let mut values = vec![0.4f32; w * h];
        values[20 * w + 20] = 2.0;
        let bayer = Cfa::with_letters(2, 2, vec![0, 1, 1, 2], *b"RGBE").unwrap();
        let s = sensor(w, h, bayer, values);
        let area = Area {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        let plan = Plan {
            sensor: &s,
            area,
            keep: area,
            scaling: true,
            multipliers: None,
            step: MosaicStep::Opposed,
            rebuild: Rebuild::AsIs,
            mosaic: None,
        };
        let (out, counts) = collect(&plan, 12, 3);
        assert_eq!((counts.at_clip, counts.changed, counts.repaired), (0, 0, 1));
        assert!(out.iter().all(|&v| v == 0.4));
        assert!(diffused(&plan, 3, Cancel::NONE).unwrap().is_none());
    }

    /// [`repair_defects`] said plainly: every photosite asks every position
    /// in reach its colour, and reads a copy of the mosaic.
    fn plain_repair(
        cfa: &Cfa,
        reach: usize,
        area: Area,
        sub: Area,
        mosaic: &mut [f32],
        own: &Range<usize>,
    ) -> u64 {
        let (w, h) = (sub.width, sub.height);
        let src = mosaic.to_vec();
        let radius = reach as isize;
        let colour = |row: usize, col: usize| cfa.colour(sub.y + row, sub.x + col);
        let mut repaired = 0u64;
        for (row, line) in mosaic.chunks_exact_mut(w).enumerate() {
            let held = (row >= reach || sub.y == area.y)
                && (row + reach < h || sub.y + h == area.y + area.height);
            if !held {
                continue;
            }
            for (col, v) in line.iter_mut().enumerate() {
                let mut near = Vec::new();
                for dy in -radius..=radius {
                    for dx in -radius..=radius {
                        let (ny, nx) = (row as isize + dy, col as isize + dx);
                        let inside = ny >= 0 && nx >= 0 && ny < h as isize && nx < w as isize;
                        if (dy, dx) != (0, 0)
                            && inside
                            && colour(ny as usize, nx as usize) == colour(row, col)
                        {
                            near.push(src[ny as usize * w + nx as usize]);
                        }
                    }
                }
                if near.len() < 3 {
                    continue;
                }
                let mine = near
                    .iter()
                    .map(|&x| (*v - x).abs())
                    .fold(f32::INFINITY, f32::min);
                let mid = (near.len() - 1) / 2;
                let (_, med, _) = near.select_nth_unstable_by(mid, f32::total_cmp);
                if (*v - *med).abs() > DEFECT_DEVIATION && mine > DEFECT_DEVIATION {
                    *v = *med;
                    repaired += u64::from(own.contains(&row));
                }
            }
        }
        repaired
    }

    #[test]
    fn the_defect_repair_is_the_plain_one_bit_for_bit() {
        // Tall enough that several threads get rows of their own.
        let (w, h) = (97usize, 180usize);
        // Noise, with hot, dead, signed zero and NaN photosites among it, and
        // hot and dead ones on the corners.
        let mut seed = 0x9e37_79b9_u32;
        let mut values: Vec<f32> = (0..w * h)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                match seed % 97 {
                    0..4 => 2.0,
                    4..8 => -0.4,
                    8 => -0.0,
                    9 => f32::NAN,
                    n => 0.2 + n as f32 / 200.0,
                }
            })
            .collect();
        (values[0], values[w - 1]) = (2.0, -0.4);
        (values[w * (h - 1)], values[w * h - 1]) = (-0.4, 2.0);

        let bayer = Cfa::with_letters(2, 2, vec![0, 1, 1, 2], *b"RGBE").unwrap();
        let tiles = [
            bayer.shifted(0, 0),
            bayer.shifted(1, 0),
            bayer.shifted(0, 1),
            bayer.shifted(1, 1),
            Cfa::with_letters(6, 6, XTRANS.to_vec(), *b"RGBE").unwrap(),
            Cfa::with_letters(3, 2, vec![0, 1, 2, 2, 0, 1], *b"RGBE").unwrap(),
            Cfa::with_letters(5, 3, [0, 1, 2, 3, 1].repeat(3), *b"GMCY").unwrap(),
        ];
        let area = Area {
            x: 1,
            y: 3,
            width: w - 2,
            height: h - 4,
        };
        for cfa in tiles {
            let s = sensor(w, h, cfa.clone(), values.clone());
            let plan = Plan {
                sensor: &s,
                area,
                keep: area,
                scaling: true,
                multipliers: None,
                step: MosaicStep::None,
                rebuild: Rebuild::AsIs,
                mosaic: None,
            };
            let reach = plan.repair_radius();
            // The whole area, its first band, a middle one, its last, and one
            // lower than the reach.
            for (top, rows) in [
                (0, area.height),
                (0, 60),
                (41, 100),
                (area.height - 30, 30),
                (7, 2),
            ] {
                let sub = Area {
                    y: area.y + top,
                    height: rows,
                    ..area
                };
                let own = rows / 4..rows - rows / 4;
                let start = plan.scaled(sub, true, 1);
                let mut plain = start.clone();
                let count = plain_repair(&cfa, reach, area, sub, &mut plain, &own);
                if rows == area.height {
                    assert!(count > 0, "{}: something repaired", cfa.name());
                }
                for threads in [1, 7] {
                    let mut out = start.clone();
                    let found = repair_defects(&plan, &mut out, sub, &own, threads);
                    assert_eq!(found, count, "{} {top} {rows} {threads}", cfa.name());
                    assert!(
                        out.iter()
                            .zip(&plain)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{} {top} {rows} {threads}",
                        cfa.name()
                    );
                }
                let colours = ByColour::new(Some(&cfa), sub, |c| c);
                for row in 0..sub.height {
                    assert!(
                        colours
                            .row(row)
                            .iter()
                            .enumerate()
                            .all(|(col, &c)| c == cfa.colour(sub.y + row, sub.x + col))
                    );
                }
            }
        }
    }

    #[test]
    fn inpainting_rebuilds_a_clipped_green_from_red_and_blue() {
        // An RGGB mosaic, white-balance multipliers 1 (G), 2 (R, B): a flat
        // patch whose green clipped while red and blue read 0.7 of clip, so
        // after the multipliers they stand at 1.4 and green at 1.0.
        let (w, h) = (16, 16);
        let cfa = Cfa::with_letters(2, 2, vec![0, 1, 1, 2], *b"RGBE").unwrap();
        let values: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let inner = (4..12).contains(&y) && (4..12).contains(&x);
                match (cfa.colour(y, x), inner) {
                    (1, true) => 1.0,
                    (1, false) => 0.6,
                    (_, true) => 0.7,
                    (_, false) => 0.3,
                }
            })
            .collect();
        let s = sensor(w, h, cfa, values);
        let plan = Plan {
            sensor: &s,
            area: s.active,
            keep: s.active,
            scaling: true,
            multipliers: Some(vec![2.0, 1.0, 2.0]),
            step: MosaicStep::Opposed,
            rebuild: Rebuild::AsIs,
            mosaic: None,
        };
        let (mosaic, counts) = collect(&plan, 1000, 1);
        assert_eq!(counts.at_clip, 32, "the inner greens");
        assert!(counts.changed > 0);
        // A rebuilt green stands above clip, and never below what it read.
        let g = mosaic[6 * w + 7];
        assert!(g > 1.0, "rebuilt green {g}");
        let (again, _) = collect(&plan, 4, 7);
        assert!(
            mosaic
                .iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn dilation_reaches_exactly_the_stated_distance() {
        let (w, h) = (9, 7);
        let mut mask = vec![0u8; w * h];
        mask[3 * w + 4] = 1;
        let d = dilate(&mask, w, h, 2, 3);
        for y in 0..h {
            for x in 0..w {
                let inside = (y as i32 - 3).abs() <= 2 && (x as i32 - 4).abs() <= 2;
                assert_eq!(d[y * w + x] == 1, inside, "({x}, {y})");
            }
        }
    }

    #[test]
    fn a_frame_placed_in_bands_is_the_frame_turned_whole() {
        let (w, h, unit) = (7, 11, 2);
        let frame: Vec<u8> = (0..w * h * unit).map(|i| (i * 7 % 251) as u8).collect();
        for e in 1..=8u16 {
            let o = Orientation::from_exif(e).unwrap();
            let (want, ow, oh) = crate::framing::orient_samples(&frame, unit, w, h, o);
            let mut out = Oriented::new(w, h, unit, o);
            assert_eq!(out.size(), (ow, oh));
            for (y0, rows) in [(0, 3), (3, 1), (4, 6), (10, 1)] {
                let band = &frame[y0 * w * unit..(y0 + rows) * w * unit];
                out.placing().place(y0, rows, band, 3);
            }
            assert_eq!(out.data, want, "orientation {e}");
        }
    }

    #[test]
    fn cells_are_the_smallest_squares_holding_every_colour() {
        let sensor = |cfa: Cfa| sensor(12, 12, cfa, vec![0.0; 144]);
        let bayer = Cfa::with_letters(2, 2, vec![0, 1, 1, 2], *b"RGBE").unwrap();
        let xtrans = Cfa::with_letters(6, 6, XTRANS.to_vec(), *b"RGBE").unwrap();
        let grid = |cfa: Cfa| cell_grid(&sensor(cfa)).map(|g| (g.k, g.ox, g.oy));
        assert_eq!(grid(bayer), Some((2, 0, 0)));
        assert_eq!(grid(xtrans.clone()), Some((3, 0, 0)));
        let cygm = Cfa::with_letters(2, 2, vec![0, 1, 2, 3], *b"CYGM").unwrap();
        assert_eq!(grid(cygm), Some((2, 0, 0)));
        // In every phase of X-Trans, every 3 × 3 cell holds 2 reds, 5
        // greens and 2 blues.
        for y in 0..6 {
            for x in 0..6 {
                let cfa = xtrans.shifted(x, y);
                let g = cell_grid(&sensor(cfa.clone())).unwrap();
                assert_eq!(g.k, 3, "shift {x},{y}");
                for by in (0..12).step_by(3) {
                    for bx in (0..12).step_by(3) {
                        let mut n = [0; 3];
                        for r in g.oy + by..g.oy + by + 3 {
                            for c in g.ox + bx..g.ox + bx + 3 {
                                n[cfa.colour(r, c)] += 1;
                            }
                        }
                        assert_eq!(n, [2, 5, 2], "shift {x},{y}");
                    }
                }
            }
        }
        // The cells wholly inside an area off the grid.
        let area = Area {
            x: 1,
            y: 4,
            width: 8,
            height: 7,
        };
        let g = |k, ox, oy| CellGrid { k, ox, oy };
        assert_eq!(g(3, 0, 0).cells(area), (1, 2, 2, 1));
        assert_eq!(g(2, 0, 0).cells(area), (1, 2, 3, 3));
        assert_eq!(g(3, 1, 1).cells(area), (0, 1, 2, 2));
    }
}
