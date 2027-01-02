//! PIXL's own demosaic, for [`RawMode::Scene`]: a white-balanced sensor
//! mosaic in, three colours per pixel out, unclamped `f32` both ways.
//!
//! - **Bayer** (any of the four phases): Chuan-kai Lin's Patterned Pixel
//!   Grouping ([`ppg`]), written from his published description. `Scene`
//!   ran it through rawler before, so its look stays close.
//! - **X-Trans** (Fuji's 6 × 6): Frank Markesteijn's algorithm, one pass
//!   ([`markesteijn`]). No paper describes it; it is written from Dave
//!   Coffin's dcraw 9.28 (`xtrans_interpolate`), whose terms leave everything
//!   but its Foveon functions "free for all uses".
//!
//! Neither is ported from rawler's (LGPL) or any other copyleft
//! implementation. Both work in floats and clip nothing (a negative from the
//! black level and a highlight above clip go through), and the thread count
//! is the caller's: every sample is a function of the mosaic alone, so the
//! output is bit-identical at any `threads`. Where Markesteijn's differs from
//! dcraw's, its module says so.
//!
//! A photosite's own colour is its mosaic value, exactly.
//!
//! [`RawMode::Scene`]: crate::request::RawMode::Scene

pub(crate) mod ahd;
mod markesteijn;
mod ppg;
#[cfg(test)]
mod r2;

use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::par;

/// A colour filter array's repeating tile: each photosite's colour, row by
/// row, with `(0, 0)` at the mosaic's first sample. For a red/green/blue
/// sensor 0 is red, 1 green and 2 blue; a four-colour sensor (CYGM, RGBE)
/// uses 0–3 and names them in `letters`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cfa {
    width: usize,
    height: usize,
    colours: Vec<u8>,
    letters: [u8; 4],
}

/// The layouts PIXL demosaics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Layout {
    /// 2 × 2, red and blue once, green on a diagonal.
    Bayer,
    /// Fuji's 6 × 6: 20 green, 8 red, 8 blue, the greens repeating every 3.
    XTrans,
}

impl Cfa {
    /// A red/green/blue tile of `width × height` colours (each 0, 1 or 2);
    /// `None` for an empty tile or another colour.
    #[cfg(test)]
    pub(crate) fn new(width: usize, height: usize, colours: Vec<u8>) -> Option<Cfa> {
        if colours.iter().any(|&c| c > 2) {
            return None;
        }
        Cfa::with_letters(width, height, colours, *b"RGBE")
    }

    /// A tile of up to four colours (0–3), named by `letters` (`cdesc`'s
    /// order, e.g. `GMCY`); `None` for an empty tile or a colour above 3.
    pub(crate) fn with_letters(
        width: usize,
        height: usize,
        colours: Vec<u8>,
        letters: [u8; 4],
    ) -> Option<Cfa> {
        (width > 0
            && height > 0
            && colours.len() == width * height
            && colours.iter().all(|&c| c <= 3))
        .then_some(Cfa {
            width,
            height,
            colours,
            letters,
        })
    }

    /// A one-cell red tile: stands for "a CFA" where only the layout's
    /// kind matters (a DNG's CFA layout before its pattern is read).
    pub(crate) fn one_cell() -> Cfa {
        Cfa {
            width: 1,
            height: 1,
            colours: vec![0],
            letters: *b"RGBE",
        }
    }

    /// The tile's size, columns × rows.
    pub(crate) fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// How many colours the tile holds: 3 for red/green/blue, 4 for a
    /// four-colour sensor.
    pub(crate) fn colour_count(&self) -> usize {
        if self.colours.contains(&3) { 4 } else { 3 }
    }

    /// The colour at a mosaic position.
    #[inline]
    pub(crate) fn colour(&self, row: usize, col: usize) -> usize {
        self.colours[(row % self.height) * self.width + col % self.width] as usize
    }

    /// The same filter seen from `(x, y)`: the tile of the mosaic cut there.
    pub(crate) fn shifted(&self, x: usize, y: usize) -> Cfa {
        let mut colours = Vec::with_capacity(self.colours.len());
        for row in 0..self.height {
            for col in 0..self.width {
                colours.push(self.colour(row + y, col + x) as u8);
            }
        }
        Cfa {
            width: self.width,
            height: self.height,
            colours,
            letters: self.letters,
        }
    }

    /// The letter naming colour `c` (`R`, `G`, `B`, or a four-colour
    /// sensor's own).
    pub(crate) fn letter(&self, c: usize) -> u8 {
        self.letters[c.min(3)]
    }

    /// The tile as letters, row by row (`RGGB`).
    pub(crate) fn name(&self) -> String {
        self.colours
            .iter()
            .map(|&c| self.letters[c as usize] as char)
            .collect()
    }

    /// Which layout this is, if PIXL can demosaic it.
    pub(crate) fn layout(&self) -> Option<Layout> {
        let count = |c: u8| self.colours.iter().filter(|&&v| v == c).count();
        match (self.width, self.height) {
            (2, 2) => {
                let diagonal = (self.colour(0, 0) == 1 && self.colour(1, 1) == 1)
                    || (self.colour(0, 1) == 1 && self.colour(1, 0) == 1);
                (count(0) == 1 && count(2) == 1 && diagonal).then_some(Layout::Bayer)
            }
            (6, 6) => (count(1) == 20
                && count(0) == 8
                && count(2) == 8
                && markesteijn::hexagons(self).is_some())
            .then_some(Layout::XTrans),
            _ => None,
        }
    }
}

/// Which demosaic a Bayer sensor gets (an X-Trans sensor always gets
/// Markesteijn's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Bayer {
    /// Lin's PPG (0.18.0's, the classic).
    Ppg,
    /// AHD with the paper's median ([`ahd`], Pass 107b), its homogeneity in
    /// the CIELAB of the given `camera → XYZ`.
    Ahd(ahd::LabFrom),
}

impl Bayer {
    /// The rows a band reads beyond its own for this Bayer demosaic.
    pub(crate) fn reach(self) -> usize {
        match self {
            // PPG reads 4 and fills a 3-photosite border.
            Bayer::Ppg => 8,
            Bayer::Ahd(_) => ahd::REACH,
        }
    }
}

/// Demosaic `mosaic` (`width × height`, white-balanced, 1.0 = clip) into
/// interleaved RGB. `camera_to_xyz` takes the white-balanced camera's RGB to
/// XYZ with D65 white at `(1, 1, 1)`: X-Trans judges homogeneity in CIELAB.
/// `bayer` picks a Bayer sensor's demosaic.
#[expect(clippy::too_many_arguments)]
pub(crate) fn demosaic(
    mosaic: &[f32],
    width: usize,
    height: usize,
    cfa: &Cfa,
    camera_to_xyz: [[f32; 3]; 3],
    bayer: Bayer,
    threads: usize,
    cancel: Cancel,
) -> Result<Vec<f32>, PixlError> {
    debug_assert_eq!(mosaic.len(), width * height);
    match cfa.layout() {
        Some(Layout::Bayer) => Ok(match bayer {
            Bayer::Ppg => ppg::ppg(mosaic, width, height, cfa, threads),
            Bayer::Ahd(lab) => ahd::ahd(mosaic, width, height, cfa, lab, threads),
        }),
        Some(Layout::XTrans) => {
            markesteijn::markesteijn(mosaic, width, height, cfa, camera_to_xyz, threads, cancel)
        }
        None => Err(PixlError::unsupported(
            "raw scene develop",
            format!(
                "no demosaic for the {}×{} `{}` colour filter array — PIXL demosaics Bayer and X-Trans",
                cfa.width,
                cfa.height,
                cfa.name()
            ),
        )),
    }
}

/// [`demosaic`] of a frame `height` tall, for its rows `rows` only, from
/// `mosaic` holding frame rows `top..` (with `cfa` anchored at the frame's
/// first row): what the whole frame's demosaic gives those rows, bit for
/// bit. Returns `width × 3` samples a row and the frame rows they are, which
/// hold `rows` (PPG and AHD hand out every row they were given, so nothing is
/// copied out; only `rows` are the whole frame's). `mosaic` must hold the rows the
/// demosaic reads: [`Bayer::reach`] beyond `rows` for a Bayer sensor; for
/// X-Trans every row of the tiles that write `rows` ([`xtrans_tile_rows`])
/// and 8 more.
#[expect(clippy::too_many_arguments)]
pub(crate) fn demosaic_rows(
    mosaic: &[f32],
    width: usize,
    top: usize,
    height: usize,
    cfa: &Cfa,
    camera_to_xyz: [[f32; 3]; 3],
    bayer: Bayer,
    rows: std::ops::Range<usize>,
    threads: usize,
    cancel: Cancel,
) -> Result<(Vec<f32>, std::ops::Range<usize>), PixlError> {
    let held = mosaic.len() / width.max(1);
    match cfa.layout() {
        Some(Layout::XTrans) => markesteijn::markesteijn_rows(
            mosaic,
            width,
            top,
            height,
            cfa,
            camera_to_xyz,
            rows.clone(),
            threads,
            cancel,
        )
        .map(|rgb| (rgb, rows)),
        _ => {
            // PPG and AHD read only the mosaic within their reach, so the
            // held rows demosaiced as a frame of their own give these rows
            // exactly.
            let local = cfa.shifted(0, top);
            let rgb = demosaic(
                mosaic,
                width,
                held,
                &local,
                camera_to_xyz,
                bayer,
                threads,
                cancel,
            )?;
            Ok((rgb, top..top + held))
        }
    }
}

/// An X-Trans filter's hexagons of green neighbours, and its solitary green.
pub(crate) use markesteijn::hexagons as xtrans_hexagons;

/// The X-Trans demosaic's tile rows for a frame `height` tall: each tile
/// row's first row and the frame rows it writes.
pub(crate) fn xtrans_tile_rows(height: usize) -> Vec<(usize, std::ops::Range<usize>)> {
    markesteijn::tile_rows(height)
}

/// How far beyond its rows an X-Trans tile reads.
pub(crate) const XTRANS_TILE_READS: usize = markesteijn::TILE_READS;

/// Any tile, any number of colours: each photosite keeps its own value and
/// takes every other colour from [`mean_around`] — the 3 × 3 mean of that
/// colour's photosites, widened at a corner that holds none. dcraw's
/// `lin_interpolate` in its plainest form: what `Develop` uses for a sensor
/// neither PPG nor Markesteijn is written for (a four-colour CYGM or RGBE
/// sensor, an unusual red/green/blue tile). `channels` interleaved samples
/// out, one per colour (3 or 4).
pub(crate) fn bilinear(
    mosaic: &[f32],
    width: usize,
    height: usize,
    cfa: &Cfa,
    channels: usize,
    threads: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; width * height * channels];
    par::for_each_run_min(
        &mut out,
        channels * width,
        par::min_rows(width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (j, line) in rows.chunks_exact_mut(channels * width).enumerate() {
                let row = first + j;
                for col in 0..width {
                    let own = cfa.colour(row, col);
                    for c in 0..channels {
                        line[channels * col + c] = if c == own {
                            mosaic[row * width + col]
                        } else {
                            mean_around(mosaic, width, height, cfa, row, col, c)
                        };
                    }
                }
            }
        },
    );
    out
}

/// The mean of colour `c`'s photosites around `(row, col)`: the 3 × 3, or the
/// 5 × 5 or 7 × 7 where a window cut by the frame's corner holds none of it.
/// dcraw's `border_interpolate`, which stops at the 3 × 3 and leaves a
/// channel with no photosite there as it was.
pub(crate) fn mean_around(
    mosaic: &[f32],
    width: usize,
    height: usize,
    cfa: &Cfa,
    row: usize,
    col: usize,
    c: usize,
) -> f32 {
    for reach in 1..=3usize {
        let (mut sum, mut n) = (0f32, 0u32);
        for y in row.saturating_sub(reach)..(row + reach + 1).min(height) {
            for x in col.saturating_sub(reach)..(col + reach + 1).min(width) {
                if cfa.colour(y, x) == c {
                    sum += mosaic[y * width + x];
                    n += 1;
                }
            }
        }
        if n > 0 {
            return sum / n as f32;
        }
    }
    0.0
}

/// Fill every channel of the pixels within `band` of the frame's edge from
/// the mosaic alone: a photosite's own colour is its value, the others
/// [`mean_around`].
pub(crate) fn fill_border(
    out: &mut [f32],
    mosaic: &[f32],
    width: usize,
    height: usize,
    cfa: &Cfa,
    band: usize,
    threads: usize,
) {
    par::for_each_run_min(
        out,
        3 * width,
        par::min_rows(width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (j, line) in rows.chunks_exact_mut(3 * width).enumerate() {
                let row = first + j;
                let whole = row < band || row + band >= height;
                for col in 0..width {
                    if !whole && col >= band && col + band < width {
                        continue;
                    }
                    let own = cfa.colour(row, col);
                    for c in 0..3 {
                        line[3 * col + c] = if c == own {
                            mosaic[row * width + col]
                        } else {
                            mean_around(mosaic, width, height, cfa, row, col, c)
                        };
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const RGGB: [u8; 4] = [0, 1, 1, 2];
    /// Fuji's X-Trans tile, as dcraw writes it (`xtrans_abs`).
    pub(crate) const XTRANS: [u8; 36] = [
        1, 1, 0, 1, 1, 2, //
        1, 1, 2, 1, 1, 0, //
        2, 0, 1, 0, 2, 1, //
        1, 1, 2, 1, 1, 0, //
        1, 1, 0, 1, 1, 2, //
        0, 2, 1, 2, 0, 1, //
    ];

    #[test]
    fn every_bayer_phase_and_every_x_trans_shift_is_recognised() {
        let bayer = Cfa::new(2, 2, RGGB.to_vec()).unwrap();
        for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            assert_eq!(bayer.shifted(x, y).layout(), Some(Layout::Bayer), "{x},{y}");
        }
        let names: Vec<String> = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .iter()
            .map(|&(x, y)| bayer.shifted(x, y).name())
            .collect();
        assert_eq!(names, ["RGGB", "GRBG", "GBRG", "BGGR"]);
        let xtrans = Cfa::new(6, 6, XTRANS.to_vec()).unwrap();
        for y in 0..6 {
            for x in 0..6 {
                assert_eq!(
                    xtrans.shifted(x, y).layout(),
                    Some(Layout::XTrans),
                    "{x},{y}"
                );
            }
        }
    }

    #[test]
    fn other_layouts_are_not_demosaiced() {
        // Two reds; greens in one row; greens in one column; then BGGR, a
        // Bayer.
        for (tile, bayer) in [
            ([0u8, 0, 1, 2], false),
            ([1, 1, 0, 2], false),
            ([0, 1, 2, 1], false),
            ([2, 1, 1, 0], true),
        ] {
            let cfa = Cfa::new(2, 2, tile.to_vec()).unwrap();
            assert_eq!(cfa.layout().is_some(), bayer, "{tile:?}");
        }
        let mut broken = XTRANS;
        broken.swap(0, 2);
        assert_eq!(Cfa::new(6, 6, broken.to_vec()).unwrap().layout(), None);
        // A red/green/blue tile has no fourth colour; a four-colour one names
        // its colours and is neither layout.
        assert!(Cfa::new(2, 2, vec![0, 1, 3, 2]).is_none());
        let cygm = Cfa::with_letters(2, 2, vec![2, 3, 0, 1], *b"GMCY").unwrap();
        assert_eq!(cygm.name(), "CYGM");
        assert_eq!(cygm.colour_count(), 4);
        assert_eq!(cygm.layout(), None);
        assert!(Cfa::with_letters(2, 2, vec![0, 1, 4, 2], *b"GMCY").is_none());
    }

    #[test]
    fn bilinear_keeps_each_photosite_and_averages_its_neighbours() {
        let cygm = Cfa::with_letters(2, 2, vec![0, 1, 2, 3], *b"CYGM").unwrap();
        let (w, h) = (6, 4);
        let mosaic: Vec<f32> = (0..w * h).map(|i| i as f32).collect();
        let out = bilinear(&mosaic, w, h, &cygm, 4, 3);
        for row in 0..h {
            for col in 0..w {
                let own = cygm.colour(row, col);
                assert_eq!(out[4 * (row * w + col) + own], mosaic[row * w + col]);
            }
        }
        // (1, 1) is colour 3; colour 0 sits on its four diagonals.
        let at = 4 * (w + 1);
        assert_eq!(out[at], (0.0 + 2.0 + 12.0 + 14.0) / 4.0);
        assert_eq!(out, bilinear(&mosaic, w, h, &cygm, 4, 1));
    }
}
