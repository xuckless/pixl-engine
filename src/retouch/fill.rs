//! Content-aware fill: a hole rebuilt from patches of the rest of the frame.
//!
//! Wexler, Shechtman and Irani's completion (2007) with Barnes et al.'s
//! PatchMatch (2009) as the search, on an image pyramid, in the retouch
//! space. Every number that shapes the result is stated here or named by the
//! caller (`patch`, `iterations`, `seed`); the same request on a frame of
//! another size is a different fill, because the pixels are.
//!
//! A stated **source area** restricts the candidates: at every level a
//! candidate centre is a source only when its whole square patch lies
//! inside the area (the level's pixels of the area, a coarse pixel counting
//! when all its in-frame children are inside), on top of the usual
//! in-frame and outside-the-hole rules. No candidate at some level is a
//! refusal by `source_area`. The membrane a coarsest level starts from is
//! not a candidate and is unrestricted.
//!
//! # The pyramid
//!
//! Level 0 is the frame. Each coarser level halves it (`⌈w/2⌉ × ⌈h/2⌉`,
//! each pixel the mean of its in-frame children) and a pixel is in the hole
//! when any of its children is. Levels are added while the hole's box is
//! longer than `2 × patch` on its longer side and the next level would keep
//! a shorter side of at least `4 × patch`, up to 12 levels.
//!
//! # A level
//!
//! With `r = patch / 2`: a **target** is a pixel within `r` of the hole (in
//! both axes), so its patch overlaps the hole; a **source** is a pixel whose
//! whole patch lies in the frame and outside the hole. Each target keeps a
//! source (the nearest-neighbour field). The distance between a target's
//! patch and a source's is the sum of squared differences over the target
//! patch's pixels inside the frame — the hole's pixels at their current
//! estimate — summed row by row in `f32`, and abandoned once it passes the
//! best so far.
//!
//! - **The coarsest level** starts from the heal's membrane (`heal.rs`: the
//!   harmonic interpolation of the pixels around the hole), and every target
//!   from a random source.
//! - **A finer level** takes each target's source from the level above —
//!   `2q + (p − 2⌊p/2⌋)` for the source `q` of the target `⌊p/2⌋` — or a
//!   random source where that is not one, and votes (below) to start.
//! - Then `iterations` rounds of **search** and **vote**. Search: each
//!   target tries its left and upper neighbours' sources shifted by one
//!   (right and lower on odd rounds, the scan reversed), then random sources
//!   around its best at radii `max(w, h) / 2^k` down to one pixel, keeping
//!   any that is closer. Vote: every hole pixel becomes the mean, in `f64`,
//!   of the source pixel each target patch covering it points to, weighted
//!   by `exp(−d / 2σ²)` with `d` the patch's squared difference per sample
//!   from its source and `σ²` the median of `d` over the level's targets
//!   (Wexler's similarity weight; the vote that opens a finer level, before
//!   any search there, is unweighted). Weighting was measured against the
//!   plain mean and against copying from the single closest patch on a
//!   24 MP photograph: it matched patches more closely (mean distance 7.9e-5
//!   against 9.2e-5) and kept more mid-scale texture; the closest patch
//!   alone left a visible repeated streak.
//!
//! # Threads, and the seed
//!
//! Targets are cut into 64 × 64-pixel tiles of the level. A tile's search
//! runs in scan order and reads its own targets as this round leaves them,
//! and other tiles' as the previous round left them; tiles run on any
//! thread. Every random choice is SplitMix64 of `(seed, level, round,
//! pixel, try)`. The vote is a gather per pixel in a fixed order. So the
//! fill is a function of the frame, the hole and the three numbers, and of
//! nothing else — not the thread count, not the region rendered.

use std::ops::Range;

use super::heal;
use crate::cancel::Cancel;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::par;

/// The side of a search tile, in pixels of its level.
const TILE: u32 = 64;
/// The most pyramid levels.
const MAX_LEVELS: usize = 12;
/// Random draws before a random source falls back to a scan.
const RANDOM_TRIES: u64 = 64;
const NONE: u32 = u32::MAX;

/// Tags keeping the random streams apart.
const INIT: u64 = 1;
const SEARCH: u64 = 2;
const RESTART: u64 = 3;

/// The hole's new values and what it took.
pub(crate) struct Filled {
    /// `ch` values per hole pixel, in the order the hole was given.
    pub values: Vec<f32>,
    pub levels: u32,
    /// The finest level's last search: the mean over targets of the
    /// squared difference per sample between each target patch and its
    /// source.
    pub mean_distance: f32,
}

/// One pyramid level: the image, and the hole's neighbourhood in a local
/// grid.
struct Level {
    w: u32,
    h: u32,
    img: Vec<f32>,
    /// The hole's box grown by `r`, cut to the level.
    g: MaskBounds,
    /// Over `g`: in the hole.
    hole: Vec<bool>,
    /// Over `g`: within `r` of the hole — a target, and never a source.
    near: Vec<bool>,
    /// The hole's pixels, in scan order.
    holes: Vec<(u32, u32)>,
    /// The hole's box.
    hole_box: MaskBounds,
    /// Targets, tile by tile, in scan order within a tile.
    targets: Vec<(u32, u32)>,
    tiles: Vec<Range<usize>>,
    /// Over `g`: the target's index, or `NONE`.
    index: Vec<u32>,
    /// Over the whole level: inside the source area, when one is stated.
    source_mask: Option<Vec<bool>>,
    /// Over the whole level: a candidate centre whose whole patch lies
    /// inside `source_mask` (`None` centres are all candidates). Centre
    /// `(x, y)` is at `y × w + x`.
    patch_inside: Option<Vec<bool>>,
}

impl Level {
    fn new(
        w: u32,
        h: u32,
        img: Vec<f32>,
        holes: Vec<(u32, u32)>,
        r: u32,
        source_mask: Option<Vec<bool>>,
    ) -> Level {
        let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
        for &(x, y) in &holes {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        let hole_box = MaskBounds {
            x: x0,
            y: y0,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
        };
        let gx = x0.saturating_sub(r);
        let gy = y0.saturating_sub(r);
        let g = MaskBounds {
            x: gx,
            y: gy,
            width: (x1 + r).min(w - 1) - gx + 1,
            height: (y1 + r).min(h - 1) - gy + 1,
        };
        let (gw, gh) = (g.width as usize, g.height as usize);
        let mut hole = vec![false; gw * gh];
        for &(x, y) in &holes {
            hole[(y - g.y) as usize * gw + (x - g.x) as usize] = true;
        }
        // Within r in both axes: a running count along rows, then columns.
        let r = r as usize;
        let mut across = vec![false; gw * gh];
        for j in 0..gh {
            let row = &hole[j * gw..(j + 1) * gw];
            let mut prefix = vec![0u32; gw + 1];
            for i in 0..gw {
                prefix[i + 1] = prefix[i] + u32::from(row[i]);
            }
            for i in 0..gw {
                let (a, b) = (i.saturating_sub(r), (i + r + 1).min(gw));
                across[j * gw + i] = prefix[b] > prefix[a];
            }
        }
        let mut near = vec![false; gw * gh];
        for i in 0..gw {
            let mut prefix = vec![0u32; gh + 1];
            for j in 0..gh {
                prefix[j + 1] = prefix[j] + u32::from(across[j * gw + i]);
            }
            for j in 0..gh {
                let (a, b) = (j.saturating_sub(r), (j + r + 1).min(gh));
                near[j * gw + i] = prefix[b] > prefix[a];
            }
        }
        let mut targets: Vec<(u32, u32)> = Vec::new();
        for j in 0..gh {
            for i in 0..gw {
                if near[j * gw + i] {
                    targets.push((g.x + i as u32, g.y + j as u32));
                }
            }
        }
        targets.sort_by_key(|&(x, y)| (y / TILE, x / TILE, y, x));
        let mut tiles = Vec::new();
        let mut start = 0;
        for k in 1..=targets.len() {
            let tile = |t: (u32, u32)| (t.1 / TILE, t.0 / TILE);
            if k == targets.len() || tile(targets[k]) != tile(targets[start]) {
                tiles.push(start..k);
                start = k;
            }
        }
        let mut index = vec![NONE; gw * gh];
        for (k, &(x, y)) in targets.iter().enumerate() {
            index[(y - g.y) as usize * gw + (x - g.x) as usize] = k as u32;
        }
        // A centre whose whole patch lies in the source area: a 2-D prefix
        // sum over the level's area mask, the patch counted in O(1) a centre.
        let patch_inside = source_mask.as_ref().map(|mask| {
            let (wu, hu) = (w as usize, h as usize);
            let mut prefix = vec![0u32; (wu + 1) * (hu + 1)];
            for y in 0..hu {
                let mut row = 0u32;
                for x in 0..wu {
                    row += u32::from(mask[y * wu + x]);
                    prefix[(y + 1) * (wu + 1) + x + 1] = prefix[y * (wu + 1) + x + 1] + row;
                }
            }
            let r = r as u32;
            let side = 2 * r + 1;
            let area = side * side;
            let mut ok = vec![false; wu * hu];
            if w > 2 * r && h > 2 * r {
                for y in r..h - r {
                    for x in r..w - r {
                        let (x0, x1) = ((x - r) as usize, (x + r + 1) as usize);
                        let (y0, y1) = ((y - r) as usize, (y + r + 1) as usize);
                        let at = |px: usize, py: usize| prefix[py * (wu + 1) + px];
                        ok[(y as usize) * wu + x as usize] =
                            at(x1, y1) + at(x0, y0) == area + at(x1, y0) + at(x0, y1);
                    }
                }
            }
            ok
        });
        Level {
            w,
            h,
            img,
            g,
            hole,
            near,
            holes,
            hole_box,
            targets,
            tiles,
            index,
            source_mask,
            patch_inside,
        }
    }

    #[inline]
    fn local(&self, x: i64, y: i64) -> Option<usize> {
        let (gx, gy) = (x - self.g.x as i64, y - self.g.y as i64);
        (gx >= 0 && gy >= 0 && gx < self.g.width as i64 && gy < self.g.height as i64)
            .then(|| gy as usize * self.g.width as usize + gx as usize)
    }

    #[inline]
    fn target_at(&self, x: i64, y: i64) -> Option<usize> {
        self.local(x, y)
            .map(|k| self.index[k])
            .filter(|&i| i != NONE)
            .map(|i| i as usize)
    }

    /// Whether `(x, y)` is a source: its patch in the level, off the hole,
    /// and — when a source area is stated — its whole patch inside it.
    #[inline]
    fn source(&self, x: i64, y: i64, r: u32) -> bool {
        let r = r as i64;
        x >= r
            && y >= r
            && x + r < self.w as i64
            && y + r < self.h as i64
            && !self.local(x, y).is_some_and(|k| self.near[k])
            && self
                .patch_inside
                .as_ref()
                .is_none_or(|ok| ok[(y as usize) * self.w as usize + x as usize])
    }

    /// Whether any source exists.
    fn has_source(&self, r: u32) -> bool {
        if self.w <= 2 * r || self.h <= 2 * r {
            return false;
        }
        // With an area restriction the counting shortcut below does not
        // know the area; scan (the common case finds one at once).
        if self.patch_inside.is_some() {
            for y in r..self.h - r {
                for x in r..self.w - r {
                    if self.source(x as i64, y as i64, r) {
                        return true;
                    }
                }
            }
            return false;
        }
        let interior = (self.w - 2 * r) as u64 * (self.h - 2 * r) as u64;
        let mut blocked = 0u64;
        for j in 0..self.g.height {
            for i in 0..self.g.width {
                let (x, y) = ((self.g.x + i) as i64, (self.g.y + j) as i64);
                let r = r as i64;
                let inside = x >= r && y >= r && x + r < self.w as i64 && y + r < self.h as i64;
                if inside && self.near[(j * self.g.width + i) as usize] {
                    blocked += 1;
                }
            }
        }
        interior > blocked
    }

    /// A random source for target `p`: drawn uniformly over the level's
    /// interior until one is a source, then, after [`RANDOM_TRIES`], the
    /// first source in scan order from the last draw, wrapping.
    fn random_source(&self, key: &[u64], r: u32) -> (u32, u32) {
        let (iw, ih) = ((self.w - 2 * r) as u64, (self.h - 2 * r) as u64);
        let mut last = 0u64;
        for attempt in 0..RANDOM_TRIES {
            let h = hash(key, attempt);
            let (x, y) = (r as u64 + h % iw, r as u64 + (h >> 32) % ih);
            last = (y - r as u64) * iw + (x - r as u64);
            if self.source(x as i64, y as i64, r) {
                return (x as u32, y as u32);
            }
        }
        let total = iw * ih;
        for k in 0..total {
            let n = (last + k) % total;
            let (x, y) = (r as u64 + n % iw, r as u64 + n / iw);
            if self.source(x as i64, y as i64, r) {
                return (x as u32, y as u32);
            }
        }
        // `has_source` was checked for every level before this is reached.
        (r, r)
    }

    /// The squared difference between the patches at `p` (a target) and
    /// `q` (a source), over the target patch's pixels in the level, row by
    /// row; returned early once it passes `bound`.
    #[inline]
    fn distance(&self, p: (u32, u32), q: (u32, u32), bound: f32, r: u32, ch: usize) -> f32 {
        let (w, h) = (self.w as i64, self.h as i64);
        let (px, py, qx, qy) = (p.0 as i64, p.1 as i64, q.0 as i64, q.1 as i64);
        let r = r as i64;
        let (lo, hi) = ((-r).max(-px), r.min(w - 1 - px));
        let n = (hi - lo + 1) as usize * ch;
        let mut sum = 0f32;
        for dy in -r..=r {
            let ty = py + dy;
            if ty < 0 || ty >= h {
                continue;
            }
            let a = ((ty * w + px + lo) as usize) * ch;
            let b = (((qy + dy) * w + qx + lo) as usize) * ch;
            for (s, t) in self.img[a..a + n].iter().zip(&self.img[b..b + n]) {
                let d = s - t;
                sum += d * d;
            }
            if sum >= bound {
                return sum;
            }
        }
        sum
    }

    /// Samples in the target patch at `p` that lie in the level.
    fn patch_samples(&self, p: (u32, u32), r: u32, ch: usize) -> usize {
        let span = |c: u32, len: u32| (c + r).min(len - 1) - c.saturating_sub(r) + 1;
        (span(p.0, self.w) * span(p.1, self.h)) as usize * ch
    }
}

/// SplitMix64's finaliser.
#[inline]
fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The random stream for `key`, draw `n`.
#[inline]
fn hash(key: &[u64], n: u64) -> u64 {
    mix(key.iter().fold(0x5049_584C, |h, &k| mix(h ^ k)) ^ n)
}

/// A number in `-1..1` from a draw.
#[inline]
fn unit(h: u64) -> f64 {
    (h >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

/// Fill the hole of a `w × h` frame of `ch` channels (values in the retouch
/// space), given as its pixels in scan order. `field` names the step in a
/// refusal.
#[expect(clippy::too_many_arguments)]
pub(crate) fn fill(
    img: Vec<f32>,
    (w, h): (u32, u32),
    ch: usize,
    holes: Vec<(u32, u32)>,
    patch: u32,
    iterations: u32,
    seed: u64,
    field: &str,
    source_mask: Option<&[bool]>,
    threads: usize,
    cancel: Cancel,
) -> Result<Filled, PixlError> {
    let r = patch / 2;
    if holes.is_empty() {
        return Ok(Filled {
            values: Vec::new(),
            levels: 0,
            mean_distance: 0.0,
        });
    }
    if let Some(mask) = source_mask
        && mask.len() != (w * h) as usize
    {
        return Err(PixlError::grade(
            "retouch",
            "a fill's source area does not cover the frame",
        ));
    }
    let order = holes.clone();
    let mut levels = vec![Level::new(
        w,
        h,
        img,
        holes,
        r,
        source_mask.map(|m| m.to_vec()),
    )];
    loop {
        let last = &levels[levels.len() - 1];
        let long = last.hole_box.width.max(last.hole_box.height);
        if long <= 2 * patch || levels.len() >= MAX_LEVELS || last.w.min(last.h) / 2 < 4 * patch {
            break;
        }
        let next = downsample(last, ch, r, threads);
        levels.push(next);
    }
    for (l, level) in levels.iter().enumerate() {
        if !level.has_source(r) {
            let restricted = source_mask.is_some();
            return Err(PixlError::invalid(
                &format!(
                    "{field}.{}",
                    if restricted { "source_area" } else { "shape" }
                ),
                if restricted {
                    format!(
                        "at pyramid level {l} ({}x{}) the source area leaves no {patch}×{patch} patch wholly inside it and outside the hole to copy from — make the area or the patch bigger, or the hole smaller",
                        level.w, level.h
                    )
                } else {
                    format!(
                        "at pyramid level {l} ({}x{}) the hole leaves no {patch}×{patch} patch outside it to copy from — make the hole or the patch smaller",
                        level.w, level.h
                    )
                },
            ));
        }
    }
    cancel.check("retouch")?;

    // The coarsest level: the membrane, and random sources.
    let top = levels.len() - 1;
    membrane(&mut levels[top], ch, field, threads, cancel)?;
    let mut nnf: Vec<(u32, u32)> = levels[top]
        .targets
        .iter()
        .map(|&(x, y)| levels[top].random_source(&[seed, INIT, top as u64, x as u64, y as u64], r))
        .collect();
    let mut dist = vec![0f32; nnf.len()];
    rounds(
        &mut levels[top],
        &mut nnf,
        &mut dist,
        (top as u64, seed),
        iterations,
        r,
        ch,
        threads,
        cancel,
    )?;
    for l in (0..top).rev() {
        let (fine, coarse) = levels.split_at_mut(l + 1);
        let (fine, coarse) = (&mut fine[l], &coarse[0]);
        nnf = fine
            .targets
            .iter()
            .map(|&p| {
                let (cx, cy) = (p.0 / 2, p.1 / 2);
                let from_above = coarse.target_at(cx as i64, cy as i64).map(|j| {
                    let q = nnf[j];
                    (
                        2 * q.0 as i64 + (p.0 - 2 * cx) as i64,
                        2 * q.1 as i64 + (p.1 - 2 * cy) as i64,
                    )
                });
                match from_above {
                    Some((x, y)) if fine.source(x, y, r) => (x as u32, y as u32),
                    _ => fine.random_source(&[seed, RESTART, l as u64, p.0 as u64, p.1 as u64], r),
                }
            })
            .collect();
        dist = vec![0f32; nnf.len()];
        vote(fine, &nnf, None, r, ch, threads);
        rounds(
            fine,
            &mut nnf,
            &mut dist,
            (l as u64, seed),
            iterations,
            r,
            ch,
            threads,
            cancel,
        )?;
        cancel.check("retouch")?;
    }

    let level = &levels[0];
    let mut values = Vec::with_capacity(order.len() * ch);
    for &(x, y) in &order {
        let i = (y as usize * w as usize + x as usize) * ch;
        values.extend_from_slice(&level.img[i..i + ch]);
    }
    let mut total = 0f64;
    for (k, &p) in level.targets.iter().enumerate() {
        total += dist[k] as f64 / level.patch_samples(p, r, ch) as f64;
    }
    Ok(Filled {
        values,
        levels: levels.len() as u32,
        mean_distance: (total / level.targets.len().max(1) as f64) as f32,
    })
}

/// The next coarser level.
fn downsample(fine: &Level, ch: usize, r: u32, threads: usize) -> Level {
    let (w, h) = (fine.w.div_ceil(2), fine.h.div_ceil(2));
    let (fw, fh) = (fine.w as usize, fine.h as usize);
    let row = w as usize * ch;
    let mut img = vec![0f32; row * h as usize];
    par::for_each_run_min(
        &mut img,
        row,
        par::min_rows(row),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (j, out) in run.chunks_exact_mut(row).enumerate() {
                let y = first + j;
                for x in 0..w as usize {
                    let mut sum = [0f64; 4];
                    let mut n = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (cx, cy) = (2 * x + dx, 2 * y + dy);
                        if cx < fw && cy < fh {
                            let i = (cy * fw + cx) * ch;
                            for (c, s) in sum.iter_mut().enumerate().take(ch) {
                                *s += fine.img[i + c] as f64;
                            }
                            n += 1;
                        }
                    }
                    for c in 0..ch {
                        out[x * ch + c] = (sum[c] / n as f64) as f32;
                    }
                }
            }
        },
    );
    let mut holes: Vec<(u32, u32)> = fine.holes.iter().map(|&(x, y)| (x / 2, y / 2)).collect();
    holes.sort_by_key(|&(x, y)| (y, x));
    holes.dedup();
    // A coarse pixel is in the area when every in-frame child is: a patch
    // wholly inside at this level is wholly inside at the level below.
    let source_mask = fine.source_mask.as_ref().map(|mask| {
        let mut out = vec![false; (w * h) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let mut all = true;
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (cx, cy) = (2 * x + dx, 2 * y + dy);
                    if cx < fw && cy < fh {
                        all &= mask[cy * fw + cx];
                    }
                }
                out[y * w as usize + x] = all;
            }
        }
        out
    });
    Level::new(w, h, img, holes, r, source_mask)
}

/// The coarsest level's start: the hole filled by the membrane of the
/// pixels around it.
fn membrane(
    level: &mut Level,
    ch: usize,
    field: &str,
    threads: usize,
    cancel: Cancel,
) -> Result<(), PixlError> {
    let g = level.g;
    let (gw, gh) = (g.width as usize, g.height as usize);
    let hole_at = |i: usize, j: usize| level.hole[j * gw + i];
    let mut kind = vec![heal::ABSENT; gw * gh];
    let mut ring = Vec::new();
    for j in 0..gh {
        for i in 0..gw {
            kind[j * gw + i] = if hole_at(i, j) {
                heal::UNKNOWN
            } else if (i > 0 && hole_at(i - 1, j))
                || (i + 1 < gw && hole_at(i + 1, j))
                || (j > 0 && hole_at(i, j - 1))
                || (j + 1 < gh && hole_at(i, j + 1))
            {
                let k = ((g.y as usize + j) * level.w as usize + g.x as usize + i) * ch;
                ring.extend(level.img[k..k + ch].iter().map(|&v| v as f64));
                heal::FIXED
            } else {
                heal::ABSENT
            };
        }
    }
    if ring.is_empty() {
        return Err(PixlError::invalid(
            &format!("{field}.shape"),
            "the hole covers the whole frame; there is nothing around it to fill it from",
        ));
    }
    let edges = [
        g.x == 0,
        g.x + g.width == level.w,
        g.y == 0,
        g.y + g.height == level.h,
    ];
    let solved = heal::solve(&kind, (gw, gh), edges, ch, &ring, threads, cancel, None)?;
    let mut n = 0;
    for j in 0..gh {
        for i in 0..gw {
            if kind[j * gw + i] == heal::UNKNOWN {
                let k = ((g.y as usize + j) * level.w as usize + g.x as usize + i) * ch;
                for c in 0..ch {
                    level.img[k + c] = solved.m[n * ch + c] as f32;
                }
                n += 1;
            }
        }
    }
    Ok(())
}

/// `iterations` rounds of search and vote on one level.
#[expect(clippy::too_many_arguments)]
fn rounds(
    level: &mut Level,
    nnf: &mut [(u32, u32)],
    dist: &mut [f32],
    (l, seed): (u64, u64),
    iterations: u32,
    r: u32,
    ch: usize,
    threads: usize,
    cancel: Cancel,
) -> Result<(), PixlError> {
    for round in 0..iterations {
        cancel.check("retouch")?;
        search(
            level,
            nnf,
            dist,
            [seed, SEARCH, l, round as u64],
            r,
            ch,
            threads,
        );
        let weights = similarity_weights(level, dist, r, ch);
        vote(level, nnf, Some(&weights), r, ch, threads);
    }
    Ok(())
}

/// A tile's targets, and its slices of the field and the distances.
type TileWork<'a> = (Range<usize>, &'a mut [(u32, u32)], &'a mut [f32]);

/// One round of PatchMatch: propagation and random search, tile by tile.
fn search(
    level: &Level,
    nnf: &mut [(u32, u32)],
    dist: &mut [f32],
    key: [u64; 4],
    r: u32,
    ch: usize,
    threads: usize,
) {
    let old = nnf.to_vec();
    let forward = key[3].is_multiple_of(2);
    // Each tile's targets are contiguous: one slice of each per tile.
    let mut items: Vec<TileWork> = Vec::with_capacity(level.tiles.len());
    let (mut rest_n, mut rest_d) = (nnf, dist);
    for t in &level.tiles {
        let (n, tail_n) = std::mem::take(&mut rest_n).split_at_mut(t.len());
        let (d, tail_d) = std::mem::take(&mut rest_d).split_at_mut(t.len());
        items.push((t.clone(), n, d));
        rest_n = tail_n;
        rest_d = tail_d;
    }
    let run = |group: &mut [TileWork]| {
        for (range, n, d) in group.iter_mut() {
            search_tile(level, &old, range.clone(), n, d, forward, &key, r, ch);
        }
    };
    let workers = threads.clamp(1, items.len().max(1));
    if workers == 1 {
        run(&mut items);
        return;
    }
    let per = items.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let run = &run;
        let handles: Vec<_> = items
            .chunks_mut(per)
            .map(|group| scope.spawn(move || run(group)))
            .collect();
        for h in handles {
            if let Err(payload) = h.join() {
                std::panic::resume_unwind(payload);
            }
        }
    });
}

#[expect(clippy::too_many_arguments)]
fn search_tile(
    level: &Level,
    old: &[(u32, u32)],
    range: Range<usize>,
    nnf: &mut [(u32, u32)],
    dist: &mut [f32],
    forward: bool,
    key: &[u64; 4],
    r: u32,
    ch: usize,
) {
    let start = range.start;
    let order: Vec<usize> = if forward {
        range.collect()
    } else {
        range.rev().collect()
    };
    let steps: [(i64, i64); 2] = if forward {
        [(-1, 0), (0, -1)]
    } else {
        [(1, 0), (0, 1)]
    };
    let radius0 = level.w.max(level.h) as f64;
    let (lo_x, hi_x) = (r as i64, (level.w - 1 - r) as i64);
    let (lo_y, hi_y) = (r as i64, (level.h - 1 - r) as i64);
    for i in order {
        let p = level.targets[i];
        let mut best = nnf[i - start];
        let mut bd = level.distance(p, best, f32::INFINITY, r, ch);
        let try_source = |x: i64, y: i64, best: &mut (u32, u32), bd: &mut f32| {
            if (x, y) != (best.0 as i64, best.1 as i64) && level.source(x, y, r) {
                let q = (x as u32, y as u32);
                let d = level.distance(p, q, *bd, r, ch);
                if d < *bd {
                    *best = q;
                    *bd = d;
                }
            }
        };
        for (dx, dy) in steps {
            if let Some(j) = level.target_at(p.0 as i64 + dx, p.1 as i64 + dy) {
                let q = if (start..start + nnf.len()).contains(&j) {
                    nnf[j - start]
                } else {
                    old[j]
                };
                try_source(q.0 as i64 - dx, q.1 as i64 - dy, &mut best, &mut bd);
            }
        }
        let mut radius = radius0;
        let mut k = 0u64;
        let stream = [key[0], key[1], key[2], key[3], p.0 as u64, p.1 as u64];
        while radius >= 1.0 {
            let h = hash(&stream, k);
            let x = (best.0 as i64 + (unit(h) * radius).round() as i64).clamp(lo_x, hi_x);
            let y = (best.1 as i64 + (unit(mix(h)) * radius).round() as i64).clamp(lo_y, hi_y);
            try_source(x, y, &mut best, &mut bd);
            radius /= 2.0;
            k += 1;
        }
        nnf[i - start] = best;
        dist[i - start] = bd;
    }
}

/// Each target's weight in the vote: `exp(−d / 2σ²)`, `d` its patch's
/// squared difference per sample from its source, `σ²` the median of `d`
/// over the level's targets (all weights 1 when that is 0).
fn similarity_weights(level: &Level, dist: &[f32], r: u32, ch: usize) -> Vec<f64> {
    let per: Vec<f64> = level
        .targets
        .iter()
        .zip(dist)
        .map(|(&p, &d)| d as f64 / level.patch_samples(p, r, ch) as f64)
        .collect();
    let mut sorted = per.clone();
    sorted.sort_by(f64::total_cmp);
    let s2 = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
    per.iter()
        .map(|&d| {
            if s2 > 0.0 {
                (-d / (2.0 * s2)).exp()
            } else {
                1.0
            }
        })
        .collect()
}

/// Every hole pixel becomes the mean of what the target patches covering it
/// point to, weighted by `weights` (per target) or not at all.
fn vote(
    level: &mut Level,
    nnf: &[(u32, u32)],
    weights: Option<&[f64]>,
    r: u32,
    ch: usize,
    threads: usize,
) {
    let mut out = vec![0f32; level.holes.len() * ch];
    {
        let level = &*level;
        let w = level.w as usize;
        let r = r as i64;
        par::for_each_run(&mut out, ch, threads, |first, run| {
            for (k, v) in run.chunks_exact_mut(ch).enumerate() {
                let (x, y) = level.holes[first + k];
                let mut sum = [0f64; 4];
                let mut n = 0f64;
                for dy in -r..=r {
                    for dx in -r..=r {
                        if let Some(j) = level.target_at(x as i64 - dx, y as i64 - dy) {
                            let (sx, sy) = (nnf[j].0 as i64 + dx, nnf[j].1 as i64 + dy);
                            let i = (sy as usize * w + sx as usize) * ch;
                            let wt = weights.map_or(1.0, |ws| ws[j]);
                            for (c, s) in sum.iter_mut().enumerate().take(ch) {
                                *s += wt * level.img[i + c] as f64;
                            }
                            n += wt;
                        }
                    }
                }
                // Every hole pixel is its own target, so `n` is above 0
                // unless every weight underflowed; then the plain mean.
                if n > 0.0 {
                    for c in 0..ch {
                        v[c] = (sum[c] / n) as f32;
                    }
                } else {
                    let mut plain = [0f64; 4];
                    let mut m = 0u32;
                    for dy in -r..=r {
                        for dx in -r..=r {
                            if let Some(j) = level.target_at(x as i64 - dx, y as i64 - dy) {
                                let (sx, sy) = (nnf[j].0 as i64 + dx, nnf[j].1 as i64 + dy);
                                let i = (sy as usize * w + sx as usize) * ch;
                                for (c, s) in plain.iter_mut().enumerate().take(ch) {
                                    *s += level.img[i + c] as f64;
                                }
                                m += 1;
                            }
                        }
                    }
                    for c in 0..ch {
                        v[c] = (plain[c] / m.max(1) as f64) as f32;
                    }
                }
            }
        });
    }
    let w = level.w as usize;
    for (k, &(x, y)) in level.holes.iter().enumerate() {
        let i = (y as usize * w + x as usize) * ch;
        level.img[i..i + ch].copy_from_slice(&out[k * ch..(k + 1) * ch]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Vertical stripes 8 px dark, 8 px light, with a disc cut out.
    fn stripes(w: u32, h: u32) -> (Vec<f32>, Vec<(u32, u32)>, Vec<f32>) {
        let truth: Vec<f32> = (0..h)
            .flat_map(|_| (0..w).map(|x| if (x / 8).is_multiple_of(2) { 0.2 } else { 0.8 }))
            .collect();
        let mut holes = Vec::new();
        let mut img = truth.clone();
        for y in 0..h {
            for x in 0..w {
                if (x as f64 + 0.5 - 60.0).hypot(y as f64 + 0.5 - 50.0) < 14.0 {
                    holes.push((x, y));
                    img[(y * w + x) as usize] = 0.5;
                }
            }
        }
        (img, holes, truth)
    }

    #[test]
    fn stripes_are_continued_through_the_hole() {
        let (w, h) = (128u32, 100u32);
        let (img, holes, truth) = stripes(w, h);
        let f = fill(
            img,
            (w, h),
            1,
            holes.clone(),
            7,
            5,
            1,
            "fill",
            None,
            4,
            Cancel::NONE,
        )
        .unwrap();
        let err: f64 = holes
            .iter()
            .zip(&f.values)
            .map(|(&(x, y), &v)| (v - truth[(y * w + x) as usize]).abs() as f64)
            .sum::<f64>()
            / holes.len() as f64;
        assert!(
            err < 0.02,
            "mean error {err} over {} px, {} levels",
            holes.len(),
            f.levels
        );
    }
}
