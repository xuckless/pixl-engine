//! Cutting an image into the windows a model can take, and blending the
//! answers back.
//!
//! The image is cut into **cores** that tile it exactly. Each core is sent to
//! the model inside a **window**: the core plus `overlap` pixels of context
//! on every side that has a neighbour, padded by edge replication to the
//! size the model takes (a multiple for a dynamic model, the exact shape for
//! a fixed one). The model's answer is cropped back to the window.
//!
//! Two neighbouring windows share `2 · overlap` pixels around the boundary
//! between their cores. Their answers are **cross-faded** over the middle
//! `overlap` of those, centred on the boundary: at output position `x` of
//! the fade the core on the right weighs `(x + ½) / (overlap·scale)` and the
//! core on the left the rest; outside the fade each core's own window alone
//! answers for it. So every answer that counts comes from at least
//! `overlap / 2` pixels inside its window — a model whose reach is no more
//! than that is exactly seamless — and the weights of every output pixel
//! sum to 1 (a product of two such partitions at a corner), so the answers
//! accumulate straight into the output: no weight plane and no division.
//! Image edges get no fade; there is nothing to blend with there. Windows
//! run in raster order and add in raster order, so the result does not
//! depend on any thread count.
//!
//! **A part of the output** ([`run_tiled_part`]) is made on the whole
//! image's grid: the cuts are the whole image's, only the windows whose
//! weight reaches the part run (fed the whole image's pixels, so each
//! answers exactly as in a whole run), and they add in the same raster
//! order. A window left out would only have added zeros there, so every
//! sample of the part is the whole run's, bit for bit — which is what lets a
//! region render run a model over a fraction of the frame.

use crate::ai::ModelInput;
use crate::cancel::Cancel;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;

/// Something that turns one RGB tile into another, `scale` times the size:
/// a model, or a stand-in for one in a test.
pub trait TileModel {
    /// Output pixels per input pixel along each axis: 1 for a restorer.
    fn scale(&self) -> u32;

    /// Samples per pixel, in and out: 3 for an RGB model (the default), 4
    /// for a RAW denoiser's packed Bayer planes.
    fn channels(&self) -> usize {
        3
    }

    /// Samples per pixel of the answer, where a model answers fewer planes
    /// than it reads (a learned demosaic told the noise reads four and
    /// answers RGB): [`channels`](Self::channels) otherwise.
    fn out_channels(&self) -> usize {
        self.channels()
    }

    /// Run one tile: interleaved `f32` samples (RGB in `0..=1` for an image
    /// model), `width × height` pixels, returning `(width × scale) ×
    /// (height × scale)` in the same layout.
    fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError>;
}

/// One axis cut into cores and windows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cut {
    core: (usize, usize),
    window: (usize, usize),
    /// Whether a core lies before / after this one on the axis: where the
    /// cross-fades are.
    before: bool,
    after: bool,
}

/// Cut `n` samples into cores of `core` (the last shorter) with `overlap`
/// of context each side — or one window over everything when `n` fits in
/// `whole`.
fn cuts(n: usize, core: usize, overlap: usize, whole: usize) -> Vec<Cut> {
    if n <= whole {
        return vec![Cut {
            core: (0, n),
            window: (0, n),
            before: false,
            after: false,
        }];
    }
    let mut out = Vec::with_capacity(n.div_ceil(core));
    let mut start = 0;
    while start < n {
        let end = (start + core).min(n);
        out.push(Cut {
            core: (start, end),
            window: (start.saturating_sub(overlap), (end + overlap).min(n)),
            before: start > 0,
            after: end < n,
        });
        start = end;
    }
    out
}

/// The weight of output sample `x` (window-relative) for a window cut `c`,
/// at `scale`: 1 inside the core, a linear fade across the `overlap` pixels
/// centred on each boundary with a neighbour (the neighbour's weight being
/// exactly the complement), 0 in the context beyond the fade.
fn weight(x: usize, c: &Cut, overlap: usize, scale: usize) -> f32 {
    let abs = c.window.0 * scale + x;
    let span = (overlap * scale) as f32;
    if c.before {
        let from = (c.core.0 - overlap / 2) * scale;
        let to = from + overlap * scale;
        if abs < from {
            return 0.0;
        }
        if abs < to {
            return ((abs - from) as f32 + 0.5) / span;
        }
    }
    if c.after {
        let from = (c.core.1 - overlap / 2) * scale;
        let to = from + overlap * scale;
        if abs >= to {
            return 0.0;
        }
        if abs >= from {
            return 1.0 - ((abs - from) as f32 + 0.5) / span;
        }
    }
    1.0
}

/// Where an output sample's weight can be non-zero for a window cut `c`, in
/// output samples along the axis: `[lo, hi)`, the window less the context
/// beyond each fade (see [`weight`]).
fn reach(c: &Cut, overlap: usize, scale: usize) -> (usize, usize) {
    let lo = if c.before {
        (c.core.0 - overlap / 2) * scale
    } else {
        c.window.0 * scale
    };
    let hi = if c.after {
        (c.core.1 - overlap / 2 + overlap) * scale
    } else {
        c.window.1 * scale
    };
    (lo.max(c.window.0 * scale), hi.min(c.window.1 * scale))
}

/// The whole image's cuts, the context, and the padding, for a `w × h`
/// image as `input` says the model takes it.
fn layout(w: usize, h: usize, input: &ModelInput) -> (Vec<Cut>, Vec<Cut>, usize, Pad) {
    match *input {
        ModelInput::Dynamic {
            tile,
            overlap,
            multiple,
        } => {
            let (t, o) = (tile as usize, overlap as usize);
            (
                cuts(w, t, o, t),
                cuts(h, t, o, t),
                o,
                Pad::Multiple(multiple.max(1) as usize),
            )
        }
        ModelInput::Fixed {
            width: fw,
            height: fh,
            overlap,
        } => {
            let (fw, fh, o) = (fw as usize, fh as usize, overlap as usize);
            (
                cuts(w, fw - 2 * o, o, fw),
                cuts(h, fh - 2 * o, o, fh),
                o,
                Pad::Exact(fw, fh),
            )
        }
    }
}

/// The cuts of one axis whose weight reaches output samples `[a, b)`.
fn reaching(cuts: &[Cut], overlap: usize, scale: usize, (a, b): (usize, usize)) -> Vec<Cut> {
    cuts.iter()
        .filter(|c| {
            let (lo, hi) = reach(c, overlap, scale);
            lo < b && a < hi
        })
        .copied()
        .collect()
}

/// The rectangle of a `width × height` input that a tiled run at `scale`
/// reads to make `want` of its output: every window whose weight reaches
/// `want`, on the whole image's grid. What the step before must hand over.
pub(crate) fn tiled_reads(
    (width, height): (u32, u32),
    input: &ModelInput,
    scale: u32,
    want: MaskBounds,
) -> MaskBounds {
    let (w, h, s) = (width as usize, height as usize, scale.max(1) as usize);
    let (xcuts, ycuts, overlap, _) = layout(w, h, input);
    let span = |cuts: &[Cut], a: u32, len: u32| {
        let picked = reaching(cuts, overlap, s, (a as usize, (a + len) as usize));
        let lo = picked.iter().map(|c| c.window.0).min().unwrap_or(0);
        let hi = picked.iter().map(|c| c.window.1).max().unwrap_or(0);
        (lo as u32, hi.saturating_sub(lo) as u32)
    };
    let (x, rw) = span(&xcuts, want.x, want.width);
    let (y, rh) = span(&ycuts, want.y, want.height);
    MaskBounds {
        x,
        y,
        width: rw,
        height: rh,
    }
}

/// The passes [`run_tiled_part`] makes for `want` of a `width × height`
/// input at scale 1: the windows of the whole image's grid that reach it.
pub(crate) fn tiled_passes(
    (width, height): (u32, u32),
    input: &ModelInput,
    want: MaskBounds,
) -> u32 {
    tiles_of((width, height), input, 1, want) as u32
}

/// How many windows a tiled run of a `width × height` input at `scale`
/// runs to make `want` of its output ([`run_tiled_part`]'s passes): what a
/// caller that plans several runs at once adds to a token's progress before
/// the first, handing each run a [`Cancel::planned`] view.
pub(crate) fn tiles_of(
    (width, height): (u32, u32),
    input: &ModelInput,
    scale: u32,
    want: MaskBounds,
) -> u64 {
    let (w, h, s) = (width as usize, height as usize, scale.max(1) as usize);
    let (xcuts, ycuts, overlap, _) = layout(w, h, input);
    let across = reaching(
        &xcuts,
        overlap,
        s,
        (want.x as usize, (want.x + want.width) as usize),
    );
    let down = reaching(
        &ycuts,
        overlap,
        s,
        (want.y as usize, (want.y + want.height) as usize),
    );
    (across.len() * down.len()) as u64
}

/// What part of a tiled run to make: the input buffer is `placed` of the
/// whole `full` input, and the answer is `want` of the whole output (`scale
/// ×` the input). `placed` must hold [`tiled_reads`] of `want`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TilePart {
    pub full: (u32, u32),
    pub placed: MaskBounds,
    pub want: MaskBounds,
}

/// As [`run_tiled`], looking at a cancel token before each window: a
/// cancelled run stops between two model passes with `Cancelled { stage }`.
pub(crate) fn run_tiled_with(
    model: &mut dyn TileModel,
    rgb: &[f32],
    width: u32,
    height: u32,
    input: &ModelInput,
    scale_field: &str,
    run: (Cancel, &str),
) -> Result<(Vec<f32>, u32), PixlError> {
    let s = model.scale();
    let whole = MaskBounds {
        x: 0,
        y: 0,
        width,
        height,
    };
    let part = TilePart {
        full: (width, height),
        placed: whole,
        want: MaskBounds {
            x: 0,
            y: 0,
            width: width * s,
            height: height * s,
        },
    };
    run_tiled_part(model, rgb, part, input, scale_field, run)
}

/// As [`run_tiled_with`], for `part.want` of the output only: the whole
/// image's cuts, only the windows that reach `want`, each fed its pixels
/// from `rgb` (which is `part.placed` of the input), adding in the whole
/// run's order. Returns `want`'s samples and the passes made.
pub(crate) fn run_tiled_part(
    model: &mut dyn TileModel,
    rgb: &[f32],
    part: TilePart,
    input: &ModelInput,
    scale_field: &str,
    (cancel, stage): (Cancel, &str),
) -> Result<(Vec<f32>, u32), PixlError> {
    let (w, h) = (part.full.0 as usize, part.full.1 as usize);
    let (px, py, pw, ph) = (
        part.placed.x as usize,
        part.placed.y as usize,
        part.placed.width as usize,
        part.placed.height as usize,
    );
    let s = model.scale() as usize;
    let ch = model.channels();
    if rgb.len() != pw * ph * ch {
        return Err(PixlError::Model {
            stage: "tile".into(),
            detail: format!(
                "expected {} samples for a {pw}x{ph} image of {ch} channels, got {}",
                pw * ph * ch,
                rgb.len()
            ),
        });
    }
    if s == 0 || w == 0 || h == 0 {
        return Err(PixlError::Model {
            stage: "tile".into(),
            detail: format!("cannot run a {w}x{h} image at ×{s}"),
        });
    }
    // Per axis: the core size, the context, the largest image that goes in
    // one window, and how a window is padded — the whole image's.
    let (xcuts, ycuts, overlap, pad) = layout(w, h, input);
    let (wx, wy, ww, wh) = (
        part.want.x as usize,
        part.want.y as usize,
        part.want.width as usize,
        part.want.height as usize,
    );
    let xcuts = reaching(&xcuts, overlap, s, (wx, wx + ww));
    let ycuts = reaching(&ycuts, overlap, s, (wy, wy + wh));
    // Every window is one step of the token's progress (a caller that
    // planned them already hands a `planned` view: `tiles_of`).
    cancel.plan((xcuts.len() * ycuts.len()) as u64);

    // The answer's samples per pixel.
    let och = model.out_channels();
    let mut out = vec![0f32; ww * wh * och];
    let mut passes = 0u32;
    for cy in &ycuts {
        for cx in &xcuts {
            cancel.check(stage)?;
            let (x0, x1) = cx.window;
            let (y0, y1) = cy.window;
            if x0 < px || y0 < py || x1 > px + pw || y1 > py + ph {
                return Err(PixlError::Model {
                    stage: "tile".into(),
                    detail: format!(
                        "window {x0}..{x1} × {y0}..{y1} lies outside the {pw}x{ph} input at {px},{py}"
                    ),
                });
            }
            let (tw, th) = (x1 - x0, y1 - y0);
            let mut buf = Vec::with_capacity(tw * th * ch);
            for y in y0..y1 {
                let row = (y - py) * pw;
                buf.extend_from_slice(&rgb[(row + x0 - px) * ch..(row + x1 - px) * ch]);
            }
            let result = run_padded(model, &buf, tw, th, s, pad, scale_field)?;
            passes += 1;
            cancel.step();
            let otw = tw * s;
            // The output samples of this window that `want` holds.
            let (ox0, ox1) = ((wx.max(x0 * s)) - x0 * s, (wx + ww).min(x1 * s) - x0 * s);
            let (oy0, oy1) = ((wy.max(y0 * s)) - y0 * s, (wy + wh).min(y1 * s) - y0 * s);
            // Where this window's first wanted sample lands in `want`:
            // recombined from the offsets (`x0 * s - wx` underflows when
            // the window starts left of `want` — in release the wraps
            // cancelled and the index was accidentally right; in an
            // overflow-checked build it panicked on a valid region).
            for oy in oy0..oy1 {
                let wgt_y = weight(oy, cy, overlap, s);
                let dst_row = (y0 * s + oy - wy) * ww + wx.max(x0 * s) - wx;
                for ox in ox0..ox1 {
                    let wgt = wgt_y * weight(ox, cx, overlap, s);
                    let dst = (dst_row + (ox - ox0)) * och;
                    let src = (oy * otw + ox) * och;
                    for k in 0..och {
                        out[dst + k] += wgt * result[src + k];
                    }
                }
            }
        }
    }
    Ok((out, passes))
}

/// How a window is padded before the model sees it.
#[derive(Debug, Clone, Copy)]
enum Pad {
    /// Up to the next multiple on each axis.
    Multiple(usize),
    /// To exactly this size.
    Exact(usize, usize),
}

/// Run one window through the model with its dimensions padded as `pad`
/// says by replicating the last column and row, and the output cropped back
/// to exactly `w × s` by `h × s`. The model's output size is checked either
/// way.
fn run_padded(
    model: &mut dyn TileModel,
    rgb: &[f32],
    w: usize,
    h: usize,
    s: usize,
    pad: Pad,
    scale_field: &str,
) -> Result<Vec<f32>, PixlError> {
    let (ch, och) = (model.channels(), model.out_channels());
    let (pw, ph) = match pad {
        Pad::Multiple(m) => (w.div_ceil(m) * m, h.div_ceil(m) * m),
        Pad::Exact(fw, fh) => (fw, fh),
    };
    if (pw, ph) == (w, h) {
        let out = model.run(rgb, w as u32, h as u32)?;
        check_output(&out, (w, h, och), s, scale_field)?;
        return Ok(out);
    }
    let mut padded = Vec::with_capacity(pw * ph * ch);
    for y in 0..ph {
        let sy = y.min(h - 1);
        let row = &rgb[sy * w * ch..(sy + 1) * w * ch];
        padded.extend_from_slice(row);
        let last = &row[(w - 1) * ch..];
        for _ in w..pw {
            padded.extend_from_slice(last);
        }
    }
    let out = model.run(&padded, pw as u32, ph as u32)?;
    check_output(&out, (pw, ph, och), s, scale_field)?;
    let (ow, oh, opw) = (w * s, h * s, pw * s);
    let mut cropped = Vec::with_capacity(ow * oh * och);
    for y in 0..oh {
        cropped.extend_from_slice(&out[y * opw * och..(y * opw + ow) * och]);
    }
    Ok(cropped)
}

/// A model that does not produce exactly `scale ×` its input is either the
/// wrong model or declared with the wrong factor; both are the caller's to
/// fix.
fn check_output(
    out: &[f32],
    (w, h, ch): (usize, usize, usize),
    s: usize,
    scale_field: &str,
) -> Result<(), PixlError> {
    let expected = w * h * s * s * ch;
    if out.len() != expected {
        let produced = ((out.len() / ch) as f64 / (w * h) as f64).sqrt();
        return Err(PixlError::invalid(
            scale_field,
            format!(
                "the model turned a {w}x{h} tile into {} samples, a factor of about ×{produced:.2}, not the declared ×{s}",
                out.len()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ×`s` nearest-neighbour "model": every output pixel is exactly one
    /// input pixel, so any blending error shows up as a value that exists
    /// nowhere in the input.
    struct Nearest(u32);

    impl TileModel for Nearest {
        fn scale(&self) -> u32 {
            self.0
        }
        fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
            let (w, h, s) = (width as usize, height as usize, self.0 as usize);
            let mut out = Vec::with_capacity(w * h * s * s * 3);
            for y in 0..h * s {
                for x in 0..w * s {
                    let src = ((y / s) * w + x / s) * 3;
                    out.extend_from_slice(&rgb[src..src + 3]);
                }
            }
            Ok(out)
        }
    }

    /// A model whose answer depends on where in its tile a pixel sits and on
    /// its neighbours: a 3 × 3 box mean, plus a term in the position within
    /// the tile, at ×`s` nearest. So a window that was cut differently, or
    /// fed other pixels, answers differently.
    struct Neighbourly(u32);

    impl TileModel for Neighbourly {
        fn scale(&self) -> u32 {
            self.0
        }
        fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
            let (w, h) = (width as usize, height as usize);
            let mut mean = vec![0f32; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        let (mut sum, mut n) = (0f32, 0f32);
                        for yy in y.saturating_sub(1)..(y + 2).min(h) {
                            for xx in x.saturating_sub(1)..(x + 2).min(w) {
                                sum += rgb[(yy * w + xx) * 3 + c];
                                n += 1.0;
                            }
                        }
                        mean[(y * w + x) * 3 + c] = sum / n + 0.001 * (x + 2 * y) as f32;
                    }
                }
            }
            Nearest(self.0).run(&mean, width, height)
        }
    }

    /// Reads four planes and answers three (a learned demosaic told the
    /// noise): the first three planes' sum, the fourth, and the fourth's
    /// 3 × 3 mean with a term in the position within the tile.
    struct FourToThree;

    impl TileModel for FourToThree {
        fn scale(&self) -> u32 {
            1
        }
        fn channels(&self) -> usize {
            4
        }
        fn out_channels(&self) -> usize {
            3
        }
        fn run(&mut self, px: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
            let (w, h) = (width as usize, height as usize);
            let mut out = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                for x in 0..w {
                    let p = &px[(y * w + x) * 4..(y * w + x) * 4 + 4];
                    let (mut sum, mut n) = (0f32, 0f32);
                    for yy in y.saturating_sub(1)..(y + 2).min(h) {
                        for xx in x.saturating_sub(1)..(x + 2).min(w) {
                            sum += px[(yy * w + xx) * 4 + 3];
                            n += 1.0;
                        }
                    }
                    out.extend_from_slice(&[
                        p[0] + p[1] + p[2],
                        p[3],
                        sum / n + 0.001 * (x + 2 * y) as f32,
                    ]);
                }
            }
            Ok(out)
        }
    }

    /// Declares ×2 but produces ×3.
    struct Liar;

    impl TileModel for Liar {
        fn scale(&self) -> u32 {
            2
        }
        fn run(&mut self, _: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
            Ok(vec![0.5; (width * height * 9 * 3) as usize])
        }
    }

    /// Takes exactly `size × size` and refuses anything else, as a
    /// fixed-shape export does; nearest ×`s` otherwise.
    struct FixedOnly {
        size: u32,
        scale: u32,
        calls: u32,
    }

    impl TileModel for FixedOnly {
        fn scale(&self) -> u32 {
            self.scale
        }
        fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
            if (width, height) != (self.size, self.size) {
                return Err(PixlError::Model {
                    stage: "run".into(),
                    detail: format!("fixed at {0}x{0}, given {width}x{height}", self.size),
                });
            }
            self.calls += 1;
            Nearest(self.scale).run(rgb, width, height)
        }
    }

    /// Refuses odd dimensions, as a pixel-unshuffle model does.
    struct EvenOnly2;

    impl TileModel for EvenOnly2 {
        fn scale(&self) -> u32 {
            2
        }
        fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
            if width % 2 == 1 || height % 2 == 1 {
                return Err(PixlError::Model {
                    stage: "run".into(),
                    detail: format!("cannot reshape {width}x{height}"),
                });
            }
            Nearest(2).run(rgb, width, height)
        }
    }

    /// A 3×3 box blur at ×1: a model whose answer depends on its
    /// neighbours, so a missing context shows.
    struct Blur;

    impl TileModel for Blur {
        fn scale(&self) -> u32 {
            1
        }
        fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
            let (w, h) = (width as usize, height as usize);
            let mut out = vec![0f32; w * h * 3];
            for y in 0..h {
                for x in 0..w {
                    for c in 0..3 {
                        let mut s = 0f32;
                        for dy in -1i64..=1 {
                            for dx in -1i64..=1 {
                                let sy = (y as i64 + dy).clamp(0, h as i64 - 1) as usize;
                                let sx = (x as i64 + dx).clamp(0, w as i64 - 1) as usize;
                                s += rgb[(sy * w + sx) * 3 + c];
                            }
                        }
                        out[(y * w + x) * 3 + c] = s / 9.0;
                    }
                }
            }
            Ok(out)
        }
    }

    fn gradient(w: usize, h: usize) -> Vec<f32> {
        let mut v = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                v.extend_from_slice(&[
                    x as f32 / w as f32,
                    y as f32 / h as f32,
                    ((x * 7 + y * 13) % 17) as f32 / 17.0,
                ]);
            }
        }
        v
    }

    fn dynamic(tile: u32, overlap: u32, multiple: u32) -> ModelInput {
        ModelInput::Dynamic {
            tile,
            overlap,
            multiple,
        }
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!((x - y).abs() <= tol, "sample {i}: {x} vs {y}");
        }
    }

    #[test]
    fn cuts_cover_the_axis_exactly_once() {
        for (n, core, overlap, whole) in [
            (37, 10, 3, 10),
            (150, 48, 8, 64),
            (64, 48, 8, 64),
            (5, 48, 8, 64),
        ] {
            let c = cuts(n, core, overlap, whole);
            assert_eq!(c.first().unwrap().core.0, 0);
            assert_eq!(c.last().unwrap().core.1, n);
            for pair in c.windows(2) {
                assert_eq!(pair[0].core.1, pair[1].core.0);
            }
            for cut in &c {
                assert!(cut.window.1 - cut.window.0 <= whole.max(core + 2 * overlap));
            }
        }
    }

    /// Counts its runs into a token's progress as the tiler does, and checks
    /// that the token's `done` matches what it has run when it is called.
    struct Counting<'t> {
        token: &'t std::sync::Arc<crate::cancel::CancelToken>,
        runs: u64,
        base: u64,
    }

    impl TileModel for Counting<'_> {
        fn scale(&self) -> u32 {
            1
        }
        fn run(&mut self, rgb: &[f32], _: u32, _: u32) -> Result<Vec<f32>, PixlError> {
            assert_eq!(self.token.progress().done, self.base + self.runs);
            self.runs += 1;
            Ok(rgb.to_vec())
        }
    }

    #[test]
    fn a_cancel_between_windows_stops_the_run_and_counts_what_ran() {
        use crate::cancel::CancelToken;
        /// Cancels its token on its third window.
        struct CancelsOnThird<'t>(&'t CancelToken, u32);
        impl TileModel for CancelsOnThird<'_> {
            fn scale(&self) -> u32 {
                1
            }
            fn run(&mut self, rgb: &[f32], _: u32, _: u32) -> Result<Vec<f32>, PixlError> {
                self.1 += 1;
                if self.1 == 3 {
                    self.0.cancel();
                }
                Ok(rgb.to_vec())
            }
        }
        let token = CancelToken::new();
        let img = gradient(90, 70);
        let err = run_tiled_with(
            &mut CancelsOnThird(&token, 0),
            &img,
            90,
            70,
            &dynamic(16, 2, 1),
            "s",
            (Cancel::of(Some(&token)), "enhance"),
        )
        .unwrap_err();
        assert!(matches!(err, PixlError::Cancelled { ref stage } if stage == "enhance"));
        let p = token.progress();
        assert_eq!(p.done, 3);
        assert!(p.total > 3);
    }

    /// [`run_tiled_with`] with nothing to cancel it.
    fn run_tiled(
        model: &mut dyn TileModel,
        rgb: &[f32],
        width: u32,
        height: u32,
        input: &ModelInput,
        scale_field: &str,
    ) -> Result<(Vec<f32>, u32), PixlError> {
        run_tiled_with(
            model,
            rgb,
            width,
            height,
            input,
            scale_field,
            (Cancel::NONE, "tile"),
        )
    }

    #[test]
    fn tiling_reproduces_the_single_pass_result() {
        let img = gradient(37, 23);
        let (whole, passes) =
            run_tiled(&mut Nearest(2), &img, 37, 23, &dynamic(64, 4, 1), "m").unwrap();
        assert_eq!(passes, 1);
        let (tiled, passes) =
            run_tiled(&mut Nearest(2), &img, 37, 23, &dynamic(10, 3, 1), "m").unwrap();
        assert_eq!(passes, 4 * 3, "ceil(37/10) × ceil(23/10) tiles");
        close(&whole, &tiled, 1e-6);
        let (x4, _) = run_tiled(&mut Nearest(4), &img, 37, 23, &dynamic(12, 2, 1), "m").unwrap();
        let (x4_whole, _) =
            run_tiled(&mut Nearest(4), &img, 37, 23, &dynamic(64, 0, 1), "m").unwrap();
        close(&x4, &x4_whole, 1e-6);
    }

    #[test]
    fn a_fixed_shape_model_sees_only_its_own_shape() {
        let (w, h) = (150usize, 97usize);
        let img = gradient(w, h);
        let mut model = FixedOnly {
            size: 64,
            scale: 2,
            calls: 0,
        };
        let input = ModelInput::Fixed {
            width: 64,
            height: 64,
            overlap: 8,
        };
        let (out, passes) = run_tiled(&mut model, &img, w as u32, h as u32, &input, "m").unwrap();
        // Cores of 64 − 16 = 48: ceil(150/48) × ceil(97/48).
        assert_eq!((passes, model.calls), (4 * 3, 12));
        let (reference, _) = run_tiled(
            &mut Nearest(2),
            &img,
            w as u32,
            h as u32,
            &dynamic(512, 0, 1),
            "m",
        )
        .unwrap();
        close(&out, &reference, 1e-6);

        // An image smaller than the model's shape is one padded window.
        let small = gradient(20, 9);
        let mut model = FixedOnly {
            size: 64,
            scale: 2,
            calls: 0,
        };
        let (out, passes) = run_tiled(&mut model, &small, 20, 9, &input, "m").unwrap();
        assert_eq!(passes, 1);
        let (reference, _) =
            run_tiled(&mut Nearest(2), &small, 20, 9, &dynamic(64, 0, 1), "m").unwrap();
        close(&out, &reference, 1e-6);
    }

    #[test]
    fn padding_to_the_models_input_multiple_hides_odd_tiles_from_it() {
        let img = gradient(37, 23);
        assert!(run_tiled(&mut EvenOnly2, &img, 37, 23, &dynamic(10, 3, 1), "m").is_err());
        let (padded, _) = run_tiled(&mut EvenOnly2, &img, 37, 23, &dynamic(10, 3, 2), "m").unwrap();
        let (reference, _) =
            run_tiled(&mut Nearest(2), &img, 37, 23, &dynamic(10, 3, 1), "m").unwrap();
        close(&padded, &reference, 1e-5);
    }

    #[test]
    fn a_part_of_a_tiled_run_is_the_whole_run_cut_bit_for_bit() {
        let (w, h) = (157u32, 93u32);
        let rgb: Vec<f32> = (0..w * h * 3)
            .map(|i| ((i.wrapping_mul(2654435761)) % 1000) as f32 / 1000.0)
            .collect();
        let inputs = [
            ModelInput::Dynamic {
                tile: 40,
                overlap: 8,
                multiple: 4,
            },
            ModelInput::Fixed {
                width: 32,
                height: 32,
                overlap: 6,
            },
        ];
        for input in inputs {
            for s in [1u32, 2] {
                let (whole, _) = run_tiled(&mut Neighbourly(s), &rgb, w, h, &input, "s").unwrap();
                let (ow, oh) = (w * s, h * s);
                for want in [
                    MaskBounds {
                        x: 0,
                        y: 0,
                        width: 30,
                        height: 20,
                    },
                    MaskBounds {
                        x: 41 * s,
                        y: 17 * s,
                        width: 50,
                        height: 33,
                    },
                    MaskBounds {
                        x: ow - 25,
                        y: oh - 40,
                        width: 25,
                        height: 40,
                    },
                ] {
                    // Hand over exactly what the part reads, cut from the input.
                    let placed = tiled_reads((w, h), &input, s, want);
                    let mut part_in = Vec::new();
                    for y in placed.y..placed.y + placed.height {
                        let row = (y * w + placed.x) as usize * 3;
                        part_in.extend_from_slice(&rgb[row..row + placed.width as usize * 3]);
                    }
                    let part = TilePart {
                        full: (w, h),
                        placed,
                        want,
                    };
                    let (got, passes) = run_tiled_part(
                        &mut Neighbourly(s),
                        &part_in,
                        part,
                        &input,
                        "s",
                        (Cancel::NONE, ""),
                    )
                    .unwrap();
                    for y in 0..want.height {
                        for x in 0..want.width {
                            for c in 0..3 {
                                let a = got[((y * want.width + x) * 3 + c) as usize];
                                let b = whole[(((want.y + y) * ow + want.x + x) * 3 + c) as usize];
                                assert_eq!(
                                    a.to_bits(),
                                    b.to_bits(),
                                    "{input:?} ×{s}, want {want:?}: ({x}, {y}, {c})"
                                );
                            }
                        }
                    }
                    assert!(passes >= 1);
                }
            }
        }
    }

    /// A model that answers fewer planes than it reads is tiled like any
    /// other: the answer holds `out_channels` a pixel, a window padded to a
    /// multiple is cropped back in them, and a part is the whole run, cut.
    #[test]
    fn a_model_that_answers_fewer_planes_than_it_reads_is_tiled_the_same() {
        let (w, h) = (101u32, 67u32);
        let px: Vec<f32> = (0..w * h * 4)
            .map(|i| ((i.wrapping_mul(2654435761)) % 1000) as f32 / 1000.0)
            .collect();
        let input = ModelInput::Dynamic {
            tile: 40,
            overlap: 8,
            multiple: 16,
        };
        let (whole, passes) = run_tiled(&mut FourToThree, &px, w, h, &input, "s").unwrap();
        assert_eq!(whole.len(), (w * h * 3) as usize);
        assert!(passes > 1);
        // Away from the cross-fades each answer is one window's own: the
        // planes' sum and the fourth plane, exactly.
        for (i, p) in px.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (i as u32 % w, i as u32 / w);
            if x % 40 >= 4 && x % 40 < 36 && y % 40 >= 4 && y % 40 < 36 {
                assert_eq!(whole[i * 3], p[0] + p[1] + p[2], "({x}, {y})");
                assert_eq!(whole[i * 3 + 1], p[3], "({x}, {y})");
            }
        }
        let want = MaskBounds {
            x: 33,
            y: 21,
            width: 50,
            height: 30,
        };
        let placed = tiled_reads((w, h), &input, 1, want);
        let mut part_in = Vec::new();
        for y in placed.y..placed.y + placed.height {
            let row = (y * w + placed.x) as usize * 4;
            part_in.extend_from_slice(&px[row..row + placed.width as usize * 4]);
        }
        let part = TilePart {
            full: (w, h),
            placed,
            want,
        };
        let (got, _) = run_tiled_part(
            &mut FourToThree,
            &part_in,
            part,
            &input,
            "s",
            (Cancel::NONE, ""),
        )
        .unwrap();
        for y in 0..want.height {
            let at = (((want.y + y) * w + want.x) * 3) as usize;
            let row = &got[(y * want.width * 3) as usize..((y + 1) * want.width * 3) as usize];
            assert!(
                row.iter()
                    .zip(&whole[at..at + row.len()])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "row {y} of the part is not the whole run's"
            );
        }
    }

    #[test]
    fn the_cross_fade_weights_sum_to_one_everywhere() {
        // A flat image through a pointwise model comes back flat only if
        // every output pixel's weights sum to one: a gap or a double count
        // shows as a different value.
        for (w, h, input) in [
            (33, 17, dynamic(8, 2, 1)),
            (100, 41, dynamic(32, 15, 1)),
            (
                150,
                97,
                ModelInput::Fixed {
                    width: 64,
                    height: 64,
                    overlap: 8,
                },
            ),
            (
                9,
                70,
                ModelInput::Fixed {
                    width: 16,
                    height: 16,
                    overlap: 4,
                },
            ),
        ] {
            let img = vec![0.25f32; w * h * 3];
            let (out, _) =
                run_tiled(&mut Nearest(3), &img, w as u32, h as u32, &input, "m").unwrap();
            assert!(out.iter().all(|v| (v - 0.25).abs() < 1e-6), "{input:?}");
        }
    }

    #[test]
    fn context_makes_a_neighbourhood_model_seamless() {
        let img = gradient(90, 70);
        let (whole, _) = run_tiled(&mut Blur, &img, 90, 70, &dynamic(128, 0, 1), "m").unwrap();
        // With no context each tile blurs against replicated edges: seams.
        let (bare, _) = run_tiled(&mut Blur, &img, 90, 70, &dynamic(32, 0, 1), "m").unwrap();
        // With two pixels of context for a one-pixel reach, the fade
        // happens where both tiles saw their neighbours.
        let (faded, _) = run_tiled(&mut Blur, &img, 90, 70, &dynamic(32, 2, 1), "m").unwrap();
        let worst = |a: &[f32]| {
            a.iter()
                .zip(&whole)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        assert!(worst(&bare) > 1e-3, "no context must show");
        assert!(worst(&faded) < 1e-5, "{}", worst(&faded));
    }

    #[test]
    fn a_model_that_does_not_match_its_declared_scale_is_refused_by_name() {
        let img = vec![0.5f32; 16 * 16 * 3];
        let err = run_tiled(
            &mut Liar,
            &img,
            16,
            16,
            &dynamic(64, 4, 1),
            "upscaler.scale",
        )
        .unwrap_err();
        assert!(
            matches!(err, PixlError::InvalidRequest { ref field, .. } if field == "upscaler.scale"),
            "got {err:?}"
        );
    }

    #[test]
    fn every_window_is_one_step_of_the_tokens_progress_and_counting_changes_no_sample() {
        use crate::cancel::{CancelToken, Progress};
        let (w, h) = (157u32, 93u32);
        let rgb: Vec<f32> = (0..w * h * 3)
            .map(|i| ((i.wrapping_mul(2654435761)) % 1000) as f32 / 1000.0)
            .collect();
        for input in [
            dynamic(40, 8, 4),
            ModelInput::Fixed {
                width: 32,
                height: 32,
                overlap: 6,
            },
        ] {
            let token = CancelToken::new();
            let (counted, passes) = run_tiled_with(
                &mut Neighbourly(1),
                &rgb,
                w,
                h,
                &input,
                "s",
                (Cancel::of(Some(&token)), "enhance"),
            )
            .unwrap();
            let (bare, _) = run_tiled(&mut Neighbourly(1), &rgb, w, h, &input, "s").unwrap();
            assert!(
                counted
                    .iter()
                    .zip(&bare)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            let whole = MaskBounds {
                x: 0,
                y: 0,
                width: w,
                height: h,
            };
            assert_eq!(tiles_of((w, h), &input, 1, whole), u64::from(passes));
            assert_eq!(
                token.progress(),
                Progress {
                    done: u64::from(passes),
                    total: u64::from(passes)
                }
            );
            // A part plans only its own windows, as `tiles_of` counts them.
            let want = MaskBounds {
                x: 41,
                y: 17,
                width: 50,
                height: 33,
            };
            let placed = tiled_reads((w, h), &input, 1, want);
            let mut part_in = Vec::new();
            for y in placed.y..placed.y + placed.height {
                let row = (y * w + placed.x) as usize * 3;
                part_in.extend_from_slice(&rgb[row..row + placed.width as usize * 3]);
            }
            let before = token.progress().done;
            let mut model = Counting {
                token: &token,
                runs: 0,
                base: before,
            };
            let (_, part_passes) = run_tiled_part(
                &mut model,
                &part_in,
                TilePart {
                    full: (w, h),
                    placed,
                    want,
                },
                &input,
                "s",
                (Cancel::of(Some(&token)), "enhance"),
            )
            .unwrap();
            assert_eq!(tiles_of((w, h), &input, 1, want), u64::from(part_passes));
            assert_eq!(token.progress().done, before + u64::from(part_passes));
            assert_eq!(token.progress().total, token.progress().done);
            // A planned view adds nothing to the total.
            let token = CancelToken::new();
            let c = Cancel::of(Some(&token));
            c.plan(tiles_of((w, h), &input, 1, whole));
            run_tiled_with(
                &mut Neighbourly(1),
                &rgb,
                w,
                h,
                &input,
                "s",
                (c.planned(), "enhance"),
            )
            .unwrap();
            let p = token.progress();
            assert_eq!((p.done, p.total), (u64::from(passes), u64::from(passes)));
        }
    }
}
