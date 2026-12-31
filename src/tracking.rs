//! Planar (corner) tracking, homographies and corner pinning: pure
//! functions on the `f32` planes a host already decoded.
//!
//! Concepts after storytold/effectcraft: `crates/track/src/lib.rs`
//! tracks a point by the pattern in its feature region searched in
//! the next frame (normalised cross-correlation), `crates/track/
//! src/plane.rs` and `solve.rs` carry the planar/homography model,
//! and `crates/track/src/roto.rs` propagates a matte by warping it
//! along measured motion. PIXL's versions reuse clipfx's stated
//! primitives — [`crate::clipfx::track_template`] (normalised
//! cross-correlation, ties toward the search centre) and
//! [`crate::clipfx::smooth_path`] — and add the exact planar algebra
//! (DLT homography, inverse-warp corner pin) on top, with every
//! refusal naming the field to change.
//!
//! ## Stated models
//!
//! - **Planar tracking** ([`track_corners`]): each of the four
//!   corners is tracked independently. A square template (side
//!   stated below) is cut once from the *first* frame, centred on
//!   the corner (clamped inside the frame, the clamp offset
//!   remembered and added back), and never re-sampled — the fixed
//!   template is the anchor, so drift cannot accumulate through
//!   template replacement. Each later frame searches ±
//!   `search_radius` around the corner's previous position with
//!   [`crate::clipfx::track_template`]; a `None` (no legal placement)
//!   carries the previous position forward, stated, never a guess at
//!   a better one. Template side: `base = min(32, min_quad_edge / 4)`
//!   (the shortest initial quad edge, floored), shrunk by
//!   `template_inset` to `base · (1 − inset/2)`, rounded, forced odd
//!   and at least 3. **Limitation, stated:** a corner template
//!   straddles the quad edge, so it contains whatever lies outside
//!   the quad too; on a corner whose surroundings change (an object
//!   crossing the edge) the match degrades where an interior-feature
//!   tracker would not. Positions are pixel coordinates; the first
//!   frame's corners are `initial`, exactly.
//! - **Homography** (`pin_homography`): the direct linear transform
//!   with `h33 = 1`, solved in `f64` by Gaussian elimination with
//!   partial pivoting on the raw (unnormalised) coordinates — no
//!   normalisation transform, so conditioning is the caller's
//!   geometry to keep sane. A degenerate quad — three corners on one
//!   line or two coincident — is refused by the `src`/`dst`
//!   field naming the quad, never a least-squares shrug (four point
//!   pairs determine a homography exactly or not at all).
//! - **Corner pin** ([`corner_pin`]): the dst→src homography maps
//!   each output pixel back into the source, sampled bilinearly
//!   (border neighbours clamped); outside the source plane the
//!   output is transparent `(0, 0, 0, 0)`. Sequential and
//!   deterministic — a caller may parallelise rows outside if it
//!   likes; the samples do not depend on it.

use crate::cancel::Cancel;
use crate::clipfx::track_template;
use crate::error::PixlError;
use crate::par;

/// Parameters of [`track_corners`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlanarTrackParams {
    /// Search radius in pixels around each corner's previous
    /// position (`>= 0`).
    pub search_radius: i32,
    /// `0..=1`: shrinks the corner template from its base side
    /// toward half of it, deeper into the quad interior
    /// (`0` keeps the base side).
    pub template_inset: f32,
}

fn check_finite(samples: &[f32], field: &str) -> Result<(), PixlError> {
    for (i, v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invalid(
                field,
                format!("sample {i} is {v}; every sample must be a number"),
            ));
        }
    }
    Ok(())
}

fn check_output(samples: &[f32], stage: &str) -> Result<(), PixlError> {
    for (i, v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invariant(
                stage,
                format!("sample {i} is {v} after {stage}"),
            ));
        }
    }
    Ok(())
}

/// Track a quad's four corners across grey frames by fixed-template
/// matching (module docs). Returns one `[[f32; 2]; 4]` per frame —
/// the corner positions in that frame, in the caller's corner order;
/// frame 0 is `initial` exactly. An empty `frames_luma` returns an
/// empty sequence.
pub fn track_corners(
    frames_luma: &[Vec<f32>],
    width: u32,
    height: u32,
    initial: [[f32; 2]; 4],
    params: &PlanarTrackParams,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Vec<[[f32; 2]; 4]>, PixlError> {
    if width == 0 {
        return Err(PixlError::invalid("width", "must be at least 1"));
    }
    if height == 0 {
        return Err(PixlError::invalid("height", "must be at least 1"));
    }
    if params.search_radius < 0 {
        return Err(PixlError::invalid(
            "params.search_radius",
            format!("must be non-negative, got {}", params.search_radius),
        ));
    }
    if !params.template_inset.is_finite() || !(0.0..=1.0).contains(&params.template_inset) {
        return Err(PixlError::invalid(
            "params.template_inset",
            format!("must be finite and in 0..=1, got {}", params.template_inset),
        ));
    }
    for (i, c) in initial.iter().enumerate() {
        check_finite(c, &format!("initial[{i}]"))?;
    }
    let n = width as usize * height as usize;
    for (i, f) in frames_luma.iter().enumerate() {
        if f.len() != n {
            return Err(PixlError::invalid(
                "frames_luma",
                format!(
                    "frames_luma[{i}] is {} samples for {width} x {height}, needs {n}",
                    f.len()
                ),
            ));
        }
        check_finite(f, &format!("frames_luma[{i}]"))?;
    }
    if frames_luma.is_empty() {
        return Ok(Vec::new());
    }
    let (fw, fh) = (width as i32, height as i32);
    if fw < 3 || fh < 3 {
        return Err(PixlError::invalid(
            "frames_luma",
            format!("{width} x {height} cannot hold the minimum 3 x 3 corner template"),
        ));
    }

    // Template side: min(32, shortest edge / 4), shrunk by the inset,
    // rounded, forced odd and at least 3, at most the frame.
    let edge = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let min_edge = (edge(initial[0], initial[1])
        .min(edge(initial[1], initial[2]))
        .min(edge(initial[2], initial[3]))
        .min(edge(initial[3], initial[0]))) as i32;
    let base = (min_edge / 4).clamp(3, 32);
    let mut side = (base as f32 * (1.0 - params.template_inset / 2.0)).round() as i32;
    side = side.max(3).min(fw.min(fh));
    if side % 2 == 0 {
        side = (side - 1).max(3);
    }
    let half = side / 2;

    // One fixed template per corner, from frame 0, with the
    // clamp offset between the corner and the template centre
    // remembered so a clamped (near-edge) template still reports
    // the corner's own position.
    struct Anchor {
        template: Vec<f32>,
        offset: [f32; 2],
    }
    let mut anchors: Vec<Anchor> = Vec::with_capacity(4);
    for c in &initial {
        let cx = c[0].round() as i32;
        let cy = c[1].round() as i32;
        let tlx = (cx - half).clamp(0, fw - side);
        let tly = (cy - half).clamp(0, fh - side);
        let mut template = Vec::with_capacity((side * side) as usize);
        for y in tly..tly + side {
            let row = y as usize * width as usize;
            template.extend_from_slice(
                &frames_luma[0][row + tlx as usize..row + (tlx + side) as usize],
            );
        }
        anchors.push(Anchor {
            template,
            offset: [c[0] - (tlx + half) as f32, c[1] - (tly + half) as f32],
        });
    }

    let mut positions = initial;
    let mut out = Vec::with_capacity(frames_luma.len());
    out.push(positions);
    for frame in &frames_luma[1..] {
        cancel.check("tracking.track_corners")?;
        for (ci, anchor) in anchors.iter().enumerate() {
            let centre = (
                (positions[ci][0] - anchor.offset[0]).round() as i32,
                (positions[ci][1] - anchor.offset[1]).round() as i32,
            );
            if let Some((cx, cy, _ncc)) = track_template(
                frame,
                width,
                height,
                &anchor.template,
                side as u32,
                side as u32,
                centre,
                params.search_radius,
                threads,
                cancel,
            )? {
                positions[ci] = [cx as f32 + anchor.offset[0], cy as f32 + anchor.offset[1]];
            }
            // None: carry the previous position forward (stated).
        }
        out.push(positions);
    }
    Ok(out)
}

/// A triangle of a quad's corners is flat when twice its area is at most
/// this much of the quad's extent squared: three points on a line to within
/// a few thousandths of a pixel in a frame thousands across.
const FLAT_TRIANGLE: f64 = 1e-6;

/// Refuse a quad with three corners on a line or two at one place: it does
/// not determine a homography, whatever the elimination's pivots say.
fn check_quad(quad: [[f32; 2]; 4], field: &str) -> Result<(), PixlError> {
    for (i, p) in quad.iter().enumerate() {
        check_finite(p, &format!("{field}[{i}]"))?;
    }
    let p = quad.map(|p| p.map(f64::from));
    let span = |k: usize| {
        let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), q| {
            (lo.min(q[k]), hi.max(q[k]))
        });
        hi - lo
    };
    let extent = span(0).max(span(1));
    let flat =
        [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
            .iter()
            .any(|&[a, b, c]: &[usize; 3]| {
                let (u, v) = (
                    [p[b][0] - p[a][0], p[b][1] - p[a][1]],
                    [p[c][0] - p[a][0], p[c][1] - p[a][1]],
                );
                (u[0] * v[1] - u[1] * v[0]).abs() <= FLAT_TRIANGLE * extent * extent
            });
    if flat {
        return Err(PixlError::invalid(
            field,
            "degenerate quad: three corners are on one line or two coincide — name four corners, no three collinear",
        ));
    }
    Ok(())
}

/// The homography of a pin of the quad `src` onto `dst`: it takes each
/// output pixel back to the input (`dst` → `src`, four point pairs in `x, y`
/// pixel coordinates), row-major `[f64; 9]` with `h[8] = 1`:
/// `apply_homography(h, x, y) = ((h0·x + h1·y + h2)/w, (h3·x + h4·y +
/// h5)/w)` with `w = h6·x + h7·y + h8`. Solved by the DLT in `f64`
/// (module docs); a degenerate quad is refused under its own name.
pub(crate) fn pin_homography(
    src: [[f32; 2]; 4],
    dst: [[f32; 2]; 4],
) -> Result<[f64; 9], PixlError> {
    check_quad(src, "src")?;
    check_quad(dst, "dst")?;
    // 8x8 system in h0..h7 (h8 = 1), two rows per correspondence.
    let mut a = [[0.0f64; 9]; 8]; // 8 coefficients + rhs
    for i in 0..4 {
        let (x, y) = (dst[i][0] as f64, dst[i][1] as f64);
        let (u, v) = (src[i][0] as f64, src[i][1] as f64);
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..8 {
        let mut piv = col;
        for r in col + 1..8 {
            if a[r][col].abs() > a[piv][col].abs() {
                piv = r;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return Err(PixlError::invalid(
                "dst",
                "degenerate quad: the four points do not determine a homography (collinear or coincident?) — name four non-collinear corners in src and dst",
            ));
        }
        a.swap(col, piv);
        let d = a[col][col];
        let pivot_row = a[col];
        for row in &mut a[col + 1..] {
            let f = row[col] / d;
            if f != 0.0 {
                for (rk, ck) in row[col..9].iter_mut().zip(pivot_row[col..9].iter()) {
                    *rk -= f * ck;
                }
            }
        }
    }
    let mut h = [0.0f64; 9];
    h[8] = 1.0;
    for i in (0..8).rev() {
        let mut s = a[i][8];
        for k in i + 1..8 {
            s -= a[i][k] * h[k];
        }
        h[i] = s / a[i][i];
    }
    for (i, v) in h.iter().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invalid(
                "src",
                format!(
                    "homography entry h[{i}] is {v}; the quad pair is degenerate at this scale"
                ),
            ));
        }
    }
    Ok(h)
}

/// Apply a row-major homography: `(u, v)` from `(x, y)`. Where the
/// denominator `w` is 0 the f64 result is infinite/NaN by ordinary
/// arithmetic — the caller named that geometry.
pub fn apply_homography(h: [f64; 9], x: f64, y: f64) -> (f64, f64) {
    let w = h[6] * x + h[7] * y + h[8];
    (
        (h[0] * x + h[1] * y + h[2]) / w,
        (h[3] * x + h[4] * y + h[5]) / w,
    )
}

/// Corner-pin a `w × h` RGBA picture: the content quad
/// `src_corners` of the input is warped onto `dst_corners` of an
/// output of the same size, by the inverse (dst→src) homography and
/// a bilinear sample per output pixel. Output pixels sampling
/// outside the input are transparent `(0, 0, 0, 0)`. Samples are
/// straight RGBA as given — no premultiplication is applied or
/// assumed. Sequential; see the module docs.
pub fn corner_pin(
    rgba: &[f32],
    width: u32,
    height: u32,
    src_corners: [[f32; 2]; 4],
    dst_corners: [[f32; 2]; 4],
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Vec<f32>, PixlError> {
    if width == 0 {
        return Err(PixlError::invalid("width", "must be at least 1"));
    }
    if height == 0 {
        return Err(PixlError::invalid("height", "must be at least 1"));
    }
    let n = width as usize * height as usize;
    if rgba.len() != n * 4 {
        return Err(PixlError::invalid(
            "rgba",
            format!(
                "{} x {} RGBA needs {} samples, got {}",
                width,
                height,
                n * 4,
                rgba.len()
            ),
        ));
    }
    check_finite(rgba, "rgba")?;
    for (i, p) in src_corners.iter().enumerate() {
        check_finite(p, &format!("src_corners[{i}]"))?;
    }
    for (i, p) in dst_corners.iter().enumerate() {
        check_finite(p, &format!("dst_corners[{i}]"))?;
    }
    // dst -> src, solved directly (no matrix inversion needed).
    let h = pin_homography(src_corners, dst_corners)?;
    let (fw, fh) = (width as f64 - 1.0, height as f64 - 1.0);
    let wu = width as usize;
    let hu = height as usize;
    let row_parts = par::map_ranges_min(
        hu,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first_row, rows| {
            cancel.check("tracking.corner_pin")?;
            let mut out = vec![0.0f32; rows * wu * 4];
            for (ry, y) in (first_row..first_row + rows).enumerate() {
                for x in 0..wu {
                    let (sx, sy) = apply_homography(h, x as f64, y as f64);
                    if !sx.is_finite()
                        || !sy.is_finite()
                        || sx < 0.0
                        || sy < 0.0
                        || sx > fw
                        || sy > fh
                    {
                        continue; // stays transparent (0, 0, 0, 0)
                    }
                    let x0 = sx.floor() as usize;
                    let y0 = sy.floor() as usize;
                    let x1 = (x0 + 1).min(wu - 1);
                    let y1 = (y0 + 1).min(hu - 1);
                    let tx = (sx - x0 as f64) as f32;
                    let ty = (sy - y0 as f64) as f32;
                    let base = (ry * wu + x) * 4;
                    for ch in 0..4 {
                        let s00 = rgba[(y0 * wu + x0) * 4 + ch];
                        let s10 = rgba[(y0 * wu + x1) * 4 + ch];
                        let s01 = rgba[(y1 * wu + x0) * 4 + ch];
                        let s11 = rgba[(y1 * wu + x1) * 4 + ch];
                        let top = s00 + (s10 - s00) * tx;
                        let bot = s01 + (s11 - s01) * tx;
                        out[base + ch] = top + (bot - top) * ty;
                    }
                }
            }
            Ok::<_, PixlError>(out)
        },
    );
    let mut out = Vec::with_capacity(n * 4);
    for part in row_parts {
        out.extend_from_slice(&part?);
    }
    check_output(&out, "tracking.corner_pin")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SQUARE: [[f32; 2]; 4] = [[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]];

    #[test]
    fn a_degenerate_quad_is_refused_by_its_own_name() {
        for quad in [
            // Two corners at one place.
            [
                [100.0, 100.0],
                [100.0, 100.0],
                [700.0, 500.0],
                [100.0, 700.0],
            ],
            // Three on the line through (13, 7) with slope 2/3.
            [[13.0, 7.0], [613.0, 407.0], [913.0, 607.0], [5.0, 900.0]],
            // All four at one place.
            [[4.0, 4.0]; 4],
        ] {
            for (refused, named) in [
                (pin_homography(quad, SQUARE), "src"),
                (pin_homography(SQUARE, quad), "dst"),
            ] {
                assert!(
                    matches!(&refused, Err(PixlError::InvalidRequest { field, .. }) if field == named),
                    "{named} {quad:?}: {refused:?}"
                );
            }
        }
    }

    #[test]
    fn a_pin_solves_the_closed_form_maps() {
        // The unit square onto the trapezium (0,0) (1,0) (0.75,0.5)
        // (0.25,0.5) is x' = (x + 0.5·y)/(1 + y), y' = y/(1 + y): the pin's
        // h runs the other way, output to input.
        let square = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let trapezium = [[0.0, 0.0], [1.0, 0.0], [0.75, 0.5], [0.25, 0.5]];
        let h = pin_homography(square, trapezium).unwrap();
        for (x, y) in [(0.0, 0.0), (0.5, 0.5), (0.2, 0.9), (1.0, 1.0)] {
            let (u, v) = ((x + 0.5 * y) / (1.0 + y), y / (1.0 + y));
            let (bx, by) = apply_homography(h, u, v);
            assert!((bx - x).abs() < 1e-9 && (by - y).abs() < 1e-9, "{x} {y}");
        }
    }

    #[test]
    fn a_pin_by_whole_pixels_moves_them_exactly() {
        let (w, h) = (8u32, 8u32);
        let rgba: Vec<f32> = (0..w * h * 4).map(|i| i as f32 / 256.0).collect();
        let moved = SQUARE.map(|[x, y]| [x + 2.0, y + 1.0]);
        for (dst, dx, dy) in [(SQUARE, 0usize, 0usize), (moved, 2, 1)] {
            let out = corner_pin(&rgba, w, h, SQUARE, dst, 1, Cancel::NONE).unwrap();
            for y in 0..h as usize {
                for x in 0..w as usize {
                    let at = (y * 8 + x) * 4;
                    let want = if x >= dx && y >= dy {
                        let from = ((y - dy) * 8 + x - dx) * 4;
                        &rgba[from..from + 4]
                    } else {
                        &[0.0; 4][..]
                    };
                    for c in 0..4 {
                        assert!((out[at + c] - want[c]).abs() < 1e-6, "{dx} {x} {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_translating_texture_carries_its_corners() {
        let (w, h) = (64u32, 64u32);
        let frame = |k: i64| -> Vec<f32> {
            (0..i64::from(w * h))
                .map(|p| {
                    let (x, y) = (p % 64 - 3 * k, p / 64 + 2 * k);
                    (crate::expr::unit(crate::expr::mix(&[x as u64, y as u64]))) as f32
                })
                .collect()
        };
        let frames: Vec<Vec<f32>> = (0..3).map(frame).collect();
        // One corner close enough to the edge that its template is clamped.
        let initial = [[1.0, 20.0], [44.0, 20.0], [44.0, 52.0], [20.0, 52.0]];
        let params = PlanarTrackParams {
            search_radius: 5,
            template_inset: 0.0,
        };
        let quads = track_corners(&frames, w, h, initial, &params, 2, Cancel::NONE).unwrap();
        for (k, quad) in quads.iter().enumerate() {
            let k = k as f32;
            assert_eq!(*quad, initial.map(|[x, y]| [x + 3.0 * k, y - 2.0 * k]));
        }
    }
}
