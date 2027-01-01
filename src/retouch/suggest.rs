//! Where a heal or clone could copy from: measured, never chosen for the
//! caller.
//!
//! `suggest_heal_source` is pure and advisory, like `suggest_upright`:
//! `convert` never calls it, and its answer is a `source_offset` the caller
//! can show, move or ignore.
//!
//! # How
//!
//! On the frame `convert` retouches — decoded, oriented, through `lens` when
//! one is stated — as sRGB values, relative colorimetric, clamped to
//! `0..=1` (a grey frame: its light through the sRGB curve), so differences
//! are roughly perceptual and highlights do not dominate:
//!
//! 1. **The ring** around the spot: the pixels whose centres lie outside the
//!    shape, farther than the feather's reach (and a refine's bound, Pass
//!    127b: `mask_run::refine_bound`) plus one pixel and at most `g`
//!    beyond that, with `e` half the longer side of the shape's box in
//!    pixels and `g = max(2, round(e / 2))`. It is what a source has to
//!    match for its copy to sit well.
//! 2. **Candidates**: offsets of length `k × (e + reach)` for `k` in 2, 2.5,
//!    3 and 4, each at 32 angles (every 11.25°, starting along +x and
//!    turning clockwise on screen), rounded to whole pixels; the first of
//!    any repeat is kept. A candidate is dropped when its moved support and
//!    ring leave the frame, or its moved support overlaps the spot's own.
//! 3. **Score**: the mean squared difference per sample between the ring
//!    and the ring moved by the offset, summed in `f64` in scan order.
//!    [`HealSourceScore::Texture`] first takes each ring's own mean off per
//!    channel — what a heal needs, since its membrane absorbs a difference
//!    in level; [`HealSourceScore::Difference`] compares the values as they
//!    are — what a clone needs. The lowest score wins, the first in the
//!    order above on a tie.
//!
//! Every candidate is scored on its own, so the answer does not depend on
//! `threads`.

use std::time::Instant;

use super::{SpotShape, contour_bounds, grow, intersects, spot_contours, union};
use crate::color::mask::{Feather, MaskBounds, Point};
use crate::error::PixlError;
use crate::par;

/// What a candidate is compared on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum HealSourceScore {
    /// The values as they are: for a clone, which copies them.
    Difference,
    /// The values less each ring's mean, per channel: for a heal, which
    /// fits the level to the surroundings itself.
    Texture,
}

/// The best candidate, and what it was chosen from.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HealSourceReport {
    /// For `Spot::source_offset`: `offset_x_px / frame_width`,
    /// `offset_y_px / frame_height`, which round back to those pixels.
    pub source_offset: Point,
    /// The source's horizontal offset from the spot, in frame pixels, signed.
    pub offset_x_px: i32,
    /// The source's vertical offset from the spot, in frame pixels, positive down.
    pub offset_y_px: i32,
    /// Its mean squared difference per sample over the ring, in the
    /// sRGB-curve values described on the module.
    pub score: f32,
    /// How many pixels of the ring around the spot were compared.
    pub ring_pixels: u32,
    /// How many candidates fitted the frame and were scored.
    pub candidates: u32,
    /// The frame the answer is in.
    pub frame_width: u32,
    /// The frame's height in pixels.
    pub frame_height: u32,
    /// Wall-clock time spent decoding, in milliseconds.
    pub decode_ms: u64,
    /// Wall-clock time spent searching, in milliseconds.
    pub search_ms: u64,
}

/// [`suggest_heal_source`] on a frame: scored on its display values (sRGB,
/// grey through the sRGB curve, clamped to `0..=1`).
pub(crate) fn heal_source_of(
    frame: &crate::analysis_frame::LinearFrame,
    shape: &SpotShape,
    feather: &Feather,
    refine: Option<&crate::color::mask::Refine>,
    score: HealSourceScore,
    threads: usize,
) -> Result<HealSourceReport, PixlError> {
    shape.validate("shape")?;
    feather.validate("feather")?;
    if let Some(r) = refine {
        r.validate("refine")?;
    }
    let mut values = frame.srgb(threads)?;
    par::for_each_run(&mut values, 1, threads, |_, run| {
        for v in run.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
    });
    let (ch, w, h) = (frame.channels as usize, frame.width, frame.height);
    let decode_ms = frame.decode_ms;

    let started = Instant::now();
    let frame = MaskBounds {
        x: 0,
        y: 0,
        width: w,
        height: h,
    };
    let (fw, fh) = (w as f64, h as f64);
    let shorter = w.min(h) as f64;
    let contours = spot_contours(shape, (fw, fh), shorter);
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for &(x, y) in contours.iter().flatten() {
        x0 = x0.min(x as f64);
        y0 = y0.min(y as f64);
        x1 = x1.max(x as f64);
        y1 = y1.max(y as f64);
    }
    let e = ((x1 - x0).max(y1 - y0) / 2.0).max(0.5);
    let reach = 3 * feather.pixels(w, h)
        + refine.map_or(0, |r| crate::color::mask_run::refine_bound(r, (w, h)));
    let support = grow(contour_bounds(&contours, (w, h)), reach, frame);
    let g = (e / 2.0).round().max(2.0);
    let (inner, outer) = (reach as f64 + 1.0, reach as f64 + 1.0 + g);

    // The ring, in scan order, and its box.
    let distance = distance_to(shape, (fw, fh), shorter);
    let search = grow(support, outer.ceil() as usize + 1, frame);
    let mut ring: Vec<(u32, u32)> = Vec::new();
    for y in search.y..search.y + search.height {
        for x in search.x..search.x + search.width {
            let d = distance(x as f64 + 0.5, y as f64 + 0.5);
            if d > inner && d <= outer {
                ring.push((x, y));
            }
        }
    }
    if ring.is_empty() {
        return Err(PixlError::unsupported(
            "heal source",
            "the spot leaves no ring of pixels around it inside the frame to compare a source with — make it smaller",
        ));
    }
    let ring_box = ring.iter().fold(None, |b: Option<MaskBounds>, &(x, y)| {
        let one = MaskBounds {
            x,
            y,
            width: 1,
            height: 1,
        };
        Some(b.map_or(one, |b| union(b, one)))
    });
    let reads = union(grow(support, 1, frame), ring_box.unwrap_or(support));

    // The candidates, in the stated order, repeats dropped.
    let mut candidates: Vec<(i64, i64)> = Vec::new();
    for k in [2.0, 2.5, 3.0, 4.0] {
        let d = k * (e + reach as f64);
        for j in 0..32 {
            let t = j as f64 * std::f64::consts::PI / 16.0;
            let o = ((d * t.cos()).round() as i64, (d * t.sin()).round() as i64);
            let moved = |r: MaskBounds| {
                let (ax, ay) = (r.x as i64 + o.0, r.y as i64 + o.1);
                (ax >= 0
                    && ay >= 0
                    && ax + r.width as i64 <= fw as i64
                    && ay + r.height as i64 <= fh as i64)
                    .then_some(MaskBounds {
                        x: ax as u32,
                        y: ay as u32,
                        width: r.width,
                        height: r.height,
                    })
            };
            let fits =
                moved(reads).is_some() && moved(support).is_some_and(|m| !intersects(m, support));
            if fits && !candidates.contains(&o) {
                candidates.push(o);
            }
        }
    }
    if candidates.is_empty() {
        return Err(PixlError::unsupported(
            "heal source",
            "no candidate source around the spot lies inside the frame without overlapping it — place the source by hand",
        ));
    }

    let texture = score == HealSourceScore::Texture;
    let wu = w as usize;
    let value = |x: i64, y: i64, c: usize| values[(y as usize * wu + x as usize) * ch + c] as f64;
    let mean = |o: (i64, i64)| -> [f64; 3] {
        let mut m = [0f64; 3];
        for &(x, y) in &ring {
            for (c, v) in m.iter_mut().enumerate().take(ch) {
                *v += value(x as i64 + o.0, y as i64 + o.1, c);
            }
        }
        m.map(|v| v / ring.len() as f64)
    };
    let own = if texture { mean((0, 0)) } else { [0.0; 3] };
    let scores: Vec<f64> = par::map_ranges_min(
        candidates.len(),
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            (first..first + count)
                .map(|i| {
                    let o = candidates[i];
                    let theirs = if texture { mean(o) } else { [0.0; 3] };
                    let mut sum = 0f64;
                    for &(x, y) in &ring {
                        for c in 0..ch {
                            let a = value(x as i64, y as i64, c) - own[c];
                            let b = value(x as i64 + o.0, y as i64 + o.1, c) - theirs[c];
                            sum += (a - b) * (a - b);
                        }
                    }
                    sum / (ring.len() * ch) as f64
                })
                .collect::<Vec<_>>()
        },
    )
    .into_iter()
    .flatten()
    .collect();
    let mut best = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s < scores[best] {
            best = i;
        }
    }
    let (dx, dy) = candidates[best];
    Ok(HealSourceReport {
        source_offset: Point {
            x: (dx as f64 / fw) as f32,
            y: (dy as f64 / fh) as f32,
        },
        offset_x_px: dx as i32,
        offset_y_px: dy as i32,
        score: scores[best] as f32,
        ring_pixels: ring.len() as u32,
        candidates: candidates.len() as u32,
        frame_width: w,
        frame_height: h,
        decode_ms,
        search_ms: started.elapsed().as_millis() as u64,
    })
}

/// How far a frame point lies outside the shape, in pixels (negative
/// inside).
fn distance_to(
    shape: &SpotShape,
    (fw, fh): (f64, f64),
    shorter: f64,
) -> Box<dyn Fn(f64, f64) -> f64> {
    let px = |points: &[crate::color::mask::Point]| -> Vec<(f64, f64)> {
        points
            .iter()
            .map(|p| (p.x as f64 * fw, p.y as f64 * fh))
            .collect()
    };
    let seg_dist = |(ax, ay): (f64, f64), (bx, by): (f64, f64), x: f64, y: f64| {
        let (vx, vy) = (bx - ax, by - ay);
        let len2 = vx * vx + vy * vy;
        let t = if len2 > 0.0 {
            (((x - ax) * vx + (y - ay) * vy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (x - ax - t * vx).hypot(y - ay - t * vy)
    };
    match shape {
        SpotShape::Polygon { points } => {
            let pts = px(points);
            Box::new(move |x, y| {
                // Distance to the nearest edge, negative inside: the
                // non-zero rule, as the spot is filled. A ray to +x
                // counts +1 for an edge going down, -1 for one going up.
                let mut best = f64::MAX;
                let mut winding = 0i32;
                for i in 0..pts.len() {
                    let a = pts[i];
                    let b = pts[(i + 1) % pts.len()];
                    best = best.min(seg_dist(a, b, x, y));
                    if (a.1 > y) != (b.1 > y) && x < (b.0 - a.0) * (y - a.1) / (b.1 - a.1) + a.0 {
                        winding += if b.1 > a.1 { 1 } else { -1 };
                    }
                }
                if winding != 0 { -best } else { best }
            })
        }
        SpotShape::Circle { centre, radius } => {
            let pts = px(std::slice::from_ref(centre));
            let r = f64::from(*radius) * shorter;
            Box::new(move |x, y| {
                let mut best = (x - pts[0].0).hypot(y - pts[0].1);
                for s in pts.windows(2) {
                    best = best.min(seg_dist(s[0], s[1], x, y));
                }
                best - r
            })
        }
        SpotShape::Stroke { points, radius } => {
            let pts = px(points);
            let r = f64::from(*radius) * shorter;
            Box::new(move |x, y| {
                let mut best = pts.first().map_or(f64::MAX, |p| (x - p.0).hypot(y - p.1));
                for s in pts.windows(2) {
                    best = best.min(seg_dist(s[0], s[1], x, y));
                }
                best - r
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_polygon_distance_is_negative_inside_and_positive_outside() {
        // The square 25..75 px on a 100 × 100 frame.
        let shape = SpotShape::Polygon {
            points: vec![
                Point { x: 0.25, y: 0.25 },
                Point { x: 0.75, y: 0.25 },
                Point { x: 0.75, y: 0.75 },
                Point { x: 0.25, y: 0.75 },
            ],
        };
        let d = distance_to(&shape, (100.0, 100.0), 100.0);
        assert!(d(50.0, 50.0) < 0.0, "centre {}", d(50.0, 50.0));
        assert!((d(50.0, 50.0) + 25.0).abs() < 1e-9);
        assert!(d(10.0, 50.0) > 0.0, "left {}", d(10.0, 50.0));
        assert!((d(80.0, 50.0) - 5.0).abs() < 1e-9);
        assert!(d(90.0, 90.0) > 0.0);
    }

    /// Closed forms. A pentagram of circumradius 40 winds twice round its
    /// centre, which the non-zero rule fills (even-odd would not); each
    /// edge is a chord 144 degrees wide, `40 cos 72` from the centre. A
    /// stroke is a segment's distance less its radius.
    #[test]
    fn distances_follow_the_non_zero_fill_and_the_capsule() {
        let star = SpotShape::Polygon {
            points: (0..5)
                .map(|i| {
                    let t = (-90.0 + 144.0 * f64::from(i)).to_radians();
                    Point {
                        x: (0.5 + 0.4 * t.cos()) as f32,
                        y: (0.5 + 0.4 * t.sin()) as f32,
                    }
                })
                .collect(),
        };
        let d = distance_to(&star, (100.0, 100.0), 100.0);
        let inner = -40.0 * 72f64.to_radians().cos();
        assert!((d(50.0, 50.0) - inner).abs() < 1e-4, "{}", d(50.0, 50.0));
        assert!(d(1.0, 1.0) > 0.0);

        let capsule = SpotShape::Stroke {
            points: vec![Point { x: 0.25, y: 0.5 }, Point { x: 0.75, y: 0.5 }],
            radius: 0.125,
        };
        let d = distance_to(&capsule, (100.0, 100.0), 100.0);
        assert!((d(50.0, 80.0) - 17.5).abs() < 1e-9);
        assert!((d(50.0, 50.0) + 12.5).abs() < 1e-9);
        assert!((d(85.0, 50.0) + 2.5).abs() < 1e-9);

        let dot = SpotShape::Stroke {
            points: vec![Point { x: 0.5, y: 0.5 }],
            radius: 0.125,
        };
        let d = distance_to(&dot, (100.0, 100.0), 100.0);
        assert!((d(80.0, 90.0) - 37.5).abs() < 1e-9);
    }
}
