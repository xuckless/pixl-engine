//! `measure_mask` (Pass 97): numbers about a coverage plane — its shape, how
//! it agrees with other planes, and how its edges sit on a depth plane's. A
//! host ranks segmentations, culls bad ones, or picks a threshold with them.
//! What counts as "good" is the caller's. Nothing here decodes a picture.
//!
//! - **Planes:** a one-channel 16-bit PNG (what `segment` writes,
//!   `SegmentPlane::png`), or `f32` samples with their size. Every plane in
//!   a request is the same size, refused by its field otherwise.
//! - **A mask** is a plane binarised at the caller's threshold `t`: a 16-bit
//!   code `c` is selected when `c ≥ ⌈t × 65535⌉` (`SegmentPlane::bounds`'
//!   rule), an `f32` sample `v` when `v ≥ t`.
//! - **Exact.** Counts are integers; the distance transform is exact on
//!   integers (Felzenszwalb & Huttenlocher's, its squared distances whole
//!   numbers in `f64`); percentiles are nearest-rank. The numbers are the
//!   same at any thread count.

use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::limits::{Cap, Limits};
use crate::par;
use crate::request::Depth;

/// A plane of samples.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum PlaneInput {
    /// A one-channel 16-bit PNG, read as `code / 65535`. 8-bit is refused:
    /// the threshold rule is on 16-bit codes.
    Png16(Vec<u8>),
    /// `width × height` samples, row-major. Each must be finite.
    F32 {
        /// Samples per row.
        width: u32,
        /// Number of rows.
        height: u32,
        /// The samples, row-major, each finite.
        data: Vec<f32>,
    },
}

/// A plane and the threshold that binarises it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskPlane {
    /// The plane to binarise.
    pub plane: PlaneInput,
    /// Above 0 and at most 1 (for `F32`, on the plane's own values).
    pub threshold: f32,
}

/// How the mask's edges sit on a depth plane.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DepthCheck {
    /// Any finite values (a model's relative depth, or metres); read as they
    /// are, never normalised.
    pub plane: PlaneInput,
    /// The depth-edge threshold: a pixel is a depth edge when its Sobel
    /// magnitude is above 0 and at or above this percentile (nearest-rank,
    /// `0..=100`) of every pixel's magnitude.
    pub edge_percentile: f32,
    /// A mask-edge pixel is aligned when a depth edge lies within this many
    /// pixels (Euclidean).
    pub edge_tolerance: u32,
}

/// One `measure_mask` call. Every field is the caller's; none has a default.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskMeasureRequest {
    /// The mask measured.
    pub mask: MaskPlane,
    /// Planes the mask is compared with, each binarised at its own
    /// threshold: another model's mask, a reference, the same plane at
    /// another threshold. May be empty.
    pub compare: Vec<MaskPlane>,
    /// The boundary F-score's tolerance, in pixels (Euclidean): a boundary
    /// pixel of one mask matches when one of the other's lies this close.
    pub boundary_tolerance: u32,
    /// How the mask's edges sit on depth. `None` measures nothing on depth.
    pub depth: Option<DepthCheck>,
    /// `1..=1024`. The numbers are the same whatever the count.
    pub threads: u32,
    /// The largest PNG decoded, checked from its header. `None` is no cap.
    pub limits: Option<Limits>,
}

/// A rectangle as fractions of the frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct NormalisedBounds {
    /// Left edge, as a fraction of the width.
    pub x: f64,
    /// Top edge, as a fraction of the height.
    pub y: f64,
    /// Width, as a fraction of the frame's.
    pub width: f64,
    /// Height, as a fraction of the frame's.
    pub height: f64,
}

/// The mask's shape.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MaskShapeStats {
    /// Selected pixels.
    pub pixels: u64,
    /// `pixels / (width × height)`.
    pub area_fraction: f64,
    /// 8-connected components of the selection.
    pub components: u32,
    /// The largest component's share of `pixels`; `None` when nothing is
    /// selected.
    pub largest_share: Option<f64>,
    /// Holes: 4-connected components of the unselected pixels that don't
    /// touch the frame's edge.
    pub holes: u32,
    /// The pixels in them.
    pub hole_pixels: u64,
    /// The outline's length in pixel edges: every side of a selected pixel
    /// that faces an unselected pixel or the frame's edge.
    pub perimeter: u64,
    /// `perimeter² / pixels`: 16 for a square, about 20 for a digital disc,
    /// more for a ragged or scattered mask. `None` when nothing is selected.
    pub fragmentation: Option<f64>,
    /// The smallest rectangle holding every selected pixel; `None` when
    /// nothing is.
    pub bounds: Option<MaskBounds>,
    /// `bounds` over the frame's size.
    pub bounds_normalised: Option<NormalisedBounds>,
}

/// The mask against one of `compare`, in order. A boundary pixel is a
/// selected pixel with a 4-neighbour inside the frame that isn't selected
/// (the frame's edge is no boundary).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MaskComparison {
    /// `|A ∩ B| / |A ∪ B|`; `None` when neither selects anything.
    pub iou: Option<f64>,
    /// The share of the mask's boundary pixels within `boundary_tolerance`
    /// of the other's boundary; `None` when either has no boundary.
    pub boundary_precision: Option<f64>,
    /// The share of the other's boundary pixels within the tolerance of the
    /// mask's; `None` as above.
    pub boundary_recall: Option<f64>,
    /// Their harmonic mean (Csurka et al., 2013); `None` as above, and 0
    /// when both are 0.
    pub boundary_f: Option<f64>,
}

/// The depth values on one side of the mask, nearest-rank.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DepthSpread {
    /// The median depth value, in the plane's own units.
    pub median: f64,
    /// The 75th percentile less the 25th.
    pub iqr: f64,
}

/// The mask on the depth plane.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DepthAgreement {
    /// Over the selected pixels; `None` when there are none.
    pub inside: Option<DepthSpread>,
    /// Over the rest; `None` when there are none.
    pub outside: Option<DepthSpread>,
    /// `inside.median / outside.median`; `None` without both, or when the
    /// outside median is 0.
    pub median_ratio: Option<f64>,
    /// `inside.iqr / outside.iqr`; `None` without both, or when the outside
    /// IQR is 0.
    pub iqr_ratio: Option<f64>,
    /// The Sobel magnitude at `edge_percentile`.
    pub edge_threshold: f64,
    /// Pixels that are depth edges.
    pub depth_edges: u64,
    /// The share of the mask's boundary pixels within `edge_tolerance` of a
    /// depth edge (0 when there is no depth edge); `None` when the mask has
    /// no boundary.
    pub boundary_alignment: Option<f64>,
}

/// What `measure_mask` found.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MaskMeasureReport {
    /// The mask's width in pixels.
    pub width: u32,
    /// The mask's height in pixels.
    pub height: u32,
    /// The shape of the binarised mask.
    pub shape: MaskShapeStats,
    /// One per `compare` plane, in order.
    pub compare: Vec<MaskComparison>,
    /// Present with `depth`.
    pub depth: Option<DepthAgreement>,
}

/// A plane's samples, read and checked.
enum Samples {
    Codes(Vec<u16>),
    Floats(Vec<f32>),
}

/// Read `plane` at `field`, its size.
fn read(plane: &PlaneInput, field: &str, cap: Cap<'_>) -> Result<(Samples, u32, u32), PixlError> {
    match plane {
        PlaneInput::Png16(bytes) => {
            let at = format!("{field}.Png16");
            let img = crate::decode::png::decode_png_capped(bytes, cap.at(&at))?;
            if img.channels != 1 || img.depth != Depth::Sixteen {
                return Err(PixlError::invalid(
                    &at,
                    format!(
                        "a plane is one channel of 16 bits (what segment writes), and this PNG has {} channel(s) of {} bits — write a 16-bit greyscale PNG, or pass F32 samples",
                        img.channels,
                        img.depth.bits()
                    ),
                ));
            }
            Ok((Samples::Codes(img.as_u16()), img.width, img.height))
        }
        PlaneInput::F32 {
            width,
            height,
            data,
        } => {
            let at = format!("{field}.F32");
            if *width == 0 || *height == 0 || data.len() as u64 != *width as u64 * *height as u64 {
                return Err(PixlError::invalid(
                    &at,
                    format!(
                        "{} samples do not make a {width}×{height} plane — pass width × height samples, row-major",
                        data.len()
                    ),
                ));
            }
            if let Some(i) = data.iter().position(|v| !v.is_finite()) {
                return Err(PixlError::invalid(
                    &at,
                    format!(
                        "sample {i} (pixel {}, {}) is {} — every sample must be a number",
                        i % *width as usize,
                        i / *width as usize,
                        data[i]
                    ),
                ));
            }
            Ok((Samples::Floats(data.clone()), *width, *height))
        }
    }
}

fn check_threshold(t: f32, field: &str) -> Result<(), PixlError> {
    if !(t.is_finite() && t > 0.0 && t <= 1.0) {
        return Err(PixlError::invalid(
            field,
            format!("must be above 0 and at most 1, got {t}"),
        ));
    }
    Ok(())
}

/// The plane at `field` binarised, at `(w, h)`.
fn binarise(
    m: &MaskPlane,
    field: &str,
    size: Option<(u32, u32)>,
    cap: Cap<'_>,
    threads: usize,
) -> Result<(Vec<bool>, u32, u32), PixlError> {
    check_threshold(m.threshold, &format!("{field}.threshold"))?;
    let (samples, w, h) = read(&m.plane, &format!("{field}.plane"), cap)?;
    if let Some((fw, fh)) = size {
        same_size((w, h), (fw, fh), &format!("{field}.plane"))?;
    }
    // Pass 124 (P6): each sample on its own, in runs.
    let mut sel = vec![false; w as usize * h as usize];
    match samples {
        Samples::Codes(c) => {
            let at = (m.threshold as f64 * 65535.0).ceil() as u32;
            par::for_each_run(&mut sel, 1, threads, |first, run| {
                for (o, &v) in run.iter_mut().zip(&c[first..]) {
                    *o = v as u32 >= at;
                }
            });
        }
        Samples::Floats(f) => par::for_each_run(&mut sel, 1, threads, |first, run| {
            for (o, &v) in run.iter_mut().zip(&f[first..]) {
                *o = v >= m.threshold;
            }
        }),
    }
    Ok((sel, w, h))
}

fn same_size(got: (u32, u32), want: (u32, u32), field: &str) -> Result<(), PixlError> {
    if got != want {
        return Err(PixlError::invalid(
            field,
            format!(
                "this plane is {}×{} and the mask is {}×{} — pass planes of one size",
                got.0, got.1, want.0, want.1
            ),
        ));
    }
    Ok(())
}

/// Measure a mask: its shape, how it agrees with `compare`, how it sits on
/// `depth`. See [`MaskMeasureRequest`].
pub fn measure_mask(request: MaskMeasureRequest) -> Result<MaskMeasureReport, PixlError> {
    if !(1..=1024).contains(&request.threads) {
        return Err(PixlError::invalid(
            "threads",
            format!("must be 1–1024, got {}", request.threads),
        ));
    }
    if let Some(l) = &request.limits {
        l.validate("limits")?;
    }
    if let Some(d) = &request.depth
        && !(d.edge_percentile.is_finite() && (0.0..=100.0).contains(&d.edge_percentile))
    {
        return Err(PixlError::invalid(
            "depth.edge_percentile",
            format!("must be 0.0..=100.0, got {}", d.edge_percentile),
        ));
    }
    let threads = request.threads as usize;
    let cap = Cap::new(request.limits.as_ref(), "mask");
    let (mask, w, h) = binarise(&request.mask, "mask", None, cap, threads)?;
    let (wu, hu) = (w as usize, h as usize);
    let boundary = boundary_of(&mask, wu, hu, threads);

    let mut compare = Vec::with_capacity(request.compare.len());
    for (i, c) in request.compare.iter().enumerate() {
        let (other, _, _) = binarise(c, &format!("compare[{i}]"), Some((w, h)), cap, threads)?;
        compare.push(comparison(
            &mask,
            &boundary,
            &other,
            wu,
            hu,
            request.boundary_tolerance,
            threads,
        ));
    }
    let depth = request
        .depth
        .as_ref()
        .map(|d| depth_agreement(d, &mask, &boundary, (w, h), threads, cap))
        .transpose()?;
    Ok(MaskMeasureReport {
        width: w,
        height: h,
        shape: shape(&mask, wu, hu),
        compare,
        depth,
    })
}

/// Selected pixels with a 4-neighbour in the frame that isn't selected.
/// Each pixel on its own, in runs of rows (Pass 124, P6).
fn boundary_of(m: &[bool], w: usize, h: usize, threads: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    par::for_each_run_min(
        &mut out,
        w,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (i, o) in run.iter_mut().enumerate() {
                let p = first * w + i;
                let (x, y) = (p % w, p / w);
                *o = m[p]
                    && ((x > 0 && !m[p - 1])
                        || (x + 1 < w && !m[p + 1])
                        || (y > 0 && !m[p - w])
                        || (y + 1 < h && !m[p + w]));
            }
        },
    );
    out
}

/// Connected components of the pixels where `m` is `want`, 8- or
/// 4-connected: each component's size and whether it touches the frame's
/// edge. One thread, a stack, in scan order.
fn components(m: &[bool], w: usize, h: usize, want: bool, eight: bool) -> Vec<(u64, bool)> {
    let mut seen = vec![false; w * h];
    let mut stack = Vec::new();
    let mut out = Vec::new();
    for start in 0..w * h {
        if seen[start] || m[start] != want {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        let (mut size, mut edge) = (0u64, false);
        while let Some(p) = stack.pop() {
            size += 1;
            let (x, y) = ((p % w) as isize, (p / w) as isize);
            if x == 0 || y == 0 || x as usize + 1 == w || y as usize + 1 == h {
                edge = true;
            }
            for (dx, dy) in [
                (-1, 0),
                (1, 0),
                (0, -1),
                (0, 1),
                (-1, -1),
                (1, -1),
                (-1, 1),
                (1, 1),
            ]
            .into_iter()
            .take(if eight { 8 } else { 4 })
            {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                    continue;
                }
                let q = ny as usize * w + nx as usize;
                if !seen[q] && m[q] == want {
                    seen[q] = true;
                    stack.push(q);
                }
            }
        }
        out.push((size, edge));
    }
    out
}

fn shape(m: &[bool], w: usize, h: usize) -> MaskShapeStats {
    let pixels = m.iter().filter(|&&v| v).count() as u64;
    let parts = components(m, w, h, true, true);
    let largest = parts.iter().map(|&(s, _)| s).max().unwrap_or(0);
    let holes: Vec<u64> = components(m, w, h, false, false)
        .into_iter()
        .filter(|&(_, edge)| !edge)
        .map(|(s, _)| s)
        .collect();
    let mut perimeter = 0u64;
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for p in 0..w * h {
        if !m[p] {
            continue;
        }
        let (x, y) = (p % w, p / w);
        perimeter += u64::from(x == 0 || !m[p - 1])
            + u64::from(x + 1 == w || !m[p + 1])
            + u64::from(y == 0 || !m[p - w])
            + u64::from(y + 1 == h || !m[p + w]);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    let bounds = (pixels > 0).then(|| MaskBounds {
        x: x0 as u32,
        y: y0 as u32,
        width: (x1 - x0 + 1) as u32,
        height: (y1 - y0 + 1) as u32,
    });
    MaskShapeStats {
        pixels,
        area_fraction: pixels as f64 / (w * h) as f64,
        components: parts.len() as u32,
        largest_share: (pixels > 0).then_some(largest as f64 / pixels as f64),
        holes: holes.len() as u32,
        hole_pixels: holes.iter().sum(),
        perimeter,
        fragmentation: (pixels > 0).then(|| (perimeter as f64).powi(2) / pixels as f64),
        bounds_normalised: bounds.map(|b| NormalisedBounds {
            x: b.x as f64 / w as f64,
            y: b.y as f64 / h as f64,
            width: b.width as f64 / w as f64,
            height: b.height as f64 / h as f64,
        }),
        bounds,
    }
}

/// The squared Euclidean distance from every pixel to the nearest `site`,
/// exactly (Felzenszwalb & Huttenlocher): rows, then columns, each line on
/// its own, on threads. A pixel with no site anywhere is `far` or more,
/// where `far` exceeds any distance inside the frame. Every value is a
/// whole number below 2⁵³, so the `f64`s hold them exactly.
fn distance_sq(sites: &[bool], w: usize, h: usize, threads: usize) -> Vec<f64> {
    let far = ((w + h) * (w + h)) as f64 + 1.0;
    let mut d = vec![0f64; w * h];
    // The rows: each set from its sites and transformed on its own.
    par::for_each_run_min(
        &mut d,
        w,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            let mut line = Line::new(w);
            for (r, row) in run.chunks_mut(w).enumerate() {
                let at = (first + r) * w;
                for (v, &s) in row.iter_mut().zip(&sites[at..at + w]) {
                    *v = if s { 0.0 } else { far };
                }
                line.transform(row);
            }
        },
    );
    let cols = par::map_ranges_min(
        w,
        par::min_rows(h),
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut line = Line::new(h);
            let mut col = vec![0.0; h];
            let mut out = Vec::with_capacity(count * h);
            for x in first..first + count {
                for (y, v) in col.iter_mut().enumerate() {
                    *v = d[y * w + x];
                }
                line.transform(&mut col);
                out.extend_from_slice(&col);
            }
            (first, out)
        },
    );
    // The columns back into rows, in runs of rows (Pass 124, P6: this
    // scatter ran serially, a quarter of S6-measure). Copies only.
    par::for_each_run_min(
        &mut d,
        w,
        par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (r, row) in run.chunks_mut(w).enumerate() {
                let y = first + r;
                for (x0, out) in &cols {
                    for (i, col) in out.chunks(h).enumerate() {
                        row[x0 + i] = col[y];
                    }
                }
            }
        },
    );
    d
}

/// One line's lower envelope of parabolas, its buffers kept between lines.
struct Line {
    f: Vec<f64>,
    v: Vec<usize>,
    z: Vec<f64>,
}

impl Line {
    fn new(n: usize) -> Self {
        Line {
            f: vec![0.0; n],
            v: vec![0; n],
            z: vec![0.0; n + 1],
        }
    }

    /// `d[q] ← min_p (q − p)² + d[p]` over the line.
    fn transform(&mut self, d: &mut [f64]) {
        let n = d.len();
        self.f[..n].copy_from_slice(d);
        let (f, v, z) = (&self.f, &mut self.v, &mut self.z);
        let mut k = 0usize;
        v[0] = 0;
        z[0] = f64::NEG_INFINITY;
        z[1] = f64::INFINITY;
        for q in 1..n {
            let qf = q as f64;
            loop {
                let p = v[k];
                let pf = p as f64;
                let s = ((f[q] + qf * qf) - (f[p] + pf * pf)) / (2.0 * (qf - pf));
                if s <= z[k] {
                    // z[0] is −∞, so k is above 0 here.
                    k -= 1;
                    continue;
                }
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
        k = 0;
        for (q, out) in d.iter_mut().enumerate() {
            let qf = q as f64;
            while z[k + 1] < qf {
                k += 1;
            }
            let p = v[k];
            let dx = qf - p as f64;
            *out = dx * dx + f[p];
        }
    }
}

/// The share of `from`'s pixels within `tol` of a `to` pixel, given `to`'s
/// squared distances; `None` when `from` has none.
fn within(from: &[bool], to_dist: Option<&[f64]>, tol: u32, threads: usize) -> Option<f64> {
    let n = from.iter().filter(|&&b| b).count();
    if n == 0 {
        return None;
    }
    let Some(dist) = to_dist else {
        return Some(0.0);
    };
    let t2 = tol as f64 * tol as f64;
    // An integer count per run, summed (Pass 124, P6).
    let hit: usize = par::map_ranges(from.len(), threads, |first, count| {
        from[first..first + count]
            .iter()
            .zip(&dist[first..first + count])
            .filter(|&(&b, &d)| b && d <= t2)
            .count()
    })
    .iter()
    .sum();
    Some(hit as f64 / n as f64)
}

fn comparison(
    a: &[bool],
    a_edge: &[bool],
    b: &[bool],
    w: usize,
    h: usize,
    tol: u32,
    threads: usize,
) -> MaskComparison {
    // Integer counts per run, summed: exact at any thread count.
    let counts = par::map_ranges(a.len(), threads, |first, count| {
        let (mut inter, mut union) = (0u64, 0u64);
        for (&x, &y) in a[first..first + count].iter().zip(&b[first..first + count]) {
            inter += u64::from(x && y);
            union += u64::from(x || y);
        }
        (inter, union)
    });
    let (inter, union) = counts
        .iter()
        .fold((0u64, 0u64), |(i, u), (ci, cu)| (i + ci, u + cu));
    let b_edge = boundary_of(b, w, h, threads);
    let (pr, rc) = if a_edge.contains(&true) && b_edge.contains(&true) {
        let da = distance_sq(a_edge, w, h, threads);
        let db = distance_sq(&b_edge, w, h, threads);
        (
            within(a_edge, Some(&db), tol, threads),
            within(&b_edge, Some(&da), tol, threads),
        )
    } else {
        (None, None)
    };
    let f = match (pr, rc) {
        (Some(p), Some(r)) if p + r > 0.0 => Some(2.0 * p * r / (p + r)),
        (Some(_), Some(_)) => Some(0.0),
        _ => None,
    };
    MaskComparison {
        iou: (union > 0).then_some(inter as f64 / union as f64),
        boundary_precision: pr,
        boundary_recall: rc,
        boundary_f: f,
    }
}

/// The nearest-rank `p`th percentile of sorted `v` (not empty): the value at
/// rank `⌈p/100 · n⌉`, at least the first.
fn nearest_rank(v: &[f64], p: f64) -> f64 {
    let rank = ((p / 100.0) * v.len() as f64).ceil() as usize;
    v[rank.clamp(1, v.len()) - 1]
}

fn spread(mut v: Vec<f64>) -> Option<DepthSpread> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(DepthSpread {
        median: nearest_rank(&v, 50.0),
        iqr: nearest_rank(&v, 75.0) - nearest_rank(&v, 25.0),
    })
}

fn depth_agreement(
    d: &DepthCheck,
    mask: &[bool],
    boundary: &[bool],
    (w, h): (u32, u32),
    threads: usize,
    cap: Cap<'_>,
) -> Result<DepthAgreement, PixlError> {
    let (samples, dw, dh) = read(&d.plane, "depth.plane", cap)?;
    same_size((dw, dh), (w, h), "depth.plane")?;
    let depth: Vec<f64> = match samples {
        Samples::Codes(c) => c.iter().map(|&v| v as f64 / 65535.0).collect(),
        Samples::Floats(f) => f.iter().map(|&v| v as f64).collect(),
    };
    let (wu, hu) = (w as usize, h as usize);
    let (mut inside, mut outside) = (Vec::new(), Vec::new());
    for (&m, &v) in mask.iter().zip(&depth) {
        if m {
            inside.push(v);
        } else {
            outside.push(v);
        }
    }
    let (inside, outside) = (spread(inside), spread(outside));
    let ratio = |a: f64, b: f64| (b != 0.0).then_some(a / b);
    let (median_ratio, iqr_ratio) = match (inside, outside) {
        (Some(i), Some(o)) => (ratio(i.median, o.median), ratio(i.iqr, o.iqr)),
        _ => (None, None),
    };

    // Sobel's magnitude, each row on its own.
    let mut mag = vec![0.0f64; wu * hu];
    par::for_each_run_min(
        &mut mag,
        wu,
        par::min_rows(wu),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            let v = |x: isize, y: isize| depth[reflect(y, hu) * wu + reflect(x, wu)];
            for (i, out) in run.iter_mut().enumerate() {
                let (x, y) = ((i % wu) as isize, (first + i / wu) as isize);
                let gx = (v(x + 1, y - 1) + 2.0 * v(x + 1, y) + v(x + 1, y + 1))
                    - (v(x - 1, y - 1) + 2.0 * v(x - 1, y) + v(x - 1, y + 1));
                let gy = (v(x - 1, y + 1) + 2.0 * v(x, y + 1) + v(x + 1, y + 1))
                    - (v(x - 1, y - 1) + 2.0 * v(x, y - 1) + v(x + 1, y - 1));
                *out = (gx * gx + gy * gy).sqrt() / 8.0;
            }
        },
    );
    let mut sorted = mag.clone();
    sorted.sort_by(f64::total_cmp);
    let edge_threshold = nearest_rank(&sorted, d.edge_percentile as f64);
    let edges: Vec<bool> = mag
        .iter()
        .map(|&m| m > 0.0 && m >= edge_threshold)
        .collect();
    let depth_edges = edges.iter().filter(|&&e| e).count() as u64;
    let dist = (depth_edges > 0).then(|| distance_sq(&edges, wu, hu, threads));
    Ok(DepthAgreement {
        inside,
        outside,
        median_ratio,
        iqr_ratio,
        edge_threshold,
        depth_edges,
        boundary_alignment: within(boundary, dist.as_deref(), d.edge_tolerance, threads),
    })
}

/// Mirror reflection about the edge pixel: −1 → 1, n → n − 2.
#[inline]
pub(crate) fn reflect(i: isize, n: usize) -> usize {
    if i >= 0 && (i as usize) < n {
        return i as usize;
    }
    if n == 1 {
        return 0;
    }
    let n = n as isize;
    let period = 2 * (n - 1);
    let mut i = i.rem_euclid(period);
    if i >= n {
        i = period - i;
    }
    i as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(sites: &[bool], w: usize, h: usize) -> Vec<f64> {
        (0..w * h)
            .map(|p| {
                let (x, y) = ((p % w) as f64, (p / w) as f64);
                (0..w * h)
                    .filter(|&q| sites[q])
                    .map(|q| {
                        let (qx, qy) = ((q % w) as f64, (q / w) as f64);
                        (x - qx).powi(2) + (y - qy).powi(2)
                    })
                    .fold(f64::INFINITY, f64::min)
            })
            .collect()
    }

    /// Pass 124 (P6): at 120 × 90 the rows split into runs; the
    /// transform is still the brute force's at any thread count, and the
    /// boundary and a comparison's counts are the same at 1 thread and 7.
    #[test]
    fn the_parallel_passes_are_exact_across_runs() {
        let (w, h) = (120, 90);
        let mut s = 0x2545_f491u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let sites: Vec<bool> = (0..w * h).map(|_| next().is_multiple_of(53)).collect();
        // At least two runs of rows at 7 threads.
        assert!(h >= 2 * par::min_rows(w));
        let want = brute(&sites, w, h);
        for threads in [1, 3, 7] {
            assert_eq!(distance_sq(&sites, w, h, threads), want, "{threads}");
        }
        // Two blobs, one shifted: their boundaries, IoU and boundary F.
        let blob = |cx: f64, cy: f64| -> Vec<bool> {
            (0..w * h)
                .map(|p| {
                    let (x, y) = ((p % w) as f64, (p / w) as f64);
                    (x - cx).powi(2) / 900.0 + (y - cy).powi(2) / 400.0 < 1.0
                })
                .collect()
        };
        let (a, b) = (blob(60.0, 45.0), blob(66.0, 41.0));
        let a_edge = boundary_of(&a, w, h, 1);
        assert_eq!(boundary_of(&a, w, h, 7), a_edge);
        let one = comparison(&a, &a_edge, &b, w, h, 2, 1);
        let seven = comparison(&a, &a_edge, &b, w, h, 2, 7);
        assert_eq!(format!("{one:?}"), format!("{seven:?}"));
        assert!(one.iou.is_some_and(|v| v > 0.5 && v < 1.0), "{one:?}");
    }

    #[test]
    fn diagonal_pixels_are_one_component_and_their_gap_no_hole() {
        // 8-connected selection, 4-connected background.
        let (w, h) = (4, 4);
        let m: Vec<bool> = (0..16usize).map(|p| p.is_multiple_of(5)).collect();
        let s = shape(&m, w, h);
        assert_eq!((s.components, s.holes), (1, 0));
    }

    #[test]
    fn nearest_rank_is_the_ranked_value() {
        let v = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(nearest_rank(&v, 50.0), 2.0);
        assert_eq!(nearest_rank(&v, 0.0), 1.0);
        assert_eq!(nearest_rank(&v, 100.0), 4.0);
        assert_eq!(nearest_rank(&v, 75.0), 3.0);
    }
}
