//! The transformations a HEIF states for its primary image (`irot`, `imir`,
//! `clap`), applied to decoded samples in association order as libheif applies
//! them: the picture every platform hands on is the one a viewer shows.

use super::heif::be32;
use crate::error::PixlError;
use crate::request::InputFormat;

fn decode_error(detail: impl Into<String>) -> PixlError {
    PixlError::decode(InputFormat::Heif, detail.into())
}

/// `data`, `w × h` of `px` bytes a pixel, through the transformations among
/// `props`, and its size after them.
pub(super) fn transformed(
    mut data: Vec<u8>,
    (mut w, mut h): (usize, usize),
    px: usize,
    props: &[([u8; 4], &[u8])],
    threads: usize,
) -> Result<(Vec<u8>, usize, usize), PixlError> {
    for (kind, payload) in props {
        match kind {
            b"irot" => {
                let quarters = payload.first().map_or(0, |b| b & 0x03);
                (data, w, h) = rotate_ccw(data, w, h, px, quarters, threads);
            }
            b"imir" => {
                let horizontal = payload.first().is_some_and(|b| b & 1 != 0);
                mirror(&mut data, w, h, px, horizontal);
            }
            b"clap" => {
                let (left, top, right, bottom) = clean_aperture(payload, w, h)?;
                data = crop(&data, w, px, left, top, right, bottom);
                (w, h) = (right - left + 1, bottom - top + 1);
            }
            _ => {}
        }
    }
    Ok((data, w, h))
}

/// The size `transformed` answers for a `w × h` picture.
#[cfg(any(not(feature = "libheif"), test))]
pub(super) fn transformed_size(
    (mut w, mut h): (usize, usize),
    props: &[([u8; 4], &[u8])],
) -> Result<(usize, usize), PixlError> {
    for (kind, payload) in props {
        match kind {
            b"irot" if payload.first().is_some_and(|b| b & 1 != 0) => (w, h) = (h, w),
            b"clap" => {
                let (left, top, right, bottom) = clean_aperture(payload, w, h)?;
                (w, h) = (right - left + 1, bottom - top + 1);
            }
            _ => {}
        }
    }
    Ok((w, h))
}

/// `irot`: `quarters` quarter turns counter-clockwise (libheif's
/// `ImagePlane::rotate_ccw`), on `threads` by output rows.
pub(super) fn rotate_ccw(
    buf: Vec<u8>,
    w: usize,
    h: usize,
    px: usize,
    quarters: u8,
    threads: usize,
) -> (Vec<u8>, usize, usize) {
    if quarters == 0 {
        return (buf, w, h);
    }
    let (ow, oh) = if quarters % 2 == 1 { (h, w) } else { (w, h) };
    let mut out = vec![0u8; buf.len()];
    crate::par::for_each_run_min(
        &mut out,
        ow * px,
        crate::par::min_rows(ow),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            for (n, line) in run.chunks_exact_mut(ow * px).enumerate() {
                let oy = first + n;
                // The source pixel of output pixel `ox` in row `oy`.
                let source = |ox: usize| match quarters {
                    1 => (ox * w + (w - 1 - oy)) * px,
                    2 => ((h - 1 - oy) * w + (w - 1 - ox)) * px,
                    _ => ((h - 1 - ox) * w + oy) * px,
                };
                match px {
                    3 => turn_row::<3>(&buf, line, source),
                    4 => turn_row::<4>(&buf, line, source),
                    6 => turn_row::<6>(&buf, line, source),
                    8 => turn_row::<8>(&buf, line, source),
                    _ => {
                        for (ox, d) in line.chunks_exact_mut(px).enumerate() {
                            d.copy_from_slice(&buf[source(ox)..][..px]);
                        }
                    }
                }
            }
        },
    );
    (out, ow, oh)
}

/// One output row of a turn, `N` bytes a pixel.
#[inline(always)]
fn turn_row<const N: usize>(buf: &[u8], line: &mut [u8], source: impl Fn(usize) -> usize) {
    for (ox, d) in line.as_chunks_mut::<N>().0.iter_mut().enumerate() {
        let at = source(ox);
        d.copy_from_slice(&buf[at..at + N]);
    }
}

/// `imir`: libheif reads axis 1 as a left–right flip and 0 as top–bottom
/// (`Box_imir::parse`, `ImagePlane::mirror_inplace`).
pub(super) fn mirror(buf: &mut [u8], w: usize, h: usize, px: usize, horizontal: bool) {
    if horizontal {
        for row in buf.chunks_exact_mut(w * px) {
            for x in 0..w / 2 {
                for k in 0..px {
                    row.swap(x * px + k, (w - 1 - x) * px + k);
                }
            }
        }
    } else {
        let line = w * px;
        for y in 0..h / 2 {
            let (top, bottom) = buf.split_at_mut((h - 1 - y) * line);
            top[y * line..(y + 1) * line].swap_with_slice(&mut bottom[..line]);
        }
    }
}

/// `clap`'s rectangle as libheif rounds it (`Box_clap::left_rounded` …):
/// the left edge rounded toward zero, the top, right and bottom to nearest,
/// then clamped into the picture. Exact rational arithmetic.
pub(super) fn clean_aperture(
    payload: &[u8],
    w: usize,
    h: usize,
) -> Result<(usize, usize, usize, usize), PixlError> {
    let field = |i: usize| be32(payload, 4 * i).map(i128::from);
    let signed = |i: usize| be32(payload, 4 * i).map(|v| i128::from(v as i32));
    let (
        Some(cw_n),
        Some(cw_d),
        Some(ch_n),
        Some(ch_d),
        Some(ho_n),
        Some(ho_d),
        Some(vo_n),
        Some(vo_d),
    ) = (
        field(0),
        field(1),
        field(2),
        field(3),
        signed(4),
        field(5),
        signed(6),
        field(7),
    )
    else {
        return Err(decode_error("the clean aperture box is too short"));
    };
    if cw_d == 0 || ch_d == 0 || ho_d == 0 || vo_d == 0 {
        return Err(decode_error(
            "the clean aperture box has a zero denominator",
        ));
    }
    // offset + (size − 1)/2 − (aperture − 1)/2, as n / d with d > 0.
    let corner = |off_n: i128, off_d: i128, size: usize, ap_n: i128, ap_d: i128| {
        let d = 2 * off_d * ap_d;
        let n = 2 * off_n * ap_d + (size as i128 - 1) * off_d * ap_d - (ap_n - ap_d) * off_d;
        (n, d)
    };
    let round = |n: i128, d: i128| (n + d / 2) / d;
    let (ln, ld) = corner(ho_n, ho_d, w, cw_n, cw_d);
    let left = ln / ld;
    let right = round(cw_n - cw_d + left * cw_d, cw_d);
    let (tn, td) = corner(vo_n, vo_d, h, ch_n, ch_d);
    let top = round(tn, td);
    let bottom = round(ch_n - ch_d + top * ch_d, ch_d);
    let left = left.max(0);
    let top = top.max(0);
    let right = right.min(w as i128 - 1);
    let bottom = bottom.min(h as i128 - 1);
    if left > right || top > bottom {
        return Err(decode_error("the clean aperture keeps no pixel"));
    }
    Ok((left as usize, top as usize, right as usize, bottom as usize))
}

/// The rectangle `left..=right × top..=bottom` of a `w`-wide buffer.
pub(super) fn crop(
    buf: &[u8],
    w: usize,
    px: usize,
    left: usize,
    top: usize,
    right: usize,
    bottom: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity((right - left + 1) * (bottom - top + 1) * px);
    for y in top..=bottom {
        out.extend_from_slice(&buf[(y * w + left) * px..(y * w + right + 1) * px]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_size_foretold_is_the_size_made() {
        // A 4 × 2 picture kept to its 3 × 2 middle, then a quarter turn.
        let clap: Vec<u8> = [3u32, 1, 2, 1, 0, 1, 0, 1]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        let props: Vec<([u8; 4], &[u8])> = vec![(*b"clap", &clap), (*b"irot", &[1])];
        let (data, w, h) = transformed((0..8).collect(), (4, 2), 1, &props, 1).unwrap();
        assert_eq!((w, h), (2, 3));
        assert_eq!(data.len(), 6);
        assert_eq!(transformed_size((4, 2), &props).unwrap(), (w, h));
    }
}
