//! Resampling and the explicit pixel conversions a caller can ask for.
//!
//! Nothing here runs unless the request asked for it.

use fast_image_resize::images::Image as FirImage;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};

use crate::error::PixlError;
use crate::image::Image;
use crate::request::{Depth, Resampler, Resize};

/// How many of an interleaved buffer's channels carry colour, as opposed to alpha.
pub(crate) fn colour_channels(channels: u8) -> u8 {
    if channels <= 2 { 1 } else { 3 }
}

/// Whether an interleaved buffer of this many channels ends with an alpha channel.
pub(crate) fn has_alpha(channels: u8) -> bool {
    channels == 2 || channels == 4
}

/// [`target_size`] for a picture of `width × height` — the size it will have
/// by the time it is resampled, after any framing or region.
pub fn target_size_for(width: u32, height: u32, resize: Resize) -> Option<(u32, u32)> {
    let img = (width, height);
    match resize {
        Resize::None => None,
        Resize::Exact { width, height } => Some((width, height)),
        Resize::Scale { factor } => {
            let w = ((img.0 as f64) * factor as f64).round().max(1.0) as u32;
            let h = ((img.1 as f64) * factor as f64).round().max(1.0) as u32;
            Some((w, h))
        }
    }
}

fn pixel_type(channels: u8, depth: Depth) -> Result<PixelType, PixlError> {
    Ok(match (depth, channels) {
        (Depth::Eight, 1) => PixelType::U8,
        (Depth::Eight, 2) => PixelType::U8x2,
        (Depth::Eight, 3) => PixelType::U8x3,
        (Depth::Eight, 4) => PixelType::U8x4,
        (Depth::Sixteen, 1) => PixelType::U16,
        (Depth::Sixteen, 2) => PixelType::U16x2,
        (Depth::Sixteen, 3) => PixelType::U16x3,
        (Depth::Sixteen, 4) => PixelType::U16x4,
        _ => {
            return Err(PixlError::unsupported(
                "resize",
                format!("no resampler for {channels} channels at {:?}", depth),
            ));
        }
    })
}

fn algorithm(resampler: Resampler) -> Result<ResizeAlg, PixlError> {
    Ok(match resampler {
        Resampler::Nearest => ResizeAlg::Nearest,
        Resampler::Bilinear => ResizeAlg::Convolution(FilterType::Bilinear),
        Resampler::CatmullRom => ResizeAlg::Convolution(FilterType::CatmullRom),
        Resampler::Lanczos3 => ResizeAlg::Convolution(FilterType::Lanczos3),
        // The model path never reaches the kernel resampler: `color::apply::run`
        // routes `Ai` to the upscaler first. Refusing here is the backstop that
        // keeps a routing mistake from becoming a silent Lanczos.
        Resampler::Ai => {
            return Err(PixlError::NotImplemented {
                feature: "ai-upscale via the kernel resampler".into(),
            });
        }
    })
}

/// `f32` colour (`cc` channels) and its alpha plane from `from` to `to`:
/// the colour premultiplied by the alpha, both resized, the colour divided
/// back and the alpha clamped to `0..=1`. An `f32` image's resize, and the
/// enhance chain's encoded egress before it quantises (Pass 95b). Computed
/// over `window` as [`resize_f32_window`] is (the buffers hold its rows).
#[expect(clippy::too_many_arguments)]
pub(crate) fn resize_f32_with_alpha(
    mut colour: Vec<f32>,
    alpha: Option<Vec<f32>>,
    src: (u32, u32),
    cc: u8,
    to: (u32, u32),
    window: ResizeWindow,
    resampler: Resampler,
    threads: usize,
) -> Result<(Vec<f32>, Option<Vec<f32>>), PixlError> {
    if let Some(a) = &alpha {
        premultiply(&mut colour, a, cc, threads);
    }
    let mut colour = resize_f32_window(colour, src, cc, to, window, resampler, threads)?;
    let alpha = alpha
        .map(|a| resize_f32_window(a, src, 1, to, window, resampler, threads))
        .transpose()?;
    if let Some(a) = &alpha {
        unpremultiply(&mut colour, a, cc, threads);
    }
    // Held after the colour is divided by it, so no colour moves.
    Ok((colour, alpha.map(clamp_alpha)))
}

/// Native-endian `f32` samples out of an `f32` image's bytes.
pub(crate) fn f32_samples(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// `bytes`, pixels of `pixel` samples of `depth` each, as floats by `convert`,
/// piece by piece from the last to the first, the bytes handed back as they
/// are read: a 100 MP frame's two forms never stand whole beside each other.
/// `convert` answers a pixel from that pixel alone.
pub(crate) fn floats_of<E>(
    mut bytes: Vec<u8>,
    pixel: usize,
    depth: Depth,
    convert: impl Fn(&[u8]) -> Result<Vec<f32>, E>,
) -> Result<Vec<f32>, E> {
    /// Pixels between two shrinks.
    const PIECE: usize = 1 << 22;
    let sample = depth.bytes();
    let mut out = vec![0f32; bytes.len() / sample];
    for first in (0..out.len()).step_by(PIECE * pixel).rev() {
        let end = bytes.len() / sample;
        out[first..end].copy_from_slice(&convert(&bytes[first * sample..end * sample])?);
        bytes.truncate(first * sample);
        bytes.shrink_to_fit();
    }
    Ok(out)
}

/// [`f32_samples`] of bytes nothing else needs ([`floats_of`]).
pub(crate) fn f32_samples_of(bytes: Vec<u8>) -> Vec<f32> {
    let Ok(out) = floats_of(bytes, 1, Depth::F32, |b| {
        Ok::<_, std::convert::Infallible>(f32_samples(b))
    });
    out
}

/// The inverse of [`f32_samples`].
pub(crate) fn f32_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 4);
    for v in samples {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

/// Resample `img` to `(width, height)` with the caller's kernel. Integer
/// samples only; [`resize_image`] takes every depth.
pub fn resize(
    img: Image,
    width: u32,
    height: u32,
    resampler: Resampler,
) -> Result<Image, PixlError> {
    if img.width == width && img.height == height {
        return Ok(img);
    }
    let alg = algorithm(resampler)?;
    let ptype = pixel_type(img.channels, img.depth)?;

    let Image {
        width: sw,
        height: sh,
        channels,
        depth,
        data,
        meta,
    } = img;

    let src = FirImage::from_vec_u8(sw, sh, data, ptype)
        .map_err(|e| PixlError::unsupported("resize", format!("source buffer rejected: {e}")))?;
    let mut dst = FirImage::new(width, height, ptype);

    Resizer::new()
        .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(alg))
        .map_err(|e| PixlError::unsupported("resize", e))?;

    Ok(Image {
        width,
        height,
        channels,
        depth,
        data: dst.into_vec(),
        meta,
    })
}

// ── Linear-light resampling ───────────────────────────────────────────────────

/// The float resampler takes colour only — one or three channels. Alpha is
/// split off, and the colour premultiplied by it, before a float resample
/// (see `color::apply`), so `fast_image_resize`'s own alpha handling, which
/// would premultiply a second time, is never asked for.
fn float_pixel_type(channels: u8) -> Result<PixelType, PixlError> {
    Ok(match channels {
        1 => PixelType::F32,
        3 => PixelType::F32x3,
        n => {
            return Err(PixlError::unsupported(
                "resize",
                format!(
                    "the float resampler takes 1 or 3 colour channels (alpha is split off first), got {n}"
                ),
            ));
        }
    })
}

/// [`resize_f32`] of a straight alpha plane, held in `0..=1` after (Pass
/// 98): a kernel's lobes overshoot, and an alpha past `0..=1` means
/// nothing. Integer outputs clamp it when they round, so only an F32
/// output's alpha moves. Only the model paths resize a lone alpha plane.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resize_alpha(
    data: Vec<f32>,
    src_w: u32,
    src_h: u32,
    width: u32,
    height: u32,
    resampler: Resampler,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    resize_f32(data, src_w, src_h, 1, width, height, resampler, threads).map(clamp_alpha)
}

/// An alpha plane held in `0..=1` (see `resize_alpha`).
pub(crate) fn clamp_alpha(mut a: Vec<f32>) -> Vec<f32> {
    a.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    a
}

/// Resample interleaved `f32` samples. Used for the linear-light path, where the
/// samples are scene-linear rather than display-encoded.
///
/// `fast_image_resize` is separable: for `f32` it runs a horizontal pass over
/// the source rows into a `width × src_h` buffer, then a vertical pass from
/// that into the output, every output sample a sum of `f64` products taken in
/// tap order and cast to `f32` once, one row (or one column) at a time. So
/// the work is cut the way the arithmetic already is, on `threads` scoped
/// threads: the horizontal pass in bands of source rows (a crop `0, y0, src_w,
/// n` into those rows of one buffer), the vertical pass in bands of output
/// columns (a crop `x0, 0, n, src_h` of that buffer), each band a call of its
/// own with exactly the coefficients the whole-image call computes — they
/// depend only on the full source size, the crop's integral offset shifts
/// which rows or columns are read, never how they are summed. The result is
/// bit-identical to one call over the whole image, at any thread count
/// (`resize_f32_in_bands_is_the_single_call_bit_for_bit`). `Nearest` has no
/// arithmetic worth cutting and stays one call.
#[expect(clippy::too_many_arguments)]
pub(crate) fn resize_f32(
    data: Vec<f32>,
    src_w: u32,
    src_h: u32,
    channels: u8,
    width: u32,
    height: u32,
    resampler: Resampler,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    resize_f32_window(
        data,
        (src_w, src_h),
        channels,
        (width, height),
        ResizeWindow::whole(src_h, width),
        resampler,
        threads,
    )
}

/// The part of a resize [`resize_f32_window`] computes: the source rows its
/// buffer holds (`rows`: first, count) and the output columns it returns
/// (`cols`: first, count).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResizeWindow {
    pub rows: (u32, u32),
    pub cols: (u32, u32),
}

impl ResizeWindow {
    /// Every source row of a `src_h`-row source, every column of a
    /// `width`-column output.
    pub(crate) fn whole(src_h: u32, width: u32) -> ResizeWindow {
        ResizeWindow {
            rows: (0, src_h),
            cols: (0, width),
        }
    }

    /// The window serving output rectangle `(x, y, w, h)` of a `src → dst`
    /// resize by `resampler`: every source row and column a tap of it can
    /// read (each kernel's support widened by the minification and a pixel
    /// to spare), clamped to the source, and the output's columns. Returns
    /// the window and the source columns (first, count) it needs.
    pub(crate) fn serving(
        (x, y, w, h): (u32, u32, u32, u32),
        (sw, sh): (u32, u32),
        (dw, dh): (u32, u32),
        resampler: Resampler,
    ) -> (ResizeWindow, (u32, u32)) {
        let support = match resampler {
            Resampler::Nearest => 0.5,
            Resampler::Bilinear => 1.0,
            Resampler::CatmullRom => 2.0,
            // A model's, refused by `algorithm` before any tap is read.
            Resampler::Lanczos3 | Resampler::Ai => 3.0,
        };
        let span = |o: u32, n: u32, s: u32, d: u32| {
            let scale = f64::from(s) / f64::from(d);
            let reach = support * scale.max(1.0) + 1.0;
            let lo = (f64::from(o) + 0.5) * scale - reach;
            let hi = (f64::from(o + n) - 0.5) * scale + reach;
            let lo = lo.floor().clamp(0.0, f64::from(s)) as u32;
            let hi = (hi.ceil() + 1.0).clamp(0.0, f64::from(s)) as u32;
            (lo, hi.saturating_sub(lo))
        };
        (
            ResizeWindow {
                rows: span(y, h, sh, dh),
                cols: (x, w),
            },
            span(x, w, sw, dw),
        )
    }
}

/// [`resize_f32`] computed in part: `data` holds `window.rows` of a
/// `src_w × src_h` source (every column; a column no wanted tap reads may
/// hold anything), and the result is output columns `window.cols` over
/// every output row, `cols.1 × height`. An output sample whose taps all
/// fall in the held rows and in the columns that hold the picture is the
/// whole call's, bit for bit: the horizontal pass runs on the held rows
/// only (a row's arithmetic reads no other row), the vertical pass on the
/// wanted columns only (a column's reads no other column), each exactly as
/// the whole call's bands run; rows outside the window are zeros. `Nearest`
/// is one call over a zero-padded source; a resize to the source's own size
/// is a copy.
pub(crate) fn resize_f32_window(
    data: Vec<f32>,
    (src_w, src_h): (u32, u32),
    channels: u8,
    (width, height): (u32, u32),
    window: ResizeWindow,
    resampler: Resampler,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let alg = algorithm(resampler)?;
    let ptype = float_pixel_type(channels)?;
    let ch = channels as usize;
    let options = ResizeOptions::new().resize_alg(alg).use_alpha(false);
    let (row0, held) = (window.rows.0 as usize, window.rows.1 as usize);
    let (col0, n) = (window.cols.0 as usize, window.cols.1 as usize);
    if data.len() != src_w as usize * held * ch
        || row0 + held > src_h as usize
        || col0 + n > width as usize
    {
        return Err(PixlError::invariant(
            "resize",
            "a resize window outside its source or output",
        ));
    }
    // The held rows in a full-height source, zeros elsewhere.
    let padded = |data: Vec<f32>, row: usize| -> Vec<f32> {
        if held == src_h as usize {
            return data;
        }
        let mut full = vec![0f32; row * src_h as usize];
        full[row0 * row..(row0 + held) * row].copy_from_slice(&data);
        full
    };
    let columns = |full: Vec<f32>, w: usize| -> Vec<f32> {
        if (col0, n) == (0, w) {
            return full;
        }
        full.chunks_exact(w * ch)
            .flat_map(|r| &r[col0 * ch..(col0 + n) * ch])
            .copied()
            .collect()
    };

    if (src_w, src_h) == (width, height) {
        return Ok(columns(padded(data, width as usize * ch), width as usize));
    }
    if matches!(alg, ResizeAlg::Nearest) {
        let full = padded(data, src_w as usize * ch);
        let mut out = vec![0f32; width as usize * height as usize * ch];
        fir_resize(
            &full, src_w, src_h, &mut out, width, height, ptype, &options,
        )?;
        return Ok(columns(out, width as usize));
    }

    // Horizontal: the held source rows, cut into bands of rows, into a
    // full-height buffer.
    let across = if width != src_w {
        let row = width as usize * ch;
        let mut tmp = vec![0f32; row * src_h as usize];
        let done: Result<(), PixlError> = crate::par::map_runs_min(
            &mut tmp[row0 * row..(row0 + held) * row],
            row,
            crate::par::min_rows(width as usize),
            &crate::par::Threads::Scoped(threads as u32),
            |first, band| {
                let rows = (band.len() / row) as u32;
                let crop = options.crop(0.0, first as f64, src_w as f64, rows as f64);
                fir_resize(&data, src_w, held as u32, band, width, rows, ptype, &crop)
            },
        )
        .into_iter()
        .collect();
        done?;
        tmp
    } else {
        padded(data, src_w as usize * ch)
    };
    if height == src_h {
        return Ok(columns(across, width as usize));
    }

    // Vertical: bands of the wanted output columns, each written to a
    // buffer of its own and interleaved back row by row.
    let bands: Vec<(usize, usize, Vec<f32>)> = crate::par::map_ranges_min(
        n,
        crate::par::min_rows(height as usize),
        &crate::par::Threads::Scoped(threads as u32),
        |x0, k| {
            let mut band = vec![0f32; k * height as usize * ch];
            let crop = options.crop((col0 + x0) as f64, 0.0, k as f64, src_h as f64);
            fir_resize(
                &across, width, src_h, &mut band, k as u32, height, ptype, &crop,
            )
            .map(|()| (x0, k, band))
        },
    )
    .into_iter()
    .collect::<Result<_, _>>()?;
    drop(across);
    let row = n * ch;
    let mut out = vec![0f32; row * height as usize];
    let bands = &bands;
    crate::par::for_each_run_min(
        &mut out,
        row,
        crate::par::min_rows(n),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (r, dst) in rows.chunks_exact_mut(row).enumerate() {
                let y = first + r;
                for (x0, k, band) in bands {
                    let src = &band[y * k * ch..(y + 1) * k * ch];
                    dst[x0 * ch..(x0 + k) * ch].copy_from_slice(src);
                }
            }
        },
    );
    Ok(out)
}

/// The rectangle `(x, y, w, h)` of a `src_w × src_h` float buffer — in source
/// pixels, fractional edges allowed — resampled to `width × height` with
/// `resampler`, in one `fast_image_resize` call: the kernel is placed at the
/// rectangle's own sub-pixel positions, so a plane on a model's grid comes
/// back to a frame without first being cut to whole pixels. One call, so
/// the result depends on nothing but its arguments.
#[expect(clippy::too_many_arguments)]
pub(crate) fn resize_f32_rect(
    data: &[f32],
    src_w: u32,
    src_h: u32,
    channels: u8,
    (x, y, w, h): (f64, f64, f64, f64),
    width: u32,
    height: u32,
    resampler: Resampler,
) -> Result<Vec<f32>, PixlError> {
    let alg = algorithm(resampler)?;
    let ptype = float_pixel_type(channels)?;
    let options = ResizeOptions::new()
        .resize_alg(alg)
        .use_alpha(false)
        .crop(x, y, w, h);
    let mut out = vec![0f32; width as usize * height as usize * channels as usize];
    fir_resize(data, src_w, src_h, &mut out, width, height, ptype, &options)?;
    Ok(out)
}

/// One `fast_image_resize` call from a borrowed `src_w × src_h` buffer into a
/// borrowed `dst_w × dst_h` one — no copy on either side.
#[expect(clippy::too_many_arguments)]
fn fir_resize(
    src: &[f32],
    src_w: u32,
    src_h: u32,
    dst: &mut [f32],
    dst_w: u32,
    dst_h: u32,
    ptype: PixelType,
    options: &ResizeOptions,
) -> Result<(), PixlError> {
    let src =
        fast_image_resize::images::ImageRef::new(src_w, src_h, bytemuck::cast_slice(src), ptype)
            .map_err(|e| {
                PixlError::unsupported("resize", format!("source float buffer rejected: {e}"))
            })?;
    let mut dst = FirImage::from_slice_u8(dst_w, dst_h, bytemuck::cast_slice_mut(dst), ptype)
        .map_err(|e| {
            PixlError::unsupported("resize", format!("output float buffer rejected: {e}"))
        })?;
    Resizer::new()
        .resize(&src, &mut dst, options)
        .map_err(|e| PixlError::unsupported("resize", e))
}

/// Split interleaved pixels into a colour-only buffer and an alpha-only buffer.
///
/// Alpha is separated because it is not colour: it carries no profile, must not
/// be transformed by a colour engine, and is the one channel that has to be
/// premultiplied before resampling.
///
/// This and the helpers below are copies and per-sample arithmetic, cut into
/// runs of whole pixels on `threads` scoped threads; each output sample reads
/// only its own pixel, so the result does not depend on the cut.
pub(crate) fn split_alpha(
    data: &[u8],
    channels: u8,
    depth: Depth,
    threads: usize,
) -> (std::borrow::Cow<'_, [u8]>, Option<Vec<u8>>) {
    if !has_alpha(channels) {
        return (data.into(), None);
    }
    let bpc = depth.bytes();
    let cw = colour_channels(channels) as usize * bpc;
    let stride = channels as usize * bpc;
    let count = data.len() / stride;
    let mut colours = vec![0u8; count * cw];
    let mut alphas = vec![0u8; count * bpc];
    crate::par::for_each_run(&mut colours, cw, threads, |first, run| {
        for (dst, px) in run
            .chunks_exact_mut(cw)
            .zip(data[first * stride..].chunks_exact(stride))
        {
            dst.copy_from_slice(&px[..cw]);
        }
    });
    crate::par::for_each_run(&mut alphas, bpc, threads, |first, run| {
        for (dst, px) in run
            .chunks_exact_mut(bpc)
            .zip(data[first * stride..].chunks_exact(stride))
        {
            dst.copy_from_slice(&px[cw..]);
        }
    });
    (colours.into(), Some(alphas))
}

/// Re-interleave a colour buffer with its alpha channel.
pub(crate) fn merge_alpha(
    colour: &[u8],
    alpha: Option<&[u8]>,
    colour_channels: u8,
    depth: Depth,
    threads: usize,
) -> Vec<u8> {
    let Some(alpha) = alpha else {
        return colour.to_vec();
    };
    let bpc = depth.bytes();
    let cstride = colour_channels as usize * bpc;
    let stride = cstride + bpc;
    let count = (colour.len() / cstride).min(alpha.len() / bpc);
    let mut out = vec![0u8; count * stride];
    crate::par::for_each_run(&mut out, stride, threads, |first, run| {
        let colours = colour[first * cstride..].chunks_exact(cstride);
        let alphas = alpha[first * bpc..].chunks_exact(bpc);
        for ((dst, c), a) in run.chunks_exact_mut(stride).zip(colours).zip(alphas) {
            dst[..cstride].copy_from_slice(c);
            dst[cstride..].copy_from_slice(a);
        }
    });
    out
}

/// Normalise integer alpha samples to 0.0–1.0.
pub(crate) fn alpha_to_f32(alpha: &[u8], depth: Depth, threads: usize) -> Vec<f32> {
    let bpc = depth.bytes();
    let mut out = vec![0f32; alpha.len() / bpc];
    crate::par::for_each_run(&mut out, 1, threads, |first, run| {
        let src = &alpha[first * bpc..];
        match depth {
            Depth::Eight => {
                for (v, &a) in run.iter_mut().zip(src) {
                    *v = a as f32 / 255.0;
                }
            }
            Depth::Sixteen => {
                for (v, a) in run.iter_mut().zip(src.as_chunks::<2>().0) {
                    *v = u16::from_ne_bytes([a[0], a[1]]) as f32 / 65535.0;
                }
            }
            Depth::F32 => {
                for (v, a) in run.iter_mut().zip(src.as_chunks::<4>().0) {
                    *v = f32::from_ne_bytes([a[0], a[1], a[2], a[3]]);
                }
            }
        }
    });
    out
}

/// The inverse of [`alpha_to_f32`].
pub(crate) fn alpha_from_f32(alpha: &[f32], depth: Depth, threads: usize) -> Vec<u8> {
    let bpc = depth.bytes();
    let mut out = vec![0u8; alpha.len() * bpc];
    crate::par::for_each_run(&mut out, bpc, threads, |first, run| {
        let src = &alpha[first..];
        match depth {
            Depth::Eight => {
                for (o, v) in run.iter_mut().zip(src) {
                    *o = (v * 255.0).round().clamp(0.0, 255.0) as u8;
                }
            }
            Depth::Sixteen => {
                for (o, v) in run.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                    o.copy_from_slice(
                        &((v * 65535.0).round().clamp(0.0, 65535.0) as u16).to_ne_bytes(),
                    );
                }
            }
            // Nothing rounds on the way into f32, and nothing clamps.
            Depth::F32 => {
                for (o, v) in run.as_chunks_mut::<4>().0.iter_mut().zip(src) {
                    o.copy_from_slice(&v.to_ne_bytes());
                }
            }
        }
    });
    out
}

/// Multiply colour by alpha ahead of resampling.
///
/// Without this, a transparent pixel's colour — which is arbitrary, and often
/// black — is averaged into its visible neighbours, producing dark fringes along
/// hard transparent edges.
pub(crate) fn premultiply(colour: &mut [f32], alpha: &[f32], channels: u8, threads: usize) {
    let ch = channels as usize;
    crate::par::for_each_run(colour, ch, threads, |first, run| {
        for (px, a) in run.chunks_exact_mut(ch).zip(&alpha[first..]) {
            for c in px {
                *c *= *a;
            }
        }
    });
}

/// The least alpha a colour is divided by when it is unpremultiplied (Pass
/// 98): a kernel's lobes leave alphas near 1e-7, and a colour divided by
/// one reached 1e7 or infinity. Below it the alpha is 0 at every integer
/// depth, and the colour is set to 0.
pub(crate) const UNPREMULTIPLY_FLOOR: f32 = 1.0 / 65535.0;

/// Undo [`premultiply`] after resampling. A pixel whose alpha is below
/// [`UNPREMULTIPLY_FLOOR`] gets colour 0 rather than a division by nearly
/// zero.
pub(crate) fn unpremultiply(colour: &mut [f32], alpha: &[f32], channels: u8, threads: usize) {
    let ch = channels as usize;
    crate::par::for_each_run(colour, ch, threads, |first, run| {
        for (px, a) in run.chunks_exact_mut(ch).zip(&alpha[first..]) {
            if a.is_nan() || *a < UNPREMULTIPLY_FLOOR {
                px.fill(0.0);
                continue;
            }
            for c in px {
                *c /= *a;
            }
        }
    });
}

// ── Explicit pixel conversions ────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_rounds_to_whole_pixels_and_never_hits_zero() {
        let scaled = |factor| target_size_for(101, 3, Resize::Scale { factor });
        assert_eq!(scaled(2.0), Some((202, 6)));
        assert_eq!(scaled(0.01), Some((1, 1)));
        assert_eq!(target_size_for(101, 3, Resize::None), None);
    }

    /// Each kernel by its closed form: an output sample is the kernel at
    /// the source centres' distances from its own centre `(i + ½)·s`, the
    /// support widened by the minification `s`, over the weights' sum (the
    /// sum runs over the source only, so an edge renormalises). Nearest
    /// takes the sample under the centre. A constant stays constant.
    #[test]
    fn an_impulse_gives_each_kernels_weights() {
        let sinc = |x: f64| match x == 0.0 {
            true => 1.0,
            false => (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x),
        };
        let triangle = |x: f64| (1.0 - x.abs()).max(0.0);
        let keys = |x: f64| match x.abs() {
            x if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
            x if x < 2.0 => ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0,
            _ => 0.0,
        };
        let lanczos = |x: f64| match x.abs() < 3.0 {
            true => sinc(x) * sinc(x / 3.0),
            false => 0.0,
        };
        let kernels: [(Resampler, &dyn Fn(f64) -> f64); 3] = [
            (Resampler::Bilinear, &triangle),
            (Resampler::CatmullRom, &keys),
            (Resampler::Lanczos3, &lanczos),
        ];
        let (sw, sh) = (16u32, 4u32);
        let run = |data: Vec<f32>, dw: u32, resampler| {
            resize_f32(data, sw, sh, 1, dw, sh, resampler, 1).unwrap()
        };
        let impulse: Vec<f32> = (0..sw * sh)
            .map(|i| if i % sw == 8 { 1.0 } else { 0.0 })
            .collect();
        for dw in [32u32, 8] {
            let s = f64::from(sw) / f64::from(dw);
            let widen = s.max(1.0);
            for (resampler, k) in kernels {
                let got = run(impulse.clone(), dw, resampler);
                for i in 0..dw {
                    let c = (f64::from(i) + 0.5) * s;
                    let at = |j: u32| k((f64::from(j) + 0.5 - c) / widen);
                    let want = at(8) / (0..sw).map(at).sum::<f64>();
                    let g = f64::from(got[i as usize]);
                    assert!(
                        (g - want).abs() < 1e-5,
                        "{resampler:?} to {dw}, sample {i}: {g}, the kernel gives {want}"
                    );
                }
                let flat = run(vec![0.25; (sw * sh) as usize], dw, resampler);
                assert!(
                    flat.iter().all(|v| (v - 0.25).abs() < 1e-6),
                    "{resampler:?}"
                );
            }
        }
        let got = run(impulse, 32, Resampler::Nearest);
        for (i, v) in got[..32].iter().enumerate() {
            assert_eq!(*v, if i / 2 == 8 { 1.0 } else { 0.0 }, "nearest, {i}");
        }
    }

    /// Premultiplied: what a transparent pixel holds reaches no colour, and
    /// no kernel's lobes push an alpha past 0 or 1.
    #[test]
    fn a_hard_alpha_edge_leaves_no_fringe() {
        let (sw, sh) = (16u32, 4u32);
        let alpha: Vec<f32> = (0..sw * sh)
            .map(|i| if i % sw < 8 { 1.0 } else { 0.0 })
            .collect();
        let colour: Vec<f32> = alpha
            .iter()
            .map(|a| if *a > 0.0 { 0.7 } else { 0.1 })
            .collect();
        for resampler in [
            Resampler::Bilinear,
            Resampler::CatmullRom,
            Resampler::Lanczos3,
        ] {
            let (colour, alpha) = resize_f32_with_alpha(
                colour.clone(),
                Some(alpha.clone()),
                (sw, sh),
                1,
                (32, sh),
                ResizeWindow::whole(sh, 32),
                resampler,
                1,
            )
            .unwrap();
            for (c, a) in colour.iter().zip(alpha.unwrap()) {
                assert!((0.0..=1.0).contains(&a), "{resampler:?}: alpha {a}");
                if a > 0.05 {
                    assert!((c - 0.7).abs() < 1e-4, "{resampler:?}: colour {c} at {a}");
                }
            }
        }
    }

    #[test]
    fn the_alpha_helpers_give_the_same_bytes_at_any_thread_count() {
        // Past `par`'s minimum run, so seven threads really cut the work.
        let n = 20_000usize;
        let noise = |i: usize| ((i * 2_654_435_761) >> 7) as u8;
        for depth in [Depth::Eight, Depth::Sixteen] {
            let bpc = depth.bytes();
            for channels in [2u8, 4] {
                let data: Vec<u8> = (0..n * channels as usize * bpc).map(noise).collect();
                let colour_ch = colour_channels(channels);
                let (c1, a1) = split_alpha(&data, channels, depth, 1);
                let (c7, a7) = split_alpha(&data, channels, depth, 7);
                assert_eq!((&c1, &a1), (&c7, &a7));
                // The old sequential split, byte for byte.
                let stride = channels as usize * bpc;
                let cw = colour_ch as usize * bpc;
                let want_c: Vec<u8> = data
                    .chunks_exact(stride)
                    .flat_map(|p| p[..cw].to_vec())
                    .collect();
                let want_a: Vec<u8> = data
                    .chunks_exact(stride)
                    .flat_map(|p| p[cw..].to_vec())
                    .collect();
                assert_eq!((c1.clone(), a1.clone()), (want_c.into(), Some(want_a)));
                let a = a1.unwrap();
                for threads in [1, 7] {
                    assert_eq!(merge_alpha(&c1, Some(&a), colour_ch, depth, threads), data);
                }
                let af1 = alpha_to_f32(&a, depth, 1);
                assert_eq!(af1, alpha_to_f32(&a, depth, 7));
                assert_eq!(alpha_from_f32(&af1, depth, 7), a, "the round trip is exact");
                let colour: Vec<f32> = (0..n * colour_ch as usize)
                    .map(|i| noise(i) as f32 / 7.0)
                    .collect();
                let (mut p1, mut p7) = (colour.clone(), colour.clone());
                premultiply(&mut p1, &af1, colour_ch, 1);
                premultiply(&mut p7, &af1, colour_ch, 7);
                assert_eq!(p1, p7);
                unpremultiply(&mut p1, &af1, colour_ch, 1);
                unpremultiply(&mut p7, &af1, colour_ch, 7);
                assert_eq!(p1, p7);
            }
        }
    }

    /// `resize_f32` as it was: one `fast_image_resize` call over the whole
    /// image. The reference the banded version must reproduce bit for bit.
    fn resize_f32_single_call(
        data: &[f32],
        src_w: u32,
        src_h: u32,
        channels: u8,
        width: u32,
        height: u32,
        resampler: Resampler,
    ) -> Vec<f32> {
        let alg = algorithm(resampler).unwrap();
        let ptype = float_pixel_type(channels).unwrap();
        let bytes: Vec<u8> = bytemuck::cast_slice(data).to_vec();
        let src = FirImage::from_vec_u8(src_w, src_h, bytes, ptype).unwrap();
        let mut dst = FirImage::new(width, height, ptype);
        Resizer::new()
            .resize(&src, &mut dst, &ResizeOptions::new().resize_alg(alg))
            .unwrap();
        bytemuck::cast_slice(&dst.into_vec()).to_vec()
    }

    #[test]
    fn resize_f32_in_bands_is_the_single_call_bit_for_bit() {
        // Values a working space holds: negatives, zeros of both signs, tiny
        // values and highlights far above 1.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = (state >> 40) as f32 / (1u64 << 24) as f32;
            match state % 11 {
                0 => -0.0,
                1 => -u * 0.2,
                2 => u * 12.0,
                3 => u * 1e-6,
                _ => u,
            }
        };
        let geometries = [
            (97, 61, 40, 33),   // down both ways
            (97, 61, 211, 150), // up both ways
            (97, 61, 40, 61),   // width only
            (97, 61, 97, 23),   // height only
            (1, 67, 1, 30),     // one column
            (67, 1, 30, 1),     // one row
            (640, 9, 2000, 17), // wide, many columns to band
            (10, 4, 10, 4096),  // narrow × tall: more column runs than columns divide
        ];
        for channels in [1u8, 3] {
            for &(sw, sh, tw, th) in &geometries {
                let data: Vec<f32> = (0..sw * sh * channels as u32).map(|_| next()).collect();
                for resampler in [
                    Resampler::Nearest,
                    Resampler::Bilinear,
                    Resampler::CatmullRom,
                    Resampler::Lanczos3,
                ] {
                    let want = resize_f32_single_call(&data, sw, sh, channels, tw, th, resampler);
                    for threads in [1, 2, 7] {
                        let got =
                            resize_f32(data.clone(), sw, sh, channels, tw, th, resampler, threads)
                                .unwrap();
                        assert_eq!(got.len(), want.len());
                        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                            assert_eq!(
                                g.to_bits(),
                                w.to_bits(),
                                "{channels} ch {sw}x{sh} → {tw}x{th} {resampler:?} at {threads} threads: sample {i} is {g}, the single call gives {w}"
                            );
                        }
                    }
                }
            }
        }
    }
}
