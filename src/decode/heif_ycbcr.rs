//! A subsampled HEIF's colour, made by PIXL from its coded planes (Pass 72).
//!
//! libheif turns 4:2:0 and 4:2:2 into RGB with nearest-neighbour chroma by
//! default. Its bilinear option gets the outer two pixels of every edge
//! wrong (its border loops index the chroma at `cx / 2` for `cx`), up to 154
//! codes on the iPhone corpus. Core Image upsamples bilinearly, from chroma
//! sited at the centre of each block, with the edge repeated. So PIXL asks
//! libheif for the coded planes, untouched and untransformed, and does the
//! rest itself:
//!
//! 1. **The siting** (`heif_stream::siting`): what the stream states (an HEVC SPS's
//!    VUI `chroma_sample_loc_type_top_field` for 4:2:0, AV1's `av1C`
//!    `chroma_sample_position`), else the centre: the decision of
//!    2026-10-03, measured against macOS 27.0 (see [`ChromaSiting`]).
//! 2. **Bilinear upsampling**: chroma sample `j` sits at luma position
//!    `2j + offset` on each subsampled axis; a luma sample takes the two
//!    chroma samples either side, weighted by distance, the edge sample
//!    repeated past either end. Nothing is rounded.
//! 3. **The matrix libheif's own conversion uses**: the decoded image's
//!    `nclx` (the item's `colr` where it states one, else the stream's),
//!    Kr/Kb by libheif's table (12 and 13 derived from the primaries; any
//!    other code libheif's hard-coded BT.601 coefficients), full or limited
//!    range with libheif's factors (`1.1689`, `1.1429`), in `f32` as libheif
//!    computes it, and rounded once (`+ 0.5`, clipped) at the coded depth.
//! 4. **The transformations libheif would have applied**, in the primary
//!    item's association order: `irot`, `imir` and `clap` with libheif's
//!    rounding. Alpha (libheif's plane, at the picture's size) is carried
//!    through them with the colour.
//!
//! Left to libheif as before ([`decode`] answers `None`): a picture that is
//! not 4:2:0 or 4:2:2, a codec other than HEVC and AV1, an AV1 item whose
//! range no `colr` box states (it lives only in the AV1 sequence header), a
//! derived picture (a grid, an `iden`) whose sources carry transformations
//! of their own, the identity, YCgCo and YCgCo-R matrices (0, 8, 16: defined for 4:4:4),
//! and planes of different depths.
//!
//! libheif is asked for the planes through the C API, because the decoding
//! option that keeps libheif from converting them is the output `nclx`, and
//! libheif-rs has no setter for its matrix or range: with matrix and
//! primaries unspecified and the stream's own range, the output state is
//! the input's and libheif's conversion pipeline is empty. Without it,
//! libheif re-converts any picture whose `nclx` is not sRGB's (an iPhone's
//! Display P3) through RGB and back.

use std::ptr;

use libheif_sys as lh;

use super::heif_stream::{
    Stream, codec_record, item_properties, meta_boxes, nclx_full_range, primary_item,
    sources_transform, stream_of,
};
use super::heif_transform::transformed;
use crate::encode::heif_sys::{Library, check};
use crate::error::PixlError;
use crate::request::InputFormat;
use crate::source_info::ChromaSiting;

fn decode_error(detail: impl Into<String>) -> PixlError {
    PixlError::decode(InputFormat::Heif, detail.into())
}

// ── libheif, asked for the coded planes ───────────────────────────────────────

/// A context reading `data`, which it borrows.
struct Reader<'d> {
    ptr: *mut lh::heif_context,
    _data: std::marker::PhantomData<&'d [u8]>,
}

impl<'d> Reader<'d> {
    fn new(_library: &Library, data: &'d [u8]) -> Result<Reader<'d>, PixlError> {
        // SAFETY: no arguments; a null return is allocation failure, checked.
        let ptr = unsafe { lh::heif_context_alloc() };
        if ptr.is_null() {
            return Err(decode_error("libheif could not allocate a context"));
        }
        let reader = Reader {
            ptr,
            _data: std::marker::PhantomData,
        };
        // SAFETY: `ptr` is a live context; `data` outlives it (the borrow in
        // `Reader<'d>`), which `read_from_memory_without_copy` requires.
        check(unsafe {
            lh::heif_context_read_from_memory_without_copy(
                reader.ptr,
                data.as_ptr().cast(),
                data.len(),
                ptr::null(),
            )
        })
        .map_err(|e| decode_error(format!("libheif read: {e}")))?;
        Ok(reader)
    }
}

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        // SAFETY: allocated by `heif_context_alloc`, freed once, after the
        // handle and the image made from it (`coded_planes` drops the handle
        // first, and `Coded` drops its image before its reader).
        unsafe { lh::heif_context_free(self.ptr) }
    }
}

struct Handle(*mut lh::heif_image_handle);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: from `heif_context_get_primary_image_handle`, released once.
        unsafe { lh::heif_image_handle_release(self.0) }
    }
}

struct Options(*mut lh::heif_decoding_options);

impl Drop for Options {
    fn drop(&mut self) {
        // SAFETY: from `heif_decoding_options_alloc`, freed once; the `nclx`
        // it points at is freed after it (see `coded_planes`).
        unsafe { lh::heif_decoding_options_free(self.0) }
    }
}

struct Nclx(*mut lh::heif_color_profile_nclx);

impl Drop for Nclx {
    fn drop(&mut self) {
        // SAFETY: from libheif's allocator, freed once.
        unsafe { lh::heif_nclx_color_profile_free(self.0) }
    }
}

/// A decoded image as libheif holds it.
struct Decoded(*mut lh::heif_image);

impl Drop for Decoded {
    fn drop(&mut self) {
        // SAFETY: from `heif_decode_image`, released once.
        unsafe { lh::heif_image_release(self.0) }
    }
}

impl Decoded {
    /// One channel's samples, or `None` when the image has no such plane.
    fn plane(&self, channel: lh::heif_channel) -> Option<Plane<'_>> {
        // SAFETY: a live image; the plain accessors return -1 for a missing
        // channel.
        let (width, height, bits) = unsafe {
            (
                lh::heif_image_get_width(self.0, channel),
                lh::heif_image_get_height(self.0, channel),
                lh::heif_image_get_bits_per_pixel_range(self.0, channel),
            )
        };
        if width <= 0 || height <= 0 || !(1..=16).contains(&bits) {
            return None;
        }
        let mut stride = 0usize;
        // SAFETY: a live image and an existing channel; the plane is
        // `stride × height` bytes, owned by the image, valid until it is
        // released, which the borrow of `self` outlives.
        let data = unsafe {
            let p = lh::heif_image_get_plane_readonly2(self.0, channel, &mut stride);
            if p.is_null() {
                return None;
            }
            std::slice::from_raw_parts(p, stride * height as usize)
        };
        let (width, height) = (width as usize, height as usize);
        let wide = bits > 8;
        if stride < width * if wide { 2 } else { 1 } {
            return None;
        }
        Some(Plane {
            data,
            stride,
            width,
            height,
            bits: bits as u8,
            wide,
        })
    }

    /// The image's `nclx`: primaries, matrix, full range. `None` when it has
    /// none (libheif then converts with its defaults).
    fn nclx(&self) -> Option<(u16, u16, bool)> {
        let mut p: *mut lh::heif_color_profile_nclx = ptr::null_mut();
        // SAFETY: a live image; on success `p` is a fresh copy we own.
        check(unsafe { lh::heif_image_get_nclx_color_profile(self.0, &mut p) }).ok()?;
        if p.is_null() {
            return None;
        }
        let nclx = Nclx(p);
        // SAFETY: `nclx.0` is live until `nclx` drops at the end of this scope.
        let n = unsafe { &*nclx.0 };
        Some((
            n.color_primaries as u16,
            n.matrix_coefficients as u16,
            n.full_range_flag != 0,
        ))
    }
}

/// One plane of samples, 8-bit or right-aligned in native-endian 16 bits.
struct Plane<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
    bits: u8,
    wide: bool,
}

impl Plane<'_> {
    /// Row `j`'s samples onward.
    fn row(&self, j: usize) -> &[u8] {
        &self.data[j * self.stride..]
    }
}

/// A decoded image and the context it came from, dropped in that order.
struct Coded<'d> {
    image: Decoded,
    _reader: Reader<'d>,
}

/// The primary image's planes as coded: no transformations, no conversion.
/// libheif converts unless its output `nclx` equals the image's, and it
/// fills an unspecified matrix and primaries from the image's, so the range
/// is the one field the caller must state: `full_range`, the range the
/// image's `nclx` will carry.
fn coded_planes<'d>(
    library: &Library,
    data: &'d [u8],
    full_range: bool,
) -> Result<Coded<'d>, PixlError> {
    let reader = Reader::new(library, data)?;
    let mut handle: *mut lh::heif_image_handle = ptr::null_mut();
    // SAFETY: a live context; on success `handle` is ours to release.
    check(unsafe { lh::heif_context_get_primary_image_handle(reader.ptr, &mut handle) })
        .map_err(|e| decode_error(format!("libheif handle: {e}")))?;
    let handle = Handle(handle);

    // SAFETY: no arguments; null is allocation failure, checked.
    let nclx = Nclx(unsafe { lh::heif_nclx_color_profile_alloc() });
    // SAFETY: as above.
    let options = Options(unsafe { lh::heif_decoding_options_alloc() });
    if nclx.0.is_null() || options.0.is_null() {
        return Err(decode_error("libheif could not allocate decoding options"));
    }
    // SAFETY: both live and exclusively ours; `options` points at `nclx`,
    // which is dropped after it (declared first, so dropped last).
    unsafe {
        (*nclx.0).color_primaries = lh::heif_color_primaries_heif_color_primaries_unspecified;
        (*nclx.0).transfer_characteristics =
            lh::heif_transfer_characteristics_heif_transfer_characteristic_unspecified;
        (*nclx.0).matrix_coefficients =
            lh::heif_matrix_coefficients_heif_matrix_coefficients_unspecified;
        (*nclx.0).full_range_flag = u8::from(full_range);
        (*options.0).ignore_transformations = 1;
        // Strict, as every libheif decode in PIXL is (`heif::strict`): a
        // tile libheif cannot decode is an error, not green pixels.
        (*options.0).strict_decoding = 1;
        (*options.0).output_image_nclx_profile = nclx.0;
    }
    let mut image: *mut lh::heif_image = ptr::null_mut();
    // SAFETY: a live handle and options; on success `image` is ours.
    check(unsafe {
        lh::heif_decode_image(
            handle.0,
            &mut image,
            lh::heif_colorspace_heif_colorspace_undefined,
            lh::heif_chroma_heif_chroma_undefined,
            options.0,
        )
    })
    .map_err(|e| {
        decode_error(format!(
            "libheif decode: {e}{}",
            super::heif::grid_hint(data)
        ))
    })?;
    let image = Decoded(image);
    drop(options);
    drop(nclx);
    drop(handle);
    Ok(Coded {
        image,
        _reader: reader,
    })
}

// ── The conversion ────────────────────────────────────────────────────────────

/// libheif's YCbCr → RGB coefficients for a matrix code (`nclx.cc`,
/// `get_YCbCr_to_RGB_coefficients`), in `f32` as libheif computes them.
fn coefficients(matrix: u16, primaries: u16) -> [f32; 4] {
    let (kr, kb) = match matrix {
        1 => (0.2126f32, 0.0722f32),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        12 | 13 => derived_kr_kb(primaries),
        _ => (0.0, 0.0),
    };
    if kr == 0.0 && kb == 0.0 {
        // `YCbCr_to_RGB_coefficients::defaults()`.
        return [1.402, -0.344136, -0.714136, 1.772];
    }
    [
        2.0 * (-kr + 1.0),
        2.0 * kb * (-kb + 1.0) / (kb + kr - 1.0),
        2.0 * kr * (-kr + 1.0) / (kb + kr - 1.0),
        2.0 * (-kb + 1.0),
    ]
}

/// Kr and Kb from the primaries (H.273's chromaticity-derived matrices), by
/// libheif's table and formula; `(0, 0)` where libheif has no primaries.
fn derived_kr_kb(primaries: u16) -> (f32, f32) {
    // green x/y, blue x/y, red x/y, white x/y, as libheif lists them.
    let p: [f32; 8] = match primaries {
        1 => [0.300, 0.600, 0.150, 0.060, 0.640, 0.330, 0.3127, 0.3290],
        4 => [0.21, 0.71, 0.14, 0.08, 0.67, 0.33, 0.310, 0.316],
        5 => [0.29, 0.60, 0.15, 0.06, 0.64, 0.33, 0.3127, 0.3290],
        6 | 7 => [0.310, 0.595, 0.155, 0.070, 0.630, 0.340, 0.3127, 0.3290],
        8 => [0.243, 0.692, 0.145, 0.049, 0.681, 0.319, 0.310, 0.316],
        9 => [0.170, 0.797, 0.131, 0.046, 0.708, 0.292, 0.3127, 0.3290],
        10 => [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.333333, 0.33333],
        11 => [0.265, 0.690, 0.150, 0.060, 0.680, 0.320, 0.314, 0.351],
        12 => [0.265, 0.690, 0.150, 0.060, 0.680, 0.320, 0.3127, 0.3290],
        22 => [0.295, 0.605, 0.155, 0.077, 0.630, 0.340, 0.3127, 0.3290],
        _ => [0.0; 8],
    };
    let [gx, gy, bx, by, rx, ry, wx, wy] = p;
    let (zr, zg, zb, zw) = (
        1.0 - (rx + ry),
        1.0 - (gx + gy),
        1.0 - (bx + by),
        1.0 - (wx + wy),
    );
    let denom =
        wy * (rx * (gy * zb - by * zg) + gx * (by * zr - ry * zb) + bx * (ry * zg - gy * zr));
    if denom == 0.0 {
        return (0.0, 0.0);
    }
    let kr = (ry
        * (wx * (gy * zb - by * zg) + wy * (bx * zg - gx * zb) + zw * (gx * by - bx * gy)))
        / denom;
    let kb = (by
        * (wx * (ry * zg - gy * zr) + wy * (gx * zr - rx * zg) + zw * (rx * gy - gx * ry)))
        / denom;
    (kr, kb)
}

/// How the chroma is sampled: bilinearly (the reader), or as libheif's
/// default does, the block's own sample (the reference the tests hold the
/// rest of the arithmetic to).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sampling {
    Bilinear,
    #[cfg(test)]
    Nearest,
}

/// For each output position along one axis: the two chroma samples either
/// side and the weight of the second. `halved` axes place chroma sample `j`
/// at `2j + offset`; a full axis maps one to one.
fn axis(
    len: usize,
    chroma_len: usize,
    halved: bool,
    offset: f32,
    sampling: Sampling,
) -> Vec<(usize, usize, f32)> {
    let last = chroma_len.saturating_sub(1) as isize;
    (0..len)
        .map(|i| {
            if !halved {
                let j = i.min(last as usize);
                return (j, j, 0.0);
            }
            #[cfg(test)]
            if sampling == Sampling::Nearest {
                let j = (i / 2).min(last as usize);
                return (j, j, 0.0);
            }
            let _ = sampling;
            let u = (i as f32 - offset) / 2.0;
            let f = u.floor();
            let lo = f as isize;
            (
                (lo.clamp(0, last)) as usize,
                ((lo + 1).clamp(0, last)) as usize,
                u - f,
            )
        })
        .collect()
}

/// The subsampled image libheif decoded, as interleaved RGB(A) at its own
/// depth: 8-bit samples, or right-aligned native-endian 16-bit ones.
pub(super) struct Rgb {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    /// The coded depth: 8, or 10/12 in two bytes a sample.
    pub bits: u8,
    pub data: Vec<u8>,
    pub siting: ChromaSiting,
}

/// The primary image of `data` decoded by PIXL from its coded planes, as
/// the module describes; `Ok(None)` for a picture left to libheif. `size` is
/// the size libheif's handle gives the transformed image, which the result
/// is held to. The conversion runs on `threads` (the same samples at any
/// count).
pub(super) fn decode(
    data: &[u8],
    size: (u32, u32),
    threads: usize,
) -> Result<Option<Rgb>, PixlError> {
    decode_sampled(data, size, Sampling::Bilinear, threads)
}

fn decode_sampled(
    data: &[u8],
    size: (u32, u32),
    sampling: Sampling,
    threads: usize,
) -> Result<Option<Rgb>, PixlError> {
    let Some(meta) = meta_boxes(data) else {
        return Ok(None);
    };
    let Some(primary_id) = primary_item(&meta) else {
        return Ok(None);
    };
    let Some(primary) = item_properties(&meta, primary_id) else {
        return Ok(None);
    };
    let Some((codec, record, tile)) = codec_record(&meta, &primary, primary_id) else {
        return Ok(None);
    };
    // A derived picture (`tile` is its first source's properties) whose
    // sources turn or cut themselves is left to libheif.
    if !tile.is_empty() && sources_transform(&meta, primary_id) != Some(false) {
        return Ok(None);
    }
    let Some(stream) = stream_of(codec, record) else {
        return Ok(None);
    };
    // The range the decoded image's `nclx` will carry, as libheif settles
    // it: the primary item's `colr`, else (a grid) the tile's, else the
    // stream's own.
    let Some(full_range) = nclx_full_range(&primary)
        .or_else(|| nclx_full_range(&tile))
        .or(stream.full_range)
    else {
        return Ok(None);
    };

    let library = Library::new().map_err(decode_error)?;
    let coded = coded_planes(&library, data, full_range)?;
    let image = &coded.image;
    // SAFETY: a live image; plain accessors.
    let (space, chroma) = unsafe {
        (
            lh::heif_image_get_colorspace(image.0),
            lh::heif_image_get_chroma_format(image.0),
        )
    };
    let expected = match stream.halved {
        (true, true) => lh::heif_chroma_heif_chroma_420,
        (true, false) => lh::heif_chroma_heif_chroma_422,
        _ => return Ok(None),
    };
    if space != lh::heif_colorspace_heif_colorspace_YCbCr || chroma != expected {
        return Ok(None);
    }
    let (Some(y), Some(cb), Some(cr)) = (
        image.plane(lh::heif_channel_heif_channel_Y),
        image.plane(lh::heif_channel_heif_channel_Cb),
        image.plane(lh::heif_channel_heif_channel_Cr),
    ) else {
        return Ok(None);
    };
    let alpha = image.plane(lh::heif_channel_heif_channel_Alpha);
    if cb.bits != y.bits
        || cr.bits != y.bits
        || alpha.as_ref().is_some_and(|a| a.bits != y.bits)
        || (cb.width, cb.height) != (cr.width, cr.height)
        || alpha
            .as_ref()
            .is_some_and(|a| (a.width, a.height) != (y.width, y.height))
    {
        return Ok(None);
    }
    let (primaries, matrix, nclx_full) = image.nclx().unwrap_or((2, 2, true));
    if matches!(matrix, 0 | 8 | 16) {
        return Ok(None);
    }
    if nclx_full != full_range {
        return Err(decode_error(format!(
            "libheif decoded a {} range picture where the file states {} range",
            if nclx_full { "full" } else { "limited" },
            if full_range { "full" } else { "limited" },
        )));
    }

    let channels: u8 = if alpha.is_some() { 4 } else { 3 };
    let (size_coded, bits, wide) = ((y.width, y.height), y.bits, y.wide);
    let rgb = convert(
        &y,
        &cb,
        &cr,
        alpha.as_ref(),
        &stream,
        coefficients(matrix, primaries),
        full_range,
        sampling,
        threads,
    );
    drop(coded);

    let px = channels as usize * if wide { 2 } else { 1 };
    let (rgb, w, h) = transformed(rgb, size_coded, px, &primary, threads)?;
    if (w as u64, h as u64) != (u64::from(size.0), u64::from(size.1)) {
        return Err(decode_error(format!(
            "the transformed picture is {w}×{h}, where libheif's handle says {}×{}",
            size.0, size.1
        )));
    }
    Ok(Some(Rgb {
        width: w as u32,
        height: h as u32,
        channels,
        bits,
        data: rgb,
        siting: stream.siting,
    }))
}

/// Upsample the chroma, convert by the matrix and round once: interleaved
/// RGB(A) at the planes' own depth. Each output sample is
/// `lerp(lerp(c00, c10, tx), lerp(c01, c11, tx), ty)` on the chroma, the
/// horizontal lerps made once per chroma row and reused by the rows that
/// read it, then libheif's `f32` formula; the rows are cut into runs on the
/// caller's threads, and the result is the same at any count.
#[expect(clippy::too_many_arguments)]
fn convert(
    y: &Plane<'_>,
    cb: &Plane<'_>,
    cr: &Plane<'_>,
    alpha: Option<&Plane<'_>>,
    stream: &Stream,
    coefficients: [f32; 4],
    full_range: bool,
    sampling: Sampling,
    threads: usize,
) -> Vec<u8> {
    let (dx, dy) = stream.siting.location().offsets();
    let xs = axis(y.width, cb.width, stream.halved.0, dx, sampling);
    let ys = axis(y.height, cb.height, stream.halved.1, dy, sampling);
    let channels = if alpha.is_some() { 4 } else { 3 };
    #[cfg(test)]
    if tests::PER_PIXEL.with(|p| p.get()) {
        return tests::per_pixel(y, cb, cr, alpha, &xs, &ys, coefficients, full_range);
    }
    let row_bytes = y.width * channels * if y.wide { 2 } else { 1 };
    let mut out = vec![0u8; row_bytes * y.height];
    let job = Job {
        y,
        cb,
        cr,
        alpha,
        xs: &xs,
        ys: &ys,
        coefficients,
        full_range,
        channels,
    };
    crate::par::for_each_run_min(
        &mut out,
        row_bytes,
        crate::par::min_rows(y.width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            if y.wide {
                job.rows::<u16>(first, run)
            } else {
                job.rows::<u8>(first, run)
            }
        },
    );
    out
}

/// What one run of rows needs.
struct Job<'a> {
    y: &'a Plane<'a>,
    cb: &'a Plane<'a>,
    cr: &'a Plane<'a>,
    alpha: Option<&'a Plane<'a>>,
    xs: &'a [(usize, usize, f32)],
    ys: &'a [(usize, usize, f32)],
    coefficients: [f32; 4],
    full_range: bool,
    channels: usize,
}

/// A stored sample: 8 bits, or right-aligned in native-endian 16.
trait Sample {
    const SIZE: usize;
    fn load(row: &[u8], x: usize) -> f32;
    fn store(px: &mut [u8], k: usize, v: f32);
}

impl Sample for u8 {
    const SIZE: usize = 1;
    #[inline(always)]
    fn load(row: &[u8], x: usize) -> f32 {
        row[x] as f32
    }
    #[inline(always)]
    fn store(px: &mut [u8], k: usize, v: f32) {
        px[k] = v as u8;
    }
}

impl Sample for u16 {
    const SIZE: usize = 2;
    #[inline(always)]
    fn load(row: &[u8], x: usize) -> f32 {
        u16::from_ne_bytes([row[2 * x], row[2 * x + 1]]) as f32
    }
    #[inline(always)]
    fn store(px: &mut [u8], k: usize, v: f32) {
        px[2 * k..2 * k + 2].copy_from_slice(&(v as u16).to_ne_bytes());
    }
}

/// One chroma row's horizontal lerps, for both planes, kept while the rows
/// below still read it.
struct Line {
    row: usize,
    cb: Vec<f32>,
    cr: Vec<f32>,
}

impl Job<'_> {
    /// Fill `line` with chroma row `j`'s horizontal lerps, unless it holds
    /// them already.
    fn fill<S: Sample>(&self, line: &mut Line, j: usize) {
        if line.row == j {
            return;
        }
        line.row = j;
        for (plane, dst) in [(self.cb, &mut line.cb), (self.cr, &mut line.cr)] {
            let row = plane.row(j);
            for (d, &(i0, i1, tx)) in dst.iter_mut().zip(self.xs) {
                *d = S::load(row, i0) * (1.0 - tx) + S::load(row, i1) * tx;
            }
        }
    }

    fn rows<S: Sample>(&self, first: usize, run: &mut [u8]) {
        let width = self.xs.len();
        let bits = self.y.bits as u32;
        let max = ((1u32 << bits) - 1) as f32;
        let half = (1u32 << (bits - 1)) as f32;
        // libheif's limited-range factors (`yuv2rgb.cc`), today's arithmetic.
        let offset = (16u32 << (bits - 8)) as f32;
        let [r_cr, g_cb, g_cr, b_cb] = self.coefficients;
        let px = self.channels * S::SIZE;
        // `(int)(v + 0.5f)`, clipped: the truncation of a value clamped
        // non-negative is its floor.
        let round = |v: f32| (v + 0.5).clamp(0.0, max);
        let blank = || Line {
            row: usize::MAX,
            cb: vec![0.0; width],
            cr: vec![0.0; width],
        };
        let (mut top, mut bottom) = (blank(), blank());
        for (n, out) in run.chunks_exact_mut(width * px).enumerate() {
            let row = first + n;
            let (j0, j1, ty) = self.ys[row];
            // The row below's chroma is often this row's top: swap rather
            // than recompute.
            if bottom.row == j0 && top.row != j0 {
                std::mem::swap(&mut top, &mut bottom);
            }
            self.fill::<S>(&mut top, j0);
            self.fill::<S>(&mut bottom, j1);
            let luma = self.y.row(row);
            let alpha = self.alpha.map(|a| a.row(row));
            for (col, px) in out.chunks_exact_mut(px).enumerate() {
                let mut l = S::load(luma, col);
                let mut u = top.cb[col] * (1.0 - ty) + bottom.cb[col] * ty - half;
                let mut v = top.cr[col] * (1.0 - ty) + bottom.cr[col] * ty - half;
                if !self.full_range {
                    l = (l - offset) * 1.1689;
                    u *= 1.1429;
                    v *= 1.1429;
                }
                S::store(px, 0, round(l + r_cr * v));
                S::store(px, 1, round(l + g_cb * u + g_cr * v));
                S::store(px, 2, round(l + b_cb * u));
                if let Some(a) = alpha {
                    S::store(px, 3, S::load(a, col));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::heif_stream::{Codec, Sps, parse_sps, unescape};
    use super::super::heif_transform::{clean_aperture, crop, mirror, rotate_ccw};
    use super::*;
    use crate::source_info::ChromaLocation;

    thread_local! {
        /// Convert with [`per_pixel`] instead, on this thread.
        pub(super) static PER_PIXEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// The conversion as it was first written, one pixel at a time, kept as
    /// the reference the row-wise one is held to bit for bit.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn per_pixel(
        y: &Plane<'_>,
        cb: &Plane<'_>,
        cr: &Plane<'_>,
        alpha: Option<&Plane<'_>>,
        xs: &[(usize, usize, f32)],
        ys: &[(usize, usize, f32)],
        [r_cr, g_cb, g_cr, b_cb]: [f32; 4],
        full_range: bool,
    ) -> Vec<u8> {
        let at = |p: &Plane<'_>, x: usize, y: usize| {
            let row = y * p.stride;
            if p.wide {
                let i = row + 2 * x;
                u16::from_ne_bytes([p.data[i], p.data[i + 1]]) as f32
            } else {
                p.data[row + x] as f32
            }
        };
        let bits = y.bits as u32;
        let max = ((1u32 << bits) - 1) as f32;
        let half = (1u32 << (bits - 1)) as f32;
        let offset = (16u32 << (bits - 8)) as f32;
        let channels = if alpha.is_some() { 4 } else { 3 };
        let size = if y.wide { 2 } else { 1 };
        let mut out = vec![0u8; y.width * y.height * channels * size];
        let round = |v: f32| (v + 0.5).floor().clamp(0.0, max);
        for (row, &(j0, j1, ty)) in ys.iter().enumerate() {
            let line = &mut out[row * y.width * channels * size..][..y.width * channels * size];
            for (col, &(i0, i1, tx)) in xs.iter().enumerate() {
                let sample = |p: &Plane<'_>| {
                    let a = at(p, i0, j0) * (1.0 - tx) + at(p, i1, j0) * tx;
                    let b = at(p, i0, j1) * (1.0 - tx) + at(p, i1, j1) * tx;
                    a * (1.0 - ty) + b * ty
                };
                let mut l = at(y, col, row);
                let mut u = sample(cb) - half;
                let mut v = sample(cr) - half;
                if !full_range {
                    l = (l - offset) * 1.1689;
                    u *= 1.1429;
                    v *= 1.1429;
                }
                let mut values = [
                    round(l + r_cr * v),
                    round(l + g_cb * u + g_cr * v),
                    round(l + b_cb * u),
                    0.0,
                ];
                if let Some(a) = alpha {
                    values[3] = at(a, col, row);
                }
                let px = &mut line[col * channels * size..][..channels * size];
                for (k, value) in values[..channels].iter().enumerate() {
                    if size == 2 {
                        px[2 * k..2 * k + 2].copy_from_slice(&(*value as u16).to_ne_bytes());
                    } else {
                        px[k] = *value as u8;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn centre_siting_weighs_three_to_one_and_repeats_the_edge() {
        let b = Sampling::Bilinear;
        let a = axis(6, 3, true, 0.5, b);
        assert_eq!(a[0], (0, 0, 0.75)); // left of the first sample: itself
        assert_eq!(a[1], (0, 1, 0.25));
        assert_eq!(a[2], (0, 1, 0.75));
        assert_eq!(a[5], (2, 2, 0.25)); // right of the last: itself
        // Co-sited: even positions are the chroma sample, odd ones halfway.
        let o = axis(5, 3, true, 0.0, b);
        assert_eq!(o[0], (0, 1, 0.0));
        assert_eq!(o[1], (0, 1, 0.5));
        assert_eq!(o[4], (2, 2, 0.0));
        // An axis that is not halved maps one to one.
        assert_eq!(axis(3, 3, false, 0.5, b)[2], (2, 2, 0.0));
        // An odd width under centre siting: its last pixel lies inside.
        let c = axis(5, 3, true, 0.5, b);
        assert_eq!(c[4], (1, 2, 0.75));
    }

    #[test]
    fn the_matrix_is_libheifs() {
        // BT.601 from Kr/Kb, BT.709, and an unspecified code: the constants.
        let m6 = coefficients(6, 2);
        assert!((m6[0] - 1.402).abs() < 1e-6 && (m6[3] - 1.772).abs() < 1e-6);
        assert!((m6[1] + 0.344136).abs() < 1e-5 && (m6[2] + 0.714136).abs() < 1e-5);
        let m1 = coefficients(1, 1);
        assert!((m1[0] - 1.5748).abs() < 1e-6 && (m1[3] - 1.8556).abs() < 1e-6);
        assert_eq!(coefficients(2, 2), [1.402, -0.344136, -0.714136, 1.772]);
        // Chromaticity-derived from BT.709's primaries is BT.709 itself.
        let d = coefficients(12, 1);
        for k in 0..4 {
            assert!((d[k] - m1[k]).abs() < 2e-3, "{k}: {} {}", d[k], m1[k]);
        }
    }

    #[test]
    fn the_transformations_move_samples_as_libheif_does() {
        // A 3 × 2 picture of one byte a pixel: 0 1 2 / 3 4 5.
        let p = [0u8, 1, 2, 3, 4, 5];
        // 90° counter-clockwise: the right column becomes the top row.
        assert_eq!(
            rotate_ccw(p.to_vec(), 3, 2, 1, 1, 1),
            (vec![2, 5, 1, 4, 0, 3], 2, 3)
        );
        assert_eq!(
            rotate_ccw(p.to_vec(), 3, 2, 1, 2, 1),
            (vec![5, 4, 3, 2, 1, 0], 3, 2)
        );
        assert_eq!(
            rotate_ccw(p.to_vec(), 3, 2, 1, 3, 1),
            (vec![3, 0, 4, 1, 5, 2], 2, 3)
        );
        // Three bytes a pixel, on two threads: the same turn.
        let q: Vec<u8> = (0..18).collect();
        let (turned, ..) = rotate_ccw(q.clone(), 3, 2, 3, 1, 2);
        assert_eq!(&turned[..6], &[6, 7, 8, 15, 16, 17]);
        let mut lr = p;
        mirror(&mut lr, 3, 2, 1, true);
        assert_eq!(lr, [2, 1, 0, 5, 4, 3]);
        let mut tb = p;
        mirror(&mut tb, 3, 2, 1, false);
        assert_eq!(tb, [3, 4, 5, 0, 1, 2]);
        assert_eq!(crop(&p, 3, 1, 1, 0, 2, 1), vec![1, 2, 4, 5]);
    }

    fn clap(w: (u32, u32), h: (u32, u32), ho: (i32, u32), vo: (i32, u32)) -> Vec<u8> {
        [w.0, w.1, h.0, h.1, ho.0 as u32, ho.1, vo.0 as u32, vo.1]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect()
    }

    #[test]
    fn the_clean_aperture_rounds_as_libheif_does() {
        // A centred 100 × 50 aperture of 120 × 80: 10..=109, 15..=64.
        assert_eq!(
            clean_aperture(&clap((100, 1), (50, 1), (0, 1), (0, 1)), 120, 80).unwrap(),
            (10, 15, 109, 64)
        );
        // An odd remainder: left rounds toward zero (10.5 → 10), top to
        // nearest (15.5 → 16).
        assert_eq!(
            clean_aperture(&clap((99, 1), (49, 1), (0, 1), (0, 1)), 120, 80).unwrap(),
            (10, 16, 108, 64)
        );
        // An offset of −5/2 moves it left by 2.5 and clamps nothing.
        assert_eq!(
            clean_aperture(&clap((100, 1), (50, 1), (-5, 2), (0, 1)), 120, 80).unwrap(),
            (7, 15, 106, 64)
        );
        assert!(clean_aperture(&clap((100, 0), (50, 1), (0, 1), (0, 1)), 120, 80).is_err());
    }

    /// A bit writer for synthetic SPSs.
    struct W(Vec<bool>);
    impl W {
        fn u(&mut self, v: u32, n: u32) -> &mut Self {
            for i in (0..n).rev() {
                // `n` may pass 32 (a run of zero bits).
                self.0.push(v.checked_shr(i).is_some_and(|s| s & 1 == 1));
            }
            self
        }
        fn ue(&mut self, v: u32) -> &mut Self {
            let n = 32 - (v + 1).leading_zeros();
            self.u(0, n - 1).u(v + 1, n)
        }
        fn bytes(&self) -> Vec<u8> {
            self.0
                .chunks(8)
                .map(|c| {
                    c.iter()
                        .enumerate()
                        .fold(0u8, |b, (i, &x)| b | (u8::from(x) << (7 - i)))
                })
                .collect()
        }
    }

    /// An SPS with one sub-layer, no scaling lists, `sets` short-term sets
    /// (the second predicting from the first), then the VUI.
    fn sps(chroma: u32, full: Option<bool>, loc: Option<u32>, sets: u32) -> Vec<u8> {
        let mut w = W(Vec::new());
        w.u(0, 4).u(0, 3).u(1, 1).u(0, 96);
        w.ue(0)
            .ue(chroma)
            .ue(4032)
            .ue(3024)
            .u(0, 1)
            .ue(0)
            .ue(0)
            .ue(4);
        w.u(1, 1).ue(0).ue(0).ue(0);
        for _ in 0..6 {
            w.ue(1);
        }
        w.u(0, 1).u(0, 2).u(0, 1);
        w.ue(sets);
        for i in 0..sets {
            if i == 0 {
                w.ue(1).ue(0).ue(0).u(1, 1); // one negative picture
            } else {
                // predicted: sign, delta, then two used flags (1 + 1)
                w.u(1, 1).u(0, 1).ue(0).u(1, 1).u(0, 1).u(1, 1);
            }
        }
        w.u(0, 1).u(0, 2).u(1, 1);
        w.u(0, 1).u(0, 1);
        match full {
            Some(f) => w
                .u(1, 1)
                .u(5, 3)
                .u(u32::from(f), 1)
                .u(1, 1)
                .u(0x0C_01_06, 24),
            None => w.u(0, 1),
        };
        match loc {
            Some(l) => w.u(1, 1).ue(l).ue(l),
            None => w.u(0, 1),
        };
        w.u(0, 16); // the rest of the VUI, unread
        w.bytes()
    }

    #[test]
    fn an_sps_states_its_range_and_chroma_location() {
        let read = |b: Vec<u8>| parse_sps(&b).unwrap();
        assert_eq!(
            read(sps(1, Some(true), None, 0)),
            Sps {
                chroma_format_idc: 1,
                full_range: true,
                chroma_loc: None
            }
        );
        assert_eq!(
            read(sps(1, Some(false), Some(2), 2)),
            Sps {
                chroma_format_idc: 1,
                full_range: false,
                chroma_loc: Some(2)
            }
        );
        assert_eq!(read(sps(2, None, Some(0), 1)).chroma_format_idc, 2);
        assert!(!read(sps(1, None, None, 0)).full_range, "absent: limited");
        // Emulation prevention: 00 00 03 01 reads as 00 00 01.
        assert_eq!(unescape(&[0, 0, 3, 1, 0, 0, 3]), vec![0, 0, 1, 0, 0]);
    }

    /// HEIF (ISO/IEC 23008-12 § 6.6): a derived item's sources may carry
    /// their own transformative properties. Item 1 derives from 2 and 3;
    /// item 3 is associated with the one property.
    #[test]
    fn a_sources_own_transformation_is_seen() {
        fn boxed(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
            let mut out = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
            out.extend_from_slice(kind);
            out.extend_from_slice(payload);
            out
        }
        // `dimg`: from 1, two references; `ipma`: one entry, item `owner`,
        // property 1.
        let dimg = boxed(b"dimg", &[0, 1, 0, 2, 0, 2, 0, 3]);
        let iref = boxed(b"iref", &[&[0u8; 4][..], &dimg].concat());
        for (kind, owner, want) in [
            (b"irot", 3u8, true),
            (b"imir", 2, true),
            (b"clap", 3, true),
            (b"ispe", 3, false),
            (b"irot", 1, false),
        ] {
            let ipco = boxed(b"ipco", &boxed(kind, &[1]));
            let ipma = boxed(b"ipma", &[0, 0, 0, 0, 0, 0, 0, 1, 0, owner, 1, 1]);
            let iprp = boxed(b"iprp", &[ipco, ipma].concat());
            let children = [iref.clone(), iprp].concat();
            let data = boxed(b"meta", &[&[0u8; 4][..], &children].concat());
            let meta = meta_boxes(&data).unwrap();
            assert_eq!(sources_transform(&meta, 1), Some(want), "{kind:?} {owner}");
        }
    }

    #[test]
    fn a_stream_states_a_siting_or_the_centre_is_assumed() {
        // AV1: vertical, colocated, unknown; and 4:2:2.
        let av1 = |flags: u8| stream_of(Codec::Av1, &[0x81, 0, flags, 0]).map(|s| s.siting);
        assert_eq!(
            av1(0x0C | 1),
            Some(ChromaSiting::Stated(ChromaLocation::Left))
        );
        assert_eq!(
            av1(0x0C | 2),
            Some(ChromaSiting::Stated(ChromaLocation::TopLeft))
        );
        assert_eq!(
            av1(0x0C),
            Some(ChromaSiting::Assumed(ChromaLocation::Centre))
        );
        assert_eq!(
            av1(0x08 | 1),
            Some(ChromaSiting::Assumed(ChromaLocation::Centre))
        );
        assert_eq!(av1(0x00), None, "4:4:4");
        assert_eq!(av1(0x1C), None, "monochrome");
    }

    use crate::cancel::Cancel;
    use crate::encode::heif::{Params, encode_file};
    use crate::image::Image;
    use crate::limits::{Cap, Limits};
    use crate::metadata::Meta;
    use crate::request::{AvifTiling, AvifTune, Chroma, Depth, YCbCrMatrix};

    fn path(rel: &str) -> String {
        format!("{}/{rel}", env!("CARGO_MANIFEST_DIR"))
    }

    /// libheif's own RGB decode, as PIXL made it before: its nearest
    /// chroma, its matrix, its transformations.
    fn libheif_rgb(data: &[u8]) -> (u32, u32, u8, u8, Vec<u8>) {
        use libheif_rs::{ColorSpace, HeifContext, LibHeif, RgbChroma};
        let lib = LibHeif::new();
        let ctx = HeifContext::read_from_bytes(data).unwrap();
        let handle = ctx.primary_image_handle().unwrap();
        let wide = handle.luma_bits_per_pixel() > 8;
        let alpha = handle.has_alpha_channel();
        let chroma = match (wide, alpha) {
            (false, false) => RgbChroma::Rgb,
            (false, true) => RgbChroma::Rgba,
            (true, false) => RgbChroma::HdrRgbLe,
            (true, true) => RgbChroma::HdrRgbaLe,
        };
        let image = lib.decode(&handle, ColorSpace::Rgb(chroma), None).unwrap();
        let planes = image.planes();
        let p = planes.interleaved.unwrap();
        let channels = if alpha { 4 } else { 3 };
        let row = p.width as usize * channels * if wide { 2 } else { 1 };
        let data = crate::decode::strip_padding(p.data, p.stride, row, p.height as usize);
        (p.width, p.height, channels as u8, p.bits_per_pixel, data)
    }

    /// With libheif's own nearest sampling, PIXL's matrix, range, rounding
    /// and transformations reproduce libheif's decode: exactly where libheif
    /// computes in floats (high depth, limited range), and within one code
    /// where its 8-bit full-range path works in 8-bit fixed point.
    fn holds_to_libheif(data: &[u8], name: &str, exact: bool) {
        let (w, h, channels, bits, reference) = libheif_rgb(data);
        let ours = decode_sampled(data, (w, h), Sampling::Nearest, 3)
            .unwrap()
            .unwrap_or_else(|| panic!("{name}: left to libheif"));
        assert_eq!(
            (ours.width, ours.height, ours.channels, ours.bits),
            (w, h, channels, bits),
            "{name}"
        );
        let worst = if bits > 8 {
            ours.data
                .as_chunks::<2>()
                .0
                .iter()
                .zip(reference.as_chunks::<2>().0)
                .map(|(a, b)| {
                    u16::from_ne_bytes([a[0], a[1]]).abs_diff(u16::from_ne_bytes([b[0], b[1]]))
                })
                .max()
                .unwrap()
        } else {
            ours.data
                .iter()
                .zip(&reference)
                .map(|(a, b)| u16::from(a.abs_diff(*b)))
                .max()
                .unwrap()
        };
        let bound = if exact { 0 } else { 1 };
        assert!(
            worst <= bound,
            "{name}: {worst} codes from libheif's decode"
        );
    }

    /// 8-bit 4:2:0, full range: the fixture and an iPhone grid.
    #[test]
    fn the_arithmetic_is_libheifs_but_for_the_sampling() {
        for name in [
            "tests/images/heic_test.heic",
            "tests/images/iphone_gainmap.heic",
        ] {
            holds_to_libheif(&std::fs::read(path(name)).unwrap(), name, false);
        }
    }

    /// The same on a grid with an odd size (cropped by the grid) and on
    /// `irot` + `imir`, which only the private corpus holds.
    #[test]
    #[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
    fn the_arithmetic_is_libheifs_on_the_private_corpus() {
        for name in [
            "tests/heic/IMG_1361.heic",
            "tests/heic/IMG_7162.heic",
            "tests/heic/IMG_1213.heic",
        ] {
            holds_to_libheif(&std::fs::read(path(name)).unwrap(), name, false);
        }
    }

    /// A `w × h` picture of sharp colour changes, coded by PIXL's AVIF sink.
    fn avif(
        (w, h): (u32, u32),
        bits: u8,
        chroma: Chroma,
        matrix: YCbCrMatrix,
        channels: u8,
    ) -> Vec<u8> {
        let values =
            (0..w * h * u32::from(channels)).map(|i| (i.wrapping_mul(2_654_435_761) >> 16) as u16);
        let image = Image {
            width: w,
            height: h,
            channels,
            depth: if bits > 8 {
                Depth::Sixteen
            } else {
                Depth::Eight
            },
            data: if bits > 8 {
                values.flat_map(u16::to_ne_bytes).collect()
            } else {
                values.map(|v| (v >> 8) as u8).collect()
            },
            meta: Meta::default(),
        };
        let params = Params {
            quality: 80,
            lossless: false,
            bit_depth: bits,
            chroma,
            speed: 9,
            threads: 2,
            tune: AvifTune::Ssim,
            tiling: AvifTiling::Single,
            matrix,
        };
        encode_file(&image, &params, &Meta::default(), None, Cancel::NONE).unwrap()
    }

    /// 10 and 12 bits, 4:2:0 and 4:2:2, odd sizes and alpha: libheif's
    /// decode to the code, in full range and (the `colr` box's flag cleared,
    /// which overrides the stream's) limited.
    #[test]
    fn high_depth_is_libheifs_exactly_in_either_range() {
        for (bits, chroma, matrix, channels) in [
            (10, Chroma::Yuv420, YCbCrMatrix::Bt601, 3),
            (10, Chroma::Yuv422, YCbCrMatrix::Bt709, 4),
            (12, Chroma::Yuv420, YCbCrMatrix::Bt2020Ncl, 4),
            (12, Chroma::Yuv422, YCbCrMatrix::Bt601, 3),
        ] {
            let mut file = avif((33, 21), bits, chroma, matrix, channels);
            let name = format!("{bits}-bit {chroma:?} {matrix:?}");
            holds_to_libheif(&file, &name, true);
            // `nclx`, three 16-bit codes, then the flag.
            let flags: Vec<usize> = file
                .windows(4)
                .enumerate()
                .filter_map(|(at, w)| (w == b"nclx").then_some(at + 10))
                .collect();
            assert!(!flags.is_empty(), "{name}: no nclx box");
            for at in flags {
                file[at] &= 0x7F;
            }
            holds_to_libheif(&file, &format!("{name}, limited"), true);
        }
    }

    /// The rows against [`per_pixel`], bit for bit, on an iPhone grid and
    /// on a 10-bit picture in either range, at one thread and seven.
    #[test]
    fn the_rows_are_the_per_pixel_conversion_at_any_thread_count() {
        let deep = avif((301, 199), 10, Chroma::Yuv420, YCbCrMatrix::Bt709, 3);
        let mut limited = deep.clone();
        for (at, w) in deep.windows(4).enumerate() {
            if w == b"nclx" {
                limited[at + 10] &= 0x7F;
            }
        }
        assert!(limited != deep, "no nclx box to clear");
        for (name, data) in [
            (
                "iphone",
                std::fs::read(path("tests/images/iphone_gainmap.heic")).unwrap(),
            ),
            ("10-bit", deep),
            ("10-bit limited", limited),
        ] {
            let size = {
                let ctx = libheif_rs::HeifContext::read_from_bytes(&data).unwrap();
                let h = ctx.primary_image_handle().unwrap();
                (h.width(), h.height())
            };
            PER_PIXEL.with(|p| p.set(true));
            let reference = decode(&data, size, 1).unwrap().unwrap().data;
            PER_PIXEL.with(|p| p.set(false));
            for threads in [1, 7] {
                let rows = decode(&data, size, threads).unwrap().unwrap().data;
                assert!(rows == reference, "{name} at {threads} threads");
            }
        }
    }

    /// A 16 × 16 clean aperture over a 64 × 64 picture: cut as libheif cuts
    /// it, and held to the caller's cap at the size the decoder makes.
    #[test]
    fn a_clean_aperture_is_cut_and_capped_at_the_stored_size() {
        use crate::encode::heif_sys::{Context, Image, Nclx, Options};
        let library = Library::new().unwrap();
        let ctx = Context::new(&library).unwrap();
        let encoder = ctx
            .encoder(lh::heif_compression_format_heif_compression_AV1)
            .unwrap();
        let mut image = Image::interleaved(64, 64, false, 8).unwrap();
        let (plane, stride) = image.plane_mut(64).unwrap();
        for (i, v) in plane[..stride * 64].iter_mut().enumerate() {
            *v = (i.wrapping_mul(2_654_435_761) >> 16) as u8;
        }
        let nclx = Nclx::new(1, 13, 6, true).unwrap();
        let options = Options::new(false, &nclx).unwrap();
        let handle = ctx.encode_image(&image, &encoder, &options).unwrap();
        let clap: Vec<u8> = [16u32, 1, 16, 1, 0, 1, 0, 1]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        ctx.add_property(handle.item_id(), b"clap", &clap, true)
            .unwrap();
        let file = ctx.write().unwrap();
        holds_to_libheif(&file, "clap", false);
        let decode = |max_pixels| {
            let limits = Limits {
                max_pixels,
                max_side: 64,
            };
            crate::decode::heif::decode_heif_capped(&file, 1, Cap::new(Some(&limits), "limits"))
        };
        let cut = decode(4096).unwrap();
        assert_eq!((cut.width, cut.height), (16, 16));
        let refused = decode(1000).unwrap_err().to_string();
        assert!(refused.contains("64"), "{refused}");
    }
}
