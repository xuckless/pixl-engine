//! A thin wrapper over libjxl's decoder.
//!
//! Mirrors `encode/jxl.rs`: raw FFI, RAII around the decoder and its thread pool,
//! and a `// SAFETY:` note on every unsafe block. No safe JXL decoder exists in
//! the dependency tree, and using a second, independent implementation just for
//! reading would risk the encoder and decoder disagreeing about the same file.
//!
//! ## The buffer-lifetime rule
//!
//! `JxlDecoderSetBoxBuffer` and `JxlDecoderSetJPEGBuffer` hand libjxl a raw
//! pointer into a `Vec`. **Growing that `Vec` while the buffer is still set is a
//! use-after-free.** The only correct sequence is release → resize → set again
//! with the remaining tail, accounting for what was already written. Both growth
//! loops below follow it exactly.

use std::ffi::{c_char, c_int, c_void};
use std::ptr;

use crate::jxl_sys as jxl;
use crate::jxl_sys::{
    JxlBasicInfo, JxlBoxType, JxlColorEncoding, JxlColorSpace, JxlDataType, JxlEndianness,
    JxlPixelFormat, JxlPrimaries, JxlTransferFunction, JxlWhitePoint,
};

use crate::color::{Cicp, cms};
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::{self, Meta};
use crate::request::{Depth, InputFormat};
use crate::source_info::JxlInfo;

const FORMAT: InputFormat = InputFormat::Jxl;

fn err(detail: impl std::fmt::Display) -> PixlError {
    PixlError::decode(FORMAT, detail)
}

/// libjxl's `JXL_TRUE`, as the `int` its functions take.
const JXL_TRUE: c_int = jxl::JXL_TRUE as c_int;

/// A status as the bit `JxlDecoderSubscribeEvents` takes it.
fn event(status: jxl::JxlDecoderStatus) -> c_int {
    status.0 as c_int
}

/// A status's name in libjxl's header, for an error message.
fn status_name(status: jxl::JxlDecoderStatus) -> String {
    use jxl::JxlDecoderStatus as S;
    let name = match status {
        S::JXL_DEC_SUCCESS => "JXL_DEC_SUCCESS",
        S::JXL_DEC_ERROR => "JXL_DEC_ERROR",
        S::JXL_DEC_NEED_MORE_INPUT => "JXL_DEC_NEED_MORE_INPUT",
        S::JXL_DEC_NEED_PREVIEW_OUT_BUFFER => "JXL_DEC_NEED_PREVIEW_OUT_BUFFER",
        S::JXL_DEC_NEED_IMAGE_OUT_BUFFER => "JXL_DEC_NEED_IMAGE_OUT_BUFFER",
        S::JXL_DEC_JPEG_NEED_MORE_OUTPUT => "JXL_DEC_JPEG_NEED_MORE_OUTPUT",
        S::JXL_DEC_BOX_NEED_MORE_OUTPUT => "JXL_DEC_BOX_NEED_MORE_OUTPUT",
        S::JXL_DEC_BASIC_INFO => "JXL_DEC_BASIC_INFO",
        S::JXL_DEC_COLOR_ENCODING => "JXL_DEC_COLOR_ENCODING",
        S::JXL_DEC_PREVIEW_IMAGE => "JXL_DEC_PREVIEW_IMAGE",
        S::JXL_DEC_FRAME => "JXL_DEC_FRAME",
        S::JXL_DEC_FULL_IMAGE => "JXL_DEC_FULL_IMAGE",
        S::JXL_DEC_JPEG_RECONSTRUCTION => "JXL_DEC_JPEG_RECONSTRUCTION",
        S::JXL_DEC_BOX => "JXL_DEC_BOX",
        S::JXL_DEC_FRAME_PROGRESSION => "JXL_DEC_FRAME_PROGRESSION",
        S::JXL_DEC_BOX_COMPLETE => "JXL_DEC_BOX_COMPLETE",
        other => return format!("status {}", other.0),
    };
    name.to_string()
}

/// Owns the raw decoder and its thread pool so neither can leak on an early return.
struct Decoder {
    dec: *mut jxl::JxlDecoder,
    runner: *mut c_void,
}

impl Decoder {
    fn new(threads: u32) -> Result<Self, PixlError> {
        // SAFETY: a null memory manager asks libjxl for its own allocator.
        let dec = unsafe { jxl::JxlDecoderCreate(ptr::null()) };
        if dec.is_null() {
            return Err(err("JxlDecoderCreate returned null"));
        }
        let mut me = Decoder {
            dec,
            runner: ptr::null_mut(),
        };

        if threads > 1 {
            // SAFETY: `dec` is live; the runner is destroyed in Drop, strictly
            // after the decoder that borrows it.
            let runner =
                unsafe { jxl::JxlThreadParallelRunnerCreate(ptr::null(), threads as usize) };
            if runner.is_null() {
                return Err(err(format!(
                    "could not create a {threads}-thread parallel runner"
                )));
            }
            me.runner = runner;
            // SAFETY: both pointers are live and outlive the decode.
            let status = unsafe {
                jxl::JxlDecoderSetParallelRunner(me.dec, Some(jxl::JxlThreadParallelRunner), runner)
            };
            me.check(status, "set parallel runner")?;
        }
        Ok(me)
    }

    fn check(&self, status: jxl::JxlDecoderStatus, step: &str) -> Result<(), PixlError> {
        if status == jxl::JxlDecoderStatus::JXL_DEC_SUCCESS {
            Ok(())
        } else {
            Err(err(format!("{step} failed ({})", status_name(status))))
        }
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: both pointers were created by libjxl and are destroyed exactly
        // once. The decoder goes first because it may reference the runner.
        unsafe {
            jxl::JxlDecoderDestroy(self.dec);
            if !self.runner.is_null() {
                jxl::JxlThreadParallelRunnerDestroy(self.runner);
            }
        }
    }
}

/// What a JXL codestream says about itself, without decoding any pixels.
pub struct Info {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub depth: Depth,
    /// Significant bits per sample as recorded in the codestream.
    pub bits: u8,
    pub meta: Meta,
    pub has_animation: bool,
    /// True when the file carries JPEG reconstruction data and can be turned back
    /// into its original JPEG byte-for-byte.
    pub jpeg_reconstructable: bool,
    /// The codestream's `uses_original_profile` flag. See [`JxlInfo::lossless`].
    pub uses_original_profile: bool,
    /// The `pixl` box of a master cache (`crate::master_cache`).
    pub(crate) pixl: Option<Vec<u8>>,
    /// The codestream states an orientation and libjxl has applied it: the
    /// decode is upright, whatever the Exif box still says.
    pub(crate) turned: bool,
}

/// What the file says about its own encoding.
pub(crate) fn jxl_info(info: &Info) -> JxlInfo {
    JxlInfo {
        has_jpeg_reconstruction: info.jpeg_reconstructable,
        uses_original_profile: info.uses_original_profile,
        // libjxl records no lossless flag. `uses_original_profile` is what a
        // lossless encode sets and PIXL's lossy encode clears, so it is the
        // best the file can say — and "not set" is unknown, not "lossy".
        lossless: if info.uses_original_profile {
            Some(true)
        } else {
            None
        },
    }
}

/// Read geometry, colour and metadata without decoding pixels.
pub fn probe_jxl(data: &[u8]) -> Result<Info, PixlError> {
    let run = run(data, 1, false, Cap::NONE)?;
    let basic = run
        .basic
        .ok_or_else(|| err("the codestream carried no basic info"))?;
    Ok(Info {
        turned: codestream_turns(data)?,
        ..build_info(&basic, run.meta, run.reconstructable, run.pixl)
    })
}

/// Whether the codestream's own orientation is other than identity. A
/// header pass of its own: unless told to keep it, libjxl reports identity
/// and turns the pixels. A file that yields no basic info says no; the main
/// pass names what is wrong with it.
fn codestream_turns(data: &[u8]) -> Result<bool, PixlError> {
    let dec = Decoder::new(1)?;
    // SAFETY: `dec.dec` is live; events are subscribed before any processing.
    dec.check(
        unsafe {
            jxl::JxlDecoderSubscribeEvents(
                dec.dec,
                event(jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO),
            )
        },
        "subscribe to events",
    )?;
    // SAFETY: `dec.dec` is live and no input has been processed yet.
    dec.check(
        unsafe { jxl::JxlDecoderSetKeepOrientation(dec.dec, JXL_TRUE) },
        "keep orientation",
    )?;
    // SAFETY: `data` outlives the call below; libjxl only reads from it.
    dec.check(
        unsafe { jxl::JxlDecoderSetInput(dec.dec, data.as_ptr(), data.len()) },
        "set input",
    )?;
    // SAFETY: `dec.dec` is live; this only marks the input as complete.
    unsafe { jxl::JxlDecoderCloseInput(dec.dec) };
    // SAFETY: `dec.dec` is live and its input has been set.
    if unsafe { jxl::JxlDecoderProcessInput(dec.dec) } != jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO
    {
        return Ok(false);
    }
    let mut info = std::mem::MaybeUninit::<JxlBasicInfo>::uninit();
    // SAFETY: libjxl fills the struct; it is only read once filled.
    let status = unsafe { jxl::JxlDecoderGetBasicInfo(dec.dec, info.as_mut_ptr()) };
    dec.check(status, "get basic info")?;
    // SAFETY: the call above succeeded, so the struct is initialised.
    let info = unsafe { info.assume_init() };
    Ok(info.orientation != jxl::JxlOrientation::JXL_ORIENT_IDENTITY)
}

fn build_info(
    basic: &JxlBasicInfo,
    meta: Meta,
    jpeg_reconstructable: bool,
    pixl: Option<Vec<u8>>,
) -> Info {
    let alpha = basic.alpha_bits != 0;
    let channels = basic.num_color_channels as u8 + u8::from(alpha);
    let depth = if basic.exponent_bits_per_sample != 0 {
        Depth::F32
    } else if basic.bits_per_sample <= 8 {
        Depth::Eight
    } else {
        Depth::Sixteen
    };
    Info {
        width: basic.xsize,
        height: basic.ysize,
        channels,
        depth,
        bits: basic.bits_per_sample.min(depth.bits()) as u8,
        meta,
        has_animation: basic.have_animation != 0,
        jpeg_reconstructable,
        uses_original_profile: basic.uses_original_profile != 0,
        pixl,
        turned: false,
    }
}

/// [`decode_jxl`] on `threads` of libjxl's own (its output is the same at
/// any count), refusing a frame the cap does not admit at its basic info,
/// before libjxl is asked for pixels. A float codestream reads as
/// [`Depth::F32`], its samples as they stand.
pub(crate) fn decode_jxl_capped(
    data: &[u8],
    threads: usize,
    cap: Cap<'_>,
) -> Result<Image, PixlError> {
    decode_with_box(data, threads, cap).map(|(img, _)| img)
}

/// [`decode_jxl_capped`], with the file's `pixl` box beside the picture: how
/// a master cache is read.
pub(crate) fn decode_with_box(
    data: &[u8],
    threads: usize,
    cap: Cap<'_>,
) -> Result<(Image, Option<Vec<u8>>), PixlError> {
    let threads = u32::try_from(threads).unwrap_or(u32::MAX);
    let Run {
        basic,
        pixels,
        meta,
        reconstructable,
        pixl,
    } = run(data, threads, true, cap)?;
    let basic = basic.ok_or_else(|| err("the codestream carried no basic info"))?;
    let info = build_info(&basic, meta, reconstructable, None);

    if info.has_animation {
        return Err(PixlError::unsupported(
            "animated jxl",
            "this file is an animation; this call reads one picture and will not silently pick a frame",
        ));
    }
    if basic.exponent_bits_per_sample != 0 && basic.bits_per_sample != 32 {
        return Err(PixlError::unsupported(
            "floating-point jxl",
            format!(
                "this file stores {}-bit floating-point samples; PIXL reads 32-bit floats as they stand and does not widen narrower ones",
                basic.bits_per_sample
            ),
        ));
    }

    if basic.exponent_bits_per_sample == 0 && basic.bits_per_sample > 16 {
        return Err(PixlError::unsupported(
            "integer jxl above 16 bits",
            format!(
                "this file stores {}-bit integer samples; PIXL reads up to 16 and does not drop the low bits",
                basic.bits_per_sample
            ),
        ));
    }

    let data = pixels.ok_or_else(|| err("the decoder produced no pixels"))?;
    // A float file (a master cache among them) must hold numbers.
    if info.depth == Depth::F32 {
        crate::sanity::file_f32(
            FORMAT,
            &data,
            info.channels as usize,
            info.width,
            threads as usize,
        )?;
    }

    let img = super::complete(
        Image {
            width: info.width,
            height: info.height,
            channels: info.channels,
            depth: info.depth,
            data,
            meta: info.meta,
        },
        FORMAT,
    )?;
    Ok((img, pixl))
}

/// The samples of a JPEG XL tile, as a DNG stores its raw image in one.
pub(crate) enum TileSamples {
    /// Integers at the codestream's own bit depth (a 12-bit tile reads
    /// 0–4095), never rescaled to 16 bits.
    U16(Vec<u16>),
    /// 16-bit floats, widened.
    F32(Vec<f32>),
}

/// A decoded DNG tile: `width × height` pixels of `channels` interleaved
/// colour channels.
pub(crate) struct Tile {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub samples: TileSamples,
}

/// Decode one JPEG XL codestream (bare or in its container) as a DNG tile:
/// its colour channels only (DNG allows one or three planes), integers at
/// the codestream's bit depth or floats, with no colour conversion asked of
/// libjxl and no orientation applied.
pub(crate) fn decode_tile(data: &[u8], max_samples: usize) -> Result<Tile, PixlError> {
    let dec = Decoder::new(1)?;
    let events = event(jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO)
        | event(jxl::JxlDecoderStatus::JXL_DEC_FULL_IMAGE);
    // SAFETY: `dec.dec` is live; events are subscribed before any processing.
    dec.check(
        unsafe { jxl::JxlDecoderSubscribeEvents(dec.dec, events) },
        "subscribe to events",
    )?;
    // SAFETY: `dec.dec` is live; a tile is stored as the sensor lies.
    dec.check(
        unsafe { jxl::JxlDecoderSetKeepOrientation(dec.dec, JXL_TRUE) },
        "keep orientation",
    )?;
    // SAFETY: `data` outlives every call below; libjxl only reads from it.
    dec.check(
        unsafe { jxl::JxlDecoderSetInput(dec.dec, data.as_ptr(), data.len()) },
        "set input",
    )?;
    // SAFETY: `dec.dec` is live; this only marks the input as complete.
    unsafe { jxl::JxlDecoderCloseInput(dec.dec) };

    let mut basic: Option<JxlBasicInfo> = None;
    let mut out: Option<(Vec<u8>, bool)> = None;
    loop {
        // SAFETY: `dec.dec` is live and its input has been set.
        let status = unsafe { jxl::JxlDecoderProcessInput(dec.dec) };
        match status {
            jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO => {
                let mut info = std::mem::MaybeUninit::<JxlBasicInfo>::uninit();
                // SAFETY: libjxl fills the struct; it is only read once filled.
                let status = unsafe { jxl::JxlDecoderGetBasicInfo(dec.dec, info.as_mut_ptr()) };
                dec.check(status, "get basic info")?;
                // SAFETY: the call above succeeded, so the struct is initialised.
                let info = unsafe { info.assume_init() };
                // Refused from the header, before libjxl or PIXL allocates.
                let samples = u64::from(info.xsize)
                    .saturating_mul(u64::from(info.ysize))
                    .saturating_mul(u64::from(info.num_color_channels));
                if samples > max_samples as u64 {
                    return Err(err(format!(
                        "a {}×{} tile, more than the {max_samples} samples its place admits",
                        info.xsize, info.ysize
                    )));
                }
                basic = Some(info);
            }
            jxl::JxlDecoderStatus::JXL_DEC_NEED_IMAGE_OUT_BUFFER => {
                let b = basic
                    .as_ref()
                    .ok_or_else(|| err("pixels requested before the basic info arrived"))?;
                let float = b.exponent_bits_per_sample != 0;
                if !float && b.bits_per_sample > 16 {
                    return Err(err(format!("a {}-bit integer tile", b.bits_per_sample)));
                }
                let format = JxlPixelFormat {
                    num_channels: b.num_color_channels,
                    data_type: if float {
                        JxlDataType::JXL_TYPE_FLOAT
                    } else {
                        JxlDataType::JXL_TYPE_UINT16
                    },
                    endianness: JxlEndianness::JXL_NATIVE_ENDIAN,
                    align: 0,
                };
                let mut size = 0usize;
                // SAFETY: `format` is a local read by the call; `size` is written.
                let status =
                    unsafe { jxl::JxlDecoderImageOutBufferSize(dec.dec, &format, &mut size) };
                dec.check(status, "get output buffer size")?;
                let mut buf = vec![0u8; size];
                // SAFETY: `buf` is moved into `out` below without being resized,
                // and lives until the decoder is dropped.
                let status = unsafe {
                    jxl::JxlDecoderSetImageOutBuffer(
                        dec.dec,
                        &format,
                        buf.as_mut_ptr().cast::<c_void>(),
                        size,
                    )
                };
                dec.check(status, "set output buffer")?;
                if !float {
                    // After the buffer, as libjxl asks: integers at the
                    // codestream's own depth, not rescaled to 16 bits.
                    let depth = jxl::JxlBitDepth {
                        type_: jxl::JxlBitDepthType::JXL_BIT_DEPTH_FROM_CODESTREAM,
                        bits_per_sample: 0,
                        exponent_bits_per_sample: 0,
                    };
                    // SAFETY: `depth` is a local read by the call.
                    dec.check(
                        unsafe { jxl::JxlDecoderSetImageOutBitDepth(dec.dec, &depth) },
                        "set output bit depth",
                    )?;
                }
                out = Some((buf, float));
            }
            jxl::JxlDecoderStatus::JXL_DEC_FULL_IMAGE => {}
            jxl::JxlDecoderStatus::JXL_DEC_SUCCESS => break,
            jxl::JxlDecoderStatus::JXL_DEC_ERROR => {
                return Err(err("libjxl rejected the codestream"));
            }
            jxl::JxlDecoderStatus::JXL_DEC_NEED_MORE_INPUT => {
                return Err(err("the codestream ended before the image was complete"));
            }
            other => {
                return Err(err(format!(
                    "unexpected decoder status {}",
                    status_name(other)
                )));
            }
        }
    }
    drop(dec);
    let b = basic.ok_or_else(|| err("the codestream carried no basic info"))?;
    let (buf, float) = out.ok_or_else(|| err("the decoder produced no pixels"))?;
    let samples = if float {
        TileSamples::F32(
            buf.as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    } else {
        TileSamples::U16(
            buf.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_ne_bytes([c[0], c[1]]))
                .collect(),
        )
    };
    Ok(Tile {
        width: b.xsize as usize,
        height: b.ysize as usize,
        channels: b.num_color_channels as usize,
        samples,
    })
}

/// Recover the original JPEG from a JXL that was produced by the repack.
pub fn reconstruct_jpeg(data: &[u8]) -> Result<Vec<u8>, PixlError> {
    let dec = Decoder::new(1)?;

    let events = event(jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO)
        | event(jxl::JxlDecoderStatus::JXL_DEC_JPEG_RECONSTRUCTION)
        | event(jxl::JxlDecoderStatus::JXL_DEC_FULL_IMAGE);
    // SAFETY: `dec.dec` is live and events are subscribed before any processing.
    dec.check(
        unsafe { jxl::JxlDecoderSubscribeEvents(dec.dec, events) },
        "subscribe to events",
    )?;
    // SAFETY: `data` outlives every call below; libjxl only reads from it.
    dec.check(
        unsafe { jxl::JxlDecoderSetInput(dec.dec, data.as_ptr(), data.len()) },
        "set input",
    )?;
    // SAFETY: `dec.dec` is live; this only marks the input as complete.
    unsafe { jxl::JxlDecoderCloseInput(dec.dec) };

    let mut buffer = vec![0u8; data.len().saturating_mul(3).max(64 * 1024)];
    // Bytes libjxl has already committed to `buffer`; the next SetJPEGBuffer must
    // offer only the tail beyond this, never the whole buffer again.
    let mut written = 0usize;
    let mut buffer_set = false;

    loop {
        // SAFETY: `dec.dec` is live and its input has been set.
        let status = unsafe { jxl::JxlDecoderProcessInput(dec.dec) };
        match status {
            jxl::JxlDecoderStatus::JXL_DEC_ERROR => {
                return Err(err("libjxl rejected the codestream"));
            }
            jxl::JxlDecoderStatus::JXL_DEC_NEED_MORE_INPUT => {
                return Err(err("the codestream ended early"));
            }
            jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO => {}
            jxl::JxlDecoderStatus::JXL_DEC_JPEG_RECONSTRUCTION => {
                // SAFETY: the buffer lives for the whole loop and is only resized
                // while released (see JPEGNeedMoreOutput below).
                dec.check(
                    unsafe {
                        jxl::JxlDecoderSetJPEGBuffer(dec.dec, buffer.as_mut_ptr(), buffer.len())
                    },
                    "set JPEG reconstruction buffer",
                )?;
                buffer_set = true;
            }
            jxl::JxlDecoderStatus::JXL_DEC_JPEG_NEED_MORE_OUTPUT => {
                // SAFETY: releasing hands the buffer back before it is resized —
                // this ordering is what makes the resize below safe.
                let remaining = unsafe { jxl::JxlDecoderReleaseJPEGBuffer(dec.dec) };
                written = buffer.len() - remaining;
                buffer.resize(buffer.len() * 2, 0);
                // SAFETY: only the untouched tail is offered; libjxl must not be
                // shown bytes it has already written.
                dec.check(
                    unsafe {
                        jxl::JxlDecoderSetJPEGBuffer(
                            dec.dec,
                            buffer[written..].as_mut_ptr(),
                            buffer.len() - written,
                        )
                    },
                    "grow JPEG reconstruction buffer",
                )?;
                buffer_set = true;
            }
            // libjxl asks for a *pixel* buffer only when there is no JPEG to
            // reconstruct — reconstruction data would have been written instead.
            // So this status is the definitive "this file was never a JPEG".
            jxl::JxlDecoderStatus::JXL_DEC_NEED_IMAGE_OUT_BUFFER => {
                return Err(not_reconstructable());
            }

            jxl::JxlDecoderStatus::JXL_DEC_FULL_IMAGE | jxl::JxlDecoderStatus::JXL_DEC_SUCCESS => {
                if !buffer_set && written == 0 {
                    return Err(not_reconstructable());
                }
                if buffer_set {
                    // SAFETY: the decode is finished; this returns the unused tail.
                    let remaining = unsafe { jxl::JxlDecoderReleaseJPEGBuffer(dec.dec) };
                    written = buffer.len() - remaining;
                }
                buffer.truncate(written);
                return Ok(buffer);
            }
            other => {
                return Err(err(format!(
                    "unexpected decoder status {}",
                    status_name(other)
                )));
            }
        }
    }
}

/// The error for a JXL that carries no JPEG reconstruction data.
///
/// Stated plainly because the remedy is a different request, not a retry.
fn not_reconstructable() -> PixlError {
    PixlError::unsupported(
        "jpeg-from-jxl without reconstruction data",
        "this JXL was not made from a JPEG, so the original bytes do not exist inside it. \
         Use Encode::Jpeg to re-encode the pixels instead — that is a lossy operation, \
         which is why PIXL will not do it without being asked.",
    )
}

/// The shared decode loop.
///
/// Returns the basic info, the pixels (when `want_pixels`), the metadata, and
/// whether the file carries JPEG reconstruction data.
#[allow(clippy::type_complexity)]
/// What one pass of the decoder found.
struct Run {
    basic: Option<JxlBasicInfo>,
    pixels: Option<Vec<u8>>,
    meta: Meta,
    reconstructable: bool,
    /// The `pixl` box, when the file has one: a master cache's record.
    pixl: Option<Vec<u8>>,
}

fn run(data: &[u8], threads: u32, want_pixels: bool, cap: Cap<'_>) -> Result<Run, PixlError> {
    let dec = Decoder::new(threads)?;

    let mut events = event(jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO)
        | event(jxl::JxlDecoderStatus::JXL_DEC_COLOR_ENCODING)
        | event(jxl::JxlDecoderStatus::JXL_DEC_BOX)
        | event(jxl::JxlDecoderStatus::JXL_DEC_JPEG_RECONSTRUCTION);
    if want_pixels {
        events |= event(jxl::JxlDecoderStatus::JXL_DEC_FULL_IMAGE);
    }

    // SAFETY: `dec.dec` is live and events are subscribed before any processing.
    dec.check(
        unsafe { jxl::JxlDecoderSubscribeEvents(dec.dec, events) },
        "subscribe to events",
    )?;
    // PIXL holds straight alpha (its own encoder never writes premultiplied;
    // the TIFF sink states it outright). libjxl only accepts this option
    // before processing starts — it errors once the basic info has arrived —
    // and it is a no-op unless the codestream declares associated alpha, so
    // set it unconditionally here rather than when the flag is read.
    // SAFETY: `dec.dec` is live and no input has been processed yet.
    dec.check(
        unsafe { jxl::JxlDecoderSetUnpremultiplyAlpha(dec.dec, JXL_TRUE) },
        "unpremultiply alpha",
    )?;
    // SAFETY: `dec.dec` is live. Brotli-compressed (`brob`) boxes are unwrapped
    // transparently, which is how libjxl normally stores Exif and XMP.
    unsafe { jxl::JxlDecoderSetDecompressBoxes(dec.dec, JXL_TRUE) };
    // SAFETY: `data` outlives every call below; libjxl only reads from it.
    dec.check(
        unsafe { jxl::JxlDecoderSetInput(dec.dec, data.as_ptr(), data.len()) },
        "set input",
    )?;
    // SAFETY: `dec.dec` is live; this only marks the input as complete.
    unsafe { jxl::JxlDecoderCloseInput(dec.dec) };

    let mut basic: Option<JxlBasicInfo> = None;
    let mut pixels: Option<Vec<u8>> = None;
    let mut meta = Meta::default();
    let mut reconstructable = false;
    let mut boxes = BoxReader::default();

    loop {
        // SAFETY: `dec.dec` is live and its input has been set.
        let status = unsafe { jxl::JxlDecoderProcessInput(dec.dec) };
        match status {
            jxl::JxlDecoderStatus::JXL_DEC_ERROR
            | jxl::JxlDecoderStatus::JXL_DEC_NEED_MORE_INPUT => {
                // A probe reads the header libjxl already gave up: a
                // forged SizeHeader (say 100000 x 100000 over a 64 x 64
                // frame's data) is rejected by libjxl only when it reaches
                // the frame data, after BASIC_INFO stated the claimed
                // size. Reporting that claim — as WebP's chunk dims are
                // reported (`webp::header_dims`) — lets the caller's cap
                // refuse it by name before any pixel buffer exists, while
                // a decode (pixels wanted) still fails here as before.
                if !want_pixels && let Some(b) = basic {
                    return Ok(Run {
                        basic: Some(b),
                        pixels: None,
                        meta,
                        reconstructable,
                        pixl: boxes.pixl.take(),
                    });
                }
                if status == jxl::JxlDecoderStatus::JXL_DEC_ERROR {
                    return Err(err("libjxl rejected the codestream"));
                }
                return Err(err("the codestream ended before the image was complete"));
            }

            jxl::JxlDecoderStatus::JXL_DEC_BASIC_INFO => {
                let mut info = std::mem::MaybeUninit::<JxlBasicInfo>::uninit();
                // SAFETY: libjxl fills the struct; it is only read once filled.
                let status = unsafe { jxl::JxlDecoderGetBasicInfo(dec.dec, info.as_mut_ptr()) };
                dec.check(status, "get basic info")?;
                // SAFETY: the call above succeeded, so the struct is initialised.
                let info = unsafe { info.assume_init() };
                if want_pixels {
                    cap.check(u64::from(info.xsize), u64::from(info.ysize))?;
                }
                // PIXL holds straight alpha (its own encoder never writes
                // premultiplied, the TIFF sink states it outright). A
                // codestream with associated alpha — canvas and browser
                // pipelines produce these — must be unpremultiplied by
                // libjxl here, before pixels are requested, or every
                // transparent edge decodes darkened.
                basic = Some(info);
            }

            jxl::JxlDecoderStatus::JXL_DEC_COLOR_ENCODING => {
                (meta.icc, meta.cicp) = read_colour(&dec)?;
            }

            jxl::JxlDecoderStatus::JXL_DEC_JPEG_RECONSTRUCTION => reconstructable = true,

            jxl::JxlDecoderStatus::JXL_DEC_BOX => {
                boxes.finish(&dec, &mut meta)?;
                boxes.start(&dec)?;
            }
            jxl::JxlDecoderStatus::JXL_DEC_BOX_NEED_MORE_OUTPUT => boxes.grow(&dec)?,
            jxl::JxlDecoderStatus::JXL_DEC_BOX_COMPLETE => boxes.finish(&dec, &mut meta)?,

            jxl::JxlDecoderStatus::JXL_DEC_NEED_IMAGE_OUT_BUFFER => {
                let basic = basic
                    .as_ref()
                    .ok_or_else(|| err("pixels requested before the basic info arrived"))?;
                let format = pixel_format(basic);
                let mut size = 0usize;
                // SAFETY: `format` is a local read by the call; `size` is written.
                let status =
                    unsafe { jxl::JxlDecoderImageOutBufferSize(dec.dec, &format, &mut size) };
                dec.check(status, "get output buffer size")?;

                let mut buf = vec![0u8; size];
                // SAFETY: `buf` outlives the decode and is not resized while set.
                let status = unsafe {
                    jxl::JxlDecoderSetImageOutBuffer(
                        dec.dec,
                        &format,
                        buf.as_mut_ptr().cast::<c_void>(),
                        size,
                    )
                };
                dec.check(status, "set output buffer")?;
                pixels = Some(buf);
            }

            jxl::JxlDecoderStatus::JXL_DEC_FULL_IMAGE => {}

            jxl::JxlDecoderStatus::JXL_DEC_SUCCESS => {
                boxes.finish(&dec, &mut meta)?;
                // `intensity_target` is the codestream's own statement of peak
                // luminance. For SDR it is a nominal 255 that says nothing a
                // caller would act on, so it is only surfaced for HDR transfers.
                if meta.cicp.is_some_and(Cicp::is_hdr) {
                    let stated = basic.as_ref().map(|b| b.intensity_target);
                    // A peak that is not a number would reach every sink
                    // that states light (clli, cLLI, intensity_target).
                    if let Some(n) = stated.filter(|n| !n.is_finite()) {
                        return Err(err(format!(
                            "the codestream's intensity_target is {n}, not a number of cd/m²"
                        )));
                    }
                    meta.peak_nits = stated.filter(|n| *n > 0.0);
                }
                return Ok(Run {
                    basic,
                    pixels,
                    meta,
                    reconstructable,
                    pixl: boxes.pixl.take(),
                });
            }

            other => {
                return Err(err(format!(
                    "unexpected decoder status {}",
                    status_name(other)
                )));
            }
        }
    }
}

fn pixel_format(basic: &JxlBasicInfo) -> JxlPixelFormat {
    let alpha = basic.alpha_bits != 0;
    JxlPixelFormat {
        num_channels: basic.num_color_channels + u32::from(alpha),
        data_type: if basic.exponent_bits_per_sample != 0 {
            JxlDataType::JXL_TYPE_FLOAT
        } else if basic.bits_per_sample <= 8 {
            JxlDataType::JXL_TYPE_UINT8
        } else {
            JxlDataType::JXL_TYPE_UINT16
        },
        // PIXL holds 16-bit and float samples native-endian throughout.
        endianness: JxlEndianness::JXL_NATIVE_ENDIAN,
        align: 0,
    }
}

/// The pixels' colour as the file states it: its own ICC profile, or its
/// enumerated encoding as CICP alone.
///
/// libjxl answers an ICC request for any codestream. Where the file states
/// an enumerated encoding (every PQ or HLG file, and any file written from
/// code points) that profile is libjxl's synthesis, not the file's, and it
/// is not carried: the encoding is read as CICP, as a PNG's `cICP` and a
/// HEIF's `nclx` are, and a sink that needs a profile builds PIXL's own.
/// The file's own profile is carried when it holds one and the pixels are
/// in it (the data profile is the original, byte for byte: lossless, or
/// `uses_original_profile`). A lossy encode by libjxl stores a profile it
/// can match to an encoding as that encoding, so such a file holds none.
/// libjxl's profile stays only where PIXL builds none, or another colour,
/// from the code points: DCI-P3 with its own white (11) and the DCI
/// transfer (17).
fn read_colour(dec: &Decoder) -> Result<(Option<Vec<u8>>, Option<Cicp>), PixlError> {
    let data = jxl::JxlColorProfileTarget::JXL_COLOR_PROFILE_TARGET_DATA;
    let original = jxl::JxlColorProfileTarget::JXL_COLOR_PROFILE_TARGET_ORIGINAL;
    let icc = read_icc(dec, data)?;
    let cicp = read_cicp(dec);
    let its_own = encoded_profile(dec, original).is_none()
        && icc.is_some()
        && icc == read_icc(dec, original)?;
    if its_own {
        return Ok((icc, cicp));
    }
    Ok(match cicp {
        Some(c) if describes(c) => (None, Some(c)),
        _ => (icc, cicp),
    })
}

/// PIXL describes these code points as libjxl does: a transfer function
/// with no profile (PQ, HLG), or a profile it builds from them.
fn describes(cicp: Cicp) -> bool {
    cicp.is_hdr() || (cicp.primaries != 11 && cms::profile_from_cicp(cicp, false).is_ok())
}

/// The profile describing the pixels libjxl will actually produce
/// (`target` Data), or the file's original one.
///
/// `Data` for the pixels: when `uses_original_profile` is false the decoder
/// converts on the way out, and tagging the output with the original profile
/// would describe colour the buffer no longer contains.
fn read_icc(
    dec: &Decoder,
    target: jxl::JxlColorProfileTarget,
) -> Result<Option<Vec<u8>>, PixlError> {
    let mut size = 0usize;
    // SAFETY: `dec.dec` is live; `size` is written by the call.
    let status = unsafe { jxl::JxlDecoderGetICCProfileSize(dec.dec, target, &mut size) };
    if status != jxl::JxlDecoderStatus::JXL_DEC_SUCCESS || size == 0 {
        // Not every codestream can express its colour as an ICC profile; that is
        // not a decode failure, it just means there is no profile to carry.
        return Ok(None);
    }
    let mut icc = vec![0u8; size];
    // SAFETY: the buffer is exactly `size` bytes, which is what libjxl asked for.
    let status =
        unsafe { jxl::JxlDecoderGetColorAsICCProfile(dec.dec, target, icc.as_mut_ptr(), size) };
    if status != jxl::JxlDecoderStatus::JXL_DEC_SUCCESS {
        return Ok(None);
    }
    Ok(Some(icc))
}

/// The codestream's colour as H.273 code points, when it is expressed as an
/// enumerated encoding rather than (or as well as) an ICC profile.
///
/// This is how an HDR JXL states PQ or HLG — there is no ICC form of either —
/// so without it a PQ file would be resolved as "assumed sRGB".
fn read_cicp(dec: &Decoder) -> Option<Cicp> {
    let enc = encoded_profile(
        dec,
        jxl::JxlColorProfileTarget::JXL_COLOR_PROFILE_TARGET_DATA,
    )?;

    let transfer = match enc.transfer_function {
        JxlTransferFunction::JXL_TRANSFER_FUNCTION_709 => 1,
        JxlTransferFunction::JXL_TRANSFER_FUNCTION_LINEAR => 8,
        JxlTransferFunction::JXL_TRANSFER_FUNCTION_SRGB => 13,
        JxlTransferFunction::JXL_TRANSFER_FUNCTION_PQ => 16,
        JxlTransferFunction::JXL_TRANSFER_FUNCTION_DCI => 17,
        JxlTransferFunction::JXL_TRANSFER_FUNCTION_HLG => 18,
        _ => return None,
    };
    let primaries = match enc.color_space {
        // Grey has no primaries; H.273 has no "none" code point, so the sRGB
        // ones stand in, exactly as they do for a grey PNG's cICP chunk.
        JxlColorSpace::JXL_COLOR_SPACE_GRAY => 1,
        JxlColorSpace::JXL_COLOR_SPACE_RGB => match (enc.primaries, enc.white_point) {
            (JxlPrimaries::JXL_PRIMARIES_SRGB, JxlWhitePoint::JXL_WHITE_POINT_D65) => 1,
            (JxlPrimaries::JXL_PRIMARIES_2100, JxlWhitePoint::JXL_WHITE_POINT_D65) => 9,
            (JxlPrimaries::JXL_PRIMARIES_P3, JxlWhitePoint::JXL_WHITE_POINT_D65) => 12,
            (JxlPrimaries::JXL_PRIMARIES_P3, JxlWhitePoint::JXL_WHITE_POINT_DCI) => 11,
            _ => return None,
        },
        _ => return None,
    };
    Some(Cicp {
        primaries,
        transfer,
        matrix: 0,
        full_range: true,
    })
}

/// The colour as an enumerated encoding, when the codestream states one for
/// `target` (for `Original`: when the file holds no ICC profile).
fn encoded_profile(dec: &Decoder, target: jxl::JxlColorProfileTarget) -> Option<JxlColorEncoding> {
    let mut enc = std::mem::MaybeUninit::<JxlColorEncoding>::uninit();
    // SAFETY: `dec.dec` is live; libjxl fills the struct on success and the
    // value is only read after checking that status.
    let status =
        unsafe { jxl::JxlDecoderGetColorAsEncodedProfile(dec.dec, target, enc.as_mut_ptr()) };
    if status != jxl::JxlDecoderStatus::JXL_DEC_SUCCESS {
        return None;
    }
    // SAFETY: the call succeeded, so the struct is initialised.
    Some(unsafe { enc.assume_init() })
}

/// The most one metadata box (Exif, XMP, `pixl`) may hold once unpacked.
/// `brob` boxes are Brotli, so a few KB can claim gigabytes; 64 MiB is the
/// png crate's chunk limit and far past any real packet.
const MAX_BOX_BYTES: usize = 64 << 20;

fn box_too_large() -> PixlError {
    err(format!(
        "a metadata box (Exif, xml or pixl) holds more than {MAX_BOX_BYTES} bytes"
    ))
}

/// Accumulates one metadata box at a time.
#[derive(Default)]
struct BoxReader {
    kind: Option<[u8; 4]>,
    buffer: Vec<u8>,
    /// Bytes libjxl has already committed. The next `SetBoxBuffer` must offer
    /// only the tail beyond this point.
    written: usize,
    active: bool,
    /// PIXL's own box: a master cache's record of how it was made.
    pixl: Option<Vec<u8>>,
}

impl BoxReader {
    /// Begin collecting the box libjxl has just announced, if it is one we want.
    fn start(&mut self, dec: &Decoder) -> Result<(), PixlError> {
        let mut kind: JxlBoxType = [0; 4];
        // SAFETY: `dec.dec` is live; `kind` is written by the call. `True` asks
        // for the underlying type, so a Brotli-compressed Exif box reports
        // `Exif` rather than `brob`.
        let status = unsafe { jxl::JxlDecoderGetBoxType(dec.dec, kind.as_mut_ptr(), JXL_TRUE) };
        if status != jxl::JxlDecoderStatus::JXL_DEC_SUCCESS {
            return Ok(());
        }
        let kind = kind.map(|c: c_char| c as u8);
        if !matches!(&kind, b"Exif" | b"xml " | b"pixl") {
            return Ok(());
        }

        // A box buffer that is never set simply skips that box, so an initial
        // guess only has to be reasonable — `grow` handles the rest.
        self.kind = Some(kind);
        self.buffer = vec![0u8; 64 * 1024];
        self.written = 0;
        // SAFETY: `self.buffer` is owned here and only resized in `grow`, which
        // releases the buffer first.
        let status = unsafe {
            jxl::JxlDecoderSetBoxBuffer(dec.dec, self.buffer.as_mut_ptr(), self.buffer.len())
        };
        if status == jxl::JxlDecoderStatus::JXL_DEC_SUCCESS {
            self.active = true;
        } else {
            self.kind = None;
        }
        Ok(())
    }

    fn grow(&mut self, dec: &Decoder) -> Result<(), PixlError> {
        if !self.active {
            return Ok(());
        }
        // One byte past the maximum is offered, so that a box of exactly the
        // maximum never has to ask for more.
        if self.buffer.len() > MAX_BOX_BYTES {
            return Err(box_too_large());
        }
        // SAFETY: releasing hands the buffer back to us before it is resized.
        let remaining = unsafe { jxl::JxlDecoderReleaseBoxBuffer(dec.dec) };
        self.written = self.buffer.len() - remaining;
        self.buffer
            .resize((self.buffer.len() * 2).min(MAX_BOX_BYTES + 1), 0);
        // SAFETY: only the untouched tail is offered, never bytes already written.
        let status = unsafe {
            jxl::JxlDecoderSetBoxBuffer(
                dec.dec,
                self.buffer[self.written..].as_mut_ptr(),
                self.buffer.len() - self.written,
            )
        };
        dec.check(status, "grow metadata box buffer")
    }

    /// Finish the box in progress and file it under the right metadata slot.
    fn finish(&mut self, dec: &Decoder, meta: &mut Meta) -> Result<(), PixlError> {
        if !self.active {
            return Ok(());
        }
        // SAFETY: `dec.dec` is live; this returns the unwritten tail length.
        let remaining = unsafe { jxl::JxlDecoderReleaseBoxBuffer(dec.dec) };
        let written = self.buffer.len() - remaining;
        self.active = false;
        if written > MAX_BOX_BYTES {
            return Err(box_too_large());
        }

        let Some(kind) = self.kind.take() else {
            return Ok(());
        };
        let payload = &self.buffer[..written.min(self.buffer.len())];
        match &kind {
            b"Exif" => {
                // A JXL Exif box starts with a 4-byte big-endian offset to the
                // TIFF header — the same wrapper HEIF uses.
                let tiff = metadata::tiff_from_offset_block(payload);
                if !tiff.is_empty() {
                    meta.exif = Some(tiff.to_vec());
                }
            }
            b"xml " if payload.starts_with(b"<?xpacket") || payload.starts_with(b"<x:xmpmeta") => {
                meta.xmp = Some(payload.to_vec());
            }
            b"pixl" => self.pixl = Some(payload.to_vec()),
            _ => {}
        }
        self.buffer = Vec::new();
        self.written = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A lossless RGBA JXL whose samples are stored premultiplied
    /// (`alpha_premultiplied = 1`): straight (255, 0, 0) @ 128 and
    /// (0, 128, 0) @ 255 appear as (128, 0, 0, 128) and (0, 128, 0, 255).
    /// PIXL's own encoder never writes this flag, which is how the decode
    /// path came to ignore it.
    fn premultiplied_jxl() -> Vec<u8> {
        tiny_jxl(8, true)
    }

    /// A lossless 2×1 RGBA JXL of `bits` integer samples, fed as 8-bit.
    fn tiny_jxl(bits: u32, premultiplied: bool) -> Vec<u8> {
        // SAFETY: every call below uses the live encoder `enc`, created and
        // destroyed in this function; buffers outlive their calls.
        unsafe {
            let ok = jxl::JxlEncoderStatus::JXL_ENC_SUCCESS;
            let enc = jxl::JxlEncoderCreate(ptr::null());
            assert!(!enc.is_null());
            let mut info = std::mem::MaybeUninit::<JxlBasicInfo>::uninit();
            jxl::JxlEncoderInitBasicInfo(info.as_mut_ptr());
            let mut info = info.assume_init();
            info.xsize = 2;
            info.ysize = 1;
            info.bits_per_sample = bits;
            info.num_color_channels = 3;
            info.num_extra_channels = 1;
            info.alpha_bits = bits;
            info.alpha_premultiplied = c_int::from(premultiplied);
            info.uses_original_profile = JXL_TRUE;
            // Above 16 bits a codestream is level 10.
            if bits > 16 {
                assert_eq!(jxl::JxlEncoderSetCodestreamLevel(enc, 10), ok);
            }
            assert_eq!(jxl::JxlEncoderSetBasicInfo(enc, &info), ok);
            // The codestream's premultiplied flag lives on the extra
            // channel, not only on the basic info.
            let extra = crate::jxl_sys::JxlExtraChannelInfo {
                type_: jxl::JxlExtraChannelType::JXL_CHANNEL_ALPHA,
                bits_per_sample: bits,
                exponent_bits_per_sample: 0,
                dim_shift: 0,
                name_length: 0,
                alpha_premultiplied: c_int::from(premultiplied),
                spot_color: [0.0; 4],
                cfa_channel: 0,
            };
            assert_eq!(jxl::JxlEncoderSetExtraChannelInfo(enc, 0, &extra), ok);
            let mut colour = std::mem::MaybeUninit::<JxlColorEncoding>::uninit();
            jxl::JxlColorEncodingSetToSRGB(colour.as_mut_ptr(), 0);
            assert_eq!(
                jxl::JxlEncoderSetColorEncoding(enc, &colour.assume_init()),
                ok
            );
            let settings = jxl::JxlEncoderFrameSettingsCreate(enc, ptr::null());
            assert!(!settings.is_null());
            assert_eq!(jxl::JxlEncoderSetFrameDistance(settings, 0.0), ok);
            assert_eq!(jxl::JxlEncoderSetFrameLossless(settings, JXL_TRUE), ok);
            let format = JxlPixelFormat {
                num_channels: 4,
                data_type: JxlDataType::JXL_TYPE_UINT8,
                endianness: JxlEndianness::JXL_NATIVE_ENDIAN,
                align: 0,
            };
            let pixels: [u8; 8] = [128, 0, 0, 128, 0, 128, 0, 255];
            assert_eq!(
                jxl::JxlEncoderAddImageFrame(
                    settings,
                    &format,
                    pixels.as_ptr().cast::<c_void>(),
                    pixels.len(),
                ),
                ok
            );
            jxl::JxlEncoderCloseFrames(enc);
            jxl::JxlEncoderCloseInput(enc);
            let mut out = vec![0u8; 4096];
            let mut next_out = out.as_mut_ptr();
            let mut avail_out = out.len();
            assert_eq!(
                jxl::JxlEncoderProcessOutput(enc, &mut next_out, &mut avail_out),
                ok
            );
            out.truncate(out.len() - avail_out);
            jxl::JxlEncoderDestroy(enc);
            out
        }
    }

    #[test]
    fn a_premultiplied_jxl_decodes_as_straight_alpha() {
        let img = decode_jxl_capped(&premultiplied_jxl(), 1, Cap::NONE).unwrap();
        assert_eq!(img.channels, 4);
        // (128, 0, 0, 128) premultiplied is straight (255, 0, 0) at half
        // alpha; reading it straight would leave R at 128.
        assert!((254..=255).contains(&img.data[0]), "R0 = {}", img.data[0]);
        assert_eq!(&img.data[3..4], &[128]);
        assert_eq!(&img.data[4..8], &[0, 128, 0, 255]);
    }

    #[test]
    fn integers_above_16_bits_are_refused_not_narrowed() {
        match decode_jxl_capped(&tiny_jxl(24, false), 1, Cap::NONE) {
            Err(PixlError::Unsupported { operation, .. }) => {
                assert_eq!(operation, "integer jxl above 16 bits");
            }
            other => panic!("{:?}", other.map(|i| i.depth)),
        }
    }

    #[test]
    fn a_tile_larger_than_the_one_expected_is_refused() {
        let data = tiny_jxl(8, false);
        let tile = decode_tile(&data, usize::MAX).unwrap();
        let samples = tile.width * tile.height * tile.channels;
        assert!(decode_tile(&data, samples).is_ok());
        let detail = decode_tile(&data, samples - 1).err().map(|e| e.to_string());
        assert!(detail.is_some_and(|d| d.contains("its place admits")));
    }

    /// The same codestream in a container, behind an `xml ` box of `xmp`
    /// bytes: an XMP packet's opening, then spaces.
    fn jxl_with_xmp(xmp: usize) -> Vec<u8> {
        let mut file = b"\0\0\0\x0cJXL \r\n\x87\n\0\0\0\x14ftypjxl \0\0\0\0jxl ".to_vec();
        let mut packet = b"<?xpacket".to_vec();
        packet.resize(xmp, b' ');
        for (kind, payload) in [(b"xml ", packet), (b"jxlc", tiny_jxl(8, false))] {
            file.extend_from_slice(&(payload.len() as u32 + 8).to_be_bytes());
            file.extend_from_slice(kind);
            file.extend(payload);
        }
        file
    }

    #[test]
    fn a_metadata_box_is_held_to_its_maximum() {
        let at = probe_jxl(&jxl_with_xmp(MAX_BOX_BYTES)).unwrap();
        assert_eq!(at.meta.xmp.map(|x| x.len()), Some(MAX_BOX_BYTES));
        let past = probe_jxl(&jxl_with_xmp(MAX_BOX_BYTES + 1));
        let detail = past.err().map(|e| e.to_string());
        assert!(detail.is_some_and(|d| d.contains("metadata box")));
    }
}
