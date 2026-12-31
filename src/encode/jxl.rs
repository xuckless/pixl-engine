//! A thin, complete wrapper over libjxl.
//!
//! `jpegxl-rs` is deliberately not used: it cannot embed an ICC profile (so every
//! wide-gamut image would be silently re-tagged sRGB) and it applies its builder
//! options in an order libjxl rejects for true lossless. Everything here passes
//! the caller's parameters straight through to libjxl with no reinterpretation.

use std::ffi::{c_char, c_int, c_void};
use std::ptr;

use crate::jxl_sys as jxl;
use crate::jxl_sys::{
    JxlBasicInfo, JxlBoxType, JxlColorEncoding, JxlDataType, JxlEndianness, JxlPixelFormat,
};

use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::{self, Meta};
use crate::request::Depth;

/// What the frame should cost, in libjxl's own terms.
#[derive(Debug, Clone, Copy)]
pub enum Mode {
    /// Butteraugli distance; 0.0 is mathematically lossless.
    Distance(f32),
    /// True lossless: distance 0 plus the lossless frame flag and the original
    /// colour profile, which is what actually makes libjxl take the Modular path.
    Lossless,
}

const ENCODER: &str = "jxl";

/// libjxl's `JXL_TRUE` and `JXL_FALSE`, as the `int` its functions take.
const JXL_TRUE: c_int = jxl::JXL_TRUE as c_int;
const JXL_FALSE: c_int = jxl::JXL_FALSE as c_int;

/// An encoder error's name in libjxl's header, for an error message.
fn error_name(error: jxl::JxlEncoderError) -> String {
    use jxl::JxlEncoderError as E;
    let name = match error {
        E::JXL_ENC_ERR_OK => "JXL_ENC_ERR_OK",
        E::JXL_ENC_ERR_GENERIC => "JXL_ENC_ERR_GENERIC",
        E::JXL_ENC_ERR_OOM => "JXL_ENC_ERR_OOM",
        E::JXL_ENC_ERR_JBRD => "JXL_ENC_ERR_JBRD",
        E::JXL_ENC_ERR_BAD_INPUT => "JXL_ENC_ERR_BAD_INPUT",
        E::JXL_ENC_ERR_NOT_SUPPORTED => "JXL_ENC_ERR_NOT_SUPPORTED",
        E::JXL_ENC_ERR_API_USAGE => "JXL_ENC_ERR_API_USAGE",
        other => return format!("error {}", other.0),
    };
    name.to_string()
}

/// Owns the raw encoder and its thread pool so neither can leak on an early return.
struct Encoder {
    enc: *mut jxl::JxlEncoder,
    runner: *mut c_void,
}

impl Encoder {
    fn new(threads: u32) -> Result<Self, PixlError> {
        // SAFETY: a null memory manager asks libjxl for its own allocator.
        let enc = unsafe { jxl::JxlEncoderCreate(ptr::null()) };
        if enc.is_null() {
            return Err(PixlError::encode(ENCODER, "JxlEncoderCreate returned null"));
        }
        let mut me = Encoder {
            enc,
            runner: ptr::null_mut(),
        };

        if threads > 1 {
            // SAFETY: `enc` is a live encoder; the runner is destroyed in Drop,
            // strictly after the encoder that borrows it.
            let runner =
                unsafe { jxl::JxlThreadParallelRunnerCreate(ptr::null(), threads as usize) };
            if runner.is_null() {
                return Err(PixlError::encode(
                    ENCODER,
                    format!("could not create a {threads}-thread parallel runner"),
                ));
            }
            me.runner = runner;
            // SAFETY: both pointers are live and outlive the encode.
            let status = unsafe {
                jxl::JxlEncoderSetParallelRunner(me.enc, Some(jxl::JxlThreadParallelRunner), runner)
            };
            me.check(status, "set parallel runner")?;
        }
        Ok(me)
    }

    /// Turn a libjxl status into an error that names the step that produced it.
    fn check(&self, status: jxl::JxlEncoderStatus, step: &str) -> Result<(), PixlError> {
        if status == jxl::JxlEncoderStatus::JXL_ENC_SUCCESS {
            return Ok(());
        }
        // SAFETY: `self.enc` is live for the lifetime of `self`.
        let detail = unsafe { jxl::JxlEncoderGetError(self.enc) };
        Err(PixlError::encode(
            ENCODER,
            format!("{step} failed: {}", error_name(detail)),
        ))
    }

    /// Attach EXIF, XMP and any box of PIXL's own as container boxes. Must
    /// run before any frame is added.
    fn open_boxes(&self, meta: &Meta, extra: bool) -> Result<bool, PixlError> {
        if meta.exif.is_none() && meta.xmp.is_none() && !extra {
            return Ok(false);
        }
        // SAFETY: `self.enc` is live and no frame has been added yet.
        unsafe {
            self.check(
                jxl::JxlEncoderUseContainer(self.enc, JXL_TRUE),
                "enable container",
            )?;
            self.check(jxl::JxlEncoderUseBoxes(self.enc), "enable metadata boxes")?;
        }
        Ok(true)
    }

    fn add_box(&self, kind: &[u8; 4], contents: &[u8]) -> Result<(), PixlError> {
        let box_type: JxlBoxType = kind.map(|b| b as c_char);
        // SAFETY: libjxl copies `contents` before returning; the slice only has to
        // be valid for the duration of the call.
        let status = unsafe {
            jxl::JxlEncoderAddBox(
                self.enc,
                box_type.as_ptr(),
                contents.as_ptr(),
                contents.len(),
                JXL_FALSE,
            )
        };
        self.check(status, "add metadata box")
    }

    fn write_boxes(&self, meta: &Meta, extra: &[ExtraBox<'_>]) -> Result<(), PixlError> {
        if let Some(exif) = &meta.exif {
            // The Exif box carries a 4-byte offset to the TIFF header.
            self.add_box(b"Exif", &metadata::offset_block_from_tiff(exif))?;
        }
        if let Some(xmp) = &meta.xmp {
            self.add_box(b"xml ", xmp)?;
        }
        for (kind, contents) in extra {
            self.add_box(kind, contents)?;
        }
        // SAFETY: `self.enc` is live; no further boxes are added after this.
        unsafe { jxl::JxlEncoderCloseBoxes(self.enc) };
        Ok(())
    }

    /// Drain the encoder into an owned buffer.
    fn finish(&self) -> Result<Vec<u8>, PixlError> {
        // SAFETY: `self.enc` is live and all input has been closed by the caller.
        unsafe { jxl::JxlEncoderCloseInput(self.enc) };

        let mut out = vec![0u8; 1 << 20];
        let mut written = 0usize;
        loop {
            // SAFETY: `written` never exceeds `out.len()`, so this is at worst a
            // one-past-the-end pointer, which is valid to form.
            let mut next_out = unsafe { out.as_mut_ptr().add(written) };
            let mut avail_out = out.len() - written;
            // SAFETY: `next_out`/`avail_out` describe a live, writable region of `out`.
            let status =
                unsafe { jxl::JxlEncoderProcessOutput(self.enc, &mut next_out, &mut avail_out) };
            written = out.len() - avail_out;
            match status {
                jxl::JxlEncoderStatus::JXL_ENC_SUCCESS => {
                    out.truncate(written);
                    return Ok(out);
                }
                jxl::JxlEncoderStatus::JXL_ENC_NEED_MORE_OUTPUT => {
                    out.resize(out.len() * 2, 0);
                }
                // `check` always yields an error for a non-Success status; the
                // map is never reached.
                _ => return self.check(status, "process output").map(|()| Vec::new()),
            }
        }
    }
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: both pointers were produced by their matching Create calls and
        // are destroyed exactly once. The encoder goes first because it holds a
        // reference to the runner.
        unsafe {
            jxl::JxlEncoderDestroy(self.enc);
            if !self.runner.is_null() {
                jxl::JxlThreadParallelRunnerDestroy(self.runner);
            }
        }
    }
}

/// Express CICP code points as libjxl's enumerated colour encoding, for the
/// primaries and transfer functions that have one. Anything else returns
/// `None` and the codestream goes out undescribed rather than misdescribed.
fn encoding_from_cicp(cicp: crate::color::Cicp, grey: bool) -> Option<JxlColorEncoding> {
    use crate::jxl_sys::{JxlColorSpace, JxlPrimaries, JxlTransferFunction, JxlWhitePoint};
    let mut colour = std::mem::MaybeUninit::<JxlColorEncoding>::uninit();
    // SAFETY: libjxl fills every field with the sRGB defaults; the ones that
    // differ are overwritten below on an initialised value.
    let mut colour = unsafe {
        jxl::JxlColorEncodingSetToSRGB(colour.as_mut_ptr(), c_int::from(grey));
        colour.assume_init()
    };
    colour.color_space = if grey {
        JxlColorSpace::JXL_COLOR_SPACE_GRAY
    } else {
        JxlColorSpace::JXL_COLOR_SPACE_RGB
    };
    colour.white_point = JxlWhitePoint::JXL_WHITE_POINT_D65;
    colour.primaries = match cicp.primaries {
        1 => JxlPrimaries::JXL_PRIMARIES_SRGB,
        9 => JxlPrimaries::JXL_PRIMARIES_2100,
        12 => JxlPrimaries::JXL_PRIMARIES_P3,
        _ => return None,
    };
    colour.transfer_function = match cicp.transfer {
        1 => JxlTransferFunction::JXL_TRANSFER_FUNCTION_709,
        8 => JxlTransferFunction::JXL_TRANSFER_FUNCTION_LINEAR,
        13 => JxlTransferFunction::JXL_TRANSFER_FUNCTION_SRGB,
        16 => JxlTransferFunction::JXL_TRANSFER_FUNCTION_PQ,
        18 => JxlTransferFunction::JXL_TRANSFER_FUNCTION_HLG,
        _ => return None,
    };
    Some(colour)
}

/// A container box PIXL adds of its own: its type and contents.
pub(crate) type ExtraBox<'a> = ([u8; 4], &'a [u8]);

/// Encode a decoded buffer as JXL. A `Depth::F32` buffer is stored as
/// 32-bit floats, losslessly only.
pub fn encode_pixels(
    img: &Image,
    mode: Mode,
    effort: u8,
    threads: u32,
    meta: &Meta,
) -> Result<Vec<u8>, PixlError> {
    encode_with_boxes(img, mode, effort, threads, meta, &[])
}

/// [`encode_pixels`], with boxes of PIXL's own after the metadata (a master
/// cache's `pixl` box).
pub(crate) fn encode_with_boxes(
    img: &Image,
    mode: Mode,
    effort: u8,
    threads: u32,
    meta: &Meta,
    extra: &[ExtraBox<'_>],
) -> Result<Vec<u8>, PixlError> {
    if img.channels == 0 || img.channels > 4 {
        return Err(PixlError::unsupported(
            "jxl encode",
            format!(
                "libjxl takes 1–4 interleaved channels, got {}",
                img.channels
            ),
        ));
    }
    super::ensure_complete(img, ENCODER)?;
    // libjxl 0.11.2's effort-1 lossless encoder (its fast lossless path)
    // corrupts the heap on one colour channel at 16 bits (found by the 0.21.0
    // DNG timing, 2026-10-14; RGB and 8-bit grey encode): refused, never
    // moved to another effort.
    if matches!(mode, Mode::Lossless)
        && effort == 1
        && img.channels <= 2
        && img.depth == crate::request::Depth::Sixteen
    {
        return Err(PixlError::invalid(
            "encode.effort",
            "libjxl's effort-1 lossless encoder fails on a 16-bit grey picture — use effort 2 or more",
        ));
    }

    let encoder = Encoder::new(threads)?;
    let boxes = encoder.open_boxes(meta, !extra.is_empty())?;

    let has_alpha = img.has_alpha();
    let colour_channels = if img.channels <= 2 { 1u32 } else { 3 };
    let bits = img.depth.bits();
    // 32-bit floats are stored as such (IEEE single: 8 exponent bits), and
    // only losslessly: the modular coder keeps every bit, negatives and
    // values above 1.0 included.
    let float = img.depth == Depth::F32;
    if float && !matches!(mode, Mode::Lossless) {
        return Err(super::f32_refused("lossy JPEG XL"));
    }
    let exponent_bits = if float { 8 } else { 0 };

    let mut info = std::mem::MaybeUninit::<JxlBasicInfo>::uninit();
    // SAFETY: libjxl fills every field of the struct before we read it.
    let mut info = unsafe {
        jxl::JxlEncoderInitBasicInfo(info.as_mut_ptr());
        info.assume_init()
    };
    info.xsize = img.width;
    info.ysize = img.height;
    info.bits_per_sample = bits;
    info.exponent_bits_per_sample = exponent_bits;
    info.num_color_channels = colour_channels;
    info.num_extra_channels = u32::from(has_alpha);
    info.alpha_bits = if has_alpha { bits } else { 0 };
    info.alpha_exponent_bits = if has_alpha { exponent_bits } else { 0 };
    // Only lossless needs the original profile kept end-to-end. A lossy frame
    // still records the ICC profile, but lets libjxl work in XYB — forcing the
    // original profile there costs a large amount of compression for nothing.
    info.uses_original_profile = c_int::from(matches!(mode, Mode::Lossless));
    if boxes {
        info.have_container = JXL_TRUE;
    }
    // The peak luminance the source declared. Zero leaves libjxl's own default
    // (255 for SDR, the transfer function's nominal peak for PQ/HLG).
    if let Some(peak) = meta.peak_nits.filter(|n| *n > 0.0) {
        info.intensity_target = peak;
    }

    // SAFETY: `info` is fully initialised and only read during the call.
    let status = unsafe { jxl::JxlEncoderSetBasicInfo(encoder.enc, &info) };
    encoder.check(status, "set basic info")?;

    match &meta.icc {
        Some(icc) => {
            // SAFETY: libjxl copies the profile; the slice only has to be valid here.
            let status =
                unsafe { jxl::JxlEncoderSetICCProfile(encoder.enc, icc.as_ptr(), icc.len()) };
            encoder.check(status, "set ICC profile")?;
        }
        None => {
            // No profile survived the metadata policy. Declaring sRGB here would
            // be a lie whenever the source was not sRGB — which is most camera
            // images — so sRGB is only asserted when the colour stage actually
            // resolved the pixels to it. Any other CICP description that JXL can
            // express as an enumerated encoding (Rec.2100 PQ, Display P3, linear
            // sRGB…) is written as that. Otherwise the codestream is left
            // without a colour description, which readers treat as "unknown"
            // rather than being actively misled.
            let is_srgb = meta.cicp.is_none_or(|c| c == crate::color::Cicp::SRGB);
            if let Some(colour) = meta
                .cicp
                .filter(|_| !is_srgb)
                .and_then(|c| encoding_from_cicp(c, colour_channels == 1))
            {
                // SAFETY: `colour` is a fully initialised value libjxl copies.
                let status = unsafe { jxl::JxlEncoderSetColorEncoding(encoder.enc, &colour) };
                encoder.check(status, "set colour encoding")?;
            } else if !is_srgb {
                return Err(PixlError::invalid(
                    "metadata.icc",
                    "JPEG XL has no code for these pixels' CICP and no profile was given — keep metadata.icc",
                ));
            } else {
                let mut colour = std::mem::MaybeUninit::<JxlColorEncoding>::uninit();
                // SAFETY: libjxl fills the struct, then we hand the filled value back.
                let status = unsafe {
                    jxl::JxlColorEncodingSetToSRGB(
                        colour.as_mut_ptr(),
                        c_int::from(colour_channels == 1),
                    );
                    jxl::JxlEncoderSetColorEncoding(encoder.enc, &colour.assume_init())
                };
                encoder.check(status, "set sRGB colour encoding")?;
            }
        }
    }

    // SAFETY: `encoder.enc` is live; a null source means "fresh settings".
    let settings = unsafe { jxl::JxlEncoderFrameSettingsCreate(encoder.enc, ptr::null()) };
    if settings.is_null() {
        return Err(PixlError::encode(
            ENCODER,
            "could not create frame settings",
        ));
    }

    // SAFETY: `settings` belongs to the live encoder.
    let status = unsafe {
        jxl::JxlEncoderFrameSettingsSetOption(
            settings,
            jxl::JxlEncoderFrameSettingId::JXL_ENC_FRAME_SETTING_EFFORT,
            effort as i64,
        )
    };
    encoder.check(status, "set effort")?;

    match mode {
        Mode::Distance(d) => {
            // SAFETY: `settings` belongs to the live encoder.
            let status = unsafe { jxl::JxlEncoderSetFrameDistance(settings, d) };
            encoder.check(status, "set distance")?;
        }
        Mode::Lossless => {
            // Distance must reach 0 before the lossless flag is accepted.
            // SAFETY: `settings` belongs to the live encoder.
            unsafe {
                let status = jxl::JxlEncoderSetFrameDistance(settings, 0.0);
                encoder.check(status, "set distance")?;
                let status = jxl::JxlEncoderSetFrameLossless(settings, JXL_TRUE);
                encoder.check(status, "set lossless")?;
            }
        }
    }

    let format = JxlPixelFormat {
        num_channels: img.channels as u32,
        data_type: match img.depth {
            Depth::Eight => JxlDataType::JXL_TYPE_UINT8,
            Depth::Sixteen => JxlDataType::JXL_TYPE_UINT16,
            Depth::F32 => JxlDataType::JXL_TYPE_FLOAT,
        },
        endianness: JxlEndianness::JXL_NATIVE_ENDIAN,
        align: 0,
    };

    // SAFETY: libjxl copies the buffer during the call; `format` matches its layout.
    let status = unsafe {
        jxl::JxlEncoderAddImageFrame(
            settings,
            &format,
            img.data.as_ptr().cast::<c_void>(),
            img.data.len(),
        )
    };
    encoder.check(status, "add image frame")?;
    // SAFETY: `encoder.enc` is live; no further frames follow.
    unsafe { jxl::JxlEncoderCloseFrames(encoder.enc) };

    if boxes {
        encoder.write_boxes(meta, extra)?;
    }

    encoder.finish()
}

/// Repack a JPEG bitstream into JXL. Bit-exact: the original JPEG can be
/// reconstructed, and its APPn metadata rides along in the reconstruction data.
pub fn repack_jpeg(jpeg: &[u8], effort: u8, threads: u32) -> Result<Vec<u8>, PixlError> {
    let encoder = Encoder::new(threads)?;

    // SAFETY: `encoder.enc` is live and nothing has been encoded yet.
    unsafe {
        encoder.check(
            jxl::JxlEncoderUseContainer(encoder.enc, JXL_TRUE),
            "enable container",
        )?;
        encoder.check(
            jxl::JxlEncoderStoreJPEGMetadata(encoder.enc, JXL_TRUE),
            "enable JPEG reconstruction",
        )?;
    }

    // SAFETY: `encoder.enc` is live; a null source means "fresh settings".
    let settings = unsafe { jxl::JxlEncoderFrameSettingsCreate(encoder.enc, ptr::null()) };
    if settings.is_null() {
        return Err(PixlError::encode(
            ENCODER,
            "could not create frame settings",
        ));
    }
    // SAFETY: `settings` belongs to the live encoder.
    let status = unsafe {
        jxl::JxlEncoderFrameSettingsSetOption(
            settings,
            jxl::JxlEncoderFrameSettingId::JXL_ENC_FRAME_SETTING_EFFORT,
            effort as i64,
        )
    };
    encoder.check(status, "set effort")?;

    // SAFETY: libjxl copies the bitstream during the call.
    let status = unsafe { jxl::JxlEncoderAddJPEGFrame(settings, jpeg.as_ptr(), jpeg.len()) };
    encoder.check(
        status,
        "add JPEG frame (a progressive or arithmetic-coded JPEG cannot be repacked)",
    )?;
    // SAFETY: `encoder.enc` is live; no further frames follow.
    unsafe { jxl::JxlEncoderCloseFrames(encoder.enc) };

    encoder.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::Depth;

    /// Without a profile, a CICP libjxl has no code for (BT.470 M's
    /// primaries, H.273 code 4) is refused, never written uncoded.
    #[test]
    fn an_inexpressible_cicp_without_a_profile_is_refused() {
        let meta = Meta {
            cicp: Some(crate::color::Cicp {
                primaries: 4,
                ..crate::color::Cicp::SRGB
            }),
            ..Meta::default()
        };
        let e = encode_pixels(&picture(3, Depth::Eight), Mode::Lossless, 3, 1, &meta).unwrap_err();
        assert!(
            matches!(&e, PixlError::InvalidRequest { field, .. } if field == "metadata.icc"),
            "{e:?}"
        );
    }

    fn picture(channels: u8, depth: Depth) -> Image {
        let n = 64 * 64 * channels as usize * if depth == Depth::Sixteen { 2 } else { 1 };
        Image {
            width: 64,
            height: 64,
            channels,
            depth,
            data: (0..n).map(|i| (i * 37 % 251) as u8).collect(),
            meta: Meta::default(),
        }
    }

    /// libjxl 0.11.2's effort-1 lossless encoder aborts the process on one
    /// 16-bit colour channel: refused by `encode.effort` before libjxl sees
    /// it; RGB and 8-bit grey at effort 1, and 16-bit grey at 2, encode.
    #[test]
    fn effort_1_lossless_on_16_bit_grey_is_refused() {
        for channels in [1u8, 2] {
            match encode_pixels(
                &picture(channels, Depth::Sixteen),
                Mode::Lossless,
                1,
                1,
                &Meta::default(),
            ) {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "encode.effort"),
                other => panic!("{channels} channels: {:?}", other.map(|b| b.len())),
            }
        }
        for (channels, depth, effort) in [
            (3u8, Depth::Sixteen, 1u8),
            (1, Depth::Eight, 1),
            (1, Depth::Sixteen, 2),
        ] {
            encode_pixels(
                &picture(channels, depth),
                Mode::Lossless,
                effort,
                1,
                &Meta::default(),
            )
            .unwrap_or_else(|e| panic!("{channels} {depth:?} e{effort}: {e:?}"));
        }
    }
}
