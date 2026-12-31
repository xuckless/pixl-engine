//! HEIF on iOS and iPadOS: Apple's own decoder, through ImageIO (the decision of
//! 2026-12-23), so libheif and libde265 are not linked there.
//!
//! What it is held to:
//!
//! - **The samples are the file's own.** The image's stored samples are copied
//!   as they are, in its own colour space; nothing is drawn, so nothing is
//!   converted, tone mapped, premultiplied or turned. A layout that shows ImageIO
//!   changed them is refused ([`super::cg_pixels`]).
//! - **The rest is read by PIXL** from the container: the size (held to the
//!   caller's limits before ImageIO sees the file), the profile, the code
//!   points, Exif, XMP and IPTC. The turn and the cut the file states are
//!   PIXL's too (`heif_transform`), after a check that ImageIO applied neither.
//!
//! What libheif gives and ImageIO does not: the coded Y'CbCr planes (so the
//! chroma is upsampled as Apple does it, and no siting is claimed), a gain map
//! by its item, a strict mode, and a thread count. ImageIO says whether an image
//! is complete, and one that is not is refused. No sample is claimed equal to
//! libheif's.

use std::ffi::c_void;

use super::cg_pixels::{Layout, Stated};
use super::heif::{header, item_properties, primary_item, scale_to_full_range, stored_size};
use super::heif_transform::transformed;
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::request::InputFormat;

type Ref = *const c_void;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFDataCreate(allocator: Ref, bytes: *const u8, length: isize) -> Ref;
    fn CFDataGetBytePtr(data: Ref) -> *const u8;
    fn CFDataGetLength(data: Ref) -> isize;
    fn CFRelease(object: Ref);
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGImageGetWidth(image: Ref) -> usize;
    fn CGImageGetHeight(image: Ref) -> usize;
    fn CGImageGetBitsPerComponent(image: Ref) -> usize;
    fn CGImageGetBitsPerPixel(image: Ref) -> usize;
    fn CGImageGetBytesPerRow(image: Ref) -> usize;
    fn CGImageGetBitmapInfo(image: Ref) -> u32;
    fn CGImageGetColorSpace(image: Ref) -> Ref;
    fn CGImageGetDataProvider(image: Ref) -> Ref;
    fn CGColorSpaceGetModel(space: Ref) -> i32;
    fn CGDataProviderCopyData(provider: Ref) -> Ref;
}

#[link(name = "ImageIO", kind = "framework")]
unsafe extern "C" {
    fn CGImageSourceCreateWithData(data: Ref, options: Ref) -> Ref;
    fn CGImageSourceGetPrimaryImageIndex(source: Ref) -> usize;
    fn CGImageSourceGetStatusAtIndex(source: Ref, index: usize) -> i32;
    fn CGImageSourceCreateImageAtIndex(source: Ref, index: usize, options: Ref) -> Ref;
}

/// `kCGImageStatusComplete`.
const COMPLETE: i32 = 0;
/// `kCGColorSpaceModelMonochrome` and `kCGColorSpaceModelRGB`.
const GREY: i32 = 0;
const RGB: i32 = 1;

fn failed(detail: impl std::fmt::Display) -> PixlError {
    PixlError::decode(InputFormat::Heif, format!("ImageIO: {detail}"))
}

/// An object of Apple's this call was given to keep, released once.
struct Owned(Ref);

impl Owned {
    fn new(object: Ref, what: &str) -> Result<Owned, PixlError> {
        match object.is_null() {
            true => Err(failed(what)),
            false => Ok(Owned(object)),
        }
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: not null, and made by a Create or Copy call whose reference
        // is this value's alone.
        unsafe { CFRelease(self.0) }
    }
}

/// The bytes of a CFData, which it owns.
fn bytes_of(data: &Owned) -> Result<&[u8], PixlError> {
    // SAFETY: a live CFData; plain accessors.
    let (start, len) = unsafe { (CFDataGetBytePtr(data.0), CFDataGetLength(data.0)) };
    match usize::try_from(len) {
        Ok(len) if !start.is_null() => {
            // SAFETY: CFData promises `len` readable bytes at `start` for as
            // long as it lives, which the borrow of `data` holds it to, and an
            // immutable CFData does not change them.
            Ok(unsafe { std::slice::from_raw_parts(start, len) })
        }
        _ => Err(failed("the picture has no samples")),
    }
}

/// The primary image, refused by the cap from the container's own statement of
/// its size, before ImageIO is given the file.
pub(crate) fn decode_heif_capped(
    data: &[u8],
    threads: usize,
    cap: Cap<'_>,
) -> Result<Image, PixlError> {
    let head = header(data)?;
    cap.check(u64::from(head.width), u64::from(head.height))?;
    let props = primary_item(data)
        .and_then(|item| item_properties(data, item))
        .ok_or_else(|| failed("the container cannot be walked"))?;
    let stored = stored_size(&props).ok_or_else(|| failed("the picture states no size"))?;
    // ImageIO makes the stored picture and it is cut afterwards (`clap`).
    cap.check(u64::from(stored.0), u64::from(stored.1))?;
    let stored = (stored.0 as usize, stored.1 as usize);

    let len = isize::try_from(data.len()).map_err(|_| failed("the file is too large"))?;
    let file = Owned::new(
        // SAFETY: `data` is `len` readable bytes, which the call copies; a
        // null allocator is the default one.
        unsafe { CFDataCreate(std::ptr::null(), data.as_ptr(), len) },
        "could not take the file",
    )?;
    let source = Owned::new(
        // SAFETY: a live CFData, and no options.
        unsafe { CGImageSourceCreateWithData(file.0, std::ptr::null()) },
        "could not read the file",
    )?;
    // SAFETY: a live image source.
    let index = unsafe { CGImageSourceGetPrimaryImageIndex(source.0) };
    let image = Owned::new(
        // SAFETY: a live image source, the index it named, and no options.
        unsafe { CGImageSourceCreateImageAtIndex(source.0, index, std::ptr::null()) },
        "could not decode the picture (AVIF needs iOS 16)",
    )?;

    // SAFETY: a live CGImage; plain accessors.
    let (size, stride, stated, space) = unsafe {
        (
            (CGImageGetWidth(image.0), CGImageGetHeight(image.0)),
            CGImageGetBytesPerRow(image.0),
            Stated {
                bits_per_component: CGImageGetBitsPerComponent(image.0),
                bits_per_pixel: CGImageGetBitsPerPixel(image.0),
                info: CGImageGetBitmapInfo(image.0),
                grey: false,
            },
            CGImageGetColorSpace(image.0),
        )
    };
    if size != stored {
        return Err(PixlError::unsupported(
            "the system decoder's frame",
            format!(
                "ImageIO gave {}×{} where the file stores {}×{}: it turned or cut the picture",
                size.0, size.1, stored.0, stored.1
            ),
        ));
    }
    let model = match space.is_null() {
        true => None,
        // SAFETY: the image's own colour space, alive while the image is.
        false => Some(unsafe { CGColorSpaceGetModel(space) }),
    };
    let grey = match model {
        Some(GREY) => true,
        Some(RGB) => false,
        _ => {
            return Err(PixlError::unsupported(
                "the system decoder's colour",
                "ImageIO gave a picture that is neither RGB nor grey",
            ));
        }
    };
    let layout = Layout::of(Stated { grey, ..stated })?;
    if head.alpha != (layout.channels() == 4) {
        return Err(PixlError::unsupported(
            "heif alpha",
            "the file's alpha and the picture ImageIO gave do not agree",
        ));
    }

    // SAFETY: the image's own data provider, alive while the image is.
    let provider = unsafe { CGImageGetDataProvider(image.0) };
    if provider.is_null() {
        return Err(failed("the picture has no samples"));
    }
    // The copy is what makes ImageIO decode, so whether it could is asked after.
    let samples = Owned::new(
        // SAFETY: a live data provider.
        unsafe { CGDataProviderCopyData(provider) },
        "could not decode the picture's samples",
    )?;
    // SAFETY: a live image source and the index it named.
    let status = unsafe { CGImageSourceGetStatusAtIndex(source.0, index) };
    if status != COMPLETE {
        return Err(failed(format!(
            "the picture is not complete (status {status})"
        )));
    }
    let mut pixels = layout.read(bytes_of(&samples)?, stride, size)?;
    if layout.bits() == 10 {
        scale_to_full_range(&mut pixels, 10);
    }

    let px = usize::from(layout.channels()) * layout.depth().bytes();
    let (pixels, width, height) = transformed(pixels, size, px, &props, threads)?;
    super::complete(
        Image {
            width: width as u32,
            height: height as u32,
            channels: layout.channels(),
            depth: layout.depth(),
            data: pixels,
            meta: head.meta,
        },
        InputFormat::Heif,
    )
}
