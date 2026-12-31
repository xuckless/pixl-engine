//! A thin, safe layer over the libheif C API (`libheif-sys`), for writing
//! HEIF files.
//!
//! libheif-rs 2.7 (and 3.0) keeps every pointer private and has no setter for
//! what PIXL's HEIF sink must state: the output `nclx` profile — the matrix
//! libheif converts RGB to Y/Cb/Cr with — and the content light level
//! (`clli`). So the sink calls libheif directly, through these wrappers. Each
//! owns one libheif object and releases it on drop; every `unsafe` block says
//! why it holds. Decoding stays on libheif-rs, but for a subsampled
//! picture's coded planes (`decode::heif_ycbcr`, which shares `Library` and
//! `check`).
//!
//! Both crates link the same library (`libheif-sys`, `links = "heif"`, the
//! version libheif-rs itself depends on), and libheif's `heif_init` /
//! `heif_deinit` are reference-counted, so the two can be used side by side.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::{Mutex, PoisonError};

use libheif_sys as lh;

use crate::error::PixlError;

/// A libheif error as text, or `Ok` when its code says success.
pub(crate) fn check(e: lh::heif_error) -> Result<(), String> {
    if e.code == lh::heif_error_code_heif_error_Ok {
        return Ok(());
    }
    let message = if e.message.is_null() {
        String::new()
    } else {
        // SAFETY: libheif documents `message` as always defined when non-null:
        // a NUL-terminated string it owns for at least as long as the context
        // (or statically). It is read once, here, and copied.
        unsafe { CStr::from_ptr(e.message) }
            .to_string_lossy()
            .into_owned()
    };
    Err(format!(
        "{message} (code {}, subcode {})",
        e.code, e.subcode
    ))
}

/// Opens libheif for the rest of the process, once (item 73).
///
/// libheif loads its plugins when its count of `heif_init` calls leaves 0
/// and unloads them when the count returns there. A process that opened and
/// closed it around every call loaded every plugin again each time, and each
/// load took glibc's static TLS again: in Fedora's image, where RPM Fusion's
/// ffmpeg decoder plug-in links libgomp, the 15th AVIF export in a row could
/// not load it ("Cannot open plugin (dlopen)"). One `heif_init` that is
/// never matched keeps the count above 0, so the plugins load once, as ONNX
/// Runtime is loaded once. A failure is not remembered: the next call tries
/// again. Every libheif entry in PIXL calls this first ([`Library::new`],
/// and before each libheif-rs `LibHeif`).
pub(crate) fn keep_open() -> Result<(), String> {
    static OPEN: Mutex<bool> = Mutex::new(false);
    // The lock is held only around `heif_init`, which cannot panic, so a
    // poisoned lock still holds the right flag.
    let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
    if !*open {
        // SAFETY: `heif_init` accepts a null parameter block (the defaults)
        // and may be called any number of times. This success is never
        // matched by a `heif_deinit`, on purpose.
        check(unsafe { lh::heif_init(ptr::null_mut()) })?;
        *open = true;
    }
    Ok(())
}

/// `heif_init` for as long as it lives, `heif_deinit` after. libheif counts
/// the calls, so nesting with libheif-rs's own `LibHeif` is fine; it opens
/// libheif for the process first ([`keep_open`]).
pub(crate) struct Library(());

impl Library {
    pub(crate) fn new() -> Result<Library, String> {
        keep_open()?;
        // SAFETY: `heif_init` accepts a null parameter block (the defaults)
        // and may be called any number of times; each success is matched by
        // exactly one `heif_deinit` in `Drop`.
        check(unsafe { lh::heif_init(ptr::null_mut()) })?;
        Ok(Library(()))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: matches the successful `heif_init` in `new`; everything
        // built from the library is dropped before this (the wrappers borrow
        // it).
        unsafe { lh::heif_deinit() }
    }
}

/// A libheif context: the file being built.
pub(crate) struct Context<'l> {
    ptr: *mut lh::heif_context,
    _library: &'l Library,
}

impl<'l> Context<'l> {
    pub(crate) fn new(library: &'l Library) -> Result<Context<'l>, String> {
        // SAFETY: no arguments; a null return is allocation failure and is
        // checked before the pointer is used.
        let ptr = unsafe { lh::heif_context_alloc() };
        if ptr.is_null() {
            return Err("libheif could not allocate a context".into());
        }
        Ok(Context {
            ptr,
            _library: library,
        })
    }

    /// The encoder plug-in for `format`; `Err` when this libheif build has
    /// none (a build without aom has no AV1 encoder).
    pub(crate) fn encoder(
        &self,
        format: lh::heif_compression_format,
    ) -> Result<Encoder<'_>, String> {
        let mut enc = ptr::null_mut();
        // SAFETY: `self.ptr` is a live context; `enc` is a valid out pointer
        // that libheif sets to an encoder it allocated, or leaves null.
        check(unsafe { lh::heif_context_get_encoder_for_format(self.ptr, format, &mut enc) })?;
        if enc.is_null() {
            return Err("libheif returned no encoder".into());
        }
        Ok(Encoder {
            ptr: enc,
            _context: std::marker::PhantomData,
        })
    }

    /// Compress `image` with `encoder` and add it to the file; the first image
    /// added is the primary.
    pub(crate) fn encode_image(
        &self,
        image: &Image,
        encoder: &Encoder,
        options: &Options,
    ) -> Result<Handle<'_>, String> {
        let mut handle = ptr::null_mut();
        // SAFETY: all four objects are live and owned by their wrappers;
        // libheif copies what it needs from the image and the options (the
        // options' nclx profile outlives the call, held by `options`), and
        // sets `handle` to a handle it allocated, which `Handle` releases.
        check(unsafe {
            lh::heif_context_encode_image(
                self.ptr,
                image.ptr,
                encoder.ptr,
                options.ptr,
                &mut handle,
            )
        })?;
        if handle.is_null() {
            return Err("libheif returned no image handle".into());
        }
        Ok(Handle {
            ptr: handle,
            _context: std::marker::PhantomData,
        })
    }

    /// Add an empty `grid` item of `width × height`, to be filled tile by
    /// tile with [`Context::add_tile`]. `options` is what every tile is
    /// encoded with; libheif copies it into the item.
    pub(crate) fn add_grid(
        &self,
        width: u32,
        height: u32,
        columns: u32,
        rows: u32,
        options: &Options,
    ) -> Result<Handle<'_>, String> {
        let mut handle = ptr::null_mut();
        // SAFETY: live context and options; plain integers; libheif copies
        // the options (their nclx profile is read again at each tile, and
        // `Options` keeps it alive, as the callers keep `options` until the
        // file is written) and sets `handle` to a handle it allocated, which
        // `Handle` releases.
        check(unsafe {
            lh::heif_context_add_grid_image(
                self.ptr,
                width,
                height,
                columns,
                rows,
                options.ptr,
                &mut handle,
            )
        })?;
        if handle.is_null() {
            return Err("libheif returned no grid handle".into());
        }
        Ok(Handle {
            ptr: handle,
            _context: std::marker::PhantomData,
        })
    }

    /// Compress `image` with `encoder` as the tile at column `x`, row `y` of
    /// `grid`. The tile at (0, 0) gives the grid item its colour properties,
    /// so it is added first.
    pub(crate) fn add_tile(
        &self,
        grid: &Handle,
        x: u32,
        y: u32,
        image: &Image,
        encoder: &Encoder,
    ) -> Result<(), String> {
        // SAFETY: the four objects are live and owned by their wrappers;
        // libheif copies what it needs from the image before returning.
        check(unsafe {
            lh::heif_context_add_image_tile(self.ptr, grid.ptr, x, y, image.ptr, encoder.ptr)
        })
    }

    /// Make `handle`'s item the file's primary item. `encode_image` does it
    /// for the first image; a grid built with `add_grid` is not made primary
    /// by libheif.
    pub(crate) fn set_primary(&self, handle: &Handle) -> Result<(), String> {
        // SAFETY: live context and a handle of an item in it.
        check(unsafe { lh::heif_context_set_primary_image(self.ptr, handle.ptr) })
    }

    /// Attach an EXIF block (already in HEIF's offset-prefixed form).
    pub(crate) fn add_exif(&self, handle: &Handle, data: &[u8]) -> Result<(), String> {
        let size = c_len(data)?;
        // SAFETY: live context and handle; libheif copies `size` bytes from
        // `data`, which is a valid slice of that length.
        check(unsafe {
            lh::heif_context_add_exif_metadata(
                self.ptr,
                handle.ptr,
                data.as_ptr() as *const c_void,
                size,
            )
        })
    }

    /// Attach an XMP packet.
    pub(crate) fn add_xmp(&self, handle: &Handle, data: &[u8]) -> Result<(), String> {
        let size = c_len(data)?;
        // SAFETY: as for `add_exif`.
        check(unsafe {
            lh::heif_context_add_XMP_metadata(
                self.ptr,
                handle.ptr,
                data.as_ptr() as *const c_void,
                size,
            )
        })
    }

    /// Attach a metadata item of `item_type` with no content type.
    pub(crate) fn add_generic(
        &self,
        handle: &Handle,
        data: &[u8],
        item_type: &str,
    ) -> Result<(), String> {
        let size = c_len(data)?;
        let kind = CString::new(item_type).map_err(|e| e.to_string())?;
        // SAFETY: as for `add_exif`; `kind` is a NUL-terminated string that
        // outlives the call, and a null content type is documented as "none".
        check(unsafe {
            lh::heif_context_add_generic_metadata(
                self.ptr,
                handle.ptr,
                data.as_ptr() as *const c_void,
                size,
                kind.as_ptr(),
                ptr::null(),
            )
        })
    }

    /// Every item ID in the file so far.
    fn item_ids(&self) -> Vec<u32> {
        // SAFETY: live context; a plain count.
        let n = unsafe { lh::heif_context_get_number_of_items(self.ptr) }.max(0);
        let mut ids = vec![0 as lh::heif_item_id; n as usize];
        // SAFETY: `ids` has room for the `n` IDs libheif is told it may
        // write; it returns how many it did.
        let got = unsafe { lh::heif_context_get_list_of_item_IDs(self.ptr, ids.as_mut_ptr(), n) };
        ids.truncate(got.max(0) as usize);
        ids
    }

    /// Add an item of `item_type` holding `data` (libheif stores it in the
    /// file's `mdat`); its ID. libheif 1.21's own out parameter reports the
    /// wrong ID (1 for a third item), so the new ID is read off the item
    /// list: the one that was not there before, of that type.
    pub(crate) fn add_item(&self, item_type: &[u8; 4], data: &[u8]) -> Result<u32, String> {
        let size = c_len(data)?;
        let kind = CString::new(item_type.to_vec()).map_err(|e| e.to_string())?;
        let before = self.item_ids();
        let mut ignored: lh::heif_item_id = 0;
        // SAFETY: live context; `kind` is NUL-terminated and outlives the
        // call; libheif copies `size` bytes from the valid slice and writes
        // `ignored`, a valid out pointer.
        check(unsafe {
            lh::heif_context_add_item(
                self.ptr,
                kind.as_ptr(),
                data.as_ptr() as *const c_void,
                size,
                &mut ignored,
            )
        })?;
        let fourcc = u32::from_be_bytes(*item_type);
        let new: Vec<u32> = self
            .item_ids()
            .into_iter()
            .filter(|id| !before.contains(id))
            // SAFETY: live context and an ID it just listed.
            .filter(|id| unsafe { lh::heif_item_get_item_type(self.ptr, *id) } == fourcc)
            .collect();
        match new.as_slice() {
            [id] => Ok(*id),
            _ => Err(format!(
                "libheif added {} new items of that type, not one",
                new.len()
            )),
        }
    }

    /// One `iref` entry of `reference` (a fourcc) from `from` to every item
    /// in `to`, in that order.
    pub(crate) fn add_references(
        &self,
        reference: &[u8; 4],
        from: u32,
        to: &[u32],
    ) -> Result<(), String> {
        let n = c_int::try_from(to.len()).map_err(|e| e.to_string())?;
        // SAFETY: live context; `to` is a valid slice of `n` item IDs that
        // libheif copies.
        check(unsafe {
            lh::heif_context_add_item_references(
                self.ptr,
                u32::from_be_bytes(*reference),
                from,
                to.as_ptr(),
                n,
            )
        })
    }

    /// A property box of type `fourcc` whose payload is `data` (a full
    /// box's version and flags included), associated with `item`.
    pub(crate) fn add_property(
        &self,
        item: u32,
        fourcc: &[u8; 4],
        data: &[u8],
        essential: bool,
    ) -> Result<(), String> {
        let mut id: lh::heif_property_id = 0;
        // SAFETY: live context; a null UUID is documented for a non-`uuid`
        // box; libheif copies `data.len()` bytes from the valid slice and sets
        // `id`, a valid out pointer.
        check(unsafe {
            lh::heif_item_add_raw_property(
                self.ptr,
                item,
                u32::from_be_bytes(*fourcc),
                ptr::null(),
                data.as_ptr(),
                data.len(),
                c_int::from(essential),
                &mut id,
            )
        })
    }

    /// A compatible brand in `ftyp` that libheif would not add itself.
    pub(crate) fn add_compatible_brand(&self, brand: &[u8; 4]) {
        // SAFETY: live context; the brand is a plain integer.
        unsafe { lh::heif_context_add_compatible_brand(self.ptr, u32::from_be_bytes(*brand)) }
    }

    /// The whole file, as bytes.
    pub(crate) fn write(&self) -> Result<Vec<u8>, String> {
        let mut out: Vec<u8> = Vec::new();
        let mut writer = lh::heif_writer {
            writer_api_version: 1,
            write: Some(write_to_vec),
        };
        // SAFETY: live context; `writer` and `out` outlive the call, and
        // `write_to_vec` is the only code that touches `out` through the
        // userdata pointer, synchronously, during it.
        check(unsafe {
            lh::heif_context_write(
                self.ptr,
                &mut writer,
                &mut out as *mut Vec<u8> as *mut c_void,
            )
        })?;
        Ok(out)
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        // SAFETY: the context was allocated by `heif_context_alloc`, is freed
        // once, and every handle and encoder borrowed from it has been
        // dropped (their lifetimes are tied to `&self`).
        unsafe { lh::heif_context_free(self.ptr) }
    }
}

static OK_MESSAGE: &CStr = c"Success";

/// libheif's writer callback: append the chunk to the `Vec<u8>` behind
/// `userdata`. It must not unwind into C, so the append runs under
/// `catch_unwind` and a panic is reported as a libheif error.
unsafe extern "C" fn write_to_vec(
    _ctx: *mut lh::heif_context,
    data: *const c_void,
    size: usize,
    userdata: *mut c_void,
) -> lh::heif_error {
    let appended = std::panic::catch_unwind(|| {
        if size == 0 {
            return;
        }
        // SAFETY: `userdata` is the `&mut Vec<u8>` `Context::write` passed,
        // alive and not otherwise borrowed during the call; `data` points at
        // `size` readable bytes libheif owns for the duration of the call.
        let (out, chunk) = unsafe {
            (
                &mut *(userdata as *mut Vec<u8>),
                std::slice::from_raw_parts(data as *const u8, size),
            )
        };
        out.extend_from_slice(chunk);
    });
    match appended {
        Ok(()) => lh::heif_error {
            code: lh::heif_error_code_heif_error_Ok,
            subcode: 0,
            message: OK_MESSAGE.as_ptr(),
        },
        Err(_) => lh::heif_error {
            code: lh::heif_error_code_heif_error_Encoding_error,
            subcode: 0,
            message: c"the output buffer could not grow".as_ptr(),
        },
    }
}

/// An encoder plug-in instance, borrowed from its context.
pub(crate) struct Encoder<'c> {
    ptr: *mut lh::heif_encoder,
    _context: std::marker::PhantomData<&'c ()>,
}

impl Encoder<'_> {
    pub(crate) fn set_lossy_quality(&self, quality: u8) -> Result<(), String> {
        // SAFETY: live encoder; a plain integer argument.
        check(unsafe { lh::heif_encoder_set_lossy_quality(self.ptr, quality as c_int) })
    }

    pub(crate) fn set_lossless(&self, enable: bool) -> Result<(), String> {
        // SAFETY: live encoder; a plain integer argument.
        check(unsafe { lh::heif_encoder_set_lossless(self.ptr, c_int::from(enable)) })
    }

    /// The plug-in's own name for itself, version included
    /// ("AOMedia Project AV1 Encoder 3.13.3").
    pub(crate) fn name(&self) -> String {
        // SAFETY: live encoder; libheif returns a NUL-terminated string it
        // owns for the encoder's lifetime, or null.
        unsafe {
            let name = lh::heif_encoder_get_name(self.ptr);
            if name.is_null() {
                return "unnamed".into();
            }
            CStr::from_ptr(name).to_string_lossy().into_owned()
        }
    }

    /// The names of the parameters this plug-in advertises. The list is a
    /// property of how libheif was built, so it is read, never assumed.
    pub(crate) fn parameter_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        // SAFETY: live encoder; libheif returns a null-terminated array of
        // parameter pointers it owns for the encoder's lifetime (or null),
        // each with a NUL-terminated name.
        unsafe {
            let mut p = lh::heif_encoder_list_parameters(self.ptr);
            if p.is_null() {
                return names;
            }
            while !(*p).is_null() {
                let name = lh::heif_encoder_parameter_get_name(*p);
                if !name.is_null() {
                    names.push(CStr::from_ptr(name).to_string_lossy().into_owned());
                }
                p = p.add(1);
            }
        }
        names
    }

    pub(crate) fn set_parameter_string(&self, name: &str, value: &str) -> Result<(), String> {
        let (name, value) = (
            CString::new(name).map_err(|e| e.to_string())?,
            CString::new(value).map_err(|e| e.to_string())?,
        );
        // SAFETY: live encoder; both strings are NUL-terminated and outlive
        // the call, and libheif copies the value.
        check(unsafe {
            lh::heif_encoder_set_parameter_string(self.ptr, name.as_ptr(), value.as_ptr())
        })
    }

    pub(crate) fn set_parameter_integer(&self, name: &str, value: i32) -> Result<(), String> {
        let name = CString::new(name).map_err(|e| e.to_string())?;
        // SAFETY: live encoder; `name` is NUL-terminated and outlives the call.
        check(unsafe { lh::heif_encoder_set_parameter_integer(self.ptr, name.as_ptr(), value) })
    }
}

impl Drop for Encoder<'_> {
    fn drop(&mut self) {
        // SAFETY: obtained from `heif_context_get_encoder_for_format`,
        // released once, before its context.
        unsafe { lh::heif_encoder_release(self.ptr) }
    }
}

/// An image handle in the file being built.
pub(crate) struct Handle<'c> {
    ptr: *mut lh::heif_image_handle,
    _context: std::marker::PhantomData<&'c ()>,
}

impl Handle<'_> {
    /// The item ID the image was written under.
    pub(crate) fn item_id(&self) -> u32 {
        // SAFETY: live handle; a plain accessor.
        unsafe { lh::heif_image_handle_get_item_id(self.ptr) }
    }
}

impl Drop for Handle<'_> {
    fn drop(&mut self) {
        // SAFETY: obtained from `heif_context_encode_image`, released once,
        // before its context.
        unsafe { lh::heif_image_handle_release(self.ptr) }
    }
}

/// An uncompressed image, interleaved RGB(A) or one grey plane, to be
/// handed to an encoder.
pub(crate) struct Image {
    ptr: *mut lh::heif_image,
    /// The one plane it has.
    channel: lh::heif_channel,
}

impl Image {
    /// An interleaved RGB image of `width × height`: 8-bit (`bit_depth` 8,
    /// one byte a sample) or high-depth (10/12, two bytes a sample, native
    /// little-endian, right-aligned at `bit_depth`).
    pub(crate) fn interleaved(
        width: u32,
        height: u32,
        alpha: bool,
        bit_depth: u8,
    ) -> Result<Image, String> {
        let chroma = match (bit_depth > 8, alpha) {
            (false, false) => lh::heif_chroma_heif_chroma_interleaved_RGB,
            (false, true) => lh::heif_chroma_heif_chroma_interleaved_RGBA,
            (true, false) => lh::heif_chroma_heif_chroma_interleaved_RRGGBB_LE,
            (true, true) => lh::heif_chroma_heif_chroma_interleaved_RRGGBBAA_LE,
        };
        let (w, h) = (c_dim(width)?, c_dim(height)?);
        let mut ptr = ptr::null_mut();
        // SAFETY: plain arguments and a valid out pointer, which libheif sets
        // to an image it allocated (released by `Drop`).
        check(unsafe {
            lh::heif_image_create(
                w,
                h,
                lh::heif_colorspace_heif_colorspace_RGB,
                chroma,
                &mut ptr,
            )
        })?;
        if ptr.is_null() {
            return Err("libheif returned no image".into());
        }
        let image = Image {
            ptr,
            channel: lh::heif_channel_heif_channel_interleaved,
        };
        // SAFETY: live image; libheif allocates the plane. "bit depth" is
        // bits per channel here, not per pixel.
        check(unsafe {
            lh::heif_image_add_plane(
                image.ptr,
                lh::heif_channel_heif_channel_interleaved,
                w,
                h,
                bit_depth as c_int,
            )
        })?;
        Ok(image)
    }

    /// An 8-bit monochrome image of `width × height`: one `Y` plane.
    pub(crate) fn grey8(width: u32, height: u32) -> Result<Image, String> {
        let (w, h) = (c_dim(width)?, c_dim(height)?);
        let mut ptr = ptr::null_mut();
        // SAFETY: as in `interleaved`.
        check(unsafe {
            lh::heif_image_create(
                w,
                h,
                lh::heif_colorspace_heif_colorspace_monochrome,
                lh::heif_chroma_heif_chroma_monochrome,
                &mut ptr,
            )
        })?;
        if ptr.is_null() {
            return Err("libheif returned no image".into());
        }
        let image = Image {
            ptr,
            channel: lh::heif_channel_heif_channel_Y,
        };
        // SAFETY: live image; libheif allocates the plane.
        check(unsafe { lh::heif_image_add_plane(image.ptr, image.channel, w, h, 8) })?;
        Ok(image)
    }

    /// The image's plane, as rows of `stride` bytes (`height` of them).
    pub(crate) fn plane_mut(&mut self, height: u32) -> Result<(&mut [u8], usize), String> {
        let mut stride = 0usize;
        // SAFETY: live image with the plane `channel` names (added by the
        // constructor); `stride` is a valid out pointer.
        let data = unsafe { lh::heif_image_get_plane2(self.ptr, self.channel, &mut stride) };
        if data.is_null() {
            return Err("libheif did not allocate the image's plane".into());
        }
        let len = stride
            .checked_mul(height as usize)
            .ok_or("the plane's size overflows")?;
        // SAFETY: libheif allocated `height` rows of `stride` bytes for the
        // plane, owned by the image, which `&mut self` borrows exclusively
        // for the slice's lifetime.
        Ok((unsafe { std::slice::from_raw_parts_mut(data, len) }, stride))
    }

    /// An ICC profile, as the image's `prof` colour box.
    pub(crate) fn set_icc(&mut self, icc: &[u8]) -> Result<(), String> {
        // SAFETY: live image; the fourcc is a NUL-terminated literal and
        // libheif copies `icc.len()` bytes from the valid slice.
        check(unsafe {
            lh::heif_image_set_raw_color_profile(
                self.ptr,
                c"prof".as_ptr() as *const c_char,
                icc.as_ptr() as *const c_void,
                icc.len(),
            )
        })
    }

    /// The content light level (`clli`): MaxCLL and MaxFALL in cd/m², 0 for
    /// a value not stated.
    pub(crate) fn set_content_light_level(&mut self, max_cll: u16, max_fall: u16) {
        let clli = lh::heif_content_light_level {
            max_content_light_level: max_cll,
            max_pic_average_light_level: max_fall,
        };
        // SAFETY: live image; libheif copies the two values from `clli`.
        unsafe { lh::heif_image_set_content_light_level(self.ptr, &clli) }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: created by `heif_image_create`, released once.
        unsafe { lh::heif_image_release(self.ptr) }
    }
}

/// An `nclx` colour profile: four H.273 fields.
pub(crate) struct Nclx {
    ptr: *mut lh::heif_color_profile_nclx,
}

impl Nclx {
    /// The code points as given. They are set on the struct, not through
    /// libheif's setters, which refuse a code point libheif does not know —
    /// and an unknown one must survive a round trip (see `Cicp`).
    pub(crate) fn new(
        primaries: u16,
        transfer: u16,
        matrix: u16,
        full_range: bool,
    ) -> Result<Nclx, String> {
        // SAFETY: no arguments; a null return is allocation failure, checked.
        let ptr = unsafe { lh::heif_nclx_color_profile_alloc() };
        if ptr.is_null() {
            return Err("libheif could not allocate an nclx profile".into());
        }
        // SAFETY: `ptr` is a live, exclusively owned version-1 struct.
        unsafe {
            (*ptr).version = 1;
            (*ptr).color_primaries = primaries as lh::heif_color_primaries;
            (*ptr).transfer_characteristics = transfer as lh::heif_transfer_characteristics;
            (*ptr).matrix_coefficients = matrix as lh::heif_matrix_coefficients;
            (*ptr).full_range_flag = u8::from(full_range);
        }
        Ok(Nclx { ptr })
    }
}

impl Drop for Nclx {
    fn drop(&mut self) {
        // SAFETY: allocated by `heif_nclx_color_profile_alloc`, freed once,
        // after every `Options` pointing at it (they borrow it).
        unsafe { lh::heif_nclx_color_profile_free(self.ptr) }
    }
}

/// Encoding options; it borrows the `nclx` profile it points libheif at.
pub(crate) struct Options<'n> {
    ptr: *mut lh::heif_encoding_options,
    _nclx: std::marker::PhantomData<&'n Nclx>,
}

impl<'n> Options<'n> {
    /// libheif's defaults (its own struct version), then: alpha saved or
    /// not; `nclx` as the output colour profile — both the matrix libheif
    /// converts with and the `nclx` box it writes; and both `colr` boxes kept
    /// when there is an ICC profile too.
    pub(crate) fn new(alpha: bool, nclx: &'n Nclx) -> Result<Options<'n>, String> {
        // SAFETY: no arguments; a null return is allocation failure, checked.
        let ptr = unsafe { lh::heif_encoding_options_alloc() };
        if ptr.is_null() {
            return Err("libheif could not allocate encoding options".into());
        }
        // SAFETY: `ptr` is a live struct libheif allocated at its own version
        // (at least 7, which has every field set here; the bindings' struct
        // is a prefix of it); `nclx.ptr` outlives these options (`'n`).
        unsafe {
            (*ptr).save_alpha_channel = u8::from(alpha);
            (*ptr).save_two_colr_boxes_when_ICC_and_nclx_available = 1;
            (*ptr).output_nclx_profile = nclx.ptr;
        }
        Ok(Options {
            ptr,
            _nclx: std::marker::PhantomData,
        })
    }

    /// The EXIF orientation (1–8) libheif states for the image with `irot`
    /// and `imir` boxes, so a reader turns it on decode. The sink leaves
    /// libheif's default, 1; the tests make turned files with it.
    pub(crate) fn set_image_orientation(&mut self, exif: u32) {
        // SAFETY: `ptr` is the live struct `new` allocated; `image_orientation`
        // is a plain integer field of it (struct version 5 and later).
        unsafe { (*self.ptr).image_orientation = exif }
    }
}

impl Drop for Options<'_> {
    fn drop(&mut self) {
        // SAFETY: allocated by `heif_encoding_options_alloc`, freed once;
        // libheif does not free `output_nclx_profile` with it (that is
        // `Nclx`'s).
        unsafe { lh::heif_encoding_options_free(self.ptr) }
    }
}

fn c_len(data: &[u8]) -> Result<c_int, String> {
    c_int::try_from(data.len())
        .map_err(|_| format!("{} bytes is more than libheif takes", data.len()))
}

fn c_dim(v: u32) -> Result<c_int, String> {
    c_int::try_from(v).map_err(|_| format!("{v} pixels is more than libheif takes"))
}

/// Turn a wrapper's error into the sink's.
pub(crate) fn encode_err(encoder: &str) -> impl Fn(String) -> PixlError + '_ {
    move |e| PixlError::encode(encoder, e)
}
