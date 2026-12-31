//! The safe face of PIXL's shim over LibRaw (`libraw-src/shim`, built into
//! the pixl_libraw shared library, declared by `crate::libraw_sys`).
//!
//! A [`Handle`] is one open file. It borrows the bytes it was opened on (LibRaw
//! reads them lazily, during `unpack` and the thumbnail calls), and everything
//! it hands out — the mosaic, the EXIF entries — borrows the handle. It is
//! neither `Send` nor `Sync`: LibRaw's object is used from the thread that
//! made it, and dropped there.

use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::libraw_sys as sys;

/// LibRaw's `LIBRAW_FILE_UNSUPPORTED`.
pub(crate) const FILE_UNSUPPORTED: i32 = -2;
/// LibRaw's `LIBRAW_REQUEST_FOR_NONEXISTENT_IMAGE`.
pub(crate) const NONEXISTENT_IMAGE: i32 = -3;
/// LibRaw's `LIBRAW_UNSUFFICIENT_MEMORY`.
pub(crate) const OUT_OF_MEMORY: i32 = -100_007;
/// LibRaw's `LIBRAW_TOO_BIG`.
pub(crate) const TOO_BIG: i32 = -100_012;
/// LibRaw's `LIBRAW_CANCELLED_BY_CALLBACK`: an unpack stopped by
/// `pixl_raw_cancel` ([`Handle::unpack`] with a token).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const CANCELLED_BY_CALLBACK: i32 = -100_010;
/// The shim's own: `unpack` asked for more than the file holds (more than
/// 64 KiB past its end), a file cut short that LibRaw would develop from
/// stale bytes.
pub(crate) const TRUNCATED: i32 = sys::PIXL_RAW_TRUNCATED;
/// LibRaw's `LIBRAW_DECODER_UNSUPPORTED_FORMAT` decoder flag: a format LibRaw
/// recognises and has no decoder for (a JPEG XL or VC-5 DNG).
pub(crate) const DECODER_UNSUPPORTED_FORMAT: u32 = 1 << 14;

/// A failed shim call: LibRaw's error code and its message.
#[derive(Debug, Clone)]
pub(crate) struct Error {
    pub code: i32,
    pub message: String,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} (LibRaw {})", self.message, self.code)
    }
}

fn blank() -> sys::PixlRawError {
    sys::PixlRawError {
        code: 0,
        message: [0; 256],
    }
}

fn error(code: i32, err: &sys::PixlRawError) -> Error {
    Error {
        code,
        message: c_text(&err.message),
    }
}

/// A C string held in a fixed array, up to its first NUL, trimmed.
pub(crate) fn c_text(chars: &[std::os::raw::c_char]) -> String {
    let bytes: Vec<u8> = chars
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_string()
}

/// One open RAW file.
pub(crate) struct Handle<'a> {
    raw: NonNull<sys::PixlRaw>,
    _data: PhantomData<&'a [u8]>,
    /// Neither `Send` nor `Sync`.
    _thread: PhantomData<*mut ()>,
}

/// The unpacked samples, borrowed from the handle: `samples` per photosite,
/// rows `stride` apart.
pub(crate) struct Mosaic<'h> {
    pub data: &'h [u16],
    pub width: usize,
    pub height: usize,
    pub samples: usize,
    pub stride: usize,
}

/// One EXIF entry LibRaw's parser walked past (see [`Handle::exif`]).
pub(crate) struct ExifEntry<'h> {
    /// LibRaw's tag: the TIFF tag in the low 16 bits, the IFD kind above.
    pub tag: u32,
    pub kind: u16,
    pub big_endian: bool,
    pub bytes: &'h [u8],
    /// Where the value lay in the file, relative to the TIFF header it was
    /// parsed under.
    pub offset: u64,
}

/// An embedded preview LibRaw lists.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ThumbInfo {
    /// LibRaw's internal thumbnail format (4 JPEG, 7 PPM, …).
    pub format: i32,
    pub width: u16,
    pub height: u16,
    /// The preview's own orientation, as a LibRaw flip code; 0xffff unknown.
    pub flip: u16,
    pub length: u32,
    /// Where its bytes start in the file LibRaw was opened on (negative:
    /// none stated).
    pub offset: i64,
}

/// An unpacked preview, copied out of LibRaw.
pub(crate) struct Thumb {
    /// LibRaw's thumbnail format: 1 JPEG, 2 an 8-bit bitmap, 3 a 16-bit one.
    pub format: i32,
    pub width: usize,
    pub height: usize,
    pub colors: usize,
    pub data: Vec<u8>,
}

impl<'a> Handle<'a> {
    /// Open `data`, reading frame `shot_select`. LibRaw parses the container
    /// here; no photosite is decoded until [`Handle::unpack`].
    pub fn open(data: &'a [u8], shot_select: u32) -> Result<Handle<'a>, Error> {
        let mut err = blank();
        let mut out: *mut sys::PixlRaw = std::ptr::null_mut();
        // SAFETY: `data` is valid for `data.len()` bytes and outlives the
        // handle (the `'a` it carries); `out` and `err` are valid for writes.
        let rc = unsafe {
            sys::pixl_raw_open(
                data.as_ptr(),
                data.len() as u64,
                shot_select,
                &mut out,
                &mut err,
            )
        };
        match NonNull::new(out) {
            Some(raw) if rc == 0 => Ok(Handle {
                raw,
                _data: PhantomData,
                _thread: PhantomData,
            }),
            _ => Err(error(if rc == 0 { -1 } else { rc }, &err)),
        }
    }

    /// What LibRaw states about the file. The levels are final only after
    /// [`Handle::unpack`].
    pub fn info(&self) -> Result<sys::PixlRawInfo, Error> {
        let mut err = blank();
        // SAFETY: an all-zero PixlRawInfo is valid (integers, floats, arrays
        // of them); the shim fills it.
        let mut info: sys::PixlRawInfo = unsafe { std::mem::zeroed() };
        // SAFETY: the handle is live; `info` and `err` are valid for writes.
        let rc = unsafe { sys::pixl_raw_info(self.raw.as_ptr(), &mut info, &mut err) };
        if rc != 0 {
            return Err(error(rc, &err));
        }
        Ok(info)
    }

    /// The black level's repeating pattern, row by row (`pattern_rows ×
    /// pattern_cols` values of [`Handle::info`]).
    pub fn black_pattern(&self) -> Result<Vec<u32>, Error> {
        let mut err = blank();
        let mut values: *const u32 = std::ptr::null();
        let mut count = 0u64;
        // SAFETY: the handle is live; the out-pointers are valid for writes.
        let rc = unsafe {
            sys::pixl_raw_black_pattern(self.raw.as_ptr(), &mut values, &mut count, &mut err)
        };
        if rc != 0 {
            return Err(error(rc, &err));
        }
        if count == 0 || values.is_null() {
            return Ok(Vec::new());
        }
        // SAFETY: the shim returned `count` values at `values`, alive until
        // the handle is closed; they are copied out here.
        Ok(unsafe { std::slice::from_raw_parts(values, count as usize) }.to_vec())
    }

    /// Decode the photosites (and, for many cameras, measure the black level
    /// from the masked ones).
    ///
    /// A token already set is raised before LibRaw starts, so the unpack
    /// stops at its first stage boundary every time. Otherwise, with a
    /// token, a scoped thread looks at it every 5 ms while LibRaw
    /// decodes, and once it is set asks the shim to stop
    /// (`pixl_raw_cancel`): LibRaw's decoders read that between rows, and
    /// the unpack fails with LibRaw's `CANCELLED_BY_CALLBACK` (a decoder that
    /// never reads it — CR3's, Fuji's compressed RAF — finishes first). The
    /// caller reads the token after a failure: a cancelled unpack is
    /// `Cancelled`, not a decode error. Without a token this is the plain
    /// unpack; a watched unpack the token never stops decodes the same
    /// photosites, since the watcher touches nothing until it is set.
    pub fn unpack(&mut self, cancel: crate::cancel::Cancel) -> Result<(), Error> {
        use std::sync::atomic::{AtomicBool, Ordering};
        let mut err = blank();
        let raw = self.raw.as_ptr();
        let rc = if cancel.requested() {
            // A token already set is raised on this thread before the decode
            // starts, so the unpack stops at its first stage boundary (the
            // progress handler LibRaw runs before choosing a decoder) on
            // every run: no watcher races a short decode.
            // SAFETY: the handle is live and exclusively borrowed;
            // `pixl_raw_cancel` only stores to two atomics in it.
            unsafe { sys::pixl_raw_cancel(raw) };
            // SAFETY: the handle is live and exclusively borrowed.
            unsafe { sys::pixl_raw_unpack(raw, &mut err) }
        } else if cancel.watched() {
            /// The handle, handed to the watcher only to call
            /// `pixl_raw_cancel` on it.
            struct Stop(*mut sys::PixlRaw);
            // SAFETY: `pixl_raw_cancel` only stores to two atomics in the
            // handle (the shim's flag and LibRaw's `_exitflag`), which is
            // what it is for: being called from another thread while
            // `pixl_raw_unpack` runs on this one. The watcher is scoped, so
            // the handle outlives it.
            unsafe impl Send for Stop {}
            let stop = Stop(raw);
            let finished = AtomicBool::new(false);
            std::thread::scope(|scope| {
                let watcher = scope.spawn(|| {
                    let stop = stop;
                    while !finished.load(Ordering::Acquire) {
                        if cancel.requested() {
                            // SAFETY: see `Stop`; the handle is live until
                            // this scope ends.
                            unsafe { sys::pixl_raw_cancel(stop.0) };
                            return;
                        }
                        std::thread::park_timeout(std::time::Duration::from_millis(5));
                    }
                });
                // SAFETY: the handle is live and exclusively borrowed; the
                // watcher only ever calls `pixl_raw_cancel` on it.
                let rc = unsafe { sys::pixl_raw_unpack(raw, &mut err) };
                finished.store(true, Ordering::Release);
                watcher.thread().unpark();
                rc
            })
        } else {
            // SAFETY: the handle is live and exclusively borrowed.
            unsafe { sys::pixl_raw_unpack(raw, &mut err) }
        };
        if rc != 0 {
            return Err(error(rc, &err));
        }
        Ok(())
    }

    /// The unpacked samples. Valid after a successful [`Handle::unpack`].
    pub fn mosaic(&self) -> Result<Mosaic<'_>, Error> {
        let mut err = blank();
        // SAFETY: an all-zero PixlRawMosaic (a null pointer and integers) is
        // valid; the shim fills it.
        let mut m: sys::PixlRawMosaic = unsafe { std::mem::zeroed() };
        // SAFETY: the handle is live; `m` and `err` are valid for writes.
        let rc = unsafe { sys::pixl_raw_mosaic(self.raw.as_ptr(), &mut m, &mut err) };
        if rc != 0 {
            return Err(error(rc, &err));
        }
        let (width, height) = (m.width as usize, m.height as usize);
        let (samples, stride) = (m.samples as usize, m.stride as usize);
        if m.data.is_null() || width == 0 || height == 0 || stride < width * samples {
            return Err(Error {
                code: -1,
                message: format!(
                    "the unpacked frame is malformed ({width}×{height}, {samples} samples, stride {stride})"
                ),
            });
        }
        // SAFETY: LibRaw allocates the raw buffer as `raw_pitch` bytes per row
        // for every one of `raw_height` rows (plus slack), and `stride` is
        // `raw_pitch / 2`; the buffer lives until the handle is closed, which
        // the returned borrow of `self` guarantees it outlives.
        let data = unsafe { std::slice::from_raw_parts(m.data, stride * height) };
        Ok(Mosaic {
            data,
            width,
            height,
            samples,
            stride,
        })
    }

    /// Every EXIF entry the shim kept while LibRaw parsed the file (IFDs, the
    /// Exif IFD, GPS), in the order LibRaw met them.
    pub fn exif(&self) -> Vec<ExifEntry<'_>> {
        // SAFETY: the handle is live.
        let n = unsafe { sys::pixl_raw_exif_count(self.raw.as_ptr()) };
        let mut out = Vec::with_capacity(n as usize);
        for i in 0..n {
            // SAFETY: an all-zero entry is valid; the shim fills it.
            let mut e: sys::PixlRawExifEntry = unsafe { std::mem::zeroed() };
            // SAFETY: the handle is live and `i` is in range.
            if unsafe { sys::pixl_raw_exif_entry(self.raw.as_ptr(), i, &mut e) } != 0 {
                continue;
            }
            let bytes = if e.len == 0 || e.bytes.is_null() {
                &[][..]
            } else {
                // SAFETY: the shim's vector holds `len` bytes at `bytes`, alive
                // until the handle is closed; the borrow of `self` keeps it so.
                unsafe { std::slice::from_raw_parts(e.bytes, e.len as usize) }
            };
            out.push(ExifEntry {
                tag: e.tag,
                kind: e.type_,
                big_endian: e.big_endian != 0,
                bytes,
                offset: e.offset,
            });
        }
        out
    }

    /// The previews LibRaw lists, in its order.
    pub fn thumbs(&self, count: u32) -> Vec<ThumbInfo> {
        let mut out = Vec::new();
        for i in 0..count {
            let mut err = blank();
            // SAFETY: an all-zero PixlRawThumbInfo is valid; the shim fills it.
            let mut t: sys::PixlRawThumbInfo = unsafe { std::mem::zeroed() };
            // SAFETY: the handle is live; `t` and `err` are valid for writes.
            if unsafe { sys::pixl_raw_thumb_info(self.raw.as_ptr(), i, &mut t, &mut err) } == 0 {
                out.push(ThumbInfo {
                    format: t.format,
                    width: t.width,
                    height: t.height,
                    flip: t.flip,
                    length: t.length,
                    offset: t.offset,
                });
            }
        }
        out
    }

    /// Unpack preview `index` of [`Handle::thumbs`] and copy it out (LibRaw
    /// frees a preview when the next one is unpacked).
    pub fn thumb(&mut self, index: u32) -> Result<Thumb, Error> {
        let mut err = blank();
        // SAFETY: an all-zero PixlRawThumb is valid; the shim fills it.
        let mut t: sys::PixlRawThumb = unsafe { std::mem::zeroed() };
        // SAFETY: the handle is live and exclusively borrowed.
        let rc = unsafe { sys::pixl_raw_thumb(self.raw.as_ptr(), index, &mut t, &mut err) };
        if rc != 0 {
            return Err(error(rc, &err));
        }
        let data = if t.data.is_null() || t.len == 0 {
            Vec::new()
        } else {
            // SAFETY: LibRaw holds `len` bytes at `data` until the next
            // thumbnail call or close; they are copied before either.
            unsafe { std::slice::from_raw_parts(t.data, t.len as usize) }.to_vec()
        };
        Ok(Thumb {
            format: t.format,
            width: t.width as usize,
            height: t.height as usize,
            colors: t.colors.max(0) as usize,
            data,
        })
    }
}

impl Drop for Handle<'_> {
    fn drop(&mut self) {
        // SAFETY: the pointer came from pixl_raw_open and is closed once, here.
        unsafe { sys::pixl_raw_close(self.raw.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::{Cancel, CancelToken};

    fn cr2() -> Vec<u8> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/images/raw_test.CR2");
        std::fs::read(path).expect("tests/images/raw_test.CR2")
    }

    /// The photosites a handle unpacked, copied out.
    fn photosites(h: &Handle<'_>) -> Vec<u16> {
        let m = h.mosaic().expect("the mosaic");
        (0..m.height)
            .flat_map(|y| m.data[y * m.stride..y * m.stride + m.width * m.samples].to_vec())
            .collect()
    }

    /// Exif entries that share one region of the file are captured up to the
    /// shim's total (MAX_EXIF, 64 MiB), not each in full.
    #[test]
    fn overlapping_exif_entries_are_captured_up_to_a_total() {
        let mut data = cr2();
        let u16_at = |d: &[u8], at: usize| u16::from_le_bytes([d[at], d[at + 1]]);
        let u32_at =
            |d: &[u8], at: usize| u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]);
        // IFD0's Exif pointer, turned to a directory appended here: 100 BYTE
        // entries of the file's first MiB.
        let ifd0 = u32_at(&data, 4) as usize;
        let pointer = (0..usize::from(u16_at(&data, ifd0)))
            .map(|i| ifd0 + 2 + 12 * i)
            .find(|&at| u16_at(&data, at) == 0x8769)
            .expect("the CR2's Exif pointer");
        data.resize(data.len().next_multiple_of(2), 0);
        let exif_at = data.len() as u32;
        data[pointer + 8..pointer + 12].copy_from_slice(&exif_at.to_le_bytes());
        data.extend_from_slice(&100u16.to_le_bytes());
        for i in 0..100u16 {
            // The first two share a tag: the first of a tag wins.
            data.extend_from_slice(&(0xC000 + i.saturating_sub(1)).to_le_bytes());
            data.extend_from_slice(&1u16.to_le_bytes());
            data.extend_from_slice(&((1u32 << 20) - u32::from(i == 1)).to_le_bytes());
            data.extend_from_slice(&0u32.to_le_bytes());
        }
        data.extend_from_slice(&0u32.to_le_bytes());
        let handle = Handle::open(&data, 0).expect("open");
        let entries = handle.exif();
        assert!(entries.iter().any(|e| e.bytes.len() == 1 << 20));
        let held: usize = entries.iter().map(|e| e.bytes.len()).sum();
        assert!(held <= 64 << 20, "{held}");
        let captured = crate::raw::exif::Captured::from_handle(&handle);
        let first: Vec<usize> = captured
            .exif
            .iter()
            .filter(|f| f.tag == 0xC000)
            .map(|f| f.bytes.len())
            .collect();
        assert_eq!(first, [1 << 20]);
    }

    #[test]
    fn a_watched_unpack_the_token_never_stops_decodes_the_same_photosites() {
        let data = cr2();
        let mut plain = Handle::open(&data, 0).expect("open");
        plain.unpack(Cancel::NONE).expect("unpack");
        let token = CancelToken::new();
        let mut watched = Handle::open(&data, 0).expect("open");
        watched.unpack(Cancel::of(Some(&token))).expect("unpack");
        assert!(photosites(&plain) == photosites(&watched));
    }

    #[test]
    fn a_cancel_stops_libraw_inside_its_decoder() {
        // A token set before the unpack is raised on the calling thread
        // before LibRaw starts (no watcher, no race with a short decode), so
        // the unpack stops at its first stage boundary with LibRaw's own
        // code (no exception reaches Rust), long before the whole frame is
        // decoded.
        let data = cr2();
        let mut whole = Handle::open(&data, 0).expect("open");
        let started = std::time::Instant::now();
        whole.unpack(Cancel::NONE).expect("unpack");
        let full = started.elapsed();
        let token = CancelToken::new();
        token.cancel();
        let mut h = Handle::open(&data, 0).expect("open");
        let started = std::time::Instant::now();
        let err = h.unpack(Cancel::of(Some(&token))).unwrap_err();
        let stopped = started.elapsed();
        assert_eq!(err.code, CANCELLED_BY_CALLBACK, "{err}");
        assert!(
            stopped < full,
            "stopped after {stopped:?}, the whole unpack takes {full:?}"
        );
    }

    #[test]
    fn a_cancelled_unpack_is_cancelled_not_a_decode_error() {
        let data = cr2();
        let token = CancelToken::new();
        token.cancel();
        let mut h = Handle::open(&data, 0).expect("open");
        let err = crate::raw::unpack(&mut h, Cancel::of(Some(&token))).unwrap_err();
        assert!(
            matches!(err, crate::error::PixlError::Cancelled { ref stage } if stage == "decode"),
            "{err:?}"
        );
    }
}
