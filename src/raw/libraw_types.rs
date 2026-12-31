//! What crosses the face of LibRaw (`libraw.rs`), in every build: with the
//! `raw` feature or without (`libraw_absent.rs`).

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

/// A C string held in a fixed array, up to its first NUL, trimmed.
pub(crate) fn c_text(chars: &[std::os::raw::c_char]) -> String {
    let bytes: Vec<u8> = chars
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_string()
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
