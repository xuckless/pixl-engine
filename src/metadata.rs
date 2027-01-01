//! Metadata blobs and the container-specific wrappers around them.
//!
//! PIXL normalises all four kinds to their bare payload:
//!   * `exif` — a raw TIFF blob, starting with `II*\0` or `MM\0*`
//!   * `icc`  — a raw ICC profile
//!   * `xmp`  — a raw XMP packet (UTF-8 XML)
//!   * `iptc` — a raw IPTC-IIM stream (the `0x0404` Photoshop resource, unwrapped)
//!
//! Every wrapper a container demands (JPEG's `Exif\0\0` prefix, the 4-byte TIFF
//! offset that HEIF and JXL put in front of EXIF) is applied at that boundary
//! and nowhere else. The bytes themselves are never rewritten.
//!
//! [`Cicp`] is the exception to "blobs": it is three integers rather than a
//! payload, and it is the *only* colour description many HEIF and AVIF files
//! carry, so it is modelled rather than copied.

use crate::color::Cicp;
use crate::request::MetadataPolicy;

/// What a picture file states beside its pixels.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Meta {
    /// The EXIF block, as a TIFF blob.
    pub exif: Option<Vec<u8>>,
    /// The ICC profile.
    pub icc: Option<Vec<u8>>,
    /// The XMP packet.
    pub xmp: Option<Vec<u8>>,
    /// Colour signalled numerically rather than by profile — a HEIF `nclx` box
    /// or a PNG `cICP` chunk. Governed by the same policy flag as `icc`, since
    /// both answer the same question about the pixels.
    pub cicp: Option<Cicp>,
    /// IPTC-IIM, as found in a JPEG APP13 block, TIFF tag 33723 or a HEIF
    /// `iptc` item. Carried only by the sinks that have a place for it.
    pub iptc: Option<Vec<u8>>,
    /// The peak luminance the file states for its own content, in cd/m²:
    /// HEIF `clli` MaxCLL (else `mdcv` maximum mastering luminance), PNG `cLLi`
    /// (else `mDCv`), JXL `intensity_target`. Informational for SDR sources;
    /// an input to tone mapping for HDR ones.
    pub peak_nits: Option<f32>,
    /// MaxFALL, the frame-average light level the file states beside MaxCLL
    /// (HEIF `clli`, PNG `cLLi`), in cd/m². Written beside `peak_nits` where a
    /// sink has a place for both; never derived from it.
    pub frame_average_nits: Option<f32>,
    /// The samples are not the signal `cicp` names but linear light in the
    /// working space (PixlRGB, 1.0 = the request's `hdr.reference_white_nits`)
    /// — a gain map applied by `GainMapMode::Apply`, which then behaves as a
    /// source of that signal. Never read from or written to a file.
    pub linear_hdr: bool,
    /// Where the reader placed a subsampled picture's chroma when it
    /// upsampled it (a HEIF's 4:2:0 or 4:2:2): stated by the stream or
    /// assumed. Describes the decode, so a sink never writes it.
    pub chroma_siting: Option<crate::source_info::ChromaSiting>,
    /// A developed RAW's own colour planes: the camera's, which lateral CA
    /// and a DNG's per-plane warps act on. Set by the develop; describes the
    /// decode, so a sink never writes it.
    pub camera_planes: Option<CameraPlanes>,
}

/// How a developed RAW's frame was made from the camera's own colour
/// planes, for the lens stage's per-channel work (lateral CA, a warp per
/// plane, an RGB flat-field), which acts on the planes the lens split the
/// light into. `to_frame` is the matrix the develop applied to the
/// white-balanced camera values, `frame = to_frame · camera` in the frame's
/// own linear primaries (whatever those are: Scene's working primaries,
/// Develop's sRGB); white balance is a gain per plane, which a per-plane
/// warp commutes with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraPlanes {
    /// Row-major matrix taking camera RGB to the frame's linear RGB.
    pub to_frame: [[f32; 3]; 3],
    /// Pixels the develop changed after the matrix (Develop's highlight
    /// knee: a negative channel to 0, and since 0.18.0 every pixel whose
    /// largest channel passes 0.8 rolled toward white), where the frame no
    /// longer holds the camera's values and the
    /// move back is not exact. `None` when nothing was changed after it
    /// (Scene: unclipped, its highlight step in the camera's planes).
    pub clipped_pixels: Option<u64>,
}

/// How an image's colour relates to the sensor's colour planes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImagePlanes {
    /// Plain frame colour: no camera planes known (any decoded picture, and
    /// every result of an op that mixes colour).
    Frame,
    /// A developed RAW's samples, still a linear map of the camera's planes:
    /// `to_frame` here maps the white-balanced camera values straight to
    /// linear PixlRGB. Kept by ops that only move or cut pixels.
    Camera(CameraPlanes),
}

impl CameraPlanes {
    /// `M · to_frame`: given `M`, the frame's primaries to the working space
    /// (`working = M · frame`), the camera's planes to the working space.
    pub(crate) fn to_working(self, m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        let c = self.to_frame.map(|row| row.map(f64::from));
        std::array::from_fn(|r| std::array::from_fn(|k| (0..3).map(|j| m[r][j] * c[j][k]).sum()))
    }
}

impl Meta {
    /// Drop everything the caller did not ask to keep.
    pub fn filtered(&self, policy: MetadataPolicy) -> Meta {
        Meta {
            exif: if policy.exif { self.exif.clone() } else { None },
            icc: if policy.icc { self.icc.clone() } else { None },
            xmp: if policy.xmp { self.xmp.clone() } else { None },
            // CICP rides with the ICC flag: dropping the profile while keeping
            // the code points would leave the output describing its colour twice
            // with only half the caller's consent.
            cicp: if policy.icc { self.cicp } else { None },
            iptc: if policy.iptc { self.iptc.clone() } else { None },
            // Luminance signalling describes the pixels the way CICP does.
            peak_nits: if policy.icc { self.peak_nits } else { None },
            frame_average_nits: if policy.icc {
                self.frame_average_nits
            } else {
                None
            },
            linear_hdr: false,
            chroma_siting: None,
            camera_planes: None,
        }
    }

    /// What is actually present, for `ConvertReport::metadata_written`.
    pub fn present(&self) -> MetadataPolicy {
        MetadataPolicy {
            exif: self.exif.is_some(),
            icc: self.icc.is_some() || self.cicp.is_some(),
            xmp: self.xmp.is_some(),
            iptc: self.iptc.is_some(),
        }
    }
}

/// The identifier at the front of a JPEG APP13 segment that carries Photoshop
/// image resources, IPTC among them.
pub const PHOTOSHOP_PREFIX: &[u8] = b"Photoshop 3.0\0";
/// The Photoshop image-resource id that holds the IPTC-IIM stream.
const IPTC_RESOURCE: u16 = 0x0404;

/// Pull the IPTC-IIM stream out of a Photoshop image-resource block (the payload
/// of a JPEG APP13 segment, after its `Photoshop 3.0\0` prefix).
///
/// The block is a sequence of `8BIM` resources: id, a Pascal name padded to an
/// even length, a 32-bit size, and the data padded to an even length. Only the
/// `0x0404` resource is wanted; everything else is Photoshop's own state.
pub fn iptc_from_photoshop_block(block: &[u8]) -> Option<Vec<u8>> {
    let mut i = 0usize;
    while i + 12 <= block.len() {
        if &block[i..i + 4] != b"8BIM" {
            return None;
        }
        let id = u16::from_be_bytes([block[i + 4], block[i + 5]]);
        let name_len = block[i + 6] as usize;
        // The name is a Pascal string, length byte included, padded to even.
        let mut name_field = 1 + name_len;
        if name_field % 2 == 1 {
            name_field += 1;
        }
        let size_at = i + 6 + name_field;
        let b = block.get(size_at..size_at + 4)?;
        let size = u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let data_at = size_at + 4;
        let data = block.get(data_at..data_at + size)?;
        if id == IPTC_RESOURCE {
            return if data.is_empty() {
                None
            } else {
                Some(data.to_vec())
            };
        }
        i = data_at + size + (size % 2);
    }
    None
}

/// Wrap an IPTC-IIM stream as a single-resource Photoshop block, ready to sit
/// behind `Photoshop 3.0\0` in a JPEG APP13 segment.
pub fn photoshop_block_from_iptc(iptc: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + iptc.len() + 1);
    out.extend_from_slice(b"8BIM");
    out.extend_from_slice(&IPTC_RESOURCE.to_be_bytes());
    // An empty Pascal name: a zero length byte plus one pad byte.
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&(iptc.len() as u32).to_be_bytes());
    out.extend_from_slice(iptc);
    if iptc.len() % 2 == 1 {
        out.push(0);
    }
    out
}

/// `Exif\0\0`, the JPEG APP1 EXIF identifier.
pub const JPEG_EXIF_PREFIX: &[u8] = b"Exif\0\0";
/// The XMP APP1 identifier, NUL included.
pub const JPEG_XMP_PREFIX: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
/// The extended-XMP APP1 identifier, NUL included: a packet too large for
/// one segment continues in APP1 segments behind this prefix (GUID, total
/// length and offset, then the chunk), named by the main packet's
/// `xmpMM:HasExtendedXMP` GUID.
pub const JPEG_XMP_EXT_PREFIX: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";

/// Strip a leading `Exif\0\0` if present, leaving the bare TIFF blob.
///
/// The JPEG decoder calls it on what img-parts' `exif()` returns, which has
/// already lost one identifier: a second one is what PIXL 0.16.0 and earlier
/// wrote (the identifier twice), and those files still read.
pub fn tiff_from_jpeg_app1(payload: &[u8]) -> &[u8] {
    payload.strip_prefix(JPEG_EXIF_PREFIX).unwrap_or(payload)
}

/// HEIF and JXL prefix EXIF with a 4-byte big-endian offset to the TIFF header.
/// Almost always zero; honour it anyway rather than assuming.
pub fn tiff_from_offset_block(block: &[u8]) -> &[u8] {
    if block.len() < 4 {
        return block;
    }
    // Already a bare TIFF blob? Then there is no offset field to skip.
    if looks_like_tiff(block) {
        return block;
    }
    let offset = u32::from_be_bytes([block[0], block[1], block[2], block[3]]) as usize;
    let start = 4usize.saturating_add(offset);
    block.get(start..).unwrap_or(&[])
}

/// Prefix a TIFF blob with the 4-byte zero offset HEIF and JXL expect.
pub fn offset_block_from_tiff(tiff: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + tiff.len());
    out.extend_from_slice(&[0, 0, 0, 0]);
    out.extend_from_slice(tiff);
    out
}

pub fn looks_like_tiff(data: &[u8]) -> bool {
    matches!(data.get(..4), Some(b"II\x2a\x00") | Some(b"MM\x00\x2a"))
}

/// Read EXIF orientation (IFD0 tag 0x0112) out of a TIFF blob.
/// Returns 0 when absent or unparseable — this is a convenience for the caller,
/// not something PIXL acts on.
pub fn orientation(tiff: &[u8]) -> u16 {
    if tiff.len() < 8 {
        return 0;
    }
    let big_endian = match &tiff[..2] {
        b"MM" => true,
        b"II" => false,
        _ => return 0,
    };
    let u16_at = |o: usize| -> Option<u16> {
        let b = tiff.get(o..o + 2)?;
        Some(if big_endian {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let u32_at = |o: usize| -> Option<u32> {
        let b = tiff.get(o..o + 4)?;
        Some(if big_endian {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    };

    let Some(ifd0) = u32_at(4).map(|v| v as usize) else {
        return 0;
    };
    let Some(count) = u16_at(ifd0) else { return 0 };
    for i in 0..count as usize {
        let entry = ifd0 + 2 + i * 12;
        match u16_at(entry) {
            // Type-aware: the spec says SHORT, but a LONG-stored value
            // reads 0 in big-endian under a SHORT read (00 00 00 06).
            Some(0x0112) => {
                return match u16_at(entry + 2) {
                    Some(4) => u32_at(entry + 8)
                        .and_then(|v| u16::try_from(v).ok())
                        .unwrap_or(0),
                    _ => u16_at(entry + 8).unwrap_or(0),
                };
            }
            Some(_) => continue,
            None => return 0,
        }
    }
    0
}

/// Rewrite IFD0's orientation tag (0x0112) to 1, in place, when it says
/// anything else. The one edit PIXL makes inside an EXIF block, made only when
/// the pixels are upright already — the caller's `framing` turned them, or the
/// decoder did (a HEIF's `irot`/`imir`) — at which point any other value would
/// be a description that disagrees with the pixels. Every
/// other byte is left exactly as it was. Returns whether a tag was rewritten.
pub(crate) fn reset_orientation(tiff: &mut [u8]) -> bool {
    if tiff.len() < 8 {
        return false;
    }
    let big_endian = match &tiff[..2] {
        b"MM" => true,
        b"II" => false,
        _ => return false,
    };
    let u16_at = |t: &[u8], o: usize| -> Option<u16> {
        let b = t.get(o..o + 2)?;
        Some(if big_endian {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let Some(ifd0) = tiff.get(4..8).map(|b| {
        (if big_endian {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }) as usize
    }) else {
        return false;
    };
    let Some(count) = u16_at(tiff, ifd0) else {
        return false;
    };
    for i in 0..count as usize {
        let entry = ifd0 + 2 + i * 12;
        match u16_at(tiff, entry) {
            Some(0x0112) => {
                let value = entry + 8;
                // Width from the entry's own type: writing a SHORT 1 into
                // a LONG-stored value (00 00 00 06, big-endian) produced
                // 00 01 00 06 — a reset that corrupted instead.
                return match u16_at(tiff, entry + 2) {
                    Some(4) => {
                        let cur = tiff.get(value..value + 4).map(|b| {
                            if big_endian {
                                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                            } else {
                                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                            }
                        });
                        if cur.is_none_or(|v| v == 1) {
                            return false;
                        }
                        let one = if big_endian {
                            1u32.to_be_bytes()
                        } else {
                            1u32.to_le_bytes()
                        };
                        tiff[value..value + 4].copy_from_slice(&one);
                        true
                    }
                    Some(3) => {
                        if u16_at(tiff, value).is_none_or(|v| v == 1) {
                            return false;
                        }
                        let one = if big_endian {
                            1u16.to_be_bytes()
                        } else {
                            1u16.to_le_bytes()
                        };
                        tiff[value..value + 2].copy_from_slice(&one);
                        true
                    }
                    _ => false,
                };
            }
            Some(_) => continue,
            None => return false,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_jpeg_exif_payload_reads_bare_or_with_one_identifier_left() {
        let tiff = b"II\x2a\x00\x08\x00\x00\x00".to_vec();
        assert_eq!(tiff_from_jpeg_app1(&tiff), &tiff[..]);
        let doubled = [JPEG_EXIF_PREFIX, &tiff[..]].concat();
        assert_eq!(tiff_from_jpeg_app1(&doubled), &tiff[..]);
    }

    #[test]
    fn offset_block_round_trips_and_tolerates_a_bare_blob() {
        let tiff = b"MM\x00\x2a\x00\x00\x00\x08".to_vec();
        let block = offset_block_from_tiff(&tiff);
        assert_eq!(tiff_from_offset_block(&block), &tiff[..]);
        // Some writers omit the offset field entirely; don't eat four bytes of TIFF.
        assert_eq!(tiff_from_offset_block(&tiff), &tiff[..]);
    }

    #[test]
    fn iptc_round_trips_through_a_photoshop_resource_block() {
        // An IIM stream is a run of 0x1C records; the bytes are opaque to PIXL.
        let iim = vec![
            0x1C, 0x02, 0x05, 0x00, 0x05, b'T', b'i', b't', b'l', b'e', 0x1C,
        ];
        let block = photoshop_block_from_iptc(&iim);
        assert_eq!(block.len() % 2, 0, "resources are padded to an even length");
        assert_eq!(iptc_from_photoshop_block(&block).as_deref(), Some(&iim[..]));

        // A block that carries other resources first is walked past them.
        let mut with_other = Vec::new();
        with_other.extend_from_slice(b"8BIM\x04\x0b\x00\x00\x00\x00\x00\x02\xAA\xBB");
        with_other.extend_from_slice(&block);
        assert_eq!(
            iptc_from_photoshop_block(&with_other).as_deref(),
            Some(&iim[..])
        );

        assert_eq!(iptc_from_photoshop_block(b"not a resource block"), None);
    }

    #[test]
    fn orientation_is_read_from_ifd0_in_both_byte_orders() {
        // II, IFD0 at 8, one entry: tag 0x0112, type SHORT, count 1, value 6.
        let le = b"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x03\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00";
        assert_eq!(orientation(le), 6);
        let be = b"MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x08\x00\x00\x00\x00\x00\x00";
        assert_eq!(orientation(be), 8);
        assert_eq!(orientation(b"not tiff"), 0);
        // LONG-stored (type 4), both byte orders: big-endian used to read 0.
        let be_long = b"MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x04\x00\x00\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00";
        assert_eq!(orientation(be_long), 6);
        let le_long = b"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x04\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00";
        assert_eq!(orientation(le_long), 6);
    }

    #[test]
    fn reset_orientation_writes_the_entry_its_own_width() {
        // SHORT, big-endian (the spec form).
        let mut be_short = b"MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x03\x00\x00\x00\x01\x00\x08\x00\x00\x00\x00\x00\x00".to_vec();
        assert!(reset_orientation(&mut be_short));
        assert_eq!(orientation(&be_short), 1);
        assert!(!reset_orientation(&mut be_short), "already 1: no rewrite");
        // LONG, big-endian: value 6 is 00 00 00 06; a SHORT write made
        // 00 01 00 06 (65542). The reset writes all four bytes.
        let mut be_long = b"MM\x00\x2a\x00\x00\x00\x08\x00\x01\x01\x12\x00\x04\x00\x00\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00".to_vec();
        assert!(reset_orientation(&mut be_long));
        assert_eq!(&be_long[18..22], &[0, 0, 0, 1]);
        assert_eq!(orientation(&be_long), 1);
        // LONG, little-endian.
        let mut le_long = b"II\x2a\x00\x08\x00\x00\x00\x01\x00\x12\x01\x04\x00\x01\x00\x00\x00\x06\x00\x00\x00\x00\x00\x00\x00".to_vec();
        assert!(reset_orientation(&mut le_long));
        assert_eq!(&le_long[18..22], &[1, 0, 0, 0]);
        assert_eq!(orientation(&le_long), 1);
    }
}
