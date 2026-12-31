//! ISO 21496-1 gain-map metadata, as bytes.
//!
//! The binary form the standard defines and every container carries
//! verbatim — a JPEG gain map's APP2 after `urn:iso:std:iso:ts:21496:-1\0`,
//! an AVIF/HEIC `tmap` item's data after one version byte. Every number is a
//! fraction (a signed or unsigned 32-bit numerator over an unsigned 32-bit
//! denominator), with a flag for one common denominator:
//!
//! ```text
//! u16 minimum_version (0)   u16 writer_version
//! u8  flags: 0x80 multichannel, 0x40 use base colour space,
//!            0x04 backward direction, 0x08 common denominator
//! [u32 common denominator]
//! base_hdr_headroom (u32/u32)   alternate_hdr_headroom (u32/u32)
//! per channel (1 or 3): gain_map_min (s32/u32), gain_map_max (s32/u32),
//!     gamma (u32/u32), base_offset (s32/u32), alternate_offset (s32/u32)
//! ```
//!
//! Read as libultrahdr v2.0.2's `gainmapmetadata.cpp` does
//! (`decodeGainmapMetadata`), either form. **Written with a denominator per
//! value**, as an iPhone writes it: libavif 1.3.0 reads the 0x08 bit as
//! reserved and every fraction as a pair, so to it a common-denominator
//! block is truncated and the whole AVIF fails to open (Pass 73). The tests
//! hold both directions to the bytes libultrahdr and an iPhone wrote.

use super::Metadata;
use crate::error::PixlError;

/// What follows the APP2 marker's length in a JPEG ISO 21496-1 segment.
pub(crate) const JPEG_URN: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";

const MULTICHANNEL: u8 = 0x80;
const USE_BASE_COLOUR_SPACE: u8 = 0x40;
const BACKWARD: u8 = 0x04;
const COMMON_DENOMINATOR: u8 = 0x08;

fn bad(detail: impl std::fmt::Display) -> PixlError {
    PixlError::metadata("gain map", format!("ISO 21496-1 metadata: {detail}"))
}

struct Reader<'a> {
    at: crate::bytes::Cursor<'a>,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], PixlError> {
        let at = self.at.pos();
        self.at
            .take_array::<N>()
            .ok_or_else(|| bad(format!("ends at byte {at} of {}", at + self.at.remaining())))
    }
    fn u8(&mut self) -> Result<u8, PixlError> {
        Ok(self.take::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, PixlError> {
        Ok(u16::from_be_bytes(self.take()?))
    }
    fn u32(&mut self) -> Result<u32, PixlError> {
        Ok(u32::from_be_bytes(self.take()?))
    }
    fn s32(&mut self) -> Result<i32, PixlError> {
        Ok(i32::from_be_bytes(self.take()?))
    }
}

fn frac(n: f64, d: u32, what: &str) -> Result<f32, PixlError> {
    if d == 0 {
        return Err(bad(format!("{what} has a zero denominator")));
    }
    Ok((n / d as f64) as f32)
}

/// Whether the ISO block is only a version marker (a JPEG primary image's
/// APP2 announces the standard and carries no numbers: those are in the gain
/// map image's own APP2).
pub(crate) fn is_version_only(data: &[u8]) -> bool {
    data.len() <= 4
}

/// Parse the metadata body (without the JPEG URN or the `tmap` version byte).
pub(crate) fn parse(data: &[u8]) -> Result<Metadata, PixlError> {
    let mut r = Reader {
        at: crate::bytes::Cursor::new(data),
    };
    let minimum_version = r.u16()?;
    if minimum_version != 0 {
        return Err(PixlError::unsupported(
            "gain map metadata",
            format!("ISO 21496-1 minimum version {minimum_version}; PIXL reads version 0"),
        ));
    }
    let _writer_version = r.u16()?;
    let flags = r.u8()?;
    let channels = if flags & MULTICHANNEL != 0 { 3 } else { 1 };
    let common = if flags & COMMON_DENOMINATOR != 0 {
        Some(r.u32()?)
    } else {
        None
    };
    let unsigned = |r: &mut Reader, what: &str| -> Result<f32, PixlError> {
        let n = r.u32()? as f64;
        let d = match common {
            Some(d) => d,
            None => r.u32()?,
        };
        frac(n, d, what)
    };
    let base_headroom = unsigned(&mut r, "base_hdr_headroom")?;
    let alternate_headroom = unsigned(&mut r, "alternate_hdr_headroom")?;
    let mut m = Metadata {
        multichannel: channels == 3,
        use_base_colour_space: flags & USE_BASE_COLOUR_SPACE != 0,
        base_headroom,
        alternate_headroom,
        min: [0.0; 3],
        max: [0.0; 3],
        gamma: [1.0; 3],
        offset_base: [0.0; 3],
        offset_alternate: [0.0; 3],
        formula: super::Formula::Iso21496,
    };
    if flags & BACKWARD != 0 && base_headroom <= alternate_headroom {
        return Err(bad(
            "the backward-direction flag disagrees with the headrooms (the base is not the HDR one)",
        ));
    }
    let signed = |r: &mut Reader, what: &str| -> Result<f32, PixlError> {
        let n = r.s32()? as f64;
        let d = match common {
            Some(d) => d,
            None => r.u32()?,
        };
        frac(n, d, what)
    };
    for c in 0..channels {
        m.min[c] = signed(&mut r, "gain_map_min")?;
        m.max[c] = signed(&mut r, "gain_map_max")?;
        m.gamma[c] = unsigned(&mut r, "gamma")?;
        m.offset_base[c] = signed(&mut r, "base_offset")?;
        m.offset_alternate[c] = signed(&mut r, "alternate_offset")?;
    }
    if channels == 1 {
        for c in 1..3 {
            m.min[c] = m.min[0];
            m.max[c] = m.max[0];
            m.gamma[c] = m.gamma[0];
            m.offset_base[c] = m.offset_base[0];
            m.offset_alternate[c] = m.offset_alternate[0];
        }
    }
    // Consumed exactly, as every other boxed record here is: trailing
    // bytes mean the block held more values than its channel flag states
    // (a 3-channel block mis-flagged 1-channel reads 1-channel silently).
    if r.at.remaining() != 0 {
        return Err(bad(format!(
            "{} trailing byte(s) after the last value",
            r.at.remaining()
        )));
    }
    m.check()?;
    Ok(m)
}

/// A value as a fraction over one million: every number PIXL writes is
/// stated to 1e-6, which is past what an 8-bit map can resolve.
const DENOMINATOR: u32 = 1_000_000;

fn numerator(v: f32) -> i32 {
    (v as f64 * DENOMINATOR as f64).round() as i32
}

/// The metadata body, every value a numerator over its own denominator of
/// 1 000 000 — the form an iPhone and libultrahdr write. The shorter form,
/// one common denominator (flag 0x08), is not read by libavif 1.3.0 (see
/// the module's doc).
pub(crate) fn serialize(m: &Metadata) -> Vec<u8> {
    let channels = if m.multichannel { 3 } else { 1 };
    let mut out = Vec::with_capacity(21 + channels * 40);
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    let mut flags = 0u8;
    if m.multichannel {
        flags |= MULTICHANNEL;
    }
    if m.use_base_colour_space {
        flags |= USE_BASE_COLOUR_SPACE;
    }
    if m.base_headroom > m.alternate_headroom {
        flags |= BACKWARD;
    }
    out.push(flags);
    let mut fraction = |n: [u8; 4]| {
        out.extend_from_slice(&n);
        out.extend_from_slice(&DENOMINATOR.to_be_bytes());
    };
    fraction((numerator(m.base_headroom) as u32).to_be_bytes());
    fraction((numerator(m.alternate_headroom) as u32).to_be_bytes());
    for c in 0..channels {
        fraction(numerator(m.min[c]).to_be_bytes());
        fraction(numerator(m.max[c]).to_be_bytes());
        fraction((numerator(m.gamma[c]) as u32).to_be_bytes());
        fraction(numerator(m.offset_base[c]).to_be_bytes());
        fraction(numerator(m.offset_alternate[c]).to_be_bytes());
    }
    out
}

/// A JPEG primary image's APP2 body: the URN and the two version fields,
/// announcing that the gain map image carries the numbers.
pub(crate) fn jpeg_primary_segment() -> Vec<u8> {
    [JPEG_URN, &[0, 0, 0, 0]].concat()
}

/// A JPEG gain map image's APP2 body: the URN and the metadata.
pub(crate) fn jpeg_map_segment(m: &Metadata) -> Vec<u8> {
    [JPEG_URN, &serialize(m)].concat()
}

/// A HEIF `tmap` item's data: version 0, then the metadata.
pub(crate) fn tmap_item(m: &Metadata) -> Vec<u8> {
    [&[0u8][..], &serialize(m)].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// The `tmap` payload of the iPhone fixture (iOS 18), after its version
    /// byte: separate denominators of 1e6, one channel, base colour space.
    #[test]
    fn the_iphones_tmap_reads_as_its_numbers() {
        let m = parse(&hex(concat!(
            "0000", "0000", "40", "00000000", "000f4240", "0023048a", "000f4240", "fff75008",
            "000f4240", "0023048a", "000f4240", "00102722", "000f4240", "0000000a", "000f4240",
            "0000000a", "000f4240",
        )))
        .unwrap();
        assert!(!m.multichannel && m.use_base_colour_space);
        assert_eq!(m.base_headroom, 0.0);
        assert!((m.alternate_headroom - 2.294922).abs() < 1e-6);
        assert!((m.min[2] + 0.569336).abs() < 1e-6);
        assert!((m.max[0] - 2.294922).abs() < 1e-6);
        assert!((m.gamma[1] - 1.058594).abs() < 1e-6);
        assert!((m.offset_base[0] - 1e-5).abs() < 1e-9);
    }

    /// libultrahdr v2.0.2's gain map APP2 in `ultrahdr_test.jpg`.
    #[test]
    fn libultrahdrs_block_reads_as_its_probe_says() {
        let m = parse(&hex(
            "000000000000000000000000010059f54100100000ff0edb2f004000000086097d0100000000000001000000010000004d2de544770000004d2de54477",
        ))
        .unwrap();
        // ultrahdr_app -P: maxContentBoost 1.43752, minContentBoost
        // 0.0734104, hdrCapacityMax 49.2611, offsets 1e-7, not base space.
        assert!((m.max[0].exp2() - 1.43752).abs() < 1e-4);
        assert!((m.min[0].exp2() - 0.0734104).abs() < 1e-6);
        assert!((m.alternate_headroom.exp2() - 49.2611).abs() < 1e-3);
        assert!((m.offset_alternate[0] - 1e-7).abs() < 1e-12);
        assert!(!m.use_base_colour_space);
    }

    #[test]
    fn what_is_written_reads_back() {
        let m = Metadata {
            multichannel: true,
            use_base_colour_space: true,
            base_headroom: 0.0,
            alternate_headroom: 2.5,
            min: [-0.5, -0.25, 0.0],
            max: [2.5, 2.0, 1.5],
            gamma: [1.0, 1.1, 0.9],
            offset_base: [1.0 / 64.0; 3],
            offset_alternate: [1.0 / 64.0; 3],
            formula: crate::gainmap::Formula::Iso21496,
        };
        let back = parse(&serialize(&m)).unwrap();
        assert_eq!(back, m);
        assert!(is_version_only(&jpeg_primary_segment()[JPEG_URN.len()..]));
        assert_eq!(&tmap_item(&m)[1..], &serialize(&m)[..]);
    }

    /// What PIXL writes is the iPhone's own form, byte for byte: no common
    /// denominator (libavif 1.3.0 cannot read one), each value over 1e6.
    #[test]
    fn what_is_written_is_the_iphones_form() {
        let iphone = hex(concat!(
            "0000", "0000", "40", "00000000", "000f4240", "0023048a", "000f4240", "fff75008",
            "000f4240", "0023048a", "000f4240", "00102722", "000f4240", "0000000a", "000f4240",
            "0000000a", "000f4240",
        ));
        assert_eq!(serialize(&parse(&iphone).unwrap()), iphone);
        // A three-channel block is 5 + 16 + 3 × 40 bytes, flag 0x80 and no 0x08.
        let m = Metadata {
            multichannel: true,
            ..parse(&iphone).unwrap()
        };
        let three = serialize(&m);
        assert_eq!(three.len(), 5 + 16 + 3 * 40);
        assert_eq!(three[4], MULTICHANNEL | USE_BASE_COLOUR_SPACE);
    }

    #[test]
    fn trailing_bytes_after_the_last_value_are_refused() {
        let iphone = hex(concat!(
            "0000", "0000", "40", "00000000", "000f4240", "0023048a", "000f4240", "fff75008",
            "000f4240", "0023048a", "000f4240", "00102722", "000f4240", "0000000a", "000f4240",
            "0000000a", "000f4240",
        ));
        assert!(parse(&iphone).is_ok());
        let mut trailed = iphone.clone();
        trailed.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        assert!(parse(&trailed).is_err());
        // A multichannel block mis-flagged single-channel leaves two
        // channels of values trailing: refused, not read as one channel.
        let mut misflagged = serialize(&Metadata {
            multichannel: true,
            ..parse(&iphone).unwrap()
        });
        misflagged[4] &= !MULTICHANNEL;
        assert!(parse(&misflagged).is_err());
    }

    /// The common-denominator form (flag 0x08), by the layout in the module's
    /// doc: every value a numerator over 10.
    #[test]
    fn the_common_denominator_form_reads() {
        let mut b = vec![0, 0, 0, 0, 0x40 | 0x08];
        for v in [10i32, 0, 30, -5, 20, 10, 1, 2] {
            b.extend_from_slice(&v.to_be_bytes());
        }
        let m = parse(&b).unwrap();
        assert!(m.use_base_colour_space && !m.multichannel);
        assert_eq!((m.base_headroom, m.alternate_headroom), (0.0, 3.0));
        assert_eq!((m.min, m.max, m.gamma), ([-0.5; 3], [2.0; 3], [1.0; 3]));
        assert_eq!((m.offset_base, m.offset_alternate), ([0.1; 3], [0.2; 3]));
    }

    #[test]
    fn a_zero_denominator_and_a_short_block_are_refused() {
        assert!(parse(&hex("000000000000000000000000000000000000")).is_err());
        assert!(parse(&[0, 0, 0]).is_err());
        assert!(matches!(
            parse(&hex("0001000000")),
            Err(PixlError::Unsupported { .. })
        ));
    }
}
