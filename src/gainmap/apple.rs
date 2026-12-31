//! Apple's legacy gain map (iOS 14.1–17, and beside the ISO map since): an
//! auxiliary image typed `urn:com:apple:photo:2020:aux:hdrgainmap` in a HEIC,
//! a second MPF image with `HDRGainMap` XMP in a JPEG, and no metadata of its
//! own but a headroom.
//!
//! The headroom, in stops, is log2 of the map's `HDRGainMapHeadroom` (map
//! version 2, a ratio of peak to SDR white) or else derived from the
//! camera's MakerNote tags 33 and 48 by Apple's piecewise formula (stops
//! already). The map applies as Core Image applies it on macOS 27.0
//! ([`super::Formula::AppleLegacy`]): linearised by a 2.2 power, `hdr = sdr
//! · (1 + (min(H, h) − 1) · map)`, with the headrooms linear (`2^stops`).
//! Apple's "Applying Apple HDR effect to your photos" says the inverse
//! Rec.709 curve; the renders say 2.2, and Core Image is the reference.
//!
//! libultrahdr v2.0.2 reads these maps otherwise: as a log-space lerp from
//! ×1 to ×headroom with gamma 1, and `HDRGainMapHeadroom` as stops. The
//! iPhone fixture settles the unit — its XMP says 4.907274 beside an ISO
//! headroom of 2.2949 stops, and log2 4.907274 = 2.2949 — and Core Image's
//! renders the formula.

use super::Metadata;

/// The auxiliary type an Apple HEIC gives its gain map.
pub(crate) const AUX_TYPE: &str = "urn:com:apple:photo:2020:aux:hdrgainmap";

/// The metadata an Apple map stands for, from its headroom in stops.
pub(crate) fn metadata(headroom_stops: f32) -> Metadata {
    Metadata {
        multichannel: false,
        use_base_colour_space: true,
        base_headroom: 0.0,
        alternate_headroom: headroom_stops,
        min: [0.0; 3],
        max: [headroom_stops; 3],
        gamma: [1.0; 3],
        offset_base: [0.0; 3],
        offset_alternate: [0.0; 3],
        formula: super::Formula::AppleLegacy,
    }
}

/// [`metadata`], held to the rule every map PIXL reads is held to (Pass
/// 98: a negative tag 48, or an XMP headroom near f32's limit, made the
/// gain infinite).
pub(crate) fn checked(headroom: f32) -> Result<super::Metadata, crate::error::PixlError> {
    let m = metadata(headroom);
    m.check()?;
    Ok(m)
}

/// Apple's headroom in stops from MakerNote tags 33 and 48:
///
/// ```text
/// maker33 < 1: maker48 ≤ 0.01 → 1.8 − 20·maker48, else 1.601 − 0.101·maker48
/// otherwise:   maker48 ≤ 0.01 → 3.0 − 70·maker48, else 2.303 − 0.303·maker48
/// ```
pub(crate) fn headroom_from_maker_tags(maker33: f64, maker48: f64) -> f32 {
    let stops = if maker33 < 1.0 {
        if maker48 <= 0.01 {
            -20.0 * maker48 + 1.8
        } else {
            -0.101 * maker48 + 1.601
        }
    } else if maker48 <= 0.01 {
        -70.0 * maker48 + 3.0
    } else {
        -0.303 * maker48 + 2.303
    };
    stops.max(0.0) as f32
}

/// Tags 33 and 48 of an Apple MakerNote inside an EXIF TIFF blob (the bare
/// TIFF structure `Meta::exif` carries). `None` when the blob has no Apple
/// MakerNote or neither tag.
pub(crate) fn maker_tags(exif: &[u8]) -> Option<(f64, f64)> {
    let le = match exif.get(..4)? {
        [0x49, 0x49, 0x2A, 0x00] => true,
        [0x4D, 0x4D, 0x00, 0x2A] => false,
        _ => return None,
    };
    let u16_at = |b: &[u8], o: usize, le: bool| -> Option<u16> {
        let v = b.get(o..o + 2)?;
        Some(if le {
            u16::from_le_bytes([v[0], v[1]])
        } else {
            u16::from_be_bytes([v[0], v[1]])
        })
    };
    let u32_at = |b: &[u8], o: usize, le: bool| -> Option<u32> {
        let v = b.get(o..o + 4)?;
        Some(if le {
            u32::from_le_bytes([v[0], v[1], v[2], v[3]])
        } else {
            u32::from_be_bytes([v[0], v[1], v[2], v[3]])
        })
    };
    let find = |ifd: usize, tag: u16| -> Option<(u16, u32, usize)> {
        let n = u16_at(exif, ifd, le)? as usize;
        (0..n).find_map(|i| {
            let e = ifd + 2 + 12 * i;
            (u16_at(exif, e, le)? == tag)
                .then(|| Some((u16_at(exif, e + 2, le)?, u32_at(exif, e + 4, le)?, e + 8)))
                .flatten()
        })
    };
    let ifd0 = u32_at(exif, 4, le)? as usize;
    let (_, _, exif_ifd_at) = find(ifd0, 0x8769)?;
    let exif_ifd = u32_at(exif, exif_ifd_at, le)? as usize;
    let (_, count, value_at) = find(exif_ifd, 0x927C)?;
    let note_at = u32_at(exif, value_at, le)? as usize;
    let note = exif.get(note_at..note_at + count as usize)?;
    // "Apple iOS\0", a two-byte version, "MM": its IFD follows, big-endian,
    // with offsets counted from the MakerNote's own start.
    if !note.starts_with(b"Apple iOS\0") || note.get(12..14)? != b"MM" {
        return None;
    }
    let n = u16_at(note, 14, false)? as usize;
    let (mut m33, mut m48) = (None, None);
    for i in 0..n {
        let e = 16 + 12 * i;
        let tag = u16_at(note, e, false)?;
        let typ = u16_at(note, e + 2, false)?;
        if (tag == 33 || tag == 48) && (typ == 10 || typ == 5) {
            let at = u32_at(note, e + 8, false)? as usize;
            let num = u32_at(note, at, false)?;
            let den = u32_at(note, at + 4, false)?;
            if den == 0 {
                continue;
            }
            let num = if typ == 10 {
                num as i32 as f64
            } else {
                num as f64
            };
            let v = num / den as f64;
            if tag == 33 {
                m33 = Some(v);
            } else {
                m48 = Some(v);
            }
        }
    }
    if m33.is_none() && m48.is_none() {
        return None;
    }
    Some((m33.unwrap_or(0.0), m48.unwrap_or(0.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_formula_is_apples_on_both_branches() {
        // An iPhone file's tags: 1.01 and 0.02676 → 2.2949 stops, the ISO
        // alternate headroom the same file states.
        assert!((headroom_from_maker_tags(1.01, 0.026757827) - 2.29489).abs() < 1e-4);
        // libultrahdr's Apple fixtures: 1.519 and 0 → 3 stops (×8).
        assert_eq!(headroom_from_maker_tags(1.519, 0.0), 3.0);
        assert!((headroom_from_maker_tags(0.5, 0.0) - 1.8).abs() < 1e-6);
        assert!((headroom_from_maker_tags(0.5, 1.0) - 1.5).abs() < 1e-6);
    }
}
