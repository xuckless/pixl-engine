//! Writing a gain map beside an SDR base: the base is `ConvertRequest::sdr`'s
//! rendition, the alternate the HDR master the policy states, and the map
//! their ratio.
//!
//! [`make`] computes the map in the rendition's egress, where both exist:
//!
//! 1. The base, as rounded for the encoder, is read back to linear light
//!    through the description the file will carry (what a reader does), in
//!    the working space (PixlRGB), 1.0 = SDR white.
//! 2. The master's nits are divided by `sdr.target_peak_nits`, the luminance
//!    the base's white stands for, so both sides share one unit.
//! 3. Per pixel, `log2((hdr + offset_hdr) / (sdr + offset_sdr))`: of the
//!    luminances (the working space's `Y`) for a one-channel map, per channel in the base's
//!    own linear primaries for a three-channel one (the ISO "use base colour
//!    space" convention, which the reader applies back).
//! 4. The log gains are resampled to the map's size with the bilinear
//!    (triangle) filter, which widens with the ratio — the same pixel-centre
//!    geometry the reader upsamples with. A fitted map (the master's) clamps
//!    each gain into its range first.
//! 5. Each is placed in `min..max` ([`Metadata::encode`], clamped and
//!    counted) and rounded to 8 bits once.
//!
//! [`jpeg`] then assembles an UltraHDR JPEG around the base the JPEG sink
//! wrote; the HEIF sink writes a `tmap` itself (`encode::heif`).

use img_parts::Bytes;
use img_parts::jpeg::{Jpeg, JpegSegment};

use super::{GainMapEncode, Metadata, iso, mpf, xmp};
use crate::color::{ColorSpaceRef, cms, hdr};
use crate::error::PixlError;
use crate::metadata;
use crate::request::{Depth, Resampler};
use crate::resize;
use lcms2::Profile;

/// A gain map computed for an output: the map image and what describes it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Made {
    pub width: u32,
    pub height: u32,
    /// 1 or 3.
    pub channels: u8,
    /// 8-bit samples, interleaved.
    pub samples: Vec<u8>,
    pub metadata: Metadata,
    /// The map image's encoder quality.
    pub quality: u8,
    pub measured_min_log2: f32,
    pub measured_max_log2: f32,
    pub clamped_samples: u64,
}

/// The metadata a [`GainMapEncode`] states.
pub(crate) fn metadata_of(spec: &GainMapEncode) -> Metadata {
    Metadata {
        multichannel: spec.channels == 3,
        use_base_colour_space: true,
        base_headroom: spec.hdr_capacity_min,
        alternate_headroom: spec.hdr_capacity_max,
        min: [spec.gain_min_log2; 3],
        max: [spec.gain_max_log2; 3],
        gamma: [spec.gamma; 3],
        offset_base: [spec.offset_sdr; 3],
        offset_alternate: [spec.offset_hdr; 3],
        formula: super::Formula::Iso21496,
    }
}

/// A fitted map's terms (the master's): its ceiling, in units of white.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Fit {
    pub ceiling: f32,
}

/// The part of a ratio's operands below which the ratio is not a number
/// (a negative sum of a value and its offset): such a gain is clamped.
const TINY: f32 = 1e-20;

/// The gain map between `master_nits` (the linear working space, cd/m², `ch` colour
/// channels per pixel) and `sdr` (the base's colour samples at `depth`, as
/// the encoder receives them, described by `profile` — `known` when it is a
/// space PIXL builds), whose white is `white_nits`.
///
/// With `fit` (the master's map) the spec's `gain_min_log2`/`gain_max_log2`
/// are not used: each channel's range is the one its pixels need, its top
/// held to the gain that takes the base's white to the ceiling (Pass 90).
/// A decoded base is at most white, so no code of the map rebuilds past the
/// ceiling, however a lossy codec moved the base or the map; a colour whose
/// base channel lies below white and needs more than that gain is lifted
/// only that far.
#[expect(clippy::too_many_arguments)]
pub(crate) fn make(
    spec: &GainMapEncode,
    master_nits: &[f32],
    sdr: &[u8],
    ch: u8,
    depth: Depth,
    (w, h): (u32, u32),
    white_nits: f32,
    profile: &Profile,
    known: Option<&ColorSpaceRef>,
    fit: Option<Fit>,
    threads: usize,
) -> Result<Made, PixlError> {
    let mut m = metadata_of(spec);
    let c = ch as usize;
    let mch = spec.channels as usize;
    if c == 1 && mch == 3 {
        return Err(PixlError::invalid(
            "encode.gain_map.channels",
            "the base is grey, which takes a one-channel map",
        ));
    }
    // 1. The base as a reader will see it.
    let sdr_lin = cms::to_linear_f32(sdr, ch, depth, profile, known, threads)?;
    // A three-channel map is a ratio in the base's own primaries.
    let into_base = if mch == 3 {
        Some(hdr::invert(&super::base_to_working(profile, known)?))
    } else {
        None
    };
    let luma = if c == 1 {
        [1.0, 0.0, 0.0]
    } else {
        crate::color::pixlrgb::luma()
    };
    let scale = 1.0 / white_nits;
    let pixels = (w as usize) * (h as usize);
    let mut logs = vec![0f32; pixels * mch];
    // 3. The log gain per pixel; the range the pixels need, as a min/max
    //    pair per run (exact whatever the cut).
    let ranges = crate::par::map_runs(&mut logs, mch, threads, |first, run| {
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        // The range a fitted map takes: over the colours the base can hold
        // (no channel below black in its primaries), so a few out-of-gamut
        // pixels do not spread the map's 256 codes over stops nothing needs.
        let (mut fit_lo, mut fit_hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        let base3 = |px: &[f32]| -> [f32; 3] {
            match &into_base {
                Some(mx) => {
                    let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
                    [0, 1, 2].map(|k| (mx[k][0] * r + mx[k][1] * g + mx[k][2] * b) as f32)
                }
                None => [px[0], px[1], px[2]],
            }
        };
        for (i, out) in run.chunks_exact_mut(mch).enumerate() {
            let p = first + i;
            let hdr_px: Vec<f32> = master_nits[p * c..p * c + c]
                .iter()
                .map(|v| v * scale)
                .collect();
            let sdr_px = &sdr_lin[p * c..p * c + c];
            let pairs: [(f32, f32); 3] = if mch == 1 {
                let y = |px: &[f32]| -> f32 {
                    if c == 1 {
                        px[0]
                    } else {
                        luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2]
                    }
                };
                let pair = (y(&hdr_px), y(sdr_px));
                [pair; 3]
            } else {
                let (hb, sb) = (base3(&hdr_px), base3(sdr_px));
                [(hb[0], sb[0]), (hb[1], sb[1]), (hb[2], sb[2])]
            };
            for (k, o) in out.iter_mut().enumerate() {
                let (hv, sv) = pairs[k];
                let num = hv + m.offset_alternate[k];
                let den = sv + m.offset_base[k];
                let log = if num > TINY && den > TINY {
                    (num / den).log2()
                } else if num > TINY {
                    f32::INFINITY
                } else {
                    f32::NEG_INFINITY
                };
                if log.is_finite() {
                    lo[k] = lo[k].min(log);
                    hi[k] = hi[k].max(log);
                    if hv >= 0.0 && sv >= 0.0 {
                        fit_lo[k] = fit_lo[k].min(log);
                        fit_hi[k] = fit_hi[k].max(log);
                    }
                }
                // Resampled below: an infinite gain goes in as its clamp.
                *o = log.clamp(m.min[k] - 64.0, m.max[k] + 64.0);
            }
        }
        (lo, hi, fit_lo, fit_hi)
    });
    let (lo_k, hi_k, fit_lo, fit_hi) = ranges.into_iter().fold(
        (
            [f32::INFINITY; 3],
            [f32::NEG_INFINITY; 3],
            [f32::INFINITY; 3],
            [f32::NEG_INFINITY; 3],
        ),
        |(a, b, c, d), (lo, hi, flo, fhi)| {
            (
                [0, 1, 2].map(|k| a[k].min(lo[k])),
                [0, 1, 2].map(|k| b[k].max(hi[k])),
                [0, 1, 2].map(|k| c[k].min(flo[k])),
                [0, 1, 2].map(|k| d[k].max(fhi[k])),
            )
        },
    );
    let lo = lo_k.iter().fold(f32::INFINITY, |a, &v| a.min(v));
    let hi = hi_k.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
    drop(sdr_lin);
    if fit.is_some() {
        // Each channel's own range (a one-channel map's for all three), a
        // flat one opened by 1/256 stop so the map's 0 and 1 differ.
        for k in 0..3 {
            let j = if mch == 1 { 0 } else { k };
            let (a, b) = match (fit_lo[j].is_finite(), fit_hi[j].is_finite()) {
                (true, true) => (fit_lo[j], fit_hi[j]),
                _ => (0.0, 0.0),
            };
            // The top is held to the gain that takes the base's white to
            // the ceiling: a decoded base is at most white, so no code of
            // the map, however the codec moved it, rebuilds past it.
            let b = match &fit {
                Some(f) => b.min(((f.ceiling + spec.offset_hdr) / (1.0 + spec.offset_sdr)).log2()),
                None => b,
            };
            let a = a.min(b);
            m.min[k] = a;
            m.max[k] = if b - a >= 1.0 / 256.0 {
                b
            } else {
                a + 1.0 / 256.0
            };
        }
    }

    // A fitted map's range leaves out the colours the base cannot hold;
    // their gains, which can lie stops past it (a channel near 0 on one
    // side), are clamped into it before the resample, so they are not
    // averaged into their neighbours. A full-size map is unchanged by it
    // (the encode clamps them all the same); a half-size one read back
    // against the master went from p99 64 ten-bit PQ codes to 25 under the
    // display tone map v1 (`tests/master.rs`).
    if fit.is_some() {
        for px in logs.chunks_exact_mut(mch) {
            for (k, v) in px.iter_mut().enumerate() {
                *v = v.clamp(m.min[k], m.max[k]);
            }
        }
    }

    // 4. To the map's size.
    let s = u32::from(spec.scale);
    let (mw, mh) = (w.div_ceil(s).max(1), h.div_ceil(s).max(1));
    let logs = resize::resize_f32(
        logs,
        w,
        h,
        spec.channels,
        mw,
        mh,
        Resampler::Bilinear,
        threads,
    )?;

    // 5. Placed in the range and rounded once.
    let mut samples = vec![0u8; logs.len()];
    let clamped = crate::par::map_runs(&mut samples, mch, threads, |first, run| {
        let mut n = 0u64;
        for (i, px) in run.chunks_exact_mut(mch).enumerate() {
            for (k, o) in px.iter_mut().enumerate() {
                let (v, hit) = m.encode(k, logs[(first + i) * mch + k]);
                n += u64::from(hit);
                *o = (v * 255.0).round() as u8;
            }
        }
        n
    });
    Ok(Made {
        width: mw,
        height: mh,
        channels: spec.channels,
        samples,
        metadata: m,
        quality: spec.quality,
        measured_min_log2: if lo.is_finite() { lo } else { 0.0 },
        measured_max_log2: if hi.is_finite() { hi } else { 0.0 },
        clamped_samples: clamped.into_iter().sum(),
    })
}

fn bad(detail: impl std::fmt::Display) -> PixlError {
    PixlError::encode("jpeg gain map", detail)
}

const APP1: u8 = 0xE1;
const APP2: u8 = 0xE2;

/// A segment body JPEG can hold: a length field of 16 bits counts itself.
fn segment(marker: u8, body: Vec<u8>) -> Result<JpegSegment, PixlError> {
    if body.len() > 65533 {
        return Err(bad(format!(
            "a {}-byte segment is more than a JPEG marker segment holds",
            body.len()
        )));
    }
    Ok(JpegSegment::new_with_contents(marker, Bytes::from(body)))
}

/// Where to insert after the leading APPn segments whose marker satisfies
/// `after`: past the last one of them (or at the front).
fn after_last(segments: &[JpegSegment], after: impl Fn(&JpegSegment) -> bool) -> usize {
    segments
        .iter()
        .rposition(|s| (0xE0..=0xEF).contains(&s.marker()) && after(s))
        .map_or(0, |i| i + 1)
}

fn write(jpeg: Jpeg) -> Result<Vec<u8>, PixlError> {
    let mut out = Vec::new();
    jpeg.encoder()
        .write_to(&mut out)
        .map_err(|e| PixlError::metadata("jpeg", e))?;
    Ok(out)
}

/// An UltraHDR JPEG: `primary` (the SDR base the JPEG sink wrote) with the
/// container's XMP, an ISO 21496-1 version block and an MPF index, followed
/// by the map as a second JPEG carrying its metadata as ISO 21496-1 and as
/// `hdrgm` XMP. The XMP is written only when the base carries no XMP of its
/// own (`primary_has_xmp`): a second packet would be ambiguous, and the ISO
/// metadata is complete without it. The second value says whether it was.
pub(crate) fn jpeg(
    primary: Vec<u8>,
    made: &Made,
    primary_has_xmp: bool,
    optimize: bool,
) -> Result<(Vec<u8>, bool), PixlError> {
    let with_xmp = !primary_has_xmp;

    // The map image.
    let format = if made.channels == 1 {
        turbojpeg::PixelFormat::GRAY
    } else {
        turbojpeg::PixelFormat::RGB
    };
    let source = turbojpeg::Image {
        pixels: made.samples.as_slice(),
        width: made.width as usize,
        pitch: made.width as usize * made.channels as usize,
        height: made.height as usize,
        format,
    };
    let mut compressor = turbojpeg::Compressor::new().map_err(bad)?;
    compressor.set_quality(made.quality as i32).map_err(bad)?;
    compressor
        .set_subsamp(if made.channels == 1 {
            turbojpeg::Subsamp::Gray
        } else {
            turbojpeg::Subsamp::None
        })
        .map_err(bad)?;
    compressor.set_optimize(optimize).map_err(bad)?;
    let map = compressor.compress_to_vec(source).map_err(bad)?;
    let mut map = Jpeg::from_bytes(Bytes::from(map)).map_err(bad)?;
    let mut added = Vec::new();
    if with_xmp {
        let xmp = xmp::serialize_hdrgm(&made.metadata);
        added.push(segment(
            APP1,
            [metadata::JPEG_XMP_PREFIX, xmp.as_bytes()].concat(),
        )?);
    }
    added.push(segment(APP2, iso::jpeg_map_segment(&made.metadata))?);
    let at = after_last(map.segments(), |s| s.marker() == 0xE0);
    map.segments_mut().splice(at..at, added);
    let map = write(map)?;

    // The primary: XMP after EXIF, then the ISO version block and the MPF
    // index after the last APP2 (the ICC profile), where libultrahdr puts
    // them.
    let mut primary = Jpeg::from_bytes(Bytes::from(primary)).map_err(bad)?;
    if with_xmp {
        let xmp = xmp::serialize_primary(map.len());
        let at = after_last(primary.segments(), |s| {
            s.marker() == 0xE0
                || (s.marker() == APP1 && s.contents().starts_with(metadata::JPEG_EXIF_PREFIX))
        });
        primary.segments_mut().insert(
            at,
            segment(APP1, [metadata::JPEG_XMP_PREFIX, xmp.as_bytes()].concat())?,
        );
    }
    let at = after_last(primary.segments(), |s| s.marker() <= APP2);
    let placeholder = [mpf::SIGNATURE, &[0u8; mpf::SIZE - 4][..]].concat();
    primary.segments_mut().splice(
        at..at,
        [
            segment(APP2, iso::jpeg_primary_segment())?,
            segment(APP2, placeholder)?,
        ],
    );
    let mut primary = write(primary)?;
    // The index's own position is known only now; its size is fixed, so
    // filling it in moves nothing.
    let body_at = mpf::segments(&primary)
        .into_iter()
        .find(|s| s.marker == APP2 && s.body.starts_with(mpf::SIGNATURE))
        .map(|s| s.body_at)
        .ok_or_else(|| bad("the MPF index was not written"))?;
    let size = |n: usize| u32::try_from(n).map_err(|_| bad("the file outgrew 32-bit offsets"));
    let index = mpf::serialize(
        size(primary.len())?,
        size(map.len())?,
        size(body_at + mpf::SIGNATURE.len())?,
    );
    primary[body_at..body_at + mpf::SIZE].copy_from_slice(&index);
    primary.extend_from_slice(&map);
    Ok((primary, with_xmp))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A white grey base under a master at 1, 3, 4 and 1 times its white: the
    /// ratios are those, so over 0..2 stops the codes are log2 / 2 · 255
    /// (log2 3 → 202), and a fitted map with its ceiling at twice white holds
    /// its top at 1 stop.
    #[test]
    fn the_codes_are_the_log_ratios_and_a_ceiling_holds_the_top() {
        let spec = GainMapEncode {
            scale: 1,
            channels: 1,
            quality: 100,
            gamma: 1.0,
            offset_sdr: 0.0,
            offset_hdr: 0.0,
            gain_min_log2: 0.0,
            gain_max_log2: 2.0,
            hdr_capacity_min: 0.0,
            hdr_capacity_max: 2.0,
        };
        let white = 203.0;
        let master = [1.0, 3.0, 4.0, 1.0].map(|k| k * white);
        let profile = cms::grey_profile_for(&ColorSpaceRef::Srgb).unwrap();
        for (fit, codes, top) in [
            (None, [0, 202, 255, 0], 2.0),
            (Some(Fit { ceiling: 2.0 }), [0, 255, 255, 0], 1.0),
        ] {
            let made = make(
                &spec,
                &master,
                &[255; 4],
                1,
                Depth::Eight,
                (4, 1),
                white,
                &profile,
                Some(&ColorSpaceRef::Srgb),
                fit,
                1,
            )
            .unwrap();
            assert_eq!(made.samples, codes);
            assert!((made.metadata.max[0] - top).abs() < 1e-4);
            assert!((made.measured_max_log2 - 2.0).abs() < 1e-4);
        }
    }
}
