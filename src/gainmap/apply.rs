//! `GainMapMode::Apply`: a base and its map, made into the alternate
//! rendition.
//!
//! 1. The base is taken to the linear working space (PixlRGB) through its
//!    own profile (1.0 = the base's white).
//! 2. The map is resampled to the base's size, bilinearly, on its own values.
//! 3. Per pixel and channel, `(e + offset_base) · 2^(w · lerp(min, max,
//!    v^(1/gamma))) − offset_alternate` ([`super::Metadata::applier`]), with
//!    `w` the weight of the display headroom asked for.
//!
//! A one-channel map with one set of numbers multiplies all three channels by
//! one gain, which is the same in any RGB space with the same white (its
//! offsets are equal per channel), so it is applied in the working space
//! directly. A three-channel map image, or three sets of numbers, is applied
//! in the base's own linear primaries ([`super::base_to_working`]).

use super::read::Found;
use super::{GainMapRead, MapImage};
use crate::color::apply::FloatFrame;
use crate::color::{Cicp, ColourSpaceRef, cms, hdr};
use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;
use crate::request::Resampler;
use crate::resize;

fn refused(detail: impl Into<String>) -> PixlError {
    PixlError::unsupported("gain map", detail.into())
}

/// The alternate rendition of `base` for a display with `headroom_stops`,
/// as a float frame the HDR paths take in unchanged (`Meta::linear_hdr`),
/// described as `signal`.
pub(crate) fn apply(
    base: Image,
    found: &Found,
    map: MapImage,
    headroom_stops: f32,
    signal: &ColourSpaceRef,
    fallback: ColourSpaceRef,
    threads: usize,
) -> Result<(FloatFrame, GainMapRead), PixlError> {
    let m = found.metadata.as_ref().ok_or_else(|| {
        PixlError::metadata(
            "gain map",
            "this Apple gain map states no headroom (no HDRGainMapHeadroom, no MakerNote tags 33/48), so it cannot be applied — read it with GainMapMode::Base",
        )
    })?;
    if m.base_is_hdr() {
        return Err(refused(
            "the base of this file is the HDR rendition and the map takes it down, which PIXL does not apply yet — read it with GainMapMode::Base",
        ));
    }
    let transfer = signal.hdr_transfer().ok_or_else(|| {
        PixlError::invalid(
            "gain_map.signal",
            format!("{} is not Rec2100Pq or Rec2100Hlg", signal.name()),
        )
    })?;
    let resolved = crate::color::resolve(base.meta.icc.as_deref(), base.meta.cicp, fallback);
    if resolved.is_hdr() {
        return Err(refused(format!(
            "the base is {}, and a gain map lifts an SDR base",
            resolved.describe()
        )));
    }
    let ch = resize::colour_channels(base.channels);
    let grey = ch == 1;
    // Item 79: the map is applied on the base's light, read through its own
    // profile, whatever the policy says afterwards.
    cms::check_embedded(&resolved, ch, "source", cms::RETAG)?;
    if grey && m.multichannel {
        return Err(refused("a three-channel gain map over a grey base"));
    }
    let known = match resolved.icc {
        Some(_) => None,
        None => resolved.space.as_ref(),
    };
    let profile = cms::source_profile(&resolved, grey)?;
    // Gains that differ by channel are applied in the base's own primaries:
    // the working space → those, and back, as two matrices.
    let base_matrices = if !grey && (map.channels == 3 || m.multichannel) {
        if !m.use_base_colour_space {
            return Err(refused(
                "this three-channel map applies in the alternate rendition's colour space, which PIXL does not read yet",
            ));
        }
        let back = super::base_to_working(&profile, known)?;
        Some((hdr::invert(&back), back))
    } else {
        None
    };

    // 1. The base in linear light.
    let (colour, alpha) = resize::split_alpha(&base.data, base.channels, base.depth, threads);
    let mut lin = cms::to_linear_f32(&colour, ch, base.depth, &profile, known, threads)?;
    drop(colour);
    let alpha = alpha.map(|a| resize::alpha_to_f32(&a, base.depth, threads));

    // 2. The map at the base's size.
    let (w, h) = (base.width, base.height);
    let mch = map.channels as usize;
    let gains = if (map.width, map.height) == (w, h) {
        map.samples
    } else {
        resize::resize_f32(
            map.samples,
            map.width,
            map.height,
            map.channels,
            w,
            h,
            Resampler::Bilinear,
            threads,
        )?
    };

    // 3. The gain, per pixel.
    let weight = m.weight(headroom_stops);
    let c = ch as usize;
    let mul3 = |m3: &hdr::Mat3, px: &mut [f32]| {
        let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
        for (k, v) in px.iter_mut().enumerate() {
            *v = (m3[k][0] * r + m3[k][1] * g + m3[k][2] * b) as f32;
        }
    };
    let apply = m.applier(weight);
    crate::par::for_each_run(&mut lin, c, threads, |first, run| {
        for (i, px) in run.chunks_exact_mut(c).enumerate() {
            let at = (first + i) * mch;
            if let Some((into, _)) = &base_matrices {
                mul3(into, px);
            }
            for (k, e) in px.iter_mut().enumerate() {
                let v = gains[at + if mch == 1 { 0 } else { k }];
                *e = apply(k, *e, v);
            }
            if let Some((_, back)) = &base_matrices {
                mul3(back, px);
            }
        }
    });

    let meta = Meta {
        exif: base.meta.exif,
        xmp: base.meta.xmp,
        iptc: base.meta.iptc,
        icc: None,
        cicp: Some(Cicp {
            primaries: 9,
            transfer,
            matrix: 0,
            full_range: true,
        }),
        peak_nits: None,
        frame_average_nits: None,
        linear_hdr: true,
        // The frame was made from the base as decoded.
        chroma_siting: base.meta.chroma_siting,
        camera_planes: None,
    };
    let report = GainMapRead {
        kind: found.kind,
        headroom_stops,
        weight,
        alternate_headroom_stops: m.alternate_headroom,
        map_width: map.width,
        map_height: map.height,
        map_channels: map.channels,
    };
    Ok((
        FloatFrame {
            width: w,
            height: h,
            colour_ch: ch,
            colour: lin,
            alpha,
            source_depth: base.depth,
            meta,
        },
        report,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::read::Location;
    use super::super::{Formula, GainMapKind, Metadata};
    use super::*;
    use crate::request::Depth;

    /// A grey sRGB pixel under an RGB map with one set of numbers: the gains
    /// 4, 2 and 1 act on the base's own R, G and B, so the result's luminance
    /// is BT.709's weights over them (both white points are D65).
    #[test]
    fn an_rgb_map_lifts_each_of_the_bases_primaries() {
        let base = Image {
            width: 1,
            height: 1,
            channels: 3,
            depth: Depth::Eight,
            data: vec![128; 3],
            meta: Meta::default(),
        };
        let found = Found {
            kind: GainMapKind::Iso21496,
            metadata: Some(Metadata {
                multichannel: false,
                use_base_colour_space: true,
                base_headroom: 0.0,
                alternate_headroom: 2.0,
                min: [0.0; 3],
                max: [2.0; 3],
                gamma: [1.0; 3],
                offset_base: [0.0; 3],
                offset_alternate: [0.0; 3],
                formula: Formula::Iso21496,
            }),
            location: Location::Jpeg(0..0),
            width: 1,
            height: 1,
            channels: 3,
        };
        let map = MapImage {
            width: 1,
            height: 1,
            channels: 3,
            samples: vec![1.0, 0.5, 0.0],
        };
        let (frame, _) = apply(
            base,
            &found,
            map,
            2.0,
            &ColourSpaceRef::Rec2100Pq,
            ColourSpaceRef::Srgb,
            1,
        )
        .unwrap();
        // IEC 61966-2-1: code 128.
        let x = ((128.0f32 / 255.0 + 0.055) / 1.055).powf(2.4);
        let want = x * (0.2126 * 4.0 + 0.7152 * 2.0 + 0.0722);
        let luma = crate::color::pixlrgb::luma();
        let got: f32 = frame.colour.iter().zip(luma).map(|(v, k)| v * k).sum();
        assert!((got - want).abs() < 2e-3 * want, "{got} vs {want}");
    }
}
