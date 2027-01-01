//! Little CMS on any ICC profile, both ways: as the profile a small TIFF
//! carries (into sRGB, RGB and grey), and as the destination of a conversion
//! (`ColourSpaceRef::Icc`).

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{
    convert, ColourPolicy, ColourSpaceRef, ConvertRequest, InputFormat, RenderingIntent,
};
use pixl_engine_fuzz::{request, tiff_rgb8};

fuzz_target!(|data: &[u8]| {
    let intents = [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ];
    let pick = data.first().copied().unwrap_or(0) as usize;
    let intent = intents[pick % intents.len()];
    let bpc = pick & 4 != 0;
    // The profile as the source's: a 4 × 3 RGB ramp carrying it.
    let rgb: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 29 % 256) as u8).collect();
    if let Some(file) = tiff_rgb8(4, 3, &rgb, Some(data)) {
        let _ = convert(ConvertRequest {
            colour: ColourPolicy::ConvertTo {
                to: ColourSpaceRef::Srgb,
                intent,
                black_point_compensation: bpc,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
            ..request(&file, InputFormat::Tiff)
        });
    }
    // The profile as the destination, over a small untagged RGB TIFF.
    let untagged: Vec<u8> = (0..4 * 3 * 3).map(|i| (i * 19 % 256) as u8).collect();
    if let Some(file) = tiff_rgb8(4, 3, &untagged, None) {
        let _ = convert(ConvertRequest {
            colour: ColourPolicy::ConvertTo {
                to: ColourSpaceRef::Icc(data.to_vec()),
                intent,
                black_point_compensation: bpc,
                gamut: pixl_engine::ConvertGamut::Clip,
            },
            ..request(&file, InputFormat::Tiff)
        });
    }
});
