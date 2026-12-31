//! A RAW decoded and developed from any bytes: LibRaw's `unpack` (or PIXL's
//! DNG reader) and every step after it through `convert`. The input's length
//! picks the mode, so a seed keeps its bytes: the half-size develop (the
//! cheapest full decode), Scene at half size, or the embedded preview.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{
    convert, CameraColour, Depth, DngCrop, DngOpcodes, Encode, Highlights, InputFormat,
    PixelSpec, RawMode, RawResolution, RawWhiteBalance, SceneDemosaic, TiffCompression,
};

fuzz_target!(|data: &[u8]| {
    let mode = match data.len() % 3 {
        0 => RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Cell,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        },
        1 => RawMode::Scene {
            white_balance: RawWhiteBalance::AsShot,
            highlights: Highlights::InpaintOpposed,
            crop: DngCrop::Best,
            denoise: None,
            mosaic_denoise: None,
            demosaic: SceneDemosaic::Classic,
            resolution: RawResolution::Cell,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        },
        _ => RawMode::EmbeddedPreview,
    };
    let scene = matches!(&mode, RawMode::Scene { .. });
    let mut request = pixl_engine_fuzz::request(data, InputFormat::Raw);
    request.raw = Some(mode);
    if scene {
        request.pixel = PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        };
        request.encode = Encode::Tiff {
            compression: TiffCompression::None,
        };
    }
    let _ = convert(request);
});
