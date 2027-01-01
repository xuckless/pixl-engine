//! One raw photo to a JPEG, every field of the request stated: the sample in
//! docs/guide/using-it.md. `cargo run --example convert -- in.CR2 out.jpg`

use pixl_engine::*;

fn main() -> Result<(), PixlError> {
    let mut paths = std::env::args().skip(1);
    let (Some(input), Some(output)) = (paths.next(), paths.next()) else {
        eprintln!("convert <raw file> <jpeg to write>");
        std::process::exit(2);
    };
    let report = convert(ConvertRequest {
        source: Source::Path(input), // or Source::Bytes(..)
        sink: Sink::Path(output),    // or Sink::Bytes
        input: InputFormat::Raw,
        resize: Resize::None, // Exact { width, height } | Scale { factor }
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: None,
        },
        encode: Encode::Jpeg {
            quality: 92,
            subsampling: Subsampling::Yuv420,
            optimize: true,
            gain_map: None,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::ConvertTo {
            to: ColourSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: true,
            gamut: ConvertGamut::Clip,
        },
        raw: Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: RawResolution::Full,
            colour: CameraColour::Container,
            dng_opcodes: DngOpcodes::APPLY,
        }),
        decode_reduce: None,
        upscaler: None,
        grade: None, // layers, masks, curves, LUTs
        dither: Dither::None,
        hdr: None,
        sdr: None,      // an HDR master rendered for an SDR display
        gain_map: None, // which picture of a gain-map file
        threads: 8,     // yours; the output is identical at any count
        limits: None,
        framing: None, // orientation, perspective, straighten, crop
        region: None,  // only a rectangle, for a 1:1 view
        inspect: None, // a mask's coverage instead of the picture
        overlays: None,
        enhance: None,        // better pixels before the grade
        lens: None,           // your numbers
        retouch: None,        // clone, heal, red eye
        output_sharpen: None, // for the output's size
        measure: None,
        cancel: None, // Some(CancelToken::new()) to stop it from elsewhere
        sessions: Vec::new(),
    })?;
    for node in &report.render.nodes {
        println!("{} {} µs", node.kind, node.micros);
    }
    Ok(())
}
