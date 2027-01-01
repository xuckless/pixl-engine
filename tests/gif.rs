//! GIF through the public `probe`, `convert` and `suggest_encode`: small files
//! written here and one written by Pillow. The decoder's own cases (disposal,
//! interlace, local tables, LZW) are `src/decode/gif.rs`'s.

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::*;

const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];

/// A one-frame GIF89a over `palette`, `transparent` keyed out. Each index is
/// its own LZW code after a clear, so the codes stay 3 bits.
fn gif(
    (width, height): (u16, u16),
    palette: [[u8; 3]; 4],
    indices: &[u8],
    transparent: Option<u8>,
) -> Vec<u8> {
    let mut out = b"GIF89a".to_vec();
    out.extend(width.to_le_bytes());
    out.extend(height.to_le_bytes());
    out.extend([0x81, 0, 0]);
    out.extend(palette.concat());
    if let Some(index) = transparent {
        out.extend([0x21, 0xF9, 4, 1, 0, 0, index, 0]);
    }
    out.extend([0x2C, 0, 0, 0, 0]);
    out.extend(width.to_le_bytes());
    out.extend(height.to_le_bytes());
    out.extend([0, 2]);
    let codes = indices.iter().flat_map(|&i| [4, i]).chain([5]);
    let (mut block, mut acc, mut held) = (Vec::new(), 0u32, 0u32);
    for code in codes {
        acc |= u32::from(code) << held;
        held += 3;
        while held >= 8 {
            block.push(acc as u8);
            acc >>= 8;
            held -= 8;
        }
    }
    if held > 0 {
        block.push(acc as u8);
    }
    out.push(block.len() as u8);
    out.extend(block);
    out.extend([0, 0x3B]);
    out
}

fn request(input: InputFormat, source: Vec<u8>) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(source),
        sink: Sink::Bytes,
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::preserve_all(),
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        raw: None,
        upscaler: None,
        grade: None,
        dither: Dither::None,
        hdr: None,
        threads: 2,
        limits: None,
        framing: None,
        region: None,
        inspect: None,
        overlays: None,
        enhance: None,
        lens: None,
        retouch: None,
        output_sharpen: None,
        measure: None,
        sdr: None,
        gain_map: None,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    }
}

/// The GIF converted to PNG and read back: its channels and samples.
fn as_png(file: Vec<u8>) -> (usize, Vec<u8>) {
    let report = convert(request(InputFormat::Gif, file)).expect("a GIF converts");
    let Written::Bytes(png) = report.written else {
        panic!("expected bytes")
    };
    let mut reader = png::Decoder::new(std::io::Cursor::new(png))
        .read_info()
        .unwrap();
    let mut data = vec![0u8; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut data).unwrap();
    data.truncate(frame.buffer_size());
    (frame.color_type.samples(), data)
}

fn one_colour() -> Vec<u8> {
    gif((2, 2), [RED, BLUE, RED, BLUE], &[0; 4], None)
}

#[test]
fn a_gif_probes_and_converts() {
    let info = probe(Source::Bytes(one_colour())).unwrap();
    assert_eq!(
        (info.format.as_str(), info.input),
        ("gif", InputFormat::Gif)
    );
    assert_eq!((info.width, info.height, info.channels), (2, 2, 3));
    assert_eq!(info.depth, Depth::Eight);
    assert_eq!(as_png(one_colour()), (3, RED.repeat(4)));
}

#[test]
fn a_transparent_pixel_stays_transparent_black() {
    let file = gif((2, 1), [RED, BLUE, RED, BLUE], &[0, 1], Some(1));
    assert_eq!(probe(Source::Bytes(file.clone())).unwrap().channels, 4);
    assert_eq!(as_png(file), (4, vec![255, 0, 0, 255, 0, 0, 0, 0]));
}

/// Pillow 12.3's output: 16 x 16, an 8-colour palette (index i is (32i,
/// 255-32i, 73i mod 256)), random indices, so the LZW stream crosses several
/// code widths.
#[test]
fn a_pillow_encoded_gif_decodes_across_code_widths() {
    let hex = "4749463837611000100082000000ff0020df4940bf92609fdb807f24a05f6dc03fb6e01fff2c00000000100010004008af000b08300020408002000614346020c080000c031c20f870c00101070b162cc0f1c00183043e0208498020c901050e7074e8f0004a87050c269c985225810102044c2430b06401033803e4b4788080d0832105241438b2614ea53a750a54bab0a0428a000494c4c8f361c89446210a103811004295180f24eccaf0a3c28b04086435c051e9440318113ac44ba0a3418f01fa8e4539a030508b082d02506910e845ba101f171e39e06681ad660f0404003b";
    let file: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
        .collect();
    let (channels, data) = as_png(file);
    assert_eq!((channels, data.len()), (3, 16 * 16 * 3));
    let first_row: [[u8; 3]; 16] = [
        [160, 95, 109],
        [64, 191, 146],
        [192, 63, 182],
        [0, 255, 0],
        [32, 223, 73],
        [32, 223, 73],
        [160, 95, 109],
        [0, 255, 0],
        [96, 159, 219],
        [0, 255, 0],
        [32, 223, 73],
        [192, 63, 182],
        [192, 63, 182],
        [32, 223, 73],
        [96, 159, 219],
        [32, 223, 73],
    ];
    assert_eq!(&data[..48], &first_row.concat()[..]);
    let last_row: [[u8; 3]; 16] = [
        [64, 191, 146],
        [192, 63, 182],
        [96, 159, 219],
        [96, 159, 219],
        [0, 255, 0],
        [128, 127, 36],
        [96, 159, 219],
        [128, 127, 36],
        [96, 159, 219],
        [160, 95, 109],
        [128, 127, 36],
        [192, 63, 182],
        [64, 191, 146],
        [0, 255, 0],
        [160, 95, 109],
        [224, 31, 255],
    ];
    assert_eq!(&data[data.len() - 48..], &last_row.concat()[..]);
}

#[test]
fn suggest_encode_refuses_gif_naming_png() {
    let info = probe(Source::Bytes(one_colour())).unwrap();
    let e = suggest_encode(info, 2).unwrap_err();
    assert!(
        matches!(&e, PixlError::Unsupported { detail, .. } if detail.contains("Encode::Png")),
        "{e:?}"
    );
}

#[test]
fn a_gif_declared_as_png_is_a_format_mismatch() {
    let e = convert(request(InputFormat::Png, one_colour())).unwrap_err();
    assert!(matches!(e, PixlError::FormatMismatch { .. }), "{e:?}");
}
