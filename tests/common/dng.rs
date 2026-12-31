//! A sensor made to order: a CFA DNG of a synthetic scene, for the suites
//! that develop one.
#![allow(dead_code)] // each suite takes the parts it needs

use std::io::Cursor;
use tiff::encoder::{Rational as TiffRational, SRational, TiffEncoder};
use tiff::tags::Tag;

pub const RGGB: [u8; 4] = [0, 1, 1, 2];
pub const XTRANS: [u8; 36] = [
    1, 1, 0, 1, 1, 2, //
    1, 1, 2, 1, 1, 0, //
    2, 0, 1, 0, 2, 1, //
    1, 1, 2, 1, 1, 0, //
    1, 1, 0, 1, 1, 2, //
    0, 2, 1, 2, 0, 1, //
];

pub fn shifted(tile: &[u8], side: usize, x: usize, y: usize) -> Vec<u8> {
    (0..side * side)
        .map(|i| tile[((i / side + y) % side) * side + (i % side + x) % side])
        .collect()
}

pub const XYZ_TO_CAMERA: [f64; 9] = [
    0.6446, -0.0366, -0.0864, -0.4436, 1.2204, 0.2513, -0.0952, 0.2496, 0.6348,
];

/// A CFA DNG of `scene` (camera RGB, 1.0 = the white level; above it the
/// photosite clips), black 0, white 65535, as-shot neutral (1, 1, 1), turned
/// as EXIF's `orientation` says.
pub fn dng(
    side: usize,
    cfa: &[u8],
    orientation: u16,
    width: usize,
    height: usize,
    scene: impl Fn(usize, usize) -> [f64; 3],
) -> Vec<u8> {
    let mut raw = vec![0u16; width * height];
    for row in 0..height {
        for col in 0..width {
            let c = cfa[(row % side) * side + col % side] as usize;
            raw[row * width + col] =
                (scene(row, col)[c] * 65535.0).round().clamp(0.0, 65535.0) as u16;
        }
    }
    let mut out = Cursor::new(Vec::new());
    let mut tiff = TiffEncoder::new(&mut out).unwrap();
    let mut dir = tiff.image_directory().unwrap();
    let offset = dir.write_data(raw.as_slice()).unwrap() as u32;
    let tag = Tag::from_u16_exhaustive;
    dir.write_tag(Tag::NewSubfileType, 0u32).unwrap();
    dir.write_tag(Tag::ImageWidth, width as u32).unwrap();
    dir.write_tag(Tag::ImageLength, height as u32).unwrap();
    dir.write_tag(Tag::BitsPerSample, 16u16).unwrap();
    dir.write_tag(Tag::Compression, 1u16).unwrap();
    dir.write_tag(Tag::PhotometricInterpretation, 32803u16)
        .unwrap();
    dir.write_tag(Tag::Orientation, orientation).unwrap();
    dir.write_tag(Tag::Make, "PIXL").unwrap();
    dir.write_tag(Tag::Model, "Synthetic").unwrap();
    dir.write_tag(Tag::StripOffsets, offset).unwrap();
    dir.write_tag(Tag::SamplesPerPixel, 1u16).unwrap();
    dir.write_tag(Tag::RowsPerStrip, height as u32).unwrap();
    dir.write_tag(Tag::StripByteCounts, (raw.len() * 2) as u32)
        .unwrap();
    dir.write_tag(Tag::PlanarConfiguration, 1u16).unwrap();
    let s = side as u16;
    dir.write_tag(tag(33421), &[s, s][..]).unwrap();
    dir.write_tag(tag(33422), cfa).unwrap();
    dir.write_tag(tag(50706), &[1u8, 4, 0, 0][..]).unwrap();
    dir.write_tag(tag(50707), &[1u8, 1, 0, 0][..]).unwrap();
    dir.write_tag(tag(50708), "PIXL Synthetic").unwrap();
    dir.write_tag(tag(50710), &[0u8, 1, 2][..]).unwrap();
    dir.write_tag(tag(50711), 1u16).unwrap();
    dir.write_tag(tag(50713), &[1u16, 1][..]).unwrap();
    dir.write_tag(tag(50714), &[0u16][..]).unwrap();
    dir.write_tag(tag(50717), 65535u16).unwrap();
    let matrix: Vec<SRational> = XYZ_TO_CAMERA
        .iter()
        .map(|&v| SRational {
            n: (v * 10000.0).round() as i32,
            d: 10000,
        })
        .collect();
    dir.write_tag(tag(50721), matrix.as_slice()).unwrap();
    let one = || TiffRational { n: 1, d: 1 };
    dir.write_tag(tag(50728), &[one(), one(), one()][..])
        .unwrap();
    dir.write_tag(tag(50778), 21u16).unwrap();
    dir.finish().unwrap();
    out.into_inner()
}
