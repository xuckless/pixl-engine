//! `Encode::Pixels`: the samples themselves, and no container.
//!
//! Interleaved, rows packed, little-endian whatever the host: a display
//! surface on the other side of a binding reads a fixed layout. The colour
//! description travels in `ConvertReport::pixels`, which is why the request
//! must keep it (`metadata.icc`) and write to `Sink::Bytes`.

use crate::error::PixlError;
use crate::image::Image;
use crate::request::{Depth, PixelSample};

const ENCODER: &str = "pixels";

/// The samples, little-endian, packed. Each sample converts on its own, so
/// the bytes are the same at any `threads` (Pass 124, P5: the conversion runs
/// in runs; an F16 refusal still names the first bad sample in index order).
pub fn encode(img: &Image, sample: PixelSample, threads: usize) -> Result<Vec<u8>, PixlError> {
    super::ensure_complete(img, ENCODER)?;
    if img.depth != sample.depth() {
        return Err(PixlError::invalid(
            "encode.sample",
            format!(
                "{sample:?} is stored from a {:?} buffer, and this one is {:?} — set pixel.depth to {:?}, or name the sample that matches",
                sample.depth(),
                img.depth,
                sample.depth()
            ),
        ));
    }
    let n = img.width as usize * img.height as usize * img.channels as usize;
    let data = &img.data[..n * img.depth.bytes()];
    if let (PixelSample::U8, Depth::Eight) = (sample, img.depth) {
        return Ok(data.to_vec());
    }
    let (inb, outb) = (img.depth.bytes(), sample.bytes());
    let mut out = vec![0u8; n * outb];
    // Each run converts its samples, `first` the index of its first; an F16
    // run stops at its first sample past half's range and says which.
    let bad = crate::par::map_runs(&mut out, outb, threads, |first, run| {
        let src = &data[first * inb..first * inb + run.len() / outb * inb];
        match (sample, img.depth) {
            (PixelSample::U16, Depth::Sixteen) => {
                for (o, c) in run
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<2>().0)
                {
                    o.copy_from_slice(&u16::from_ne_bytes([c[0], c[1]]).to_le_bytes());
                }
                None
            }
            (PixelSample::F32, Depth::F32) => {
                for (o, c) in run
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0)
                {
                    o.copy_from_slice(&f32::from_ne_bytes([c[0], c[1], c[2], c[3]]).to_le_bytes());
                }
                None
            }
            (PixelSample::F16, Depth::F32) => {
                for (k, (o, c)) in run
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(src.as_chunks::<4>().0)
                    .enumerate()
                {
                    let v = f32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                    // Pass 98 C25: past half's largest number it would be
                    // written as infinity, a number the picture did not hold.
                    if v.is_nan() || v.abs() > f32::from(half::f16::MAX) {
                        return Some((first + k, v));
                    }
                    o.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
                }
                None
            }
            // `sample.depth()` was checked equal to the buffer's above, and
            // U8 returned; nothing else reaches here.
            _ => Some((usize::MAX, f32::NAN)),
        }
    });
    // Runs come back in order: the first `Some` is the lowest index.
    if let Some((i, v)) = bad.into_iter().flatten().next() {
        if i == usize::MAX {
            return Err(PixlError::encode(
                ENCODER,
                "the sample and the buffer disagree",
            ));
        }
        let ch = img.channels.max(1) as usize;
        let w = img.width.max(1) as usize;
        return Err(PixlError::invalid(
            "encode.sample",
            format!(
                "the sample at pixel ({}, {}) channel {} is {v}, beyond F16's ±65504 — name F32",
                (i / ch) % w,
                (i / ch) / w,
                i % ch
            ),
        ));
    }
    Ok(out)
}

/// [`encode`], taking the samples of an image nothing reads after: where they
/// lie as they are written, they are handed over, not copied.
pub(crate) fn encode_owned(
    img: &mut Image,
    sample: PixelSample,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    let as_written = match (sample, img.depth) {
        (PixelSample::U8, Depth::Eight) => true,
        (PixelSample::U16, Depth::Sixteen) | (PixelSample::F32, Depth::F32) => {
            cfg!(target_endian = "little")
        }
        (
            PixelSample::U8 | PixelSample::U16 | PixelSample::F16 | PixelSample::F32,
            Depth::Eight | Depth::Sixteen | Depth::F32,
        ) => false,
    };
    if !as_written {
        return encode(img, sample, threads);
    }
    super::ensure_complete(img, ENCODER)?;
    let n = img.width as usize * img.height as usize * img.channels as usize;
    let mut data = std::mem::take(&mut img.data);
    data.truncate(n * sample.bytes());
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::Meta;

    fn image(depth: Depth, data: Vec<u8>) -> Image {
        Image {
            width: 2,
            height: 1,
            channels: 1,
            depth,
            data,
            meta: Meta::default(),
        }
    }

    #[test]
    fn every_sample_is_little_endian_and_packed() {
        let u16s = image(
            Depth::Sixteen,
            [0x0102u16, 0xA0B0]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        );
        assert_eq!(
            encode(&u16s, PixelSample::U16, 1).unwrap(),
            vec![0x02, 0x01, 0xB0, 0xA0]
        );
        let floats = image(
            Depth::F32,
            [1.5f32, -2.0]
                .iter()
                .flat_map(|v| v.to_ne_bytes())
                .collect(),
        );
        let f32s = encode(&floats, PixelSample::F32, 1).unwrap();
        assert_eq!(&f32s[..4], &1.5f32.to_le_bytes());
        let f16s = encode(&floats, PixelSample::F16, 1).unwrap();
        assert_eq!(
            f16s,
            [
                half::f16::from_f32(1.5).to_le_bytes(),
                half::f16::from_f32(-2.0).to_le_bytes()
            ]
            .concat()
        );
        assert!(matches!(
            encode(&floats, PixelSample::U8, 1),
            Err(PixlError::InvalidRequest { field, .. }) if field == "encode.sample"
        ));
    }

    /// A 160 × 128 RGB frame (61 440 samples: several runs at 7 threads),
    /// index-seeded, as `depth`.
    fn frame(depth: Depth, f: impl Fn(usize) -> f32) -> Image {
        let n = 160 * 128 * 3;
        let data = match depth {
            Depth::Sixteen => (0..n)
                .flat_map(|i| ((f(i).abs() * 65535.0) as u16).to_ne_bytes())
                .collect(),
            _ => (0..n).flat_map(|i| f(i).to_ne_bytes()).collect(),
        };
        Image {
            width: 160,
            height: 128,
            channels: 3,
            depth,
            data,
            meta: Meta::default(),
        }
    }

    fn seeded(i: usize) -> f32 {
        let x = (i as u32).wrapping_mul(0x9E37_79B9).rotate_left(13);
        4.0 * (x as f32 / u32::MAX as f32) - 1.5
    }

    /// Pass 124 (P5): the same bytes at 1 thread and at 7, every sample.
    #[test]
    fn the_samples_are_the_same_at_any_thread_count() {
        for (depth, sample) in [
            (Depth::Sixteen, PixelSample::U16),
            (Depth::F32, PixelSample::F32),
            (Depth::F32, PixelSample::F16),
        ] {
            let img = frame(depth, seeded);
            let one = encode(&img, sample, 1).unwrap();
            assert_eq!(one.len(), 160 * 128 * 3 * sample.bytes());
            assert!(encode(&img, sample, 7).unwrap() == one, "{sample:?}");
        }
    }

    /// Pass 124 (P5): with two samples past F16's range in different runs,
    /// the refusal names the first in index order at any thread count.
    #[test]
    fn an_f16_refusal_names_the_first_bad_sample_at_any_thread_count() {
        // Sample 40 000 is pixel (53, 83) channel 1, 9 000 is (120, 18)
        // channel 0: at 7 threads, runs of 8 778 samples, runs 4 and 1.
        let img = frame(Depth::F32, |i| match i {
            40_000 => 1e6,
            9_000 => f32::NAN,
            _ => seeded(i),
        });
        let message = |threads| match encode(&img, PixelSample::F16, threads) {
            Err(PixlError::InvalidRequest { field, detail }) => {
                assert_eq!(field, "encode.sample");
                detail
            }
            other => panic!("{other:?}"),
        };
        let one = message(1);
        assert!(one.contains("pixel (120, 18) channel 0"), "{one}");
        assert_eq!(message(7), one);
    }
}
