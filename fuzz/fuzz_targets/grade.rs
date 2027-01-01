//! A grade from any JSON (Pass 98) on a small float frame of awkward
//! values: −0, a subnormal, 1e-8, overbright, far overbright and ordinary
//! ones, through the SDR float pass, the master, or a linear working space.
//! The first eight bytes make the frame and the path; the rest is the
//! grade's JSON (`fuzz/grade-seeds/` are the seeds).
//!
//! It asserts what Pass 98 promises: no panic, and either an output whose
//! every sample is a number or a refusal. A refusal is any error but the
//! ones a float frame through `Encode::Pixels` never meets.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{
    convert, ColourPolicy, ConvertRequest, Encode, Grade, InputFormat, MasterFloat, MasterPeak,
    MasterReach, MetadataPolicy, PixelSample, PixlError, RawLook,
};
use pixl_engine_fuzz::{request, LIMITS, THREADS};
use std::io::Cursor;
use tiff::encoder::{colortype, TiffEncoder};

const AWKWARD: [f32; 12] = [
    -0.0, 1e-40, 1e-8, 4.0, 1e4, 0.18, 0.5, 1.0, 0.0, 2.0, 1e-3, 65_000.0,
];

/// A `w × h` RGB float TIFF, each sample one of [`AWKWARD`] picked by a
/// walk the seed sets.
fn frame(w: u32, h: u32, seed: u32) -> Option<Vec<u8>> {
    let mut state = seed | 1;
    let data: Vec<f32> = (0..w * h * 3)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            AWKWARD[state as usize % AWKWARD.len()]
        })
        .collect();
    let mut out = Cursor::new(Vec::new());
    TiffEncoder::new(&mut out)
        .ok()?
        .write_image::<colortype::RGB32Float>(w, h, &data)
        .ok()?;
    Some(out.into_inner())
}

fuzz_target!(|data: &[u8]| {
    let Some((head, json)) = data.split_first_chunk::<8>() else {
        return;
    };
    let Ok(grade) = serde_json::from_str::<Grade>(&String::from_utf8_lossy(json)) else {
        return;
    };
    let (w, h) = (1 + u32::from(head[0] % 32), 1 + u32::from(head[1] % 32));
    let seed = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
    let Some(frame) = frame(w, h, seed) else {
        return;
    };
    let colour = match head[2] % 2 {
        0 => ColourPolicy::Preserve,
        _ => ColourPolicy::Master {
            headroom: head[3] & 1 == 1,
            peak: MasterPeak::Measured,
            ceiling: None,
            reach: MasterReach::Measured,
            look: RawLook::Colorimetric,
            float: MasterFloat::LinearPixlRgb,
            companion: None,
        },
    };
    let result = convert(ConvertRequest {
        grade: Some(grade),
        colour,
        encode: Encode::Pixels {
            sample: PixelSample::F32,
        },
        metadata: MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        },
        threads: THREADS,
        limits: Some(LIMITS),
        ..request(&frame, InputFormat::Tiff)
    });
    match result {
        Ok(report) => {
            let pixl_engine::graph::lower::convert::Written::Bytes(bytes) = report.written else {
                panic!("Sink::Bytes holds the output");
            };
            for c in bytes.chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                assert!(v.is_finite(), "a written sample is {v}");
            }
        }
        Err(
            e @ (PixlError::Encode { .. }
            | PixlError::EncoderUnavailable { .. }
            | PixlError::FormatMismatch { .. }
            | PixlError::Cancelled { .. }
            | PixlError::StaleCache { .. }),
        ) => panic!("{e:?}"),
        Err(_) => {}
    }
});
