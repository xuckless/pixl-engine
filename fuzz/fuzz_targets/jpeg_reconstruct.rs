//! A JPEG through `JpegReconstruct`: PIXL's marker walk over the whole
//! stream, libjpeg-turbo's coefficient callback and the solver on what
//! they read. A few iterations: the solver's arithmetic is not the target.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{
    convert, probe, ChromaUpsample, ConvertRequest, EnhanceStep, InputFormat, JpegReconstruct,
    Source, Subsampling,
};

fuzz_target!(|data: &[u8]| {
    // The file decides whether chroma is subsampled; probe says, and a file
    // probe cannot read is tried both ways.
    let subsampled = match probe(Source::Bytes(data.to_vec())) {
        Ok(info) => match info.jpeg.and_then(|j| j.subsampling) {
            Some(Subsampling::Yuv422 | Subsampling::Yuv420) => vec![true],
            Some(_) => vec![false],
            None => vec![true, false],
        },
        Err(_) => vec![true, false],
    };
    for (i, sub) in subsampled.into_iter().enumerate() {
        let chroma = sub.then_some(if i == 0 {
            ChromaUpsample::Triangle
        } else {
            ChromaUpsample::LumaGuided {
                radius: 2,
                epsilon: 1e-3,
            }
        });
        let _ = convert(ConvertRequest {
            enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
                iterations: 2,
                second_order: 0.5,
                fidelity: 500.0,
                chroma,
            })]),
            ..pixl_engine_fuzz::request(data, InputFormat::Jpeg)
        });
    }
});
