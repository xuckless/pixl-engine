//! A Lottie animation read as a graph (`graph_from_lottie`): its keys, shapes,
//! compositions and embedded pictures. No pixels are rendered.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::lower::lottie::{graph_from_lottie, LottieFonts, LottieImportRequest};
use pixl_engine::{graph::Uid, Resampler, Source, UnknownFamily};
use pixl_engine_fuzz::LIMITS;

fuzz_target!(|data: &[u8]| {
    let _ = graph_from_lottie(
        LottieImportRequest {
            source: Source::Bytes(data.to_vec()),
            resampler: Resampler::Bilinear,
            pictures: Vec::new(),
            fonts: LottieFonts {
                rows: Vec::new(),
                unknown: UnknownFamily::ListInSkipped,
            },
            limits: Some(LIMITS),
            cancel: None,
        },
        Uid(0),
    );
});
