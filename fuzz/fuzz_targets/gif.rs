//! A GIF read as a graph of frames (`graph_from_gif`): the LZW decoder and
//! its disposal, then the lowering. No pixels are rendered.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::lower::layered_files::graph_from_gif;
use pixl_engine::graph::nodes::pipeline::SourceColour;
use pixl_engine::{ColourSpaceRef, Time, graph::Uid};
use pixl_engine_fuzz::LIMITS;

fuzz_target!(|data: &[u8]| {
    let Some(zero_delay) = Time::new(1, 10) else {
        return;
    };
    let _ = graph_from_gif(
        data,
        &SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        },
        zero_delay,
        Some(&LIMITS),
        Uid(0),
    );
});
