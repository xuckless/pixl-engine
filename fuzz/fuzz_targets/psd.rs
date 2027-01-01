//! A PSD or PSB read both ways: converted flat (the layer composite), and
//! as a graph of layers (`graph_from_psd`) rendered once. Every refusal is a
//! correct answer to a damaged file.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::lower::layered_files::graph_from_psd;
use pixl_engine::graph::nodes::pipeline::SourceColour;
use pixl_engine::{ColourSpaceRef, InputFormat, graph::Uid};
use pixl_engine_fuzz::{LIMITS, probe_and_convert, render_layers};

fuzz_target!(|data: &[u8]| {
    probe_and_convert(data, InputFormat::Psd);
    let space = ColourSpaceRef::Srgb;
    let made = graph_from_psd(
        data,
        &SourceColour::Stated {
            space: space.clone(),
        },
        &space,
        Some(&LIMITS),
        Uid(0),
    );
    if let Ok(layers) = made {
        render_layers(layers);
    }
});
