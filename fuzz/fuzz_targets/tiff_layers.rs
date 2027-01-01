//! A multipage TIFF read as a graph of pages (`graph_from_tiff`): the
//! layered reader's page walk and the lowering, rendered once.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::lower::layered_files::graph_from_tiff;
use pixl_engine::graph::nodes::pipeline::SourceColour;
use pixl_engine::{ColourSpaceRef, graph::Uid};
use pixl_engine_fuzz::{LIMITS, render_layers};

fuzz_target!(|data: &[u8]| {
    let made = graph_from_tiff(
        data,
        &SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        },
        Some(&LIMITS),
        Uid(0),
    );
    if let Ok(layers) = made {
        render_layers(layers);
    }
});
