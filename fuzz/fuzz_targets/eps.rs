//! An EPS file's preview through `graph_from_eps`: the DOS binary header and
//! its TIFF, and the `%%BeginPreview` bitmap. No PostScript is interpreted.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::lower::eps::graph_from_eps;
use pixl_engine::graph::nodes::pipeline::SourceColour;
use pixl_engine::{graph::Uid, ColourSpaceRef};
use pixl_engine_fuzz::LIMITS;

fuzz_target!(|data: &[u8]| {
    let _ = graph_from_eps(
        data,
        &SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        },
        Some(&LIMITS),
        Uid(0),
    );
});
