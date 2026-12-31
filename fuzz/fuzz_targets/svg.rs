//! An SVG source through `import_svg`: the XML reader, the subset lowering
//! and its skip list. The font table is empty and an unmapped family is
//! listed as skipped, so no font bytes are needed.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{
    import_svg, Resampler, Source, SvgFonts, SvgImportRequest, graph::Uid, UnknownFamily,
};
use pixl_engine_fuzz::{LIMITS, THREADS};

fuzz_target!(|data: &[u8]| {
    let _ = import_svg(
        SvgImportRequest {
            source: Source::Bytes(data.to_vec()),
            threads: THREADS,
            limits: Some(LIMITS),
            cancel: None,
            resampler: Resampler::Bilinear,
            fonts: SvgFonts {
                families: Vec::new(),
                unknown: UnknownFamily::ListInSkipped,
            },
        },
        Uid(0),
    );
});
