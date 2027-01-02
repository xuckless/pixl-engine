//! A PDF or PDF-compatible AI file through `graph_from_pdf`: the pure-Rust
//! cross-reference and object parser, the content-stream reader and the
//! lowering of one page. DeviceCMYK paints are listed as skipped.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::lower::pdf::{
    graph_from_pdf, DeviceCmyk, PageBox, PageSelection, PdfAnnotations, PdfImportRequest, PdfLayers,
};
use pixl_engine::{Resampler, Source, graph::Uid};
use pixl_engine_fuzz::{LIMITS, THREADS};

fuzz_target!(|data: &[u8]| {
    // An encrypted seed opens with the empty password; another takes none.
    let sealed = data.windows(8).any(|w| w == b"/Encrypt");
    let _ = graph_from_pdf(
        PdfImportRequest {
            source: Source::Bytes(data.to_vec()),
            password: sealed.then(String::new),
            layers: PdfLayers::FileDefault,
            threads: THREADS,
            limits: Some(LIMITS),
            cancel: None,
            pixels_per_point: 1.0,
            page_box: PageBox::Crop,
            pages: PageSelection::All,
            cmyk: DeviceCmyk::ListInSkipped,
            resampler: Resampler::Bilinear,
            overprint: pixl_engine::graph::lower::pdf::PdfOverprint::Multiply,
            max_paint_operations: 10_000,
            annotations: PdfAnnotations::Draw,
            cmaps: Default::default(),
            fonts: Default::default(),
        },
        Uid(0),
    );
});
