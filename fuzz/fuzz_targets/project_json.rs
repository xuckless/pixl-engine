//! A host's project JSON: the serde readers of the graph and of the builders
//! a project may hold (`Graph`, `Document`, `Comp`, `Timeline`, `Grade`).
//! Nothing is lowered or rendered: an untrusted project cannot name a file to
//! read or a size to allocate. Every refusal is a correct answer.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::Graph;
use pixl_engine::{Comp, Document, Grade, Timeline};

fuzz_target!(|data: &[u8]| {
    let _ = serde_json::from_slice::<Graph>(data);
    let _ = serde_json::from_slice::<Document>(data);
    let _ = serde_json::from_slice::<Comp>(data);
    let _ = serde_json::from_slice::<Timeline>(data);
    let _ = serde_json::from_slice::<Grade>(data);
});
