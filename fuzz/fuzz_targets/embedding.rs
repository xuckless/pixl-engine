//! A prompt embedding read back from any bytes. What it accepts must
//! write back as the same bytes: the format is exact (`embedding.rs`).

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::PromptEmbedding;

fuzz_target!(|data: &[u8]| {
    if let Ok(embedding) = PromptEmbedding::from_bytes(data.to_vec()) {
        assert_eq!(embedding.to_bytes(), data);
    }
});
