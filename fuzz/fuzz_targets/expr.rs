//! An expression through the graph's evaluator (`graph::curve::eval_expr`):
//! the tokenizer, precedence-climbing parser and evaluator, with no
//! variables and a fixed time and seed.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::graph::curve::eval_expr;
use pixl_engine::Time;

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data);
    let _ = eval_expr(&text, 0, Time::ZERO, Vec::new(), "expr");
});
