//! The ONNX half of a `ModelRef`, for a suite whose models are all files.
#![allow(dead_code)]

use pixl_engine::{ModelRef, OnnxModel};

pub fn onnx(model: &ModelRef) -> &OnnxModel {
    match model {
        ModelRef::Onnx(m) => m,
        ModelRef::Client { id, .. } => panic!("`{id}` is a client's model, not a file"),
    }
}

pub fn onnx_mut(model: &mut ModelRef) -> &mut OnnxModel {
    match model {
        ModelRef::Onnx(m) => m,
        ModelRef::Client { id, .. } => panic!("`{id}` is a client's model, not a file"),
    }
}
