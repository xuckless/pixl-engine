//! `PromptSegment`: `segment_prompt` on the embedding an
//! `ImageAnalysis::PromptEmbedding` (or the caller, through a
//! `Measurement`) made — a box and clicks, candidate masks back
//! (`PromptSegmentReport`). The request is the call's own, its `threads`
//! included; its embedding is port `embedding`, its sessions
//! `Resources::model_sessions` and its cancel token the render's (none of
//! the three is part of the payload).

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::image_analysis::measured;
use crate::ai::embedding::PromptEmbedding;
use crate::ai::session::serving;
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// One decode of the embedding on port `embedding`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PromptSegment {
    /// The prompts and the segmenter that decodes them.
    pub request: crate::ai::prompt::PromptSegmentRequest,
}

impl Op for PromptSegment {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "embedding",
            ValueType::Measurement,
            Arity::Required,
        )]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn exact(&self) -> bool {
        false
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let embedding = match inputs.one(0) {
            Some(Value::Measurement(m)) => Arc::clone(m).downcast::<PromptEmbedding>().ok(),
            Some(_) | None => None,
        }
        .ok_or_else(|| {
            PixlError::invalid(
                "inputs",
                "port embedding takes the PromptEmbedding an ImageAnalysis::PromptEmbedding made",
            )
        })?;
        let mut r = self.request.clone();
        r.embedding = Some(embedding);
        r.sessions = serving(
            &cx.plan.resources.model_sessions,
            &[&self.request.decoder.model],
        );
        r.cancel = cx.cancel.token();
        Ok(measured(crate::ai::prompt::segment_prompt(r)?))
    }
}
