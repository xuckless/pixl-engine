//! `AudioUnit`: a unit of the real-time audio runtime (`pixl_audio::Unit`):
//! instruments, effects, feedback, the host's plug-ins. It is authored here,
//! in the shared graph, with its edges, curves and `Edit`s, and it runs
//! there: `graph::audio::compile` makes a program of it, which a host plays
//! live or `Runtime::bounce` renders to a file. A unit remembers what it
//! heard, so a block made by itself would not be the block of the whole; a
//! `render` that reaches one is refused by `kind`.

use pixl_audio::Unit;
use pixl_audio::unit::PortEdges;

use crate::error::PixlError;
use crate::graph::audio::refused;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

fn elsewhere(unit: &Unit) -> PixlError {
    PixlError::invalid(
        "kind",
        format!(
            "{} keeps state from block to block and runs in the audio runtime: compile the graph with graph::audio::compile and bounce it, then give the sound to an AudioSource",
            unit.name()
        ),
    )
}

impl Op for Unit {
    fn ports(&self) -> Vec<PortSpec> {
        Unit::ports(self)
            .iter()
            .map(|p| {
                let arity = match p.edges {
                    PortEdges::One => Arity::Required,
                    PortEdges::AtMostOne => Arity::Optional,
                    PortEdges::Any => Arity::Variadic,
                };
                PortSpec::new(p.name, ValueType::Audio, arity)
            })
            .collect()
    }

    fn output(&self) -> ValueType {
        ValueType::Audio
    }

    fn validate(&self) -> Result<(), PixlError> {
        Unit::validate(self).map_err(refused)
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Err(elsewhere(self))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Err(elsewhere(self))
    }
}
