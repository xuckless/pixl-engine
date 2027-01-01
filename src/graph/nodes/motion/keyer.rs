//! `Keyer`: the full keyer stack (`keying::keyer`: base key, dominance alpha
//! cut, scaled despill, edge erosion, light wrap, matched grain) once, as an
//! image: the despilled colour with the matte as its alpha. The matte alone
//! is that image through `AlphaToPlane`; the stack runs once whichever is
//! wanted. The picture is linear PixlRGB; the key colour and tolerances are in
//! its units. The grain is keyed by the pixel's index in the whole picture
//! and the edge cleanup reads neighbours, so the node asks its whole input.
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::nodes::effects::rgba_samples;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::keying::{KeyerOutput, KeyerParams, LightWrap, keyer};

/// Every stated choice of the keyer (see `keying::KeyerParams`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct KeyerSettings {
    /// The colour removed, RGB in the input's units (linear PixlRGB).
    pub key_colour: [f32; 3],
    /// At least 0.
    pub tolerance: f32,
    /// Above 0.
    pub softness: f32,
    /// 0..=1.
    pub spill_suppression: f32,
    /// 0..=1; 0 is no edge erosion.
    pub edge_cleanup: f32,
    /// `(background colour, strength 0..=1)` or none.
    pub light_wrap: Option<([f32; 3], f32)>,
    /// At least 0; 0 adds no grain.
    pub grain_sigma: f32,
    /// Keys the grain; the same seed gives the same grain.
    pub seed: u32,
}

impl KeyerSettings {
    /// The stack's parameters, as `keying` takes them.
    pub(crate) fn params(&self) -> KeyerParams {
        KeyerParams {
            key_colour: self.key_colour,
            tolerance: self.tolerance,
            softness: self.softness,
            spill_suppression: self.spill_suppression,
            edge_cleanup: self.edge_cleanup,
            light_wrap: self.light_wrap.map(|(background, strength)| LightWrap {
                background,
                strength,
            }),
            grain_sigma: self.grain_sigma,
            seed: self.seed,
        }
    }

    fn run(
        &self,
        img: &ImageValue,
        threads: usize,
        cancel: crate::cancel::Cancel<'_>,
    ) -> Result<KeyerOutput, PixlError> {
        keyer(
            &rgba_samples(img)?,
            img.rect.width,
            img.rect.height,
            &self.params(),
            threads,
            cancel,
        )
        .map_err(renamed)
    }
}

/// A refusal by `keying`'s field, by the payload's.
fn renamed(e: PixlError) -> PixlError {
    match e {
        PixlError::InvalidRequest { field, detail } => {
            PixlError::invalid(field.trim_start_matches("params."), detail)
        }
        o => o,
    }
}

/// The keyed picture: despilled colour, the matte as its alpha.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Keyer {
    /// Every stated choice of the stack.
    pub settings: KeyerSettings,
}

impl Op for Keyer {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        self.settings.params().check().map_err(renamed)
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(rect)) = (inputs.image(0), cx.rect) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        let o = self.settings.run(img, cx.threads.workers(), cx.cancel)?;
        let whole = Arc::new(ImageValue::new(
            img.rect,
            3,
            Pixels::Cpu(o.rgb),
            Some(Pixels::Cpu(o.alpha)),
            img.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&whole, rect)?))
    }
}
