//! `MosaicDenoise`: a RAW's learned mosaic denoiser as a Mosaic → Mosaic
//! step, before any develop. The mosaic comes out in linear reference
//! values (`(v − black) / (white − black)`, floats, levels black 0 and
//! white 1, as OpcodeList2 leaves a DNG), the area a develop reads
//! (`DngCrop`'s, whatever the resolution) denoised in place: a develop of
//! it is `RawMode::Scene { mosaic_denoise }`'s to the bit, for the scale
//! of a value at levels 0 and 1 is the value. The denoiser runs before the
//! white balance, where the noise is still the sensor's, so no white
//! balance is stated: none is read. A non-Bayer filter is refused by
//! `denoise`. The node's report line is the `MosaicDenoiseReport`.
//!
//! Not nodes of their own, and why: the **defect repair** runs inside the
//! banded mosaic step after the white balance, its threshold in balanced
//! units (a separate pass before it would repair other photosites), and
//! **OpcodeList1/2** run inside the DNG reader — List1 on the values as
//! stored, before the LinearizationTable, possibly trimming the frame —
//! which the `Mosaic` (already linearised) cannot hand back; `RawDecode`'s
//! `dng_opcodes` chooses each list.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::{
    Arity, EvalCx, Inputs, MosaicValue, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::raw::sensor::SampleData;

/// One mosaic denoise of the mosaic on port `mosaic`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MosaicDenoise {
    /// The model and where the frame's noise comes from, as
    /// `RawMode::Scene::mosaic_denoise`.
    pub denoise: crate::raw::mosaic_denoise::MosaicDenoise,
}

impl Op for MosaicDenoise {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("mosaic", ValueType::Mosaic, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Mosaic
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.denoise.validate("denoise")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn exact(&self) -> bool {
        false
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(Value::Mosaic(m)) = inputs.one(0) else {
            return Err(PixlError::invariant(&cx.field, "no mosaic to denoise"));
        };
        let crate::raw::sensor::Layout::Cfa(cfa) = &m.sensor.layout else {
            return Err(PixlError::invalid(
                "denoise",
                "the sensor has no colour filter array, and the mosaic denoiser takes Bayer planes",
            ));
        };
        let mut sensor = (*m.sensor).clone();
        crate::dng::read::normalise(&mut sensor, cx.threads.workers());
        let area = crate::raw_scene::areas(&sensor, m.frame.crop).0;
        let mut mosaic = crate::raw_scene::scale(&sensor, area, true, cx.threads.workers());
        let report = crate::raw::mosaic_denoise::run(
            &self.denoise,
            &mut mosaic,
            area.width,
            area.height,
            &cfa.shifted(area.x, area.y),
            m.sensor.noise_profile.as_deref(),
            crate::ai::session::Sessions::of(&cx.plan.resources.model_sessions),
            cx.cancel,
        )
        .map_err(|e| super::renamed(e, "raw.mosaic_denoise", "denoise"))?;
        let stride = sensor.samples.stride;
        let SampleData::F32(data) = &mut sensor.samples.data else {
            return Err(PixlError::invariant(
                &cx.field,
                "a normalised mosaic holds floats",
            ));
        };
        for (row, line) in mosaic.chunks_exact(area.width).enumerate() {
            let at = (area.y + row) * stride + area.x;
            data[at..at + area.width].copy_from_slice(line);
        }
        cx.detail = Some(format!("{report:?}"));
        Ok(Value::Mosaic(Arc::new(MosaicValue {
            sensor: Arc::new(sensor),
            ..(**m).clone()
        })))
    }
}
