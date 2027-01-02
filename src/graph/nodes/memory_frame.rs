//! `MemoryFrameRead`: a decoder's frame (`Resources::files[key]`, described by
//! the node) as linear PixlRGB. `EncodeFrame`: a picture as an encoder's
//! frame. The layouts and the arithmetic are [`crate::frame`]'s.

use std::borrow::Cow;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::pipeline::encode_file::{OutputSignal, code_way, egress};
use super::pipeline::{asked, cut_to, image_in, stated_colour};
use super::pixel_source::{PixelAlpha, PixelSource, raise};
use crate::color::apply::samples_to_f32;
use crate::error::PixlError;
use crate::frame::{Encoded, FrameLayout, FrameSample, MemoryFrame, write_codes};
use crate::graph::{
    Arity, Brings, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Resources, Stated, Value,
    ValueType,
};
use crate::limits::Cap;
use crate::request::{Depth, Dither};

/// A decoder's frame, its memory described.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MemoryFrameRead {
    /// The frame's bytes in `Resources::files`.
    pub key: String,
    /// How the bytes are laid out and what their colour is.
    pub frame: MemoryFrame,
}

/// `bytes` as the picture `frame` says they are, as much of it as is asked.
pub(crate) fn memory_value(
    frame: &MemoryFrame,
    bytes: &[u8],
    field: &str,
    cx: &mut EvalCx,
) -> Result<Value, PixlError> {
    frame.colour.validate(&format!("{field}.colour"))?;
    frame.validate(field, Some(bytes.len() as u64))?;
    Cap::new(cx.limits, &cx.field).check(u64::from(frame.width), u64::from(frame.height))?;
    let window = asked((frame.width, frame.height), cx)?;
    let (pixels, range) = frame.read(bytes, window, &cx.threads);
    let described = PixelSource {
        key: String::new(),
        colour: frame.colour.clone(),
        range,
        alpha: frame.layout.alpha(),
    };
    described.enter(Cow::Owned(pixels), window, cx)
}

/// What a frame described as `frame` states of its picture before its bytes
/// are read: opaque over the node's extent, where the layout has no alpha.
/// `None` where it has, and where the description or the limits would refuse
/// it. Its `planes` only say where the bytes lie.
pub(crate) fn frame_states(frame: &MemoryFrame, cx: &PlanCx) -> Option<Stated> {
    if frame.layout.alpha() != PixelAlpha::None {
        return None;
    }
    frame.colour.validate("colour").ok()?;
    frame.validate("frame", None).ok()?;
    Cap::new(cx.limits, "frame")
        .check(u64::from(frame.width), u64::from(frame.height))
        .ok()?;
    let unpacking = frame.unpacking();
    let (source, headroom) = frame.colour.entry();
    let mut colour = stated_colour(
        &source,
        &Default::default(),
        unpacking.channels,
        !unpacking.integers,
    )?;
    raise(&mut colour, headroom);
    Some(Stated {
        channels: unpacking.channels,
        colour,
        opaque: cx.extent?,
    })
}

impl MemoryFrameRead {
    fn bytes<'a>(&self, res: &'a Resources) -> Result<&'a Arc<Vec<u8>>, PixlError> {
        res.files.get(&self.key).ok_or_else(|| {
            PixlError::invalid(
                "key",
                format!("no bytes {:?} in the request's resources", self.key),
            )
        })
    }
}

impl Op for MemoryFrameRead {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.frame.colour.validate("frame.colour")?;
        self.frame.validate("frame", None)
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Rect::new(0, 0, self.frame.width, self.frame.height)))
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        let bytes = self.bytes(cx.plan.resources)?;
        memory_value(&self.frame, bytes, "frame", cx)
    }

    fn states(&self, cx: &PlanCx, _inputs: &[Option<Stated>]) -> Option<Stated> {
        frame_states(&self.frame, cx)
    }

    fn brings(&self) -> Brings {
        Brings::Whole
    }
}

/// A picture as an encoder's frame: its planes one after another
/// ([`FrameLayout::packed`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EncodeFrame {
    /// How the encoder's frame is laid out.
    pub layout: FrameLayout,
    /// The space of the RGB values, YUV's before the matrix. State the same
    /// to the encoder.
    pub signal: OutputSignal,
    /// Before the one rounding, on colour.
    pub dither: Dither,
}

const IMAGE: usize = 0;

impl Op for EncodeFrame {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Encoded
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.layout.validate("layout")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(IMAGE))
    }

    fn reach(&self, out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = &cut_to(image_in(inputs, IMAGE, cx)?, cx)?;
        let alpha = img.alpha.as_ref().map(|a| a.cpu()).transpose()?;
        let (width, height) = (img.rect.width, img.rect.height);
        let names = ("signal", "layout");
        // An interleaved 8-bit frame with no dither is written in one step
        // where the signal allows it: the same bytes as the two below.
        let coded = if let FrameLayout::Rgb {
            order,
            sample: FrameSample::U8,
            range,
            alpha: kind,
        } = self.layout
            && self.dither == Dither::None
        {
            code_way(img, &self.signal, range, names)?.map(|to| (to, (order, kind)))
        } else {
            None
        };
        let (bytes, light) = if let Some((to, shape)) = coded {
            let rgb = img.rgb.cpu()?;
            cx.checks
                .pixels(&cx.field, None, rgb, 3, None, (width, height), &cx.threads)?;
            self.layout.validate("layout")?;
            let bytes = write_codes(&to, (width, height), rgb, alpha, shape, &cx.threads);
            (bytes, String::new())
        } else {
            let (colour, meta) = egress(
                img,
                &self.signal,
                Depth::F32,
                Dither::None,
                None,
                names,
                cx,
            )?;
            let colour = samples_to_f32(&colour, Depth::F32, cx.threads.workers());
            let bytes = Encoded {
                width,
                height,
                channels: usize::from(img.channels),
                colour: &colour,
                alpha,
            }
            .write(&self.layout, self.dither, &cx.threads)?;
            let light = match (meta.peak_nits, meta.frame_average_nits) {
                (Some(peak), Some(average)) => {
                    format!(", MaxCLL {peak} cd/m², MaxFALL {average} cd/m²")
                }
                _ => String::new(),
            };
            (bytes, light)
        };
        cx.detail = Some(format!(
            "a {width}×{height} frame, {} bytes{light}",
            bytes.len()
        ));
        Ok(Value::Encoded(Arc::new(bytes)))
    }
}
