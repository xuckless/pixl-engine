//! Inpainting models: a picture and a hole in, the hole filled out.
//!
//! An inpainter takes two tensors — the image and a one-channel mask saying
//! which pixels to fill — and answers the image with the hole filled. PIXL
//! shows it a crop around the hole (see `RetouchStep::Remove`), on the grid
//! the caller describes exactly as `segment`'s is described, and keeps only
//! the hole of its answer. Every choice is the caller's: the model and how
//! it runs, its colour space, both tensors, the values that mean "fill" and
//! "keep" (models disagree about which is 1), the grid and the kernel that
//! takes the crop onto it and the answer back.

use super::segment::{SegmentFit, SegmentSize};
use super::{ModelRef, ModelSpace, TensorElement, TensorLayout, TensorSpec};
use crate::error::PixlError;
use crate::request::Resampler;

/// An inpainting model, described.
///
/// The crop is moved into `model_space` (`Srgb`; `PixlRgb`
/// is refused by `model_space`; clipped into `0..=1` and counted),
/// resized onto the grid `size` and `fit` describe with `resampler` (clipped
/// again), a letterbox filled, and packed through `input`'s mean and std; a
/// grey picture is shown as three equal channels. The mask marks a grid
/// pixel `hole` when any pixel of the crop it covers is in the hole, `keep`
/// otherwise (the letterbox included). The answer's `output` is read back
/// through its mean and std, cut to the content, resized back to the crop
/// with `resampler` and clamped into `0..=1` (counted).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InpainterRef {
    /// The model file and where it runs.
    pub model: ModelRef,
    /// The encoding the crop is moved into: `Srgb`.
    pub model_space: ModelSpace,
    /// The image tensor: three colour channels.
    pub input: TensorSpec,
    /// The mask tensor: one channel.
    pub mask: MaskTensor,
    /// The answer: three colour channels on the grid.
    pub output: TensorSpec,
    /// The grid the crop is shown on (`Fixed` for a fixed-shape export such
    /// as LaMa's 512 × 512).
    pub size: SegmentSize,
    /// How the crop is placed on the grid.
    pub fit: SegmentFit,
    /// The kernel that takes the crop onto the grid and the answer back.
    /// `Resampler::Ai` is refused.
    pub resampler: Resampler,
}

/// The mask tensor: which values mean what.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskTensor {
    /// The tensor's name in the graph.
    pub name: String,
    /// Where its one channel sits (`[1, 1, H, W]` or `[1, H, W, 1]`).
    pub layout: TensorLayout,
    /// The mask tensor's element type.
    pub element: TensorElement,
    /// The value that marks a pixel to fill (LaMa: 1).
    pub hole: f32,
    /// The value that marks a pixel to keep (LaMa: 0). Must differ from
    /// `hole`: a mask polarity is stated, never assumed.
    pub keep: f32,
}

impl InpainterRef {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.model.validate(&format!("{field}.model"))?;
        self.model_space
            .encoded_only(&format!("{field}.model_space"), "an inpainter")?;
        self.input.validate(&format!("{field}.input"))?;
        self.output.validate(&format!("{field}.output"))?;
        if self.mask.name.is_empty() || self.mask.name == self.input.name {
            return Err(PixlError::invalid(
                &format!("{field}.mask.name"),
                "must name the model's mask input, which is not its image input",
            ));
        }
        for (name, v) in [("hole", self.mask.hole), ("keep", self.mask.keep)] {
            if !v.is_finite() {
                return Err(PixlError::invalid(
                    &format!("{field}.mask.{name}"),
                    format!("must be finite, got {v}"),
                ));
            }
        }
        if self.mask.hole == self.mask.keep {
            return Err(PixlError::invalid(
                &format!("{field}.mask.keep"),
                format!(
                    "is the same value as hole ({}); name the value the model reads as a pixel to fill and the one it reads as a pixel to keep",
                    self.mask.hole
                ),
            ));
        }
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                &format!("{field}.resampler"),
                "the crop is taken onto the model's grid with a kernel — name one",
            ));
        }
        super::grid::validate(self.size, self.fit, field)
    }

    /// The model's space, named for a report.
    pub(crate) fn space_name(&self) -> &'static str {
        match self.model_space {
            ModelSpace::Srgb => "sRGB, 0–1",
            // Refused by `validate`.
            ModelSpace::PixlRgb { .. } => "linear PixlRGB through a curve, −1–1",
        }
    }
}

pub(crate) use model::Inpainter;

mod model {
    use super::*;
    use crate::ai::port::{Tensor, TensorInfo};
    use crate::ai::runtime::{element_of, names, read_one, stage};
    use crate::ai::session::{Held, Loaded, Sessions, acquire};
    use crate::ai::{pack, unpack};

    /// An inpainting model, checked against its description and ready to
    /// run — on a session built for it, or on a caller's, held until it is
    /// dropped.
    pub(crate) struct Inpainter<'a> {
        session: Held<'a>,
        spec: InpainterRef,
        pub loaded: Loaded,
    }

    /// Where a layout puts the channel axis and the two spatial ones.
    fn axes(layout: TensorLayout) -> (usize, (usize, usize)) {
        match layout {
            TensorLayout::Nchw => (1, (2, 3)),
            TensorLayout::Nhwc => (3, (1, 2)),
        }
    }

    impl<'a> Inpainter<'a> {
        /// Build the session (or take the caller's from `sessions`) and
        /// check the graph against `spec`: exactly
        /// two inputs, the image and the mask by their names; the image a
        /// batch of one, rank 4, three channels on its layout's axis; the
        /// mask the same with one; both of the declared element types and
        /// the same spatial size, which is the grid when fixed; the named
        /// output of the declared element type. `field` names the model in
        /// every refusal. `cancel` stops the session's build between its
        /// steps and a wait for a caller's session.
        pub(crate) fn load(
            spec: &InpainterRef,
            field: &str,
            sessions: Sessions<'a>,
            cancel: crate::cancel::Cancel,
        ) -> Result<Self, PixlError> {
            let (session, loaded) = acquire(
                &spec.model,
                sessions,
                &format!("{field}.model"),
                (cancel, "retouch"),
            )?;
            crate::ai::runtime::check_pinned_space(
                &session,
                &spec.model_space,
                &format!("{field}.model_space"),
            )?;
            let inputs = session.inputs();
            let find = |name: &String, what: &str| {
                inputs.iter().find(|i| i.name == *name).ok_or_else(|| {
                    PixlError::invalid(
                        &format!("{field}.{what}.name"),
                        format!(
                            "the model has no input `{name}`; its inputs are {}",
                            names(inputs)
                        ),
                    )
                })
            };
            let image = find(&spec.input.name, "input")?;
            let mask = find(&spec.mask.name, "mask")?;
            let others: Vec<String> = inputs
                .iter()
                .map(|i| &i.name)
                .filter(|n| **n != spec.input.name && **n != spec.mask.name)
                .map(|n| format!("`{n}`"))
                .collect();
            if !others.is_empty() {
                return Err(PixlError::invalid(
                    &format!("{field}.model"),
                    format!(
                        "an inpainter takes an image and a mask, and this model also takes {}",
                        others.join(", ")
                    ),
                ));
            }
            let check = |t: &TensorInfo,
                         what: &str,
                         element: TensorElement,
                         layout: TensorLayout,
                         channels: i64|
             -> Result<(i64, i64), PixlError> {
                let declared = &t.element;
                if *declared != element_of(element) {
                    return Err(PixlError::invalid(
                        &format!("{field}.{what}.element"),
                        format!("`{}` is {declared:?} in the model, not {element:?}", t.name),
                    ));
                }
                let dims = t.dims();
                if dims.len() != 4 || !matches!(dims[0], 1 | -1) {
                    return Err(stage(
                        "inspect-model",
                        format!(
                            "`{}` is shaped {dims:?}; an inpainter takes a batch of one, rank 4",
                            t.name
                        ),
                    ));
                }
                let (c, (h, w)) = axes(layout);
                let (other, _) = axes(match layout {
                    TensorLayout::Nchw => TensorLayout::Nhwc,
                    TensorLayout::Nhwc => TensorLayout::Nchw,
                });
                if dims[c] != channels && dims[c] != -1 {
                    let why = if dims[other] == channels {
                        format!("its {channels} channel(s) are where {layout:?} does not put them")
                    } else {
                        format!(
                            "it has {} channels on {layout:?}'s channel axis, not {channels}",
                            dims[c]
                        )
                    };
                    return Err(PixlError::invalid(
                        &format!("{field}.{what}.layout"),
                        format!("`{}` is shaped {dims:?}: {why}", t.name),
                    ));
                }
                Ok((dims[h], dims[w]))
            };
            let image_hw = check(image, "input", spec.input.element, spec.input.layout, 3)?;
            let mask_hw = check(mask, "mask", spec.mask.element, spec.mask.layout, 1)?;
            if image_hw != mask_hw {
                return Err(stage(
                    "inspect-model",
                    format!(
                        "the image is {:?} and the mask {:?} spatially; an inpainter takes them the same size",
                        image_hw, mask_hw
                    ),
                ));
            }
            match (spec.size, image_hw) {
                (_, (-1, -1)) => {}
                (SegmentSize::Fixed { width, height }, (h, w))
                    if h == height as i64 && w == width as i64 => {}
                (SegmentSize::Fixed { width, height }, (h, w)) if h > 0 && w > 0 => {
                    return Err(PixlError::invalid(
                        &format!("{field}.size"),
                        format!("the model takes {w}×{h}, not the {width}×{height} stated"),
                    ));
                }
                (SegmentSize::LongestSide { .. }, (h, w)) if h > 0 && w > 0 => {
                    return Err(PixlError::invalid(
                        &format!("{field}.size"),
                        format!(
                            "the model's input is fixed at {w}×{h}; describe it with SegmentSize::Fixed {{ width: {w}, height: {h} }}"
                        ),
                    ));
                }
                (_, (h, w)) => {
                    return Err(stage(
                        "inspect-model",
                        format!(
                            "the model's spatial dimensions are {h}×{w}, neither fixed nor dynamic in both"
                        ),
                    ));
                }
            }
            let outputs = session.outputs();
            let Some(out) = outputs.iter().find(|o| o.name == spec.output.name) else {
                return Err(PixlError::invalid(
                    &format!("{field}.output.name"),
                    format!(
                        "the model has no output `{}`; its outputs are {}",
                        spec.output.name,
                        names(outputs)
                    ),
                ));
            };
            let declared = &out.element;
            if *declared != element_of(spec.output.element) {
                return Err(PixlError::invalid(
                    &format!("{field}.output.element"),
                    format!(
                        "`{}` is {declared:?} in the model, not {:?}",
                        spec.output.name, spec.output.element
                    ),
                ));
            }
            Ok(Inpainter {
                session,
                spec: spec.clone(),
                loaded,
            })
        }

        /// Run once: `rgb` (interleaved, `0..=1`, `w × h`) and which pixels
        /// are the hole. Returns the answer as interleaved `0..=1` RGB of
        /// the same size and how many samples were clamped into range. The
        /// run goes through [`read_one`]: `cancel` stops it
        /// mid-run (`Cancelled { stage: "retouch" }`).
        pub(crate) fn run(
            &mut self,
            rgb: &[f32],
            hole: &[bool],
            w: usize,
            h: usize,
            cancel: crate::cancel::Cancel,
        ) -> Result<(Vec<f32>, u64), PixlError> {
            let image = pack(rgb, w, h, &self.spec.input, &[]);
            let shape = |layout: TensorLayout, c: usize| match layout {
                TensorLayout::Nchw => vec![1usize, c, h, w],
                TensorLayout::Nhwc => vec![1usize, h, w, c],
            };
            let m = &self.spec.mask;
            let mask: Vec<f32> = hole
                .iter()
                .map(|&x| if x { m.hole } else { m.keep })
                .collect();
            let feed = vec![
                Tensor::floats(
                    &self.spec.input.name,
                    shape(self.spec.input.layout, 3),
                    image,
                    self.spec.input.element,
                ),
                Tensor::floats(&m.name, shape(m.layout, 1), mask, m.element),
            ];
            let name = &self.spec.output.name;
            let (dims, data) = read_one(&mut self.session, feed, name, (cancel, "retouch"))?;
            let (c, (hy, wx)) = axes(self.spec.output.layout);
            if dims.len() != 4
                || dims[0] != 1
                || dims[c] != 3
                || dims[hy] != h as i64
                || dims[wx] != w as i64
            {
                return Err(stage(
                    "run",
                    format!(
                        "the model's output `{name}` is shaped {dims:?}; expected one 3-channel {w}×{h} image laid out {:?}",
                        self.spec.output.layout
                    ),
                ));
            }
            if data.len() != w * h * 3 {
                return Err(stage(
                    "run",
                    "the output tensor is shorter than its shape claims",
                ));
            }
            Ok(unpack(&data, w, h, &self.spec.output, (0.0, 1.0)))
        }
    }
}
