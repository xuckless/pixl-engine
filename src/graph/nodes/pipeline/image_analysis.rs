//! `ImageAnalysis`: one of PIXL's measurements and suggestions run on the
//! graph's image — `segment`, a prompt segmenter's embedding, `faces`,
//! `suggest_upright`, `suggest_lateral_ca`, `suggest_heal_source`, and the
//! culling measures (`focus`, `motion blur`, `look-alike`) — its
//! report (or the embedding) the node's `Measurement`. The image is the
//! frame each call would read off a file once decoded, oriented and
//! through the lens: whole, at the canvas origin and SDR (refused by
//! `inputs` otherwise, as the file calls refuse an HDR source). A model's
//! session comes from `Resources::model_sessions`, which are every node's: one
//! none of this node's models matches is another's. The render's cancel
//! token and limits are the call's. A developed RAW's camera planes ride on
//! the image (`ImagePlanes::Camera`), which `LateralCa` with
//! `ChannelPlanes::Camera` reads. An embedding feeds `PromptSegment`.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::image_in;
use crate::ai::segment::Segmenter;
use crate::ai::session::serving;
use crate::analysis_frame::LinearFrame;
use crate::analyze::cull::{self, Luma};
use crate::error::PixlError;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// Which analysis, with the fields its call takes past its source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ImageAnalysisKind {
    /// `segment`'s planes (`SegmentReport`).
    Segment(crate::ai::segment::SegmentFrame),
    /// `prompt_embedding`'s embedding (`PromptEmbedding`), recorded as
    /// unturned: the image is already the frame it describes.
    PromptEmbedding {
        /// The caller's image encoder model.
        encoder: crate::ai::prompt::PromptEncoder,
        /// Also keep what a guided mask upsample needs.
        guide: bool,
    },
    /// `faces`'s report (`FaceReport`).
    Faces(crate::ai::faces::FacesFrame),
    /// `suggest_upright`'s report (`UprightReport`).
    Upright {
        /// Which angles are solved for.
        mode: crate::upright::UprightMode,
        /// The lens's focal length as a fraction of the frame's diagonal, `0.05..=20.0`.
        focal: f32,
    },
    /// `suggest_lateral_ca`'s report (`LateralCaReport`).
    LateralCa {
        /// The centre and radius unit the fit is stated in.
        geometry: crate::lens::LensGeometry,
        /// The lateral CA model to fit.
        model: crate::lateral_ca::LateralCaFit,
        /// Whose red and blue are measured.
        planes: crate::lens::ChannelPlanes,
    },
    /// `suggest_heal_source`'s report (`HealSourceReport`).
    HealSource {
        /// The spot that needs a source.
        shape: crate::retouch::SpotShape,
        /// The spot's feather.
        feather: crate::color::mask::Feather,
        /// The spot's edge refine; `None` leaves the shape as it is.
        refine: Option<crate::color::mask::Refine>,
        /// What candidates are compared on.
        score: crate::retouch::suggest::HealSourceScore,
    },
    /// How sharp the picture is (`FocusReport`).
    Focus {
        /// The band measured: two Gaussian sigmas in pixels, `0 < fine <
        /// coarse <= 100`.
        band: [f32; 2],
    },
    /// Which way and how far the picture moved (`MotionBlurReport`).
    MotionBlur {
        /// The longest motion looked for, `2..=500` pixels.
        max_length: u32,
    },
    /// The picture's look-alike hash (`LookAlikeReport`).
    LookAlike,
}

/// One analysis of the image on port `image`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ImageAnalysis {
    /// Which measurement runs, with its settings.
    pub analysis: ImageAnalysisKind,
}

/// A report as a graph value.
pub(crate) fn measured<T: Send + Sync + 'static>(report: T) -> Value {
    Value::Measurement(Arc::new(report))
}

impl Op for ImageAnalysis {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    // The rest are checked by the call each one makes.
    fn validate(&self) -> Result<(), PixlError> {
        match &self.analysis {
            ImageAnalysisKind::Focus { band } => cull::check_band(*band),
            ImageAnalysisKind::MotionBlur { max_length } => cull::check_length(*max_length),
            ImageAnalysisKind::Segment(_)
            | ImageAnalysisKind::PromptEmbedding { .. }
            | ImageAnalysisKind::Faces(_)
            | ImageAnalysisKind::Upright { .. }
            | ImageAnalysisKind::LateralCa { .. }
            | ImageAnalysisKind::HealSource { .. }
            | ImageAnalysisKind::LookAlike => Ok(()),
        }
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
        let img = image_in(inputs, 0, cx)?;
        let threads = cx.threads.workers();
        let sessions = &cx.plan.resources.model_sessions;
        let what = match &self.analysis {
            ImageAnalysisKind::Segment(_) => "segment",
            ImageAnalysisKind::PromptEmbedding { .. } => "a prompt embedding",
            ImageAnalysisKind::Faces(_) => "faces",
            ImageAnalysisKind::Upright { .. } => "upright",
            ImageAnalysisKind::LateralCa { .. } => "lateral ca",
            ImageAnalysisKind::HealSource { .. } => "heal source",
            ImageAnalysisKind::Focus { .. } => "focus",
            ImageAnalysisKind::MotionBlur { .. } => "motion blur",
            ImageAnalysisKind::LookAlike => "a look-alike hash",
        };
        let frame = LinearFrame::of_image(img, what)?;
        Ok(match &self.analysis {
            ImageAnalysisKind::Segment(on) => {
                let Segmenter::Classes(s) = &on.segmenter;
                let sessions = &serving(sessions, &[&s.model]);
                on.validate(sessions)?;
                measured(crate::ai::segment::segment_frame(
                    frame,
                    on.clone(),
                    threads,
                    cx.limits,
                    sessions,
                    cx.cancel,
                )?)
            }
            ImageAnalysisKind::PromptEmbedding { encoder, guide } => {
                let sessions = &serving(sessions, &[&encoder.model]);
                measured(crate::ai::prompt::embed_frame(
                    frame,
                    crate::framing::Orientation::Normal,
                    encoder,
                    *guide,
                    threads,
                    cx.limits,
                    sessions,
                    cx.cancel,
                )?)
            }
            ImageAnalysisKind::Faces(on) => {
                let uses = on.model_uses();
                let models: Vec<_> = uses.iter().map(|(m, _)| *m).collect();
                let sessions = &serving(sessions, &models);
                on.validate(sessions)?;
                measured(crate::ai::faces::faces_frame(
                    frame,
                    on.clone(),
                    threads,
                    cx.limits,
                    sessions,
                    cx.cancel,
                )?)
            }
            ImageAnalysisKind::Upright { mode, focal } => {
                measured(crate::upright::upright_of(&frame, *mode, *focal, threads)?)
            }
            ImageAnalysisKind::LateralCa {
                geometry,
                model,
                planes,
            } => measured(crate::lateral_ca::lateral_ca_of(
                &frame, *geometry, *model, *planes, threads,
            )?),
            ImageAnalysisKind::HealSource {
                shape,
                feather,
                refine,
                score,
            } => measured(crate::retouch::suggest::heal_source_of(
                &frame,
                shape,
                feather,
                refine.as_ref(),
                *score,
                threads,
            )?),
            ImageAnalysisKind::Focus { band } => {
                measured(cull::focus(&Luma::of(&frame, threads)?, *band, threads)?)
            }
            ImageAnalysisKind::MotionBlur { max_length } => measured(cull::motion(
                &Luma::of(&frame, threads)?,
                *max_length,
                threads,
            )?),
            ImageAnalysisKind::LookAlike => {
                measured(cull::look_alike(&Luma::of(&frame, threads)?))
            }
        })
    }
}
