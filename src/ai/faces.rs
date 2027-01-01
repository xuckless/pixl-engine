//! `faces()`: faces found, their landmarks, outlines and blendshapes.
//!
//! A face detector answers with things, not pixels: a box, a score and five
//! keypoints per face. `faces` shows it the frame (or a region of it) exactly
//! as the request describes — decoded, oriented, lens-corrected, moved into
//! the model's space and fitted into its square grid — decodes its answer as
//! OpenCV's `FaceDetectorYN` does, and, when asked, reads each face's
//! landmarks from a crop turned level by the eyes, the face's outlines from
//! those landmarks and its blendshape scores from a subset of them.
//!
//! Nothing about a face is decided here. "Eyes closed" is a threshold on a
//! blendshape score and belongs to the caller; so do the detection score and
//! the overlap at which two boxes are one face. **Small faces are the
//! caller's to find:** the detector sees the frame fitted into its grid, and
//! the smallest face it finds reliably was measured at 1/8 of the shown
//! rectangle's longer side . A caller after smaller
//! faces asks again with `region` on the part of the frame that holds them;
//! the engine never tiles on its own judgement.
//!
//! The arithmetic is fixed and written once from the published decoders:
//!
//! * YuNet's decode and non-maximum suppression are OpenCV 4.x's
//!   `face_detect.cpp` and `dnn/src/nms.inl.hpp` (Apache-2.0), read and
//!   transcribed, not linked: the same faces in the same order, to float
//!   rounding (Pass 95e bar 2: 6.1e-5 px on OpenCV's own network outputs).
//! * The landmark crop is MediaPipe's rule
//!   (`face_detection_front_detection_to_roi.pbtxt`): the box squared on its
//!   longer side, scaled by `crop_scale`, turned so keypoint 0 → keypoint 1
//!   is level, sampled bilinearly with zeros outside the frame.
//! * The outline index lists and the blendshape subset and names are
//!   MediaPipe's (`face_mesh_connections.py`, `face_blendshapes_graph.cc` at
//!   `f6988c4`; Copyright The MediaPipe Authors, Apache-2.0).
//!
//! **Sidedness (item 78):** a `left_*` outline is the **subject's** left —
//! on the image's right of a face looking at the camera — as Face Mesh names
//! it (measured, Pass 95e). YuNet's keypoint 0 is the image-left eye. The
//! blendshapes keep ARKit's names (`eyeBlinkLeft`); which eye each means was
//! not measured and is stated as unverified.

use super::segment::GridRect;
use super::{ModelRan, ModelRef, ModelSpace};
use crate::color::mask::Polygon;
use crate::error::PixlError;
use crate::framing::Region;
use crate::request::Resampler;

/// The face detector, described.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FaceDetector {
    /// The detector's file and where it runs.
    pub model: ModelRef,
    /// How its outputs are decoded.
    pub decoder: FaceDecoder,
    /// The space the frame is shown in; the landmark crops are read in it
    /// too, so with `ModelSpace::PixlRgb` here `landmarks` is refused (a
    /// landmarker states no curve).
    pub model_space: ModelSpace,
    /// The side of the graph's square input, a multiple of 32 in
    /// `32..=4096`. Checked against the graph when its session is built
    /// (`detector.grid`): YuNet 2023mar takes 640. The frame (or region) is
    /// fitted inside it, its aspect kept, at the top-left, the rest black.
    pub grid: u32,
    /// The kernel that fits the frame into the grid. `Ai` is refused.
    pub resampler: Resampler,
    /// The least score a face is kept at, `0..=1` (OpenCV's
    /// `score_threshold`).
    pub score: f32,
    /// Two boxes overlapping by more than this (intersection over union of
    /// their whole-pixel boxes, `0..=1`) are one face (OpenCV's
    /// `nms_threshold`).
    pub nms_iou: f32,
    /// At most this many candidates enter suppression, highest scores first
    /// (OpenCV's `top_k`), at least 1.
    pub top_k: u32,
    /// At most this many faces are reported (and read for landmarks), in the
    /// order suppression leaves them; at least 1.
    pub max_faces: u32,
}

/// How a detector's outputs are laid out and decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum FaceDecoder {
    /// YuNet as OpenCV Zoo's 2023 export lays it out: one input, BGR
    /// `0..=255` NCHW with no mean or scale (`blobFromImage`'s defaults), and
    /// twelve outputs `cls_s`, `obj_s`, `bbox_s`, `kps_s` at strides 8, 16 and
    /// 32, decoded as OpenCV's `FaceDetectorYN` decodes them.
    YuNet2023,
}

/// The landmark model, and the blendshapes read from its landmarks.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FaceLandmarker {
    /// The landmarker's file and where it runs.
    pub model: ModelRef,
    /// How its input and outputs are laid out.
    pub decoder: LandmarkDecoder,
    /// The detection box, squared on its longer side, is scaled by this about
    /// its centre to make the crop: finite, `1..=4`. MediaPipe's is 1.5.
    pub crop_scale: f32,
    /// MediaPipe's blendshape graph, read from the 146 landmarks it takes.
    /// `None` reports no blendshapes.
    pub blendshapes: Option<ModelRef>,
}

/// How a landmark model's input and output are laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LandmarkDecoder {
    /// MediaPipe Face Mesh v2: one input `[N, 256, 256, 3]`, RGB `0..=1`;
    /// the landmarks are the one output shaped `[.., 1434]`, 478 points ×
    /// (x, y, z) in crop pixels.
    FaceMeshV2,
}

/// What a face search found, and how.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FaceReport {
    /// In the order suppression leaves them: score, highest first; ties in
    /// the order the decoder met them (stride, then row, then column).
    pub faces: Vec<Face>,
    /// The oriented (corrected) frame, which every coordinate is in.
    pub frame_width: u32,
    /// The frame's height in pixels.
    pub frame_height: u32,
    /// The rectangle shown to the detector, in frame pixels.
    pub shown: crate::color::mask::MaskBounds,
    /// Candidates at or above `score` before suppression.
    pub candidates: u32,
    /// The detector that ran.
    pub detector: ModelRan,
    /// The landmarker that ran: `None` when none was asked for, or no face
    /// was kept to show it.
    pub landmarker: Option<ModelRan>,
    /// The blendshape model that ran, as `landmarker`.
    pub blendshapes: Option<ModelRan>,
    /// The space the detector (and the crops) were shown, described.
    pub model_space: String,
    /// The detector's square input side, in pixels.
    pub grid: u32,
    /// Where the shown rectangle sits on the grid.
    pub content: GridRect,
    /// Samples clipped into `0..=1` on the way to the detector.
    pub input_clipped: u64,
    /// A grey frame was shown as three equal channels.
    pub grey_as_rgb: bool,
    /// Decoding the source, in milliseconds.
    pub decode_ms: u64,
    /// Building every session this call built; 0 on callers' sessions.
    pub model_load_ms: u64,
    /// On callers' sessions, how long the call waited for them, summed.
    pub session_wait_ms: Option<u64>,
    /// Running the detector, in milliseconds.
    pub detector_ms: u64,
    /// Running the landmarker over every face, in milliseconds.
    pub landmarks_ms: u64,
    /// Running the blendshape model over every face, in milliseconds.
    pub blendshapes_ms: u64,
}

/// One face.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Face {
    /// `[x, y, width, height]` in frame pixels (pixel `k`'s centre at
    /// `k + ½`).
    pub bounds: [f32; 4],
    /// The detector's confidence, `0..=1`.
    pub score: f32,
    /// YuNet's five points, in frame pixels, for an upright face: the
    /// image-left eye (the subject's right), the image-right eye, the nose
    /// tip, the image-left mouth corner, the image-right mouth corner.
    pub keypoints: [[f32; 2]; 5],
    /// The crop the landmarks were read from: its centre and side in frame
    /// pixels and its turn in radians (positive turns the crop's x axis
    /// towards the frame's y axis). `None` without `landmarks`.
    pub crop: Option<FaceCrop>,
    /// 478 points, `[x, y, z]`: x and y in frame pixels, z the model's
    /// relative depth in the same pixel units (crop pixels × side / 256).
    pub landmarks: Option<Vec<[f32; 3]>>,
    /// The face's parts as polygons; `None` without landmarks.
    pub outlines: Option<FaceOutlines>,
    /// All 52, in MediaPipe's order, each `0..=1` as the graph answers.
    pub blendshapes: Option<Vec<Blendshape>>,
}

/// A landmark crop, placed in the frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FaceCrop {
    /// The crop's centre `[x, y]` in frame pixels.
    pub centre: [f32; 2],
    /// The side of the square crop, in frame pixels.
    pub side: f32,
    /// Its turn in radians.
    pub rotation: f32,
}

/// A face's parts as mask polygons, ready for `MaskShape::Polygon`: points
/// are fractions of the frame (item 17), the landmarks clipped into the
/// frame. Measured as a stated stopgap (Pass 95e): eyes and inner mouth
/// good, lips, brows (beta) and oval weaker — the figures are in
/// docs/engine/enhance-ai.md.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FaceOutlines {
    /// The subject's left eye: on the image's right of a face looking at the
    /// camera (item 78).
    pub left_eye: Polygon,
    /// The subject's right eye.
    pub right_eye: Polygon,
    /// The subject's left brow.
    pub left_brow: Polygon,
    /// The subject's right brow.
    pub right_brow: Polygon,
    /// Both lips: the outer ring and the inner, `EvenOdd`.
    pub lips: Polygon,
    /// The mouth's inside: the inner ring of the lips. An outline, not a
    /// teeth segmentation.
    pub inner_mouth: Polygon,
    /// The outline of the face.
    pub oval: Polygon,
}

/// One blendshape score.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Blendshape {
    /// MediaPipe's (ARKit's) name: `eyeBlinkLeft`, `jawOpen`, …
    pub name: String,
    /// How strongly the expression shows, `0..=1`.
    pub score: f32,
}

/// A face search of a frame already read: [`FaceRequest`]'s fields past its
/// source, each as that field states it. What the graph's `Faces` node
/// runs on its image.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FacesFrame {
    /// As [`FaceRequest::region`].
    pub region: Option<Region>,
    /// As `FaceRequest::detector`.
    pub detector: FaceDetector,
    /// As [`FaceRequest::landmarks`].
    pub landmarks: Option<FaceLandmarker>,
}

impl FacesFrame {
    /// Every field by itself, and the models against `sessions`.
    pub(crate) fn validate(
        &self,
        sessions: &[std::sync::Arc<super::session::ModelSession>],
    ) -> Result<(), PixlError> {
        if let Some(r) = &self.region {
            if r.margin != 0 {
                return Err(PixlError::invalid(
                    "region.margin",
                    format!(
                        "must be 0: a face search shows exactly the rectangle named, got {}",
                        r.margin
                    ),
                ));
            }
            if r.width == 0 || r.height == 0 {
                return Err(PixlError::invalid(
                    "region",
                    format!(
                        "must be at least one pixel each way, got {}×{}",
                        r.width, r.height
                    ),
                ));
            }
        }
        let d = &self.detector;
        d.model.validate("detector.model")?;
        d.model_space.validate("detector.model_space")?;
        // The landmarker reads its crops in the detector's space and states
        // none of its own, so nothing would hold its graph to the curve.
        if self.landmarks.is_some() && matches!(d.model_space, ModelSpace::PixlRgb { .. }) {
            return Err(PixlError::invalid(
                "landmarks",
                "a landmarker is shown the detector's model space and states none of its own, and under ModelSpace::PixlRgb nothing holds its graph to that curve — set landmarks to None, or find faces with a detector in ModelSpace::Srgb",
            ));
        }
        if !(32..=4096).contains(&d.grid) || !d.grid.is_multiple_of(32) {
            return Err(PixlError::invalid(
                "detector.grid",
                format!(
                    "must be a multiple of 32 in 32–4096 (YuNet's strides reach 32), got {}",
                    d.grid
                ),
            ));
        }
        if d.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                "detector.resampler",
                "the frame is fitted into the detector's grid with a kernel — name one",
            ));
        }
        for (v, field) in [(d.score, "detector.score"), (d.nms_iou, "detector.nms_iou")] {
            if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                return Err(PixlError::invalid(field, format!("must be 0–1, got {v}")));
            }
        }
        if d.top_k == 0 {
            return Err(PixlError::invalid("detector.top_k", "must be at least 1"));
        }
        if d.max_faces == 0 {
            return Err(PixlError::invalid(
                "detector.max_faces",
                "must be at least 1",
            ));
        }
        if let Some(l) = &self.landmarks {
            l.model.validate("landmarks.model")?;
            if !(l.crop_scale.is_finite() && (1.0..=4.0).contains(&l.crop_scale)) {
                return Err(PixlError::invalid(
                    "landmarks.crop_scale",
                    format!("must be 1–4 (MediaPipe's is 1.5), got {}", l.crop_scale),
                ));
            }
            if let Some(b) = &l.blendshapes {
                b.validate("landmarks.blendshapes")?;
            }
        }
        super::session::check(sessions, &self.model_uses())
    }

    /// Every model the request runs, with the field that names it.
    pub(crate) fn model_uses(&self) -> Vec<(&ModelRef, String)> {
        let landmarks = self.landmarks.iter().flat_map(|l| {
            std::iter::once((&l.model, "landmarks.model"))
                .chain(l.blendshapes.iter().map(|b| (b, "landmarks.blendshapes")))
        });
        std::iter::once((&self.detector.model, "detector.model"))
            .chain(landmarks)
            .map(|(model, field)| (model, field.to_string()))
            .collect()
    }
}

pub(crate) use run::faces_frame;

/// MediaPipe's index lists (`face_mesh_connections.py` and
/// `face_blendshapes_graph.cc` at `f6988c4`, Copyright The MediaPipe Authors,
/// Apache-2.0), printed by a local script
/// as Pass 95e measured them: each ring walked as a cycle from its smallest
/// index, each brow its two chains (the first, then the second reversed).
pub(crate) mod mediapipe {
    pub(crate) const LIPS_RING_A: [u16; 20] = [
        0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267,
    ];
    pub(crate) const LIPS_RING_B: [u16; 20] = [
        13, 82, 81, 80, 191, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312,
    ];
    pub(crate) const LEFT_EYE: [u16; 16] = [
        249, 263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390,
    ];
    pub(crate) const RIGHT_EYE: [u16; 16] = [
        7, 33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163,
    ];
    pub(crate) const LEFT_BROW: [u16; 10] = [276, 283, 282, 295, 285, 336, 296, 334, 293, 300];
    pub(crate) const RIGHT_BROW: [u16; 10] = [46, 53, 52, 65, 55, 107, 66, 105, 63, 70];
    pub(crate) const OVAL: [u16; 36] = [
        10, 109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
        377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 251, 284, 332, 297, 338,
    ];
    pub(crate) const BLENDSHAPE_SUBSET: [u16; 146] = [
        0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63,
        65, 66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133,
        136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163,
        168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270,
        276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317,
        318, 321, 323, 324, 332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379,
        380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
        466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
    ];
    pub(crate) const BLENDSHAPE_NAMES: [&str; 52] = [
        "_neutral",
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "cheekPuff",
        "cheekSquintLeft",
        "cheekSquintRight",
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "eyeWideLeft",
        "eyeWideRight",
        "jawForward",
        "jawLeft",
        "jawOpen",
        "jawRight",
        "mouthClose",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthFunnel",
        "mouthLeft",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthPucker",
        "mouthRight",
        "mouthRollLower",
        "mouthRollUpper",
        "mouthShrugLower",
        "mouthShrugUpper",
        "mouthSmileLeft",
        "mouthSmileRight",
        "mouthStretchLeft",
        "mouthStretchRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
        "noseSneerLeft",
        "noseSneerRight",
    ];
}

/// The geometry the run shares with its tests.
pub(crate) mod geometry {
    use super::FaceOutlines;
    use super::mediapipe as mp;
    use crate::color::mask::{Contour, FillRule, Point, Polygon};

    /// One decoded face in grid pixels: box, keypoints, score (OpenCV's row
    /// of 15).
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub(crate) struct Raw {
        pub row: [f32; 15],
    }

    /// The twelve outputs of one stride, read.
    pub(crate) struct Heads<'a> {
        pub stride: u32,
        pub cls: &'a [f32],
        pub obj: &'a [f32],
        pub bbox: &'a [f32],
        pub kps: &'a [f32],
    }

    /// OpenCV's `postProcess`: every anchor at or above `score`, in stride,
    /// row, column order, decoded in `f32` as OpenCV computes it.
    pub(crate) fn decode(heads: &[Heads], grid: u32, score: f32) -> Vec<Raw> {
        let mut out = Vec::new();
        for h in heads {
            let cols = (grid / h.stride) as usize;
            let st = h.stride as f32;
            // OpenCV's MIN then MAX; the heads are finite (checked), so a clamp.
            for idx in 0..h.cls.len() {
                let cls = h.cls[idx].clamp(0.0, 1.0);
                let obj = h.obj[idx].clamp(0.0, 1.0);
                let s = (cls * obj).sqrt();
                if s < score {
                    continue;
                }
                let (r, c) = ((idx / cols) as f32, (idx % cols) as f32);
                let b = &h.bbox[idx * 4..idx * 4 + 4];
                let cx = (c + b[0]) * st;
                let cy = (r + b[1]) * st;
                let w = b[2].exp() * st;
                let hh = b[3].exp() * st;
                let mut row = [0f32; 15];
                row[0] = cx - w / 2.0;
                row[1] = cy - hh / 2.0;
                row[2] = w;
                row[3] = hh;
                for n in 0..5 {
                    row[4 + 2 * n] = (h.kps[idx * 10 + 2 * n] + c) * st;
                    row[5 + 2 * n] = (h.kps[idx * 10 + 2 * n + 1] + r) * st;
                }
                row[14] = s;
                // The heads are finite (checked), but derived geometry is
                // not: exp(100) overflows f32, and a published box of
                // infinity (or a keypoint at infinity) is not an answer.
                // Such a row is not a face; drop it like a low score.
                if row.iter().all(|v| v.is_finite()) {
                    out.push(Raw { row });
                }
            }
        }
        out
    }

    /// `1 − jaccardDistance` of two whole-pixel boxes, as `rectOverlap`
    /// computes it.
    fn overlap(a: [i32; 4], b: [i32; 4]) -> f32 {
        // A wild head saturates a box at `i32::MAX`, so the sums are wider.
        let (a, b) = (a.map(i64::from), b.map(i64::from));
        let (aa, ab) = (a[2] * a[3], b[2] * b[3]);
        if aa + ab <= 0 {
            return 1.0;
        }
        let x1 = a[0].max(b[0]);
        let y1 = a[1].max(b[1]);
        let w = (a[0] + a[2]).min(b[0] + b[2]) - x1;
        let h = (a[1] + a[3]).min(b[1] + b[3]) - y1;
        let inter = if w > 0 && h > 0 { w * h } else { 0 } as f64;
        let distance = 1.0 - inter / ((aa + ab) as f64 - inter);
        1.0f32 - distance as f32
    }

    /// OpenCV's `NMSBoxes` on whole-pixel boxes, run only when more than one
    /// face was decoded (as `postProcess` runs it): scores above `score`, a
    /// stable sort, highest first, the first `top_k`, then greedy at
    /// `nms_iou`.
    pub(crate) fn suppress(raw: Vec<Raw>, score: f32, nms_iou: f32, top_k: u32) -> Vec<Raw> {
        if raw.len() <= 1 {
            return raw;
        }
        let boxes: Vec<[i32; 4]> = raw
            .iter()
            .map(|f| {
                [
                    f.row[0] as i32,
                    f.row[1] as i32,
                    f.row[2] as i32,
                    f.row[3] as i32,
                ]
            })
            .collect();
        let mut order: Vec<usize> = (0..raw.len()).filter(|&i| raw[i].row[14] > score).collect();
        order.sort_by(|&a, &b| raw[b].row[14].total_cmp(&raw[a].row[14]));
        order.truncate(top_k as usize);
        let mut keep: Vec<usize> = Vec::new();
        for i in order {
            if keep.iter().all(|&k| overlap(boxes[i], boxes[k]) <= nms_iou) {
                keep.push(i);
            }
        }
        keep.into_iter().map(|i| raw[i]).collect()
    }

    /// MediaPipe's crop from a face in frame pixels: centre, side, rotation.
    pub(crate) fn crop(face: &[f32; 15], scale: f32) -> (f64, f64, f64, f64) {
        let [x, y, w, h] = [face[0], face[1], face[2], face[3]].map(f64::from);
        let (x0, y0, x1, y1) = (
            f64::from(face[4]),
            f64::from(face[5]),
            f64::from(face[6]),
            f64::from(face[7]),
        );
        let rotation = -(-(y1 - y0)).atan2(x1 - x0);
        (
            x + w / 2.0,
            y + h / 2.0,
            f64::from(scale) * w.max(h),
            rotation,
        )
    }

    fn polygon(contours: &[&[[f64; 2]]], rule: FillRule, (fw, fh): (u32, u32)) -> Polygon {
        Polygon {
            contours: contours
                .iter()
                .map(|c| Contour {
                    points: c
                        .iter()
                        .map(|p| Point {
                            x: (p[0] / f64::from(fw)).clamp(0.0, 1.0) as f32,
                            y: (p[1] / f64::from(fh)).clamp(0.0, 1.0) as f32,
                        })
                        .collect(),
                })
                .collect(),
            fill_rule: rule,
        }
    }

    fn area(ring: &[[f64; 2]]) -> f64 {
        let n = ring.len();
        (0..n)
            .map(|i| {
                let (a, b) = (ring[i], ring[(i + 1) % n]);
                a[0] * b[1] - b[0] * a[1]
            })
            .sum::<f64>()
            .abs()
            / 2.0
    }

    pub(crate) fn outlines(pts: &[[f64; 2]], frame: (u32, u32)) -> FaceOutlines {
        let ring = |idx: &[u16]| idx.iter().map(|&i| pts[i as usize]).collect::<Vec<_>>();
        let (a, b) = (ring(&mp::LIPS_RING_A), ring(&mp::LIPS_RING_B));
        // The outer ring is the larger, as Pass 95e measured it.
        let (outer, inner) = if area(&a) >= area(&b) { (a, b) } else { (b, a) };
        let one = |idx: &[u16]| polygon(&[&ring(idx)], FillRule::NonZero, frame);
        FaceOutlines {
            left_eye: one(&mp::LEFT_EYE),
            right_eye: one(&mp::RIGHT_EYE),
            left_brow: one(&mp::LEFT_BROW),
            right_brow: one(&mp::RIGHT_BROW),
            lips: polygon(&[&outer, &inner], FillRule::EvenOdd, frame),
            inner_mouth: polygon(&[&inner], FillRule::NonZero, frame),
            oval: one(&mp::OVAL),
        }
    }

    /// Crop pixel coordinates `(u, v)` (`0..=256`, continuous) into the frame.
    pub(crate) fn to_frame(
        (cx, cy, side, rot): (f64, f64, f64, f64),
        u: f64,
        v: f64,
    ) -> (f64, f64) {
        let (a, b) = (u / 256.0 - 0.5, v / 256.0 - 0.5);
        let (c, s) = (rot.cos(), rot.sin());
        (cx + side * (c * a - s * b), cy + side * (s * a + c * b))
    }
}

mod run {
    use std::time::Instant;

    use super::geometry::{self, Heads, Raw};
    use super::mediapipe as mp;
    use super::*;
    use crate::ai::TensorElement;
    use crate::ai::frame::{self, GridIn};
    use crate::ai::port::{ElementType, Tensor};
    use crate::ai::runtime::{LoadedModel, names, read_one, run_until_cancelled, stage};
    use crate::ai::segment::{InputScale, LetterboxAnchor, SegmentFit, SegmentSize};
    use crate::ai::session::{Sessions, acquire};
    use crate::cancel::Cancel;
    use crate::color::grade::Rgb;
    use crate::color::mask::MaskBounds;
    use crate::warp::{Sample, WarpSource, warp};

    const STRIDES: [u32; 3] = [8, 16, 32];
    const CROP: u32 = 256;

    /// One input, `f32`, rank 4, its dimensions each the stated value or
    /// free; refused by `field`.
    fn check_input(
        session: &LoadedModel,
        want: [i64; 4],
        field: &str,
        what: &str,
    ) -> Result<String, PixlError> {
        let inputs = session.inputs();
        if inputs.len() != 1 {
            return Err(PixlError::invalid(
                field,
                format!("{what} takes one input; this model takes {}", names(inputs)),
            ));
        }
        let t = &inputs[0];
        let dims = t.dims();
        let fits = dims.len() == 4 && dims.iter().zip(want).all(|(&d, w)| d == -1 || d == w);
        if !fits || t.element != ElementType::F32 {
            return Err(PixlError::invalid(
                field,
                format!(
                    "{what} takes an f32 input shaped {want:?}; `{}` is {:?} {dims:?}",
                    t.name, t.element
                ),
            ));
        }
        Ok(t.name.to_string())
    }

    /// `v`, which output `name` answered, held to the `len` numbers its
    /// decoder reads.
    fn held_to(name: &str, v: Vec<f32>, len: usize) -> Result<Vec<f32>, PixlError> {
        if v.len() != len {
            return Err(stage(
                "run",
                format!(
                    "`{name}` holds {} values, not the {len} its decoder reads",
                    v.len()
                ),
            ));
        }
        frame::finite_answer(name, &v)?;
        Ok(v)
    }

    /// The crop, sampled bilinearly from the kept frame with zeros outside
    /// it: interleaved RGB `256 × 256`.
    pub(super) fn sample_crop(
        frame: &[f32],
        (fw, fh): (u32, u32),
        at: (f64, f64, f64, f64),
        threads: usize,
    ) -> Vec<f32> {
        // Where the crop's pixel centres fall, and a source box around them
        // with two pixels to spare, zeros where it leaves the frame — so
        // every tap is read from the box and none is clamped.
        let corners = [(0.5, 0.5), (255.5, 0.5), (0.5, 255.5), (255.5, 255.5)]
            .map(|(u, v)| geometry::to_frame(at, u, v));
        let lo = |f: fn(&(f64, f64)) -> f64| corners.iter().map(f).fold(f64::INFINITY, f64::min);
        let hi =
            |f: fn(&(f64, f64)) -> f64| corners.iter().map(f).fold(f64::NEG_INFINITY, f64::max);
        // The casts saturate on a wild box, so the spare is added saturating.
        let x0 = ((lo(|p| p.0) - 0.5).floor() as i64).saturating_sub(2);
        let y0 = ((lo(|p| p.1) - 0.5).floor() as i64).saturating_sub(2);
        let x1 = ((hi(|p| p.0) - 0.5).floor() as i64).saturating_add(3);
        let y1 = ((hi(|p| p.1) - 0.5).floor() as i64).saturating_add(3);
        // Clamp the box to the frame with the same two-pixel spare: the
        // box holds frame pixels and zeros elsewhere, so taps outside
        // the frame read the zero spare either way — but a finite yet
        // astronomical side (exp(30) from a broken detector head) must
        // not size an allocation by its square. At least one pixel, so
        // the warp's rectangle is never empty.
        let x0 = x0.clamp(-2, i64::from(fw) + 2);
        let y0 = y0.clamp(-2, i64::from(fh) + 2);
        let x1 = x1.clamp(x0, i64::from(fw) + 2).max(x0 + 1);
        let y1 = y1.clamp(y0, i64::from(fh) + 2).max(y0 + 1);
        let (bw, bh) = ((x1 - x0) as usize, (y1 - y0) as usize);
        let mut boxed = vec![0f32; bw * bh * 3];
        for by in 0..bh {
            let y = y0 + by as i64;
            if y < 0 || y >= i64::from(fh) {
                continue;
            }
            let from = x0.max(0);
            let to = x1.min(i64::from(fw));
            if from >= to {
                continue;
            }
            let src = (y as usize * fw as usize + from as usize) * 3;
            let dst = (by * bw + (from - x0) as usize) * 3;
            let n = (to - from) as usize * 3;
            boxed[dst..dst + n].copy_from_slice(&frame[src..src + n]);
        }
        let src = WarpSource {
            colour: &boxed,
            alpha: None,
            ch: 3,
            rect: MaskBounds {
                x: 0,
                y: 0,
                width: bw as u32,
                height: bh as u32,
            },
            canvas: (bw as u32, bh as u32),
        };
        let (ox, oy) = (x0 as f64, y0 as f64);
        // A tap past the box reads its edge (zero wherever the crop goes
        // that far), so a position is held just outside it: the same value,
        // and a wild box cannot overflow the tap arithmetic.
        let hold = move |p: f64, side: usize| p.clamp(-4.0, side as f64 + 4.0);
        let (crop, _) = warp(
            &src,
            (CROP, CROP),
            Resampler::Bilinear,
            &crate::par::Threads::Scoped(threads as u32),
            || {
                move |i: u32, j: u32| {
                    let (x, y) = geometry::to_frame(at, f64::from(i) + 0.5, f64::from(j) + 0.5);
                    let p = (hold(x - ox, bw), hold(y - oy, bh));
                    Sample {
                        at: [p, p, p],
                        // Unwidened: MediaPipe's crop is plain bilinear.
                        scale: [(1.0, 1.0); 3],
                    }
                }
            },
        );
        crop
    }

    /// [`super::faces`] on a frame already read.
    pub(crate) fn faces_frame(
        frame: crate::analysis_frame::LinearFrame,
        on: FacesFrame,
        threads: usize,
        limits: Option<&crate::limits::Limits>,
        sessions: &[std::sync::Arc<crate::ai::session::ModelSession>],
        cancel: Cancel,
    ) -> Result<FaceReport, PixlError> {
        let FacesFrame {
            region,
            detector: d,
            landmarks,
        } = on;
        let shown = frame::show_with(
            frame,
            GridIn {
                model_space: d.model_space,
                scale: InputScale::Unit,
                size: SegmentSize::Fixed {
                    width: d.grid,
                    height: d.grid,
                },
                fit: SegmentFit::Letterbox {
                    fill: Rgb {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                    },
                    anchor: LetterboxAnchor::TopLeft,
                },
                resampler: d.resampler,
                field: "detector",
            },
            false,
            region.as_ref().map(|r| (r.x, r.y, r.width, r.height)),
            landmarks.is_some(),
            limits,
            threads,
            cancel,
        )?;
        let c = shown.geo.content;
        let (rx, ry, rw, rh) = shown.shown_rect;
        let mut load_ms = 0u64;
        let mut wait_ms: Option<u64> = None;
        let mut waited = |w: Option<u64>| {
            if let Some(w) = w {
                *wait_ms.get_or_insert(0) += w;
            }
        };

        // The detector, once.
        cancel.check("detector")?;
        let (mut session, loaded) = acquire(
            &d.model,
            Sessions::of(sessions),
            "detector.model",
            (cancel, "detector"),
        )?;
        crate::ai::runtime::check_pinned_space(&session, &d.model_space, "detector.model_space")?;
        load_ms += loaded.load_ms;
        waited(loaded.wait_ms);
        let detector = loaded.ran;
        let g = i64::from(d.grid);
        let input_name = check_input(
            &session,
            [1, 3, g, g],
            "detector.grid",
            "YuNet at this grid",
        )?;
        // By stride, then head, as `Heads` takes them: name and values a cell.
        let heads_of: Vec<(String, usize)> = STRIDES
            .iter()
            .flat_map(|&s| {
                let cells = ((d.grid / s) * (d.grid / s)) as usize;
                [("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10)]
                    .map(|(k, each)| (format!("{k}_{s}"), cells * each))
            })
            .collect();
        if let Some((missing, _)) = heads_of
            .iter()
            .find(|(n, _)| !session.outputs().iter().any(|o| o.name == *n))
        {
            return Err(PixlError::invalid(
                "detector.decoder",
                format!(
                    "YuNet2023 reads twelve outputs, and the model has no `{missing}`; its outputs are {}",
                    names(session.outputs())
                ),
            ));
        }
        // BGR 0..=255, planar.
        let n = (d.grid * d.grid) as usize;
        let mut planar = vec![0f32; 3 * n];
        for (i, px) in shown.grid.as_chunks::<3>().0.iter().enumerate() {
            planar[i] = px[2] * 255.0;
            planar[n + i] = px[1] * 255.0;
            planar[2 * n + i] = px[0] * 255.0;
        }
        let feed = vec![Tensor::floats(
            &input_name,
            vec![1, 3, d.grid as usize, d.grid as usize],
            planar,
            TensorElement::F32,
        )];
        let wanted: Vec<&str> = heads_of.iter().map(|(n, _)| n.as_str()).collect();
        let ran = Instant::now();
        let heads = run_until_cancelled(&mut session, feed, &wanted, cancel, "detector")?
            .into_iter()
            .zip(&heads_of)
            .map(|(t, (name, len))| held_to(name, t.into_floats()?.1, *len))
            .collect::<Result<Vec<_>, _>>()?;
        let detector_ms = ran.elapsed().as_millis() as u64;
        drop(session);
        let views: Vec<Heads> = STRIDES
            .iter()
            .zip(heads.as_chunks::<4>().0)
            .map(|(&stride, h)| Heads {
                stride,
                cls: &h[0],
                obj: &h[1],
                bbox: &h[2],
                kps: &h[3],
            })
            .collect();
        let decoded = geometry::decode(&views, d.grid, d.score);
        let candidates = decoded.len() as u32;
        let mut kept: Vec<Raw> = geometry::suppress(decoded, d.score, d.nms_iou, d.top_k);
        kept.truncate(d.max_faces as usize);

        // Grid pixels → frame pixels: the content is the shown rectangle,
        // scaled on each axis by what the fit did.
        let (sx, sy) = (
            f64::from(rw) / f64::from(c.width),
            f64::from(rh) / f64::from(c.height),
        );
        let found: Vec<[f32; 15]> = kept
            .iter()
            .map(|f| {
                let r = f.row;
                let mut out = [0f32; 15];
                out[0] = (f64::from(rx) + f64::from(r[0]) * sx) as f32;
                out[1] = (f64::from(ry) + f64::from(r[1]) * sy) as f32;
                out[2] = (f64::from(r[2]) * sx) as f32;
                out[3] = (f64::from(r[3]) * sy) as f32;
                for k in 0..5 {
                    out[4 + 2 * k] = (f64::from(rx) + f64::from(r[4 + 2 * k]) * sx) as f32;
                    out[5 + 2 * k] = (f64::from(ry) + f64::from(r[5 + 2 * k]) * sy) as f32;
                }
                out[14] = r[14];
                out
            })
            .collect();
        let mut faces: Vec<Face> = found
            .iter()
            .map(|f| Face {
                bounds: [f[0], f[1], f[2], f[3]],
                score: f[14],
                keypoints: [0, 1, 2, 3, 4].map(|k| [f[4 + 2 * k], f[5 + 2 * k]]),
                crop: None,
                landmarks: None,
                outlines: None,
                blendshapes: None,
            })
            .collect();

        // Landmarks, every face on one session.
        let mut landmarks_ms = 0;
        let mut blendshapes_ms = 0;
        let (mut landmarker, mut blendshapes) = (None, None);
        let mut points: Vec<Vec<[f64; 2]>> = Vec::new();
        if let (Some(l), Some(full)) = (&landmarks, shown.kept.as_deref()) {
            cancel.check("landmarks")?;
            if !faces.is_empty() {
                let (mut session, loaded) = acquire(
                    &l.model,
                    Sessions::of(sessions),
                    "landmarks.model",
                    (cancel, "landmarks"),
                )?;
                load_ms += loaded.load_ms;
                waited(loaded.wait_ms);
                landmarker = Some(loaded.ran);
                // The crops are cut from the frame as the detector was
                // shown it, so the landmarker graph is held to that same
                // space: a graph pinned to another encoding reads the
                // wrong samples silently. (Blendshapes below read landmark
                // coordinates, not pixels, and hold no space to pin.)
                crate::ai::runtime::check_pinned_space(
                    &session,
                    &d.model_space,
                    "landmarks.model_space",
                )?;
                let name = check_input(
                    &session,
                    [1, 256, 256, 3],
                    "landmarks.decoder",
                    "FaceMeshV2",
                )?;
                let outs = session
                    .outputs()
                    .iter()
                    .filter(|o| o.shape.last() == Some(&Some(1434)))
                    .map(|o| o.name.clone())
                    .collect::<Vec<_>>();
                let [out] = outs.as_slice() else {
                    return Err(PixlError::invalid(
                        "landmarks.decoder",
                        format!(
                            "FaceMeshV2 reads the one output shaped [.., 1434]; this model's outputs are {}",
                            names(session.outputs())
                        ),
                    ));
                };
                let started = Instant::now();
                for (face, raw) in faces.iter_mut().zip(&found) {
                    cancel.check("landmarks")?;
                    let at = geometry::crop(raw, l.crop_scale);
                    let crop = sample_crop(full, shown.frame, at, threads);
                    let feed = vec![Tensor::floats(
                        &name,
                        vec![1, 256, 256, 3],
                        crop,
                        TensorElement::F32,
                    )];
                    let (_, v) = read_one(&mut session, feed, out, (cancel, "landmarks"))?;
                    let v = held_to(out, v, 1434)?;
                    let z = at.2 / 256.0;
                    let mut pts = Vec::with_capacity(478);
                    let mut marks = Vec::with_capacity(478);
                    for p in v.as_chunks::<3>().0 {
                        let (x, y) = geometry::to_frame(at, f64::from(p[0]), f64::from(p[1]));
                        pts.push([x, y]);
                        marks.push([x as f32, y as f32, (f64::from(p[2]) * z) as f32]);
                    }
                    face.crop = Some(FaceCrop {
                        centre: [at.0 as f32, at.1 as f32],
                        side: at.2 as f32,
                        rotation: at.3 as f32,
                    });
                    face.outlines = Some(geometry::outlines(&pts, shown.frame));
                    face.landmarks = Some(marks);
                    points.push(pts);
                }
                landmarks_ms = started.elapsed().as_millis() as u64;
                drop(session);
            }

            // Blendshapes, every face on one session.
            if let (Some(b), false) = (&l.blendshapes, faces.is_empty()) {
                cancel.check("blendshapes")?;
                let (mut session, loaded) = acquire(
                    b,
                    Sessions::of(sessions),
                    "landmarks.blendshapes",
                    (cancel, "blendshapes"),
                )?;
                load_ms += loaded.load_ms;
                waited(loaded.wait_ms);
                blendshapes = Some(loaded.ran);
                let inputs = session.inputs();
                if inputs.len() != 1
                    || inputs[0].dims() != [1, 146, 2]
                    || session.outputs().len() != 1
                {
                    return Err(PixlError::invalid(
                        "landmarks.blendshapes",
                        format!(
                            "MediaPipe's blendshape graph takes one input [1, 146, 2] and answers one output; this model takes {} and answers {}",
                            names(inputs),
                            names(session.outputs())
                        ),
                    ));
                }
                let name = inputs[0].name.to_string();
                let out = session.outputs()[0].name.to_string();
                let started = Instant::now();
                for (face, pts) in faces.iter_mut().zip(&points) {
                    cancel.check("blendshapes")?;
                    let subset: Vec<f32> = mp::BLENDSHAPE_SUBSET
                        .iter()
                        .flat_map(|&i| [pts[i as usize][0] as f32, pts[i as usize][1] as f32])
                        .collect();
                    let feed = vec![Tensor::floats(
                        &name,
                        vec![1, 146, 2],
                        subset,
                        TensorElement::F32,
                    )];
                    let (_, v) = read_one(&mut session, feed, &out, (cancel, "blendshapes"))?;
                    let v = held_to(&out, v, 52)?;
                    face.blendshapes = Some(
                        mp::BLENDSHAPE_NAMES
                            .iter()
                            .zip(v)
                            .map(|(n, score)| Blendshape {
                                name: (*n).to_string(),
                                score,
                            })
                            .collect(),
                    );
                }
                blendshapes_ms = started.elapsed().as_millis() as u64;
                drop(session);
            }
        }
        cancel.check("blendshapes")?;

        Ok(FaceReport {
            faces,
            frame_width: shown.frame.0,
            frame_height: shown.frame.1,
            shown: MaskBounds {
                x: rx,
                y: ry,
                width: rw,
                height: rh,
            },
            candidates,
            detector,
            landmarker,
            blendshapes,
            model_space: shown.space,
            grid: d.grid,
            content: c,
            input_clipped: shown.input_clipped,
            grey_as_rgb: shown.grey,
            decode_ms: shown.decode_ms,
            model_load_ms: load_ms,
            session_wait_ms: wait_ms,
            detector_ms,
            landmarks_ms,
            blendshapes_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::geometry::{self, Heads};
    use super::mediapipe as mp;

    #[test]
    fn mediapipes_lists_are_landmark_indices() {
        let all: Vec<&[u16]> = vec![
            &mp::LIPS_RING_A,
            &mp::LIPS_RING_B,
            &mp::LEFT_EYE,
            &mp::RIGHT_EYE,
            &mp::LEFT_BROW,
            &mp::RIGHT_BROW,
            &mp::OVAL,
            &mp::BLENDSHAPE_SUBSET,
        ];
        for list in all {
            assert!(list.iter().all(|&i| i < 478));
            let mut sorted = list.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), list.len(), "an index repeats");
        }
        assert_eq!(mp::BLENDSHAPE_NAMES[0], "_neutral");
        assert!(mp::BLENDSHAPE_NAMES.contains(&"eyeBlinkLeft"));
    }

    /// Two anchors at stride 8 in a 64 grid: decoded as OpenCV decodes them,
    /// and the weaker one suppressed.
    #[test]
    fn the_decode_and_suppression_are_opencvs() {
        let cells = 8 * 8;
        let (mut cls, mut obj) = (vec![0f32; cells], vec![0f32; cells]);
        let (bbox, kps) = (vec![0f32; cells * 4], vec![0f32; cells * 10]);
        cls[5] = 0.95;
        obj[5] = 0.95;
        cls[6] = 0.93;
        obj[6] = 0.93;
        let heads = [Heads {
            stride: 8,
            cls: &cls,
            obj: &obj,
            bbox: &bbox,
            kps: &kps,
        }];
        let raw = geometry::decode(&heads, 64, 0.9);
        assert_eq!(raw.len(), 2);
        // Anchor 5: column 5, row 0; exp(0) · 8 = 8 wide, centred on 40.
        assert_eq!(&raw[0].row[..4], &[36.0, -4.0, 8.0, 8.0]);
        assert_eq!(raw[0].row[4], 40.0);
        let kept = geometry::suppress(raw, 0.9, 0.3, 5000);
        // 36..44 and 44..52 touch without overlapping: both kept, strongest first.
        assert_eq!(kept.len(), 2);
        assert!(kept[0].row[14] > kept[1].row[14]);
        // A box over the first: suppressed.
        let mut over = kept.clone();
        over[1].row[..4].copy_from_slice(&[37.0, -4.0, 8.0, 8.0]);
        assert_eq!(geometry::suppress(over, 0.9, 0.3, 5000).len(), 1);
        // One face decoded: no suppression at all, as OpenCV runs it.
        assert_eq!(
            geometry::suppress(kept[..1].to_vec(), 0.99, 0.0, 1).len(),
            1
        );
    }

    #[test]
    fn a_detector_head_past_f32_range_drops_the_row_and_the_crop_stays_bounded() {
        // dw = 100: exp() overflows f32 to infinity from a merely finite
        // head. dw = 30: finite but ~1e13 px. Neither may publish a
        // non-finite box or size a crop allocation by its square.
        let cells = 8 * 8;
        let (mut cls, mut obj) = (vec![0f32; cells], vec![0f32; cells]);
        let mut bbox = vec![0f32; cells * 4];
        let kps = vec![0f32; cells * 10];
        cls[5] = 0.95;
        obj[5] = 0.95;
        bbox[5 * 4 + 2] = 100.0; // exp -> inf
        cls[6] = 0.93;
        obj[6] = 0.93;
        bbox[6 * 4 + 2] = 30.0; // exp -> ~1e13, finite
        let heads = [Heads {
            stride: 8,
            cls: &cls,
            obj: &obj,
            bbox: &bbox,
            kps: &kps,
        }];
        let raw = geometry::decode(&heads, 64, 0.9);
        assert_eq!(raw.len(), 1, "only the finite row survives");
        assert!(raw[0].row.iter().all(|v| v.is_finite()));
        // The landmark crop of that astronomical box samples from a box
        // clamped to the frame (±2 px spare), not by its square.
        let frame = vec![0.5f32; 8 * 6 * 3];
        let crop = super::run::sample_crop(&frame, (8, 6), (4.0, 3.0, 1e13, 0.0), 1);
        assert_eq!(crop.len(), 256 * 256 * 3);
        assert!(crop.iter().all(|v| v.is_finite()));
        // Sides past `i64`: the source box still saturates into the frame.
        let crop = super::run::sample_crop(&frame, (8, 6), (4.0, 3.0, 1e27, 0.0), 1);
        assert!(crop.iter().all(|v| v.is_finite()));
        // Two boxes 1e12 pixels off, saturated in the whole-pixel NMS: far
        // from each other's overlap, identical ones fall to one.
        let far = |x: f32, score: f32| {
            let mut row = [0f32; 15];
            (row[0], row[2], row[3], row[14]) = (x, 8.0, 8.0, score);
            geometry::Raw { row }
        };
        let kept = geometry::suppress(vec![far(1e12, 0.95), far(0.0, 0.9)], 0.5, 0.3, 10);
        assert_eq!(kept.len(), 2);
        let kept = geometry::suppress(vec![far(1e12, 0.95), far(1e12, 0.9)], 0.5, 0.3, 10);
        assert_eq!(kept.len(), 1);
    }

    /// Bar 6 of Pass 95e, as a unit test: a frame and its detection turned
    /// 90° (counter-clockwise, `np.rot90`) give crops that land on the same
    /// frame points, turned back.
    #[test]
    fn the_crop_turns_with_the_frame() {
        let w = 1024.0f32;
        let face: [f32; 15] = [
            300.0, 280.0, 400.0, 460.0, 400.0, 450.0, 600.0, 470.0, 500.0, 560.0, 420.0, 640.0,
            580.0, 650.0, 0.95,
        ];
        let mut turned = [0f32; 15];
        turned[0] = face[1];
        turned[1] = w - (face[0] + face[2]);
        turned[2] = face[3];
        turned[3] = face[2];
        for k in 0..5 {
            turned[4 + 2 * k] = face[5 + 2 * k];
            turned[5 + 2 * k] = w - face[4 + 2 * k];
        }
        let (a, b) = (geometry::crop(&face, 1.5), geometry::crop(&turned, 1.5));
        for (u, v) in [(0.0, 0.0), (128.0, 128.0), (255.5, 3.0), (17.0, 240.0)] {
            let p = geometry::to_frame(a, u, v);
            let q = geometry::to_frame(b, u, v);
            let back = (f64::from(w) - q.1, q.0);
            assert!(
                (p.0 - back.0).abs() < 1e-3 && (p.1 - back.1).abs() < 1e-3,
                "{p:?} vs {back:?}"
            );
        }
    }

    #[test]
    fn the_outlines_are_the_landmarks_at_mediapipes_indices() {
        let pts: Vec<[f64; 2]> = (0..478)
            .map(|i| [100.0 + i as f64, 50.0 + (i % 7) as f64])
            .collect();
        let o = geometry::outlines(&pts, (1000, 500));
        let at = |c: &crate::color::mask::Contour, k: usize, i: u16| {
            let p = c.points[k];
            assert_eq!(
                (p.x, p.y),
                (
                    (pts[i as usize][0] / 1000.0) as f32,
                    (pts[i as usize][1] / 500.0) as f32
                )
            );
        };
        for (k, &i) in mp::LEFT_EYE.iter().enumerate() {
            at(&o.left_eye.contours[0], k, i);
        }
        for (k, &i) in mp::OVAL.iter().enumerate() {
            at(&o.oval.contours[0], k, i);
        }
        assert_eq!(o.lips.contours.len(), 2);
        assert_eq!(o.lips.fill_rule, crate::color::mask::FillRule::EvenOdd);
        assert_eq!(o.inner_mouth.contours[0], o.lips.contours[1]);
        // Past the frame, clipped into it.
        let far: Vec<[f64; 2]> = (0..478).map(|_| [-5.0, 900.0]).collect();
        let o = geometry::outlines(&far, (1000, 500));
        assert_eq!(
            (
                o.oval.contours[0].points[0].x,
                o.oval.contours[0].points[0].y
            ),
            (0.0, 1.0)
        );
    }
}
