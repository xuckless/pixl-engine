//! Bring your own model: port A (`ModelRuntime`).
//!
//! The port asks for a description of the model's tensors and one call, "run
//! these named tensors, give back those". PIXL does everything round it for a
//! feature: the colour space the model is shown, the resize onto its grid, the
//! activation, the plane at the frame's size and its report.
//!
//! The "model" is not a neural network: it is a threshold on brightness in
//! plain Rust, which is enough to drive class segmentation.
//!
//! `cargo run --example port_model [directory]`

use std::collections::BTreeMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::still::Still;
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderRequest, RenderSpan, Resources, Uid,
    Value, render,
};
use pixl_engine::*;

/// The model's grid, and the example picture's side, in pixels.
const SIDE: usize = 64;

/// A coverage plane of 1 where the three channels' mean is above a half.
struct Threshold(ModelDescription);

impl ModelRuntime for Threshold {
    fn describe(&self) -> &ModelDescription {
        &self.0
    }

    fn run(
        &self,
        inputs: Vec<Tensor<'_>>,
        _cancel: &CancelToken,
    ) -> Result<Vec<Tensor<'static>>, PixlError> {
        // One input is declared, so one is fed: `[1, 3, SIDE, SIDE]`.
        let TensorData::F32(rgb) = &inputs[0].data else {
            return Err(PixlError::invalid_public("image", "is not f32"));
        };
        let pixels = SIDE * SIDE;
        let bright = (0..pixels)
            .map(|i| {
                let mean = (rgb[i] + rgb[pixels + i] + rgb[2 * pixels + i]) / 3.0;
                f32::from(mean > 0.5)
            })
            .collect();
        Ok(vec![Tensor {
            name: "bright".into(),
            shape: vec![1, 1, SIDE, SIDE],
            data: TensorData::F32(bright),
        }])
    }
}

/// The runtime and what it declares.
fn threshold() -> Threshold {
    let tensor = |name: &str, channels| TensorInfo {
        name: name.into(),
        element: ElementType::F32,
        shape: vec![Some(1), Some(channels), Some(SIDE), Some(SIDE)],
    };
    Threshold(ModelDescription {
        inputs: vec![tensor("image", 3)],
        outputs: vec![tensor("bright", 1)],
        metadata: BTreeMap::new(),
    })
}

/// A dark picture with a light square in its middle quarter, as sRGB.
fn picture() -> Image {
    let inside = |v: usize| (SIDE / 4..3 * SIDE / 4).contains(&v);
    let data = (0..SIDE * SIDE)
        .flat_map(|i| {
            let light = inside(i % SIDE) && inside(i / SIDE);
            [if light { 230 } else { 30 }; 3]
        })
        .collect();
    Image {
        width: SIDE as u32,
        height: SIDE as u32,
        channels: 3,
        depth: Depth::Eight,
        data,
        meta: Meta {
            cicp: Some(Cicp {
                primaries: 1,
                transfer: 13,
                matrix: 0,
                full_range: true,
            }),
            ..Meta::default()
        },
    }
}

/// Segments the picture and writes the mask as `port_model.png` (16-bit).
pub fn run(dir: &Path) -> Result<String, Box<dyn Error>> {
    // The id and version go into the report and the cache key.
    let session = ModelSession::client("threshold", "1", Arc::new(threshold()))?;
    let segment = SegmentFrame {
        region: None,
        segmenter: Segmenter::Classes(ClassSegmenter {
            model: session.model(),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("image"),
            scale: InputScale::Unit,
            size: SegmentSize::Fixed {
                width: SIDE as u32,
                height: SIDE as u32,
            },
            fit: SegmentFit::Stretch,
            resampler: Resampler::Bilinear,
            outputs: vec![PlaneSource {
                tensor: "bright".into(),
                layout: TensorLayout::Nchw,
                activation: Activation::None,
                quantity: PlaneQuantity::Coverage,
                planes: vec![PlaneName {
                    indices: vec![0],
                    name: "bright".into(),
                }],
            }],
        }),
        upsample: PlaneUpsample::Resample {
            kernel: Resampler::Nearest,
        },
        refine: None,
        bounds_at: Some(0.5),
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        plane_longest: None,
    };
    let node = |uid, kind, inputs| Node {
        uid: Uid(uid),
        name: String::new(),
        kind,
        curves: Vec::new(),
        inputs,
    };
    let source = NodeKind::Still(Still {
        key: "picture".into(),
    });
    let analysis = NodeKind::ImageAnalysis(ImageAnalysis {
        analysis: ImageAnalysisKind::Segment(segment),
    });
    let image = Input {
        port: "image".into(),
        from: Uid(1),
    };
    let report = render(RenderRequest {
        graph: Graph {
            nodes: vec![
                node(1, source, Vec::new()),
                node(2, analysis, vec![image]),
            ],
            outputs: vec![Output {
                name: "mask".into(),
                from: Uid(2),
            }],
        },
        outputs: vec!["mask".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: Threads::Scoped(2),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources {
            stills: [("picture".to_string(), Arc::new(picture()))].into(),
            plugins: Default::default(),
            frame_sources: Default::default(),
            audio_sources: Default::default(),
            files: Default::default(),
            model_sessions: vec![session],
            fonts: Default::default(),
            gpu_frames: Default::default(),
            meshes: Default::default(),
            pixels: Default::default(),
        },
    })?;
    let Value::Measurement(measured) = &report.outputs[0].1 else {
        return Err("the analysis made no report".into());
    };
    let Some(found) = measured.downcast_ref::<SegmentReport>() else {
        return Err("the report is not a segmentation's".into());
    };
    let plane = &found.planes[0];
    let path = dir.join("port_model.png");
    std::fs::write(&path, &plane.png)?;
    Ok(format!(
        "a mask covering {} of the picture in {}",
        plane.coverage,
        path.display()
    ))
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args_os()
        .nth(1)
        .map_or_else(std::env::temp_dir, PathBuf::from);
    println!("{}", run(&dir)?);
    Ok(())
}
