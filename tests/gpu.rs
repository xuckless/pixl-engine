//! The graph's GPU ports on a real device: every node kind with a kernel is
//! rendered on the CPU (the oracle) and on the GPU, and the raster outputs are
//! held to the parity budget of the kinds that ran (`pixl_engine::parity`).
//!
//! The suite runs on the platform's own backend: Metal on Apple's systems,
//! Vulkan on the others (lavapipe in CI). A machine with no adapter skips it
//! unless `PIXL_GPU_REQUIRED` is set, which makes a missing device fail
//! instead of passing silently:
//!
//! ```sh
//! PIXL_GPU_REQUIRED=1 cargo test --profile ci --features gpu --test gpu
//! ```
//! (on the development PC the built test binary is run on the host: a rootless
//! container cannot open the NVIDIA device nodes)

#![cfg(feature = "gpu")]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use pixl_engine::CameraLog;
use pixl_engine::Curve as ToneCurve;
use pixl_engine::frame::{
    Deinterlace, Field, FrameChroma, FrameFields, FrameLayout, FrameSample, FrameSiting,
    MemoryFrame, PlanarOrder, PlaneAt, RgbOrder, RowSiting, YuvMatrix, YuvPlanes,
};
use pixl_engine::graph::curve::{Curve, Interp, Key, ParamCurve};
use pixl_engine::graph::live::{LiveBrush, LiveDevice, LiveStroke};
use pixl_engine::graph::nodes::comp::{
    alpha_to_plane, encoded_luma_to_plane, luma_to_plane, set_alpha,
};
use pixl_engine::graph::nodes::document::{
    erase_strokes, linear_gradient_fill, liquify, mixer, paint_fill, paint_strokes, path_literal,
    pattern_paint, plane_bevel, plane_blur, plane_offset, plane_stroke_band, radial_gradient_fill,
    ramp_fill, raster_image, smudge, tile_image, vector_fill, vector_stroke, warp_grid,
};
use pixl_engine::graph::nodes::effects::{
    displacement, fractal_noise, glitch, glow, lens_flare, light_rays, mesh_warp,
};
use pixl_engine::graph::nodes::memory_frame::EncodeFrame;
use pixl_engine::graph::nodes::motion::{
    chroma_key, corner_pin, flow_frames, keyer, mask_stabilise, mask_transport,
};
use pixl_engine::graph::nodes::multi::{focus_stack, merge_hdr};
use pixl_engine::graph::nodes::pipeline::encode_file::{
    LinearSpace, OutputSignal, SdrSignal, SdrSpace,
};
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour, decode_file};
use pixl_engine::graph::nodes::pipeline::{
    channels, display_tone_map, expand, framing as framing_node, gamut_compression,
    headroom_ceiling, inspect_plane, master_guard, master_look, peak_limit, plane_image, resample,
    tone_map,
};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::nodes::planes::{
    mask_bidirectional_gradient, mask_depth_range, mask_edges, mask_ellipse, mask_from_plane,
    mask_linear_gradient, mask_polygon, mask_radial_gradient, mask_range, mask_raster, mask_rect,
    mask_strokes, plane_combine, plane_contrast, plane_curve, plane_feather, plane_grow,
    plane_invert, plane_opacity, plane_refine, plane_shift, plane_smooth,
};
use pixl_engine::graph::nodes::text::{glyph_colour_layers, glyph_outlines, glyph_run};
use pixl_engine::graph::nodes::time::{
    frame_blend, frame_source_read, sequence, shutter_integrate, switch, temporal_denoise,
    time_remap,
};
use pixl_engine::graph::nodes::{
    composite, crop as crop_node, gpu_frame_read, grade_ops, mix, place, retime, solid, still,
    transform3,
};
use pixl_engine::graph::value::MeshGeometry;
use pixl_engine::graph::{
    ColourState, FastPath, Frame, FrameProvider, GpuTarget, Graph, ImageValue, Input, Node,
    NodeKind, Output, Pixels, Placement, Rect, Referred, RenderCache, RenderRequest, RenderSpan,
    Resources, Uid, Value,
};
use pixl_engine::parity;
use pixl_engine::*;
use sha2::{Digest, Sha256};

#[path = "common/covered.rs"]
mod covered;
#[path = "common/dng.rs"]
mod dng;
#[path = "documents/cases.rs"]
mod documents;
#[path = "common/font.rs"]
mod font;
#[path = "common/measured.rs"]
mod measured;
#[cfg(feature = "enhance")]
#[path = "common/models.rs"]
mod models;
#[path = "common/under.rs"]
mod under;
#[path = "common/zoomed.rs"]
mod zoomed;

const W: u32 = 16;
const H: u32 = 12;

fn node(id: u64, kind: NodeKind, inputs: &[(&str, u64)]) -> Node {
    node_curves(id, kind, inputs, Vec::new())
}

fn node_curves(id: u64, kind: NodeKind, inputs: &[(&str, u64)], curves: Vec<ParamCurve>) -> Node {
    Node {
        uid: Uid(u128::from(id)),
        name: format!("n{id}"),
        kind: kind.into(),
        curves,
        inputs: inputs
            .iter()
            .map(|(p, u)| Input {
                port: (*p).to_string(),
                from: Uid(u128::from(*u)),
            })
            .collect(),
    }
}

fn graph(nodes: Vec<Node>, out: u64) -> Graph {
    Graph {
        nodes,
        outputs: vec![Output {
            name: "out".into(),
            from: Uid(u128::from(out)),
        }],
    }
}

fn request_at(graph: Graph, placement: Placement, at: Time) -> RenderRequest {
    RenderRequest {
        graph: graph.into(),
        outputs: vec!["out".into()],
        at,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: Resources::empty(),
    }
}

const BACKEND: GpuBackend = if cfg!(target_vendor = "apple") {
    GpuBackend::Metal
} else {
    GpuBackend::Vulkan
};

fn open() -> Option<Arc<GpuSession>> {
    match GpuSession::open(GpuSpec {
        backend: BACKEND,
        adapter: GpuAdapter::HighPerformance,
    }) {
        Ok(session) => Some(session),
        Err(e) => {
            let no_device = matches!(
                &e,
                PixlError::InvalidRequest { field, .. }
                    if field == "gpu.adapter" || field == "gpu.backend"
            );
            if no_device && std::env::var_os("PIXL_GPU_REQUIRED").is_none() {
                eprintln!("skipping GPU parity: {e}");
                None
            } else {
                panic!("opens {BACKEND:?}: {e}");
            }
        }
    }
}

/// Nothing falls back: a backend this build lacks is refused by its field,
/// before any adapter is asked for, so this needs no device.
#[test]
fn a_backend_this_build_lacks_is_refused_by_its_field() {
    let lacked = [
        #[cfg(not(target_os = "macos"))]
        GpuBackend::Metal,
        GpuBackend::WebGpu,
    ];
    for backend in lacked {
        let spec = GpuSpec {
            backend,
            adapter: GpuAdapter::HighPerformance,
        };
        match GpuSession::open(spec) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "gpu.backend", "{backend:?}")
            }
            Err(e) => panic!("{backend:?}: refused, but not by field: {e}"),
            Ok(s) => panic!("{backend:?}: opened {}", s.adapter()),
        }
    }
}

fn sdr() -> ColourState {
    ColourState {
        headroom_nits: None,
        referred: Referred::Display,
        unbounded: false,
    }
}

fn hdr(peak_nits: f32, referred: Referred) -> ColourState {
    ColourState {
        headroom_nits: Some(peak_nits),
        referred,
        unbounded: true,
    }
}

fn rect() -> Rect {
    Rect::new(0, 0, W, H)
}

fn solid_node(id: u64, rgb: [f32; 3], alpha: f32, colour: ColourState) -> Node {
    node(
        id,
        NodeKind::Solid(solid::Solid {
            rect: rect(),
            rgb,
            alpha,
            colour,
        }),
        &[],
    )
}

/// A road of varied pixels to feed filters and grades: a linear gradient
/// across the frame.
fn gradient_node(id: u64) -> Node {
    node(
        id,
        NodeKind::LinearGradientFill(linear_gradient_fill::LinearGradientFill {
            canvas: [W, H],
            stops: vec![
                GradientStopPaint {
                    position: 0.0,
                    colour: [0.03, 0.06, 0.10],
                },
                GradientStopPaint {
                    position: 0.35,
                    colour: [0.45, 0.20, 0.12],
                },
                GradientStopPaint {
                    position: 0.7,
                    colour: [0.20, 0.55, 0.35],
                },
                GradientStopPaint {
                    position: 1.0,
                    colour: [0.95, 0.88, 0.70],
                },
            ],
            start: [0.0, 0.0],
            end: [W as f32, 0.0],
        }),
        &[],
    )
}

fn time_curve() -> Vec<ParamCurve> {
    vec![ParamCurve {
        path: "/rgb/0".into(),
        curve: Curve::Keys(vec![
            Key {
                at: Time {
                    ticks: -2,
                    timescale: 1,
                },
                value: 0.10,
                interp: Interp::Linear,
            },
            Key {
                at: Time {
                    ticks: 0,
                    timescale: 1,
                },
                value: 0.50,
                interp: Interp::Linear,
            },
            Key {
                at: Time {
                    ticks: 2,
                    timescale: 1,
                },
                value: 0.90,
                interp: Interp::Linear,
            },
        ]),
    }]
}

fn framing_identity() -> Framing {
    Framing {
        orientation: Orientation::Normal,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Bilinear,
        crop: None,
        transform: None,
        outside: None,
    }
}

fn path_rect(id: u64) -> Node {
    let k = |x, y| Knot {
        anchor: [x, y],
        in_ctrl: [x, y],
        out_ctrl: [x, y],
    };
    node(
        id,
        NodeKind::PathLiteral(path_literal::PathLiteral {
            path: VectorPath {
                subpaths: vec![Subpath {
                    closed: true,
                    knots: vec![k(2.0, 2.0), k(13.0, 2.0), k(13.0, 10.0), k(2.0, 10.0)],
                    op: PathOp::Combine,
                }],
                fill_rule: FillRule::NonZero,
                inverted: false,
            },
        }),
        &[],
    )
}

fn mask_rect_kind() -> NodeKind {
    NodeKind::MaskRect(mask_rect::MaskRect {
        x0: 0.1,
        y0: 0.15,
        x1: 0.78,
        y1: 0.82,
    })
}

fn mask_polygon_kind() -> NodeKind {
    NodeKind::MaskPolygon(mask_polygon::MaskPolygon {
        polygon: Polygon {
            contours: vec![Contour {
                points: vec![
                    Point { x: 0.15, y: 0.15 },
                    Point { x: 0.85, y: 0.2 },
                    Point { x: 0.75, y: 0.8 },
                    Point { x: 0.25, y: 0.75 },
                ],
            }],
            fill_rule: FillRule::NonZero,
        },
    })
}

fn mask_linear_kind() -> NodeKind {
    NodeKind::MaskLinearGradient(mask_linear_gradient::MaskLinearGradient {
        gradient: LinearGradient {
            from: Point { x: 0.1, y: 0.2 },
            to: Point { x: 0.8, y: 0.9 },
            ramp: Ramp::Smoothstep,
        },
    })
}

fn mask_radial_kind() -> NodeKind {
    NodeKind::MaskRadialGradient(mask_radial_gradient::MaskRadialGradient {
        gradient: RadialGradient {
            centre: Point { x: 0.45, y: 0.55 },
            radii: Radii { x: 0.3, y: 0.22 },
            rotation: 17.0,
            feather: 0.35,
            ramp: Ramp::Smoothstep,
        },
    })
}

/// A rectangle mask over the frame; the common input of the plane cases.
fn rect_mask(id: u64) -> Node {
    node(id, mask_rect_kind(), &[("frame", 1)])
}

fn case_planes() -> Vec<(String, Graph)> {
    let mut cases = Vec::new();
    let mut add = |name: &str, nodes: Vec<Node>, out: u64| {
        cases.push((name.to_string(), graph(nodes, out)));
    };

    // Generators: frame + shape -> Plane.
    add(
        "mask_rect",
        vec![solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()), rect_mask(2)],
        2,
    );
    add(
        "mask_ellipse",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(
                2,
                NodeKind::MaskEllipse(mask_ellipse::MaskEllipse {
                    centre: Point { x: 0.5, y: 0.45 },
                    radii: Radii { x: 0.3, y: 0.22 },
                    rotation: 23.0,
                }),
                &[("frame", 1)],
            ),
        ],
        2,
    );
    add(
        "mask_polygon",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_polygon_kind(), &[("frame", 1)]),
        ],
        2,
    );
    add(
        "mask_linear_gradient",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_linear_kind(), &[("frame", 1)]),
        ],
        2,
    );
    add(
        "mask_bidirectional_gradient",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(
                2,
                NodeKind::MaskBidirectionalGradient(
                    mask_bidirectional_gradient::MaskBidirectionalGradient {
                        gradient: BidirectionalGradient {
                            from: Point { x: 0.05, y: 0.5 },
                            centre: Point { x: 0.5, y: 0.5 },
                            to: Point { x: 0.95, y: 0.5 },
                            ramp: Ramp::Linear,
                        },
                    },
                ),
                &[("frame", 1)],
            ),
        ],
        2,
    );
    add(
        "mask_radial_gradient",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_radial_kind(), &[("frame", 1)]),
        ],
        2,
    );

    // Plane algebra and shapers.
    for mode in [MaskMode::Add, MaskMode::Subtract, MaskMode::Intersect] {
        add(
            &format!("plane_combine_{mode:?}"),
            vec![
                solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
                rect_mask(2),
                node(3, mask_polygon_kind(), &[("frame", 1)]),
                node(
                    4,
                    NodeKind::PlaneCombine(plane_combine::PlaneCombine { mode }),
                    &[("base", 2), ("layer", 3)],
                ),
            ],
            4,
        );
    }
    add(
        "plane_invert",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            rect_mask(2),
            node(
                3,
                NodeKind::PlaneInvert(plane_invert::PlaneInvert {}),
                &[("plane", 2)],
            ),
        ],
        3,
    );
    add(
        "plane_opacity",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            rect_mask(2),
            node(
                3,
                NodeKind::PlaneOpacity(plane_opacity::PlaneOpacity { opacity: 0.37 }),
                &[("plane", 2)],
            ),
        ],
        3,
    );
    add(
        "plane_contrast",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_linear_kind(), &[("frame", 1)]),
            node(
                3,
                NodeKind::PlaneContrast(plane_contrast::PlaneContrast { contrast: 0.45 }),
                &[("plane", 2)],
            ),
        ],
        3,
    );
    add(
        "plane_curve",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_linear_kind(), &[("frame", 1)]),
            node(
                3,
                NodeKind::PlaneCurve(plane_curve::PlaneCurve {
                    values: vec![1.0, 0.1, 0.6, 0.0],
                }),
                &[("plane", 2)],
            ),
        ],
        3,
    );
    for edge in [FeatherEdge::Zero, FeatherEdge::Extend] {
        add(
            &format!("plane_feather_{edge:?}"),
            vec![
                solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
                node(2, mask_linear_kind(), &[("frame", 1)]),
                node(
                    3,
                    NodeKind::PlaneFeather(plane_feather::PlaneFeather {
                        feather: Feather { radius: 0.12, edge },
                    }),
                    &[("plane", 2)],
                ),
            ],
            3,
        );
    }
    add(
        "plane_blur",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_linear_kind(), &[("frame", 1)]),
            node(
                3,
                NodeKind::PlaneBlur(plane_blur::PlaneBlur { sigma: 1.3 }),
                &[("plane", 2)],
            ),
        ],
        3,
    );
    add(
        "plane_offset",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_linear_kind(), &[("frame", 1)]),
            node(
                3,
                NodeKind::PlaneOffset(plane_offset::PlaneOffset {
                    offset: [1.25, -0.75],
                }),
                &[("plane", 2)],
            ),
        ],
        3,
    );
    add(
        "alpha_to_plane",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 0.37, sdr()),
            node(
                2,
                NodeKind::AlphaToPlane(alpha_to_plane::AlphaToPlane {}),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "set_alpha",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 0.37, sdr()),
            solid_node(2, [0.9, 0.1, 0.3], 0.8, sdr()),
            node(
                3,
                NodeKind::AlphaToPlane(alpha_to_plane::AlphaToPlane {}),
                &[("image", 1)],
            ),
            node(
                4,
                NodeKind::SetAlpha(set_alpha::SetAlpha {}),
                &[("image", 2), ("plane", 3)],
            ),
        ],
        4,
    );
    add(
        "mix",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 0.37, sdr()),
            solid_node(2, [0.9, 0.1, 0.3], 0.8, sdr()),
            node(
                3,
                NodeKind::Mix(mix::Mix { opacity: 0.3 }),
                &[("under", 1), ("over", 2)],
            ),
        ],
        3,
    );
    add(
        "luma_to_plane",
        vec![
            solid_node(1, [0.2, 0.5, 0.8], 1.0, sdr()),
            node(
                2,
                NodeKind::LumaToPlane(luma_to_plane::LumaToPlane {}),
                &[("image", 1)],
            ),
        ],
        2,
    );
    cases
}

fn case_exact_time_doc() -> Vec<(String, Graph)> {
    let mut cases = Vec::new();
    let mut add = |name: &str, nodes: Vec<Node>, out: u64| {
        cases.push((name.to_string(), graph(nodes, out)));
    };
    // A box with every layer, unequal borders and ellipse inner corners; a
    // sharp one with a shadow of sigma 0 past the frame's edge.
    let boxes: NodeKind = serde_json::from_value(serde_json::json!({"Boxes": {
    "width": W, "height": H, "boxes": [
        {"rect": [1.3, 0.7, 9.4, 8.2], "radii": [4.0, 2.5, 5.0, 0.0],
         "fill": [0.8, 0.3, 0.1, 0.7],
         "border": {"widths": [1.5, 0.5, 2.0, 1.0], "colour": [0.1, 0.2, 0.9, 0.9]},
         "shadow": {"offset": [1.5, 2.0], "sigma": 1.25, "spread": 0.5,
                    "colour": [0.0, 0.0, 0.0, 0.6]}},
        {"rect": [9.5, 5.25, 12.0, 4.0], "radii": [0.0, 0.0, 0.0, 0.0],
         "fill": [0.2, 0.9, 0.4, 0.5], "border": null,
         "shadow": {"offset": [-2.0, 1.0], "sigma": 0.0, "spread": 0.0,
                    "colour": [0.5, 0.0, 0.5, 1.0]}}
    ]}}))
    .expect("a Boxes payload");
    add("boxes", vec![node(1, boxes.clone(), &[])], 1);
    add(
        "boxes_over",
        vec![gradient_node(1), node(2, boxes, &[("under", 1)])],
        2,
    );
    add(
        "solid",
        vec![solid_node(1, [0.2, 0.45, 0.7], 1.0, sdr())],
        1,
    );
    add(
        "solid_alpha",
        vec![solid_node(1, [0.2, 0.45, 0.7], 0.42, sdr())],
        1,
    );
    add(
        "crop",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::Crop(crop_node::Crop {
                    rect: Rect::new(3, 2, 8, 7),
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "retime",
        vec![
            node_curves(
                1,
                NodeKind::Solid(solid::Solid {
                    rect: rect(),
                    rgb: [0.4, 0.5, 0.6],
                    alpha: 1.0,
                    colour: sdr(),
                }),
                &[],
                time_curve(),
            ),
            node(
                2,
                NodeKind::Retime(retime::Retime {
                    offset: Time {
                        ticks: 1,
                        timescale: 1,
                    },
                    speed: pixl_engine::Speed::Constant(Rational { num: 1, den: 1 }),
                    clamp: None,
                }),
                &[("source", 1)],
            ),
        ],
        2,
    );
    add(
        "time_remap",
        vec![
            node_curves(
                1,
                NodeKind::Solid(solid::Solid {
                    rect: rect(),
                    rgb: [0.4, 0.5, 0.6],
                    alpha: 1.0,
                    colour: sdr(),
                }),
                &[],
                time_curve(),
            ),
            node(
                2,
                NodeKind::TimeRemap(time_remap::TimeRemap { seconds: 1.25 }),
                &[("source", 1)],
            ),
        ],
        2,
    );
    add(
        "switch",
        vec![
            solid_node(1, [0.6, 0.1, 0.1], 1.0, sdr()),
            solid_node(2, [0.1, 0.1, 0.6], 1.0, sdr()),
            node(
                3,
                NodeKind::Switch(switch::Switch {
                    inputs: 2,
                    selector: 1.0,
                }),
                &[("input0", 1), ("input1", 2)],
            ),
        ],
        3,
    );
    add(
        "sequence",
        vec![
            solid_node(1, [0.7, 0.2, 0.1], 1.0, sdr()),
            solid_node(2, [0.1, 0.3, 0.8], 0.8, sdr()),
            node(
                3,
                NodeKind::Sequence(sequence::Sequence {
                    canvas: [W, H],
                    colour: sdr(),
                    clips: vec![
                        sequence::SequenceClip {
                            start: Time {
                                ticks: -2,
                                timescale: 1,
                            },
                            duration: Time {
                                ticks: 5,
                                timescale: 2,
                            },
                            opacity: 1.0,
                            transition_in: sequence::EdgeTransition::Cut,
                            transition_out: sequence::EdgeTransition::Crossfade {
                                duration: Time {
                                    ticks: 1,
                                    timescale: 1,
                                },
                            },
                        },
                        sequence::SequenceClip {
                            start: Time {
                                ticks: -1,
                                timescale: 2,
                            },
                            duration: Time {
                                ticks: 2,
                                timescale: 1,
                            },
                            opacity: 0.9,
                            transition_in: sequence::EdgeTransition::DipToColour {
                                duration: Time {
                                    ticks: 1,
                                    timescale: 1,
                                },
                                colour: [0.1, 0.2, 0.1],
                            },
                            transition_out: sequence::EdgeTransition::Cut,
                        },
                    ],
                }),
                &[("clip0", 1), ("clip1", 2)],
            ),
        ],
        3,
    );
    add(
        "frame_blend",
        vec![
            node_curves(
                1,
                NodeKind::Solid(solid::Solid {
                    rect: rect(),
                    rgb: [0.4, 0.5, 0.6],
                    alpha: 1.0,
                    colour: sdr(),
                }),
                &[],
                time_curve(),
            ),
            node(
                2,
                NodeKind::FrameBlend(frame_blend::FrameBlend {
                    frames: 2,
                    step: Time {
                        ticks: 1,
                        timescale: 1,
                    },
                    decay: 0.6,
                }),
                &[("source", 1)],
            ),
        ],
        2,
    );
    add(
        "shutter_integrate",
        vec![
            node_curves(
                1,
                NodeKind::Solid(solid::Solid {
                    rect: rect(),
                    rgb: [0.4, 0.5, 0.6],
                    alpha: 1.0,
                    colour: sdr(),
                }),
                &[],
                time_curve(),
            ),
            node(
                2,
                NodeKind::ShutterIntegrate(shutter_integrate::ShutterIntegrate {
                    span: 0.8,
                    samples: 5,
                }),
                &[("source", 1)],
            ),
        ],
        2,
    );

    // Document rasterisers.
    let stops = vec![
        GradientStopPaint {
            position: 0.0,
            colour: [0.1, 0.2, 0.8],
        },
        GradientStopPaint {
            position: 0.55,
            colour: [0.8, 0.4, 0.1],
        },
        GradientStopPaint {
            position: 1.0,
            colour: [0.9, 0.9, 0.2],
        },
    ];
    add(
        "linear_gradient_fill",
        vec![node(
            1,
            NodeKind::LinearGradientFill(linear_gradient_fill::LinearGradientFill {
                canvas: [W, H],
                stops: stops.clone(),
                start: [1.0, 0.0],
                end: [W as f32 - 1.0, H as f32],
            }),
            &[],
        )],
        1,
    );
    add(
        "radial_gradient_fill",
        vec![node(
            1,
            NodeKind::RadialGradientFill(radial_gradient_fill::RadialGradientFill {
                canvas: [W, H],
                stops,
                centre: [W as f32 * 0.45, H as f32 * 0.6],
                radius: 7.0,
            }),
            &[],
        )],
        1,
    );
    let ramp = |spread, shape| {
        let stop = |position, colour, alpha| ramp_fill::RampStop {
            position,
            colour,
            alpha,
        };
        NodeKind::RampFill(ramp_fill::RampFill {
            canvas: [W, H],
            to_ramp: [[1.0, 0.2, -1.0], [-0.1, 0.8, 2.0]],
            shape,
            spread,
            stops: vec![
                stop(0.1, [0.1, 0.2, 0.7], 0.2),
                stop(0.5, [0.8, 0.4, 0.1], 1.0),
                stop(0.7, [0.2, 0.9, 0.3], 0.6),
                stop(1.0, [0.9, 0.9, 0.2], 0.9),
            ],
        })
    };
    add(
        "ramp_fill_focus",
        vec![node(
            1,
            ramp(
                ramp_fill::RampSpread::Pad,
                ramp_fill::RampShape::Radial {
                    centre: [W as f32 * 0.5, H as f32 * 0.5],
                    radius: 9.0,
                    focus: [W as f32 * 0.5 + 3.0, H as f32 * 0.5 - 2.0],
                    focus_radius: 1.0,
                },
            ),
            &[],
        )],
        1,
    );
    add(
        "ramp_fill_reflect",
        vec![node(
            1,
            ramp(
                ramp_fill::RampSpread::Reflect,
                ramp_fill::RampShape::Linear {
                    from: [2.0, 1.0],
                    to: [8.0, 4.0],
                },
            ),
            &[],
        )],
        1,
    );
    add(
        "paint_fill",
        vec![
            solid_node(1, [0.2, 0.4, 0.6], 1.0, sdr()),
            node(2, mask_linear_kind(), &[("frame", 1)]),
            node(
                3,
                NodeKind::PaintFill(paint_fill::PaintFill {
                    canvas: [W, H],
                    paint: VectorPaint::RadialGradient {
                        stops: vec![
                            GradientStopPaint {
                                position: 0.0,
                                colour: [0.9, 0.2, 0.1],
                            },
                            GradientStopPaint {
                                position: 1.0,
                                colour: [0.1, 0.2, 0.9],
                            },
                        ],
                        centre: [8.0, 6.0],
                        radius: 7.0,
                    },
                }),
                &[("coverage", 2)],
            ),
        ],
        3,
    );
    add(
        "vector_fill",
        vec![
            path_rect(1),
            node(
                2,
                NodeKind::VectorFill(vector_fill::VectorFill {
                    canvas: [W, H],
                    paint: VectorPaint::LinearGradient {
                        stops: vec![
                            GradientStopPaint {
                                position: 0.0,
                                colour: [0.9, 0.1, 0.2],
                            },
                            GradientStopPaint {
                                position: 1.0,
                                colour: [0.1, 0.8, 0.3],
                            },
                        ],
                        start: [2.0, 2.0],
                        end: [13.0, 10.0],
                    },
                }),
                &[("geometry", 1)],
            ),
        ],
        2,
    );
    let open_path = node(
        1,
        NodeKind::PathLiteral(path_literal::PathLiteral {
            path: VectorPath {
                subpaths: vec![Subpath {
                    closed: false,
                    knots: vec![
                        Knot {
                            anchor: [2.0, 3.0],
                            in_ctrl: [2.0, 3.0],
                            out_ctrl: [4.0, 2.0],
                        },
                        Knot {
                            anchor: [8.0, 5.0],
                            in_ctrl: [7.0, 6.0],
                            out_ctrl: [10.0, 4.0],
                        },
                        Knot {
                            anchor: [13.0, 9.0],
                            in_ctrl: [12.0, 8.0],
                            out_ctrl: [13.0, 9.0],
                        },
                    ],
                    op: PathOp::Combine,
                }],
                fill_rule: FillRule::NonZero,
                inverted: false,
            },
        }),
        &[],
    );
    add(
        "vector_stroke",
        vec![
            open_path,
            node(
                2,
                NodeKind::VectorStroke(vector_stroke::VectorStroke {
                    canvas: [W, H],
                    stroke: VectorStroke {
                        width: 1.8,
                        paint: VectorPaint::Solid([0.2, 0.7, 0.4]),
                        opacity: 0.8,
                        align: StrokeAlign::Centre,
                        cap: LineCap::Round,
                        join: LineJoin::Miter,
                        miter_limit: 4.0,
                        dashes: Vec::new(),
                        dash_offset: 0.0,
                        width_profile: None,
                    },
                }),
                &[("geometry", 1)],
            ),
        ],
        2,
    );

    // A pentagram over many tiles: filled even-odd, and stroked wide, dashed
    // and not. Where coverage is 0 the picture is black and above it the paint,
    // which both devices tell apart (`document::LEAST_COVER`).
    let star = || {
        let knot = |p: [f32; 2]| Knot {
            anchor: p,
            in_ctrl: p,
            out_ctrl: p,
        };
        node(
            1,
            NodeKind::PathLiteral(path_literal::PathLiteral {
                path: VectorPath {
                    subpaths: vec![Subpath {
                        closed: true,
                        knots: [
                            [48.0, 4.0],
                            [72.0, 76.0],
                            [6.0, 30.3],
                            [90.0, 30.3],
                            [24.0, 76.0],
                        ]
                        .map(knot)
                        .to_vec(),
                        op: PathOp::Combine,
                    }],
                    fill_rule: FillRule::EvenOdd,
                    inverted: false,
                },
            }),
            &[],
        )
    };
    add(
        "vector_fill_tiles",
        vec![
            star(),
            node(
                2,
                NodeKind::VectorFill(vector_fill::VectorFill {
                    canvas: [96, 80],
                    paint: VectorPaint::Solid([0.6, 0.3, 0.1]),
                }),
                &[("geometry", 1)],
            ),
        ],
        2,
    );
    for (name, dashes) in [
        ("vector_stroke_tiles", Vec::new()),
        ("vector_stroke_tiles_dashed", vec![3.0, 1.5]),
    ] {
        add(
            name,
            vec![
                star(),
                node(
                    2,
                    NodeKind::VectorStroke(vector_stroke::VectorStroke {
                        canvas: [96, 80],
                        stroke: VectorStroke {
                            width: 5.0,
                            paint: VectorPaint::Solid([0.2, 0.7, 0.4]),
                            opacity: 0.9,
                            align: StrokeAlign::Outside,
                            cap: LineCap::Square,
                            join: LineJoin::Round,
                            miter_limit: 4.0,
                            dashes,
                            dash_offset: 0.0,
                            width_profile: None,
                        },
                    }),
                    &[("geometry", 1)],
                ),
            ],
            2,
        );
    }

    // Place, warps, resampling and framing.
    add(
        "place",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::Transform3(transform3::Transform3 {
                    translate: [0.75, -0.5, 0.0],
                    rotate: [0.0, 0.0, 9.0],
                    scale: [0.9, 0.85, 1.0],
                    anchor: [W as f64 * 0.5, H as f64 * 0.5, 0.0],
                }),
                &[],
            ),
            node(
                3,
                NodeKind::Place(place::Place {
                    resampler: Resampler::Bilinear,
                }),
                &[("image", 1), ("transform", 2)],
            ),
        ],
        3,
    );
    add(
        "place_nearest",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::Transform3(transform3::Transform3 {
                    translate: [1.2, 0.3, 0.0],
                    rotate: [0.0, 0.0, 17.0],
                    scale: [1.05, 0.95, 1.0],
                    anchor: [W as f64 * 0.5, H as f64 * 0.5, 0.0],
                }),
                &[],
            ),
            node(
                3,
                NodeKind::Place(place::Place {
                    resampler: Resampler::Nearest,
                }),
                &[("image", 1), ("transform", 2)],
            ),
        ],
        3,
    );
    add(
        "liquify",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::Liquify(liquify::Liquify {
                    strokes: vec![LiquifyStroke {
                        dabs: vec![LiquifyDab {
                            x: 0.5,
                            y: 0.5,
                            radius: 0.28,
                            push: [2.0, -1.4],
                        }],
                    }],
                    resampler: Resampler::Bilinear,
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "warp_grid",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::WarpGrid(warp_grid::WarpGrid {
                    grid: pixl_engine::WarpGrid {
                        cols: 2,
                        rows: 2,
                        offsets: vec![[0.0, 0.0], [1.5, 0.0], [0.0, -1.0], [0.5, 0.5]],
                    },
                    resampler: Resampler::Bilinear,
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "mesh_warp",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::MeshWarp(mesh_warp::MeshWarp {
                    cols: 2,
                    rows: 2,
                    offsets: vec![[0.0, 0.0], [0.06, 0.0], [0.0, 0.08], [0.04, 0.03]],
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "displacement",
        vec![
            gradient_node(1),
            solid_node(2, [0.8, 0.25, 0.0], 1.0, sdr()),
            node(
                3,
                NodeKind::Displacement(displacement::Displacement { scale: 3.0 }),
                &[("image", 1), ("map", 2)],
            ),
        ],
        3,
    );
    add(
        "corner_pin",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::CornerPin(corner_pin::CornerPin {
                    src: [
                        [0.0, 0.0],
                        [W as f32, 0.0],
                        [W as f32, H as f32],
                        [0.0, H as f32],
                    ],
                    dst: [
                        [1.5, 1.0],
                        [W as f32 - 1.0, 0.5],
                        [W as f32 - 1.5, H as f32 - 0.5],
                        // No pixel within 0.005 of an edge: at 0.5 and at 0.25
                        // one lay exactly on it, where rounding alone says
                        // inside or out.
                        [0.3, H as f32 - 1.0],
                    ],
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    for resampler in [
        Resampler::Nearest,
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        add(
            &format!("resample_{resampler:?}"),
            vec![
                gradient_node(1),
                node(
                    2,
                    NodeKind::Resample(resample::Resample {
                        width: 21,
                        height: 15,
                        resampler,
                    }),
                    &[("image", 1)],
                ),
            ],
            2,
        );
    }
    add(
        "framing_crop",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::Framing(framing_node::Framing {
                    exif_orientation_reset: false,
                    framing: Framing {
                        crop: Some(CropRect {
                            x: 0.1,
                            y: 0.15,
                            width: 0.75,
                            height: 0.7,
                        }),
                        ..framing_identity()
                    },
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    // Every turn, over a crop off both axes; one turned and then warped.
    for (name, orientation, rotate_degrees) in [
        ("framing_flip_h", Orientation::FlipHorizontal, 0.0),
        ("framing_turn_180", Orientation::Rotate180, 0.0),
        ("framing_flip_v", Orientation::FlipVertical, 0.0),
        ("framing_transpose", Orientation::Transpose, 0.0),
        ("framing_turn_90", Orientation::Rotate90, 0.0),
        ("framing_transverse", Orientation::Transverse, 0.0),
        ("framing_turn_270", Orientation::Rotate270, 0.0),
        ("framing_turn_and_rotate", Orientation::Rotate90, 7.0),
    ] {
        add(
            name,
            vec![
                gradient_node(1),
                node(
                    2,
                    NodeKind::Framing(framing_node::Framing {
                        exif_orientation_reset: false,
                        framing: Framing {
                            orientation,
                            rotate_degrees,
                            crop: Some(CropRect {
                                x: 0.2,
                                y: 0.25,
                                width: 0.5,
                                height: 0.45,
                            }),
                            outside: (rotate_degrees != 0.0).then_some(Outside::Refuse),
                            ..framing_identity()
                        },
                    }),
                    &[("image", 1)],
                ),
            ],
            2,
        );
    }
    add(
        "framing_rotate",
        vec![
            solid_node(1, [0.3, 0.55, 0.75], 0.8, sdr()),
            node(
                2,
                NodeKind::Framing(framing_node::Framing {
                    exif_orientation_reset: false,
                    framing: Framing {
                        rotate_degrees: 11.0,
                        rotate_resampler: Resampler::Bilinear,
                        crop: Some(CropRect {
                            x: 0.15,
                            y: 0.15,
                            width: 0.7,
                            height: 0.7,
                        }),
                        outside: Some(Outside::Transparent),
                        ..framing_identity()
                    },
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );

    // Composites: all 27 modes, in linear working and one in encoded sRGB.
    let modes = [
        BlendMode::Normal,
        BlendMode::Dissolve,
        BlendMode::Darken,
        BlendMode::Multiply,
        BlendMode::ColourBurn,
        BlendMode::LinearBurn,
        BlendMode::DarkerColour,
        BlendMode::Lighten,
        BlendMode::Screen,
        BlendMode::ColourDodge,
        BlendMode::Add,
        BlendMode::LighterColour,
        BlendMode::Overlay,
        BlendMode::SoftLight,
        BlendMode::HardLight,
        BlendMode::VividLight,
        BlendMode::LinearLight,
        BlendMode::PinLight,
        BlendMode::HardMix,
        BlendMode::Difference,
        BlendMode::Exclusion,
        BlendMode::Subtract,
        BlendMode::Divide,
        BlendMode::Hue,
        BlendMode::Saturation,
        BlendMode::Colour,
        BlendMode::Luminosity,
    ];
    let encoded_srgb = GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    };
    for mode in modes {
        add(
            &format!("composite_{mode:?}"),
            vec![
                solid_node(1, [0.22, 0.48, 0.73], 0.85, sdr()),
                solid_node(2, [0.72, 0.18, 0.38], 0.8, sdr()),
                node(
                    3,
                    NodeKind::Composite(composite::Composite {
                        blend: Blend {
                            mode,
                            space: GradeSpace::LinearWorking,
                        },
                        opacity: 0.72,
                    }),
                    &[("under", 1), ("over", 2)],
                ),
            ],
            3,
        );
    }
    add(
        "composite_encoded_srgb_mask",
        vec![
            solid_node(1, [0.22, 0.48, 0.73], 0.85, sdr()),
            solid_node(2, [0.72, 0.18, 0.38], 0.8, sdr()),
            node(3, mask_linear_kind(), &[("frame", 1)]),
            node(
                4,
                NodeKind::Composite(composite::Composite {
                    blend: Blend {
                        mode: BlendMode::SoftLight,
                        space: encoded_srgb,
                    },
                    opacity: 0.65,
                }),
                &[("under", 1), ("over", 2), ("mask", 3)],
            ),
        ],
        4,
    );
    for mode in [BlendMode::Multiply, BlendMode::Dissolve] {
        add(
            &format!("layer_mix_{mode:?}"),
            vec![
                solid_node(1, [0.22, 0.48, 0.73], 0.85, sdr()),
                solid_node(2, [0.72, 0.18, 0.38], 0.8, sdr()),
                node(
                    3,
                    NodeKind::LayerMix(composite::LayerMix {
                        blend: Blend {
                            mode,
                            space: GradeSpace::LinearWorking,
                        },
                        opacity: 0.72,
                    }),
                    &[("under", 1), ("over", 2)],
                ),
            ],
            3,
        );
    }
    cases
}

fn case_master() -> Vec<(String, Graph)> {
    let mut cases = Vec::new();
    let mut add = |name: &str, nodes: Vec<Node>, out: u64| {
        cases.push((name.to_string(), graph(nodes, out)));
    };
    add(
        "tone_map",
        vec![
            solid_node(1, [1.4, 1.1, 0.7], 1.0, hdr(1000.0, Referred::Display)),
            node(
                2,
                NodeKind::ToneMap(tone_map::ToneMap {
                    operator: ToneMapOperator::Bt2390,
                    mode: ToneMapMode::MaxRgb,
                    source_peak_nits: 1000.0,
                    target_peak_nits: 203.0,
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "expand",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::Expand(expand::Expand {
                    operator: ExpandOperator::Linear {
                        sdr_white_nits: 203.0,
                    },
                    peak_nits: 1000.0,
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "peak_limit",
        vec![
            solid_node(1, [6.0, 2.0, 0.5], 1.0, hdr(4000.0, Referred::Display)),
            node(
                2,
                NodeKind::PeakLimit(peak_limit::PeakLimit {
                    peak_nits: 1000.0,
                    limit: HdrLimit::Rolloff {
                        knee_nits: 500.0,
                        source_max_nits: 2000.0,
                    },
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "headroom_ceiling",
        vec![
            solid_node(1, [3.0, 2.0, 1.0], 1.0, hdr(1000.0, Referred::Display)),
            node(
                2,
                NodeKind::HeadroomCeiling(headroom_ceiling::HeadroomCeiling {
                    peak: MasterPeak::Measured,
                    ceiling: Ceiling::Nits(300.0),
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "display_tone_map",
        vec![
            solid_node(1, [1.7, 1.3, 0.9], 1.0, hdr(1000.0, Referred::Display)),
            node(
                2,
                NodeKind::DisplayToneMap(display_tone_map::DisplayToneMap {
                    peak: MasterPeak::Measured,
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "display_tone_map_grey",
        vec![
            solid_node(1, [1.7, 1.7, 1.7], 1.0, hdr(1000.0, Referred::Display)),
            node(
                2,
                NodeKind::DisplayToneMap(display_tone_map::DisplayToneMap {
                    peak: MasterPeak::Nits(292.6),
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "gamut_compression_stated",
        vec![
            solid_node(1, [0.85, 0.15, 0.05], 1.0, sdr()),
            node(
                2,
                NodeKind::GamutCompression(gamut_compression::GamutCompression {
                    target: gamut_compression::GamutCompressionTarget::DisplayP3,
                    reach: MasterReach::Stated(2.0),
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "gamut_compression_measured",
        vec![
            solid_node(1, [0.85, 0.15, 0.05], 1.0, sdr()),
            node(
                2,
                NodeKind::GamutCompression(gamut_compression::GamutCompression {
                    target: gamut_compression::GamutCompressionTarget::Rec2020,
                    reach: MasterReach::Measured,
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    // ConvertTo's: a stated output's primaries (sRGB), the guard first; the
    // input's green below 0 in PixlRGB is not a colour.
    for (name, reach) in [
        ("gamut_compression_stated_target", MasterReach::Stated(2.0)),
        (
            "gamut_compression_stated_target_measured",
            MasterReach::Measured,
        ),
    ] {
        add(
            name,
            vec![
                solid_node(1, [0.85, -0.05, 0.05], 1.0, sdr()),
                node(
                    2,
                    NodeKind::GamutCompression(gamut_compression::GamutCompression {
                        target: gamut_compression::GamutCompressionTarget::Stated {
                            primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
                        },
                        reach,
                    }),
                    &[("image", 1)],
                ),
            ],
            2,
        );
    }
    add(
        "master_look_pixl",
        vec![
            solid_node(1, [0.4, 0.3, 0.2], 1.0, hdr(1000.0, Referred::Scene)),
            node(
                2,
                NodeKind::MasterLook(master_look::MasterLook {
                    look: master_look::MasterLookKind::Pixl { version: 1 },
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "master_look_profile_tone",
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::MasterLook(master_look::MasterLook {
                    look: master_look::MasterLookKind::ProfileTone {
                        points: vec![[0.0, 0.0], [0.25, 0.28], [0.75, 0.78], [1.0, 1.0]],
                    },
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    add(
        "inspect_headroom",
        vec![
            solid_node(1, [1.4, 1.1, 0.7], 1.0, hdr(1000.0, Referred::Display)),
            node(
                2,
                NodeKind::InspectPlane(inspect_plane::InspectPlane {
                    inspect: inspect_plane::InspectKind::Headroom { stops: 2.0 },
                }),
                &[("image", 1)],
            ),
        ],
        2,
    );
    cases
}

fn enc_srgb() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::Srgb,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn grade_graph(space: GradeSpace, ops: Vec<GradeOp>) -> Graph {
    graph(
        vec![
            gradient_node(1),
            node(
                2,
                NodeKind::GradeOps(grade_ops::GradeOps { space, ops }),
                &[("image", 1)],
            ),
        ],
        2,
    )
}

fn bands() -> HslBands {
    HslBands {
        red: BandAdjust {
            hue: 8.0,
            saturation: 0.1,
            luminance: 0.05,
        },
        orange: BandAdjust::IDENTITY,
        yellow: BandAdjust::IDENTITY,
        green: BandAdjust::IDENTITY,
        aqua: BandAdjust::IDENTITY,
        blue: BandAdjust {
            hue: -6.0,
            saturation: -0.1,
            luminance: -0.15,
        },
        purple: BandAdjust::IDENTITY,
        magenta: BandAdjust::IDENTITY,
        smoothing: None,
    }
}

fn cube_3d() -> String {
    let mut s = String::from("LUT_3D_SIZE 2\n");
    for b in 0..2 {
        for g in 0..2 {
            for r in 0..2 {
                s.push_str(&format!("{r} {g} {b}\n"));
            }
        }
    }
    s
}

fn vignette(amount: f32, style: VignetteStyle) -> Vignette {
    Vignette {
        amount,
        midpoint: 0.45,
        roundness: 0.15,
        feather: 0.3,
        style,
        centre: Point { x: 0.5, y: 0.5 },
        half_size: Point { x: 0.52, y: 0.52 },
        rotation_degrees: 0.0,
    }
}

fn case_grades() -> Vec<(String, Graph)> {
    let mut cases = Vec::new();
    let mut add = |name: &str, space: GradeSpace, ops: Vec<GradeOp>| {
        cases.push((name.to_string(), grade_graph(space, ops)));
    };
    add(
        "grade_primary",
        enc_srgb(),
        vec![GradeOp::Primary(Primary {
            exposure: 0.35,
            lift: Rgb {
                r: 0.02,
                g: 0.01,
                b: 0.0,
            },
            gamma: Rgb {
                r: 1.05,
                g: 1.0,
                b: 0.97,
            },
            gain: Rgb {
                r: 1.1,
                g: 1.0,
                b: 0.95,
            },
            contrast: 1.15,
            contrast_pivot: 0.4,
            saturation: 1.1,
            hue_shift: 12.0,
        })],
    );
    add(
        "grade_luma_primary",
        enc_srgb(),
        vec![GradeOp::LumaPrimary(LumaPrimary {
            lift: 0.02,
            gamma: 1.1,
            gain: 1.05,
            mix: 0.7,
        })],
    );
    add(
        "grade_tone",
        enc_srgb(),
        vec![GradeOp::Tone(Tone {
            highlights: -0.4,
            shadows: 0.3,
            whites: 0.15,
            blacks: -0.1,
            smoothing: None,
            base: None,
        })],
    );
    add(
        "grade_tone_local_laplacian",
        enc_srgb(),
        vec![GradeOp::Tone(Tone {
            highlights: -0.35,
            shadows: 0.25,
            whites: 0.0,
            blacks: 0.0,
            smoothing: None,
            base: Some(ToneBase::LocalLaplacian(LocalLaplacianBase {
                radius: 0.08,
                sigma: 0.2,
                spacing: 0.05,
            })),
        })],
    );
    add(
        "grade_hsl_bands",
        enc_srgb(),
        vec![GradeOp::HslBands(bands())],
    );
    add(
        "grade_dehaze",
        enc_srgb(),
        vec![GradeOp::Dehaze(Dehaze {
            amount: 0.35,
            radius: 0.02,
            smoothing: None,
        })],
    );
    add(
        "grade_white_balance",
        GradeSpace::LinearWorking,
        vec![GradeOp::WhiteBalance(WhiteBalance {
            temperature_kelvin: 5200.0,
            tint: 0.02,
        })],
    );
    add(
        "grade_channel_mixer",
        enc_srgb(),
        vec![GradeOp::ChannelMixer(ChannelMixer {
            red: Rgb {
                r: 1.05,
                g: 0.05,
                b: -0.02,
            },
            green: Rgb {
                r: 0.02,
                g: 0.95,
                b: 0.03,
            },
            blue: Rgb {
                r: 0.01,
                g: 0.02,
                b: 1.02,
            },
        })],
    );
    add(
        "grade_gain_balance",
        enc_srgb(),
        vec![GradeOp::GainBalance(GainBalance {
            temperature_kelvin: 5600.0,
            tint: -0.01,
            hold_luminance: true,
        })],
    );
    add(
        "grade_levels",
        enc_srgb(),
        vec![GradeOp::Levels(Levels {
            black: -0.05,
            white: 1.05,
            gamma: 0.9,
        })],
    );
    add(
        "grade_threshold",
        enc_srgb(),
        vec![GradeOp::Threshold(Threshold { level: 0.45 })],
    );
    add(
        "grade_posterize",
        enc_srgb(),
        vec![GradeOp::Posterize(Posterize { levels: 5 })],
    );
    add(
        "grade_gradient_map",
        enc_srgb(),
        vec![GradeOp::GradientMap(GradientMap {
            stops: vec![
                GradientStop {
                    position: 0.0,
                    colour: Rgb {
                        r: 0.05,
                        g: 0.02,
                        b: 0.1,
                    },
                },
                GradientStop {
                    position: 0.5,
                    colour: Rgb {
                        r: 0.8,
                        g: 0.3,
                        b: 0.1,
                    },
                },
                GradientStop {
                    position: 1.0,
                    colour: Rgb {
                        r: 0.9,
                        g: 0.9,
                        b: 0.7,
                    },
                },
            ],
        })],
    );
    add(
        "grade_cdl",
        enc_srgb(),
        vec![GradeOp::Cdl(Cdl {
            slope: Rgb {
                r: 1.1,
                g: 1.0,
                b: 0.95,
            },
            offset: Rgb {
                r: 0.02,
                g: 0.0,
                b: -0.01,
            },
            power: Rgb {
                r: 1.05,
                g: 1.0,
                b: 1.1,
            },
            saturation: 1.1,
        })],
    );
    add(
        "grade_add_color",
        enc_srgb(),
        vec![GradeOp::AddColour(AddColour {
            colour: Rgb {
                r: 0.05,
                g: 0.03,
                b: 0.01,
            },
            space: ColourSpaceRef::Srgb,
            amount: 0.6,
        })],
    );
    add(
        "grade_fill",
        enc_srgb(),
        vec![GradeOp::Fill(Fill {
            colour: Rgb {
                r: 0.6,
                g: 0.3,
                b: 0.2,
            },
            space: ColourSpaceRef::Srgb,
        })],
    );
    add(
        "grade_vibrance",
        enc_srgb(),
        vec![GradeOp::Vibrance(Vibrance {
            amount: 0.4,
            skin_protection: 0.3,
            smoothing: None,
        })],
    );
    let curve = |pts: &[(f32, f32)]| ToneCurve {
        points: pts.iter().map(|&(x, y)| CurvePoint { x, y }).collect(),
    };
    add(
        "grade_curves",
        enc_srgb(),
        vec![GradeOp::Curves(Curves {
            master: Some(curve(&[(0.0, 0.0), (0.5, 0.55), (1.0, 1.0)])),
            red: Some(curve(&[(0.0, 0.02), (1.0, 1.0)])),
            green: None,
            blue: None,
            luma_vs_saturation: Some(curve(&[(0.0, 1.0), (1.0, 0.9)])),
            hue_vs_saturation: None,
            hue_vs_hue: Some(curve(&[(0.0, 5.0), (1.0, -5.0)])),
            hue_vs_luma: None,
            saturation_vs_saturation: Some(curve(&[(0.0, 1.1), (1.0, 0.9)])),
            refine_saturation: None,
        })],
    );
    add(
        "grade_parametric_curve",
        enc_srgb(),
        vec![GradeOp::ParametricCurve(ParametricCurve {
            shadows: 0.1,
            darks: -0.05,
            lights: 0.1,
            highlights: -0.1,
            splits: CurveSplits {
                low: 0.25,
                mid: 0.5,
                high: 0.75,
            },
            reach: CurveReach::HalfGap,
        })],
    );
    add(
        "grade_selective_color",
        enc_srgb(),
        vec![GradeOp::SelectiveColour(SelectiveColour {
            adjustments: vec![SelectiveAdjustment {
                colour: ColourFamily::Reds,
                cyan: 0.2,
                magenta: -0.1,
                yellow: 0.1,
                black: 0.0,
            }],
            relative: false,
        })],
    );
    for ood in [
        OutOfDomain::Clamp,
        OutOfDomain::ScaleHeadroom,
        OutOfDomain::ExtendSlope,
    ] {
        add(
            &format!("grade_lut_3d_{ood:?}"),
            enc_srgb(),
            vec![GradeOp::Lut {
                lut: LutRef::Cube(cube_3d()),
                amount: 0.8,
                out_of_domain: ood,
            }],
        );
    }
    add(
        "grade_lut_1d",
        enc_srgb(),
        vec![GradeOp::Lut {
            lut: LutRef::Cube("LUT_1D_SIZE 3\n0 0 0\n0.5 0.5 0.5\n1 1 1\n".into()),
            amount: 0.7,
            out_of_domain: OutOfDomain::Clamp,
        }],
    );
    for (tag, v) in [
        (
            "exposure",
            vignette(-0.5, VignetteStyle::Exposure { highlights: 0.4 }),
        ),
        (
            "color_priority",
            vignette(0.4, VignetteStyle::ColourPriority),
        ),
        ("paint_overlay", vignette(0.3, VignetteStyle::PaintOverlay)),
    ] {
        add(
            &format!("grade_vignette_{tag}"),
            enc_srgb(),
            vec![GradeOp::Vignette(v)],
        );
    }
    add(
        "grade_grain",
        enc_srgb(),
        vec![GradeOp::Grain(Grain {
            amount: 0.18,
            size: 0.01,
            roughness: 0.4,
            seed: 12_345,
            response: GrainResponse::Midtones,
            chroma: ChromaGrain::NONE,
        })],
    );
    add(
        "grade_grain_chroma_curve",
        enc_srgb(),
        vec![GradeOp::Grain(Grain {
            amount: 0.12,
            size: 0.01,
            roughness: 0.3,
            seed: 9,
            response: GrainResponse::Curve(curve(&[(0.0, 0.8), (0.5, 1.0), (1.0, 0.6)])),
            chroma: ChromaGrain {
                amount: 0.08,
                size: 2.0,
            },
        })],
    );
    add(
        "grade_color_grade",
        enc_srgb(),
        vec![GradeOp::ColourGrade(ColourGrade {
            shadows: Wheel::IDENTITY,
            midtones: Wheel {
                hue: 120.0,
                saturation: 0.3,
                luminance: 0.05,
            },
            highlights: Wheel::IDENTITY,
            global: Wheel::IDENTITY,
            blending: 0.4,
            balance: 0.1,
            smoothing: None,
        })],
    );
    add(
        "grade_log_wheels",
        enc_srgb(),
        vec![GradeOp::LogWheels(LogWheels {
            shadow: Rgb {
                r: 0.02,
                g: -0.01,
                b: 0.01,
            },
            midtone: Rgb {
                r: 0.0,
                g: 0.02,
                b: -0.01,
            },
            highlight: Rgb {
                r: 0.01,
                g: 0.0,
                b: 0.02,
            },
            offset: Rgb {
                r: 0.005,
                g: 0.005,
                b: 0.005,
            },
            low_range: 0.25,
            high_range: 0.75,
            transition: 0.1,
            smoothing: None,
        })],
    );
    cases
}

fn on(session: &Arc<GpuSession>) -> Placement {
    Placement::Gpu(GpuTarget {
        session: session.clone(),
        device_outputs: Vec::new(),
        fast: Vec::new(),
    })
}

fn check_cases(session: &Arc<GpuSession>, cases: Vec<(String, Graph)>) {
    let requests = cases
        .into_iter()
        .map(|(name, g)| (name, request_at(g, on(session), Time::ZERO)))
        .collect();
    check_requests(requests);
}

fn check_requests(cases: Vec<(String, RenderRequest)>) {
    let mut failures = Vec::new();
    for (name, req) in cases {
        let gpu = req.placement.clone();
        match parity(req, gpu) {
            Ok(p) if p.within => {
                eprintln!("ok   {name} (budget {:?}): {:?}", p.budget, p.outputs);
            }
            Ok(p) => {
                let detail = p
                    .outputs
                    .iter()
                    .map(|o| format!("{o:?}"))
                    .collect::<Vec<_>>()
                    .join("; ");
                failures.push(format!("{name}: parity failed ({detail})"));
            }
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "GPU parity failures:\n  {}",
        failures.join("\n  ")
    );
}

#[test]
fn planes_and_masks_hold_parity() {
    let Some(s) = open() else { return };
    eprintln!("adapter: {} ({:.1} ms)", s.adapter(), s.open_ms());
    check_cases(&s, case_planes());
}

#[test]
fn exact_time_and_document_ports_hold_parity() {
    let Some(s) = open() else { return };
    check_cases(&s, case_exact_time_doc());
}

#[test]
fn master_and_tone_ports_hold_parity() {
    let Some(s) = open() else { return };
    check_cases(&s, case_master());
}

/// A session compiles a chain of the pixel kernels a grade runs until the whole
/// one is there, so which a render takes depends on what came before it: the
/// picture may not.
#[test]
fn a_chain_of_some_kernels_is_the_whole_one() {
    let (Some(small), Some(whole)) = (open(), open()) else {
        return;
    };
    whole.prepare(&Threads::Scoped(8)).unwrap();
    let mut cases = case_grades();
    cases.extend(case_master());
    for (name, graph) in cases {
        let [some, all] = [&small, &whole].map(|s| {
            let request = request_at(graph.clone(), on(s), Time::ZERO);
            let report = pixl_engine::graph::render(request).unwrap();
            let samples = match &report.outputs[0].1 {
                Value::Image(image) => match &image.rgb {
                    Pixels::Cpu(samples) => samples.clone(),
                    Pixels::Gpu(_) => panic!("{name}: left on the device"),
                },
                Value::Plane(plane) => plane.data.clone(),
                // A measurement, made of the same pictures.
                _ => Vec::new(),
            };
            samples.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        });
        assert!(some == all, "{name}");
    }
}

#[test]
fn grade_ops_hold_parity() {
    let Some(s) = open() else { return };
    check_cases(&s, case_grades());
}

/// A frame's ramp `(x + ½) / W` is brought to half its size on the device:
/// `(x + ½) · 2 / W` where the filter stays inside.
#[test]
fn a_gpu_frame_at_a_proxy_scale_is_made_at_that_scale() {
    let Some(s) = open() else { return };
    let bytes: Vec<u8> = (0..W * H)
        .flat_map(|i| [((i % W) as f32 + 0.5) / W as f32; 3])
        .flat_map(f32::to_le_bytes)
        .collect();
    let spec = GpuFrameSpec {
        width: W,
        height: H,
        sample: GpuSample::F32,
        alpha: false,
    };
    let frame = GpuFrame::upload(s.clone(), spec, &bytes).expect("upload");
    let read = NodeKind::GpuFrameRead(gpu_frame_read::GpuFrameRead {
        key: "frame".into(),
        colour: sdr(),
    });
    let mut req = request_at(graph(vec![node(1, read, &[])], 1), on(&s), Time::ZERO);
    req.scale = Rational { num: 1, den: 2 };
    req.resources.gpu_frames.insert("frame".into(), frame);
    let (got, _) = samples_of(req);
    let (w, h) = (W as usize / 2, H as usize / 2);
    assert_eq!(got.len(), w * h * 3);
    for y in 0..h {
        for x in 1..w - 1 {
            let want = (x as f32 + 0.5) * 2.0 / W as f32;
            let v = got[(y * w + x) * 3];
            assert!((v - want).abs() < 1e-4, "({x}, {y}): {v} != {want}");
        }
    }
}

#[test]
fn gpu_frame_read_equals_the_uploaded_pixels() {
    let Some(s) = open() else { return };
    // A frame reads back as uploaded in each sample width, with and without
    // alpha, at an odd pixel count (an F16 RGB frame then isn't a whole
    // number of 4-byte words).
    let (w, h) = (257u32, 3u32);
    for sample in [GpuSample::F16, GpuSample::F32] {
        for alpha in [false, true] {
            let ch = if alpha { 4 } else { 3 };
            let values = (0..(w * h) as usize * ch).map(|i| {
                if alpha && i % 4 == 3 {
                    (i % 97) as f32 / 96.0
                } else {
                    (i as f32 * 0.37).sin() * 3.0
                }
            });
            let bytes: Vec<u8> = match sample {
                GpuSample::F16 => values
                    .flat_map(|v| half::f16::from_f32(v).to_le_bytes())
                    .collect(),
                GpuSample::F32 => values.flat_map(f32::to_le_bytes).collect(),
            };
            let spec = GpuFrameSpec {
                width: w,
                height: h,
                sample,
                alpha,
            };
            let frame = GpuFrame::upload(s.clone(), spec, &bytes).expect("upload");
            assert!(
                frame.read_back().expect("read back") == bytes,
                "{sample:?} alpha {alpha}: the readback differs"
            );
        }
    }
    let pixels: Vec<f32> = (0..W * H * 3)
        .map(|i| match i % 3 {
            0 => 0.1 + 0.8 * (i as f32 / (W * H * 3) as f32),
            1 => 0.25,
            _ => 0.75,
        })
        .collect();
    let bytes: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
    let frame = GpuFrame::upload(
        s.clone(),
        GpuFrameSpec {
            width: W,
            height: H,
            sample: GpuSample::F32,
            alpha: false,
        },
        &bytes,
    )
    .expect("upload");
    assert_eq!(frame.read_back().expect("read back"), bytes);
    let g = graph(
        vec![node(
            1,
            NodeKind::GpuFrameRead(gpu_frame_read::GpuFrameRead {
                key: "frame".into(),
                colour: sdr(),
            }),
            &[],
        )],
        1,
    );
    let mut req = request_at(g, on(&s), Time::ZERO);
    req.resources.gpu_frames.insert("frame".into(), frame);
    let report = pixl_engine::graph::render(req).expect("render the frame");
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("a frame renders an image");
    };
    let got = img.rgb.cpu().expect("CPU pixels of the readback");
    assert_eq!(got.len(), pixels.len());
    for (i, (a, b)) in pixels.iter().zip(got).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "sample {i}");
    }
}

/// Node `out`'s samples, rendered.
fn samples_of(req: RenderRequest) -> (Vec<f32>, Vec<bool>) {
    let report = pixl_engine::graph::render(req).expect("renders");
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("an image");
    };
    (
        img.rgb.cpu().expect("read back").to_vec(),
        report.nodes.iter().map(|n| n.cache_hit).collect(),
    )
}

/// A source kept whole on the CPU is uploaded once, and a GPU node reads the
/// part each render asks, as it would with no cache.
#[test]
fn a_source_kept_whole_is_uploaded_once() {
    let Some(s) = open() else { return };
    let pixels = Arc::new(CallerPixels {
        width: W,
        height: H,
        channels: 3,
        samples: PixelSamples::F32(
            (0..W * H * 3)
                .map(|i| i as f32 / (W * H * 3) as f32)
                .collect(),
        ),
    });
    let cache = RenderCache::new(1 << 20);
    let rois = [Rect::new(3, 2, 5, 4), Rect::new(0, 0, 2, 2)];
    for (k, roi) in rois.into_iter().enumerate() {
        let run = |cache: Option<Arc<RenderCache>>| {
            let source = NodeKind::PixelSource(PixelSource {
                key: "frame".into(),
                colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            });
            let luma = NodeKind::LumaToPlane(luma_to_plane::LumaToPlane {});
            let g = graph(
                vec![node(1, source, &[]), node(2, luma, &[("image", 1)])],
                2,
            );
            let place = Placement::PerNode {
                gpu: GpuTarget {
                    session: s.clone(),
                    device_outputs: Vec::new(),
                    fast: Vec::new(),
                },
                cpu_nodes: vec![Uid(1)],
            };
            let mut req = request_at(g, place, Time::ZERO);
            req.roi = Some(roi);
            req.cache = cache;
            req.resources.pixels.insert("frame".into(), pixels.clone());
            let report = pixl_engine::graph::render(req).expect("renders");
            let Value::Plane(p) = &report.outputs[0].1 else {
                panic!("a plane");
            };
            let uploaded = report
                .transfers
                .iter()
                .any(|t| t.uid == Uid(1) && t.direction == TransferDirection::Upload);
            (p.data.to_vec(), report.nodes[0].cache_hit, uploaded)
        };
        let (kept, hit, uploaded) = run(Some(cache.clone()));
        assert_eq!(kept, run(None).0, "{roi:?}");
        assert_eq!((hit, uploaded), (k > 0, k == 0), "{roi:?}");
    }
}

/// A cache holds what an uncached render makes, and another frame under the
/// same key is another picture.
#[test]
fn a_cached_gpu_render_knows_its_frame() {
    let Some(s) = open() else { return };
    let upload = |v: f32| {
        let bytes: Vec<u8> = (0..W * H * 3).flat_map(|_| v.to_le_bytes()).collect();
        GpuFrame::upload(
            s.clone(),
            GpuFrameSpec {
                width: W,
                height: H,
                sample: GpuSample::F32,
                alpha: false,
            },
            &bytes,
        )
        .expect("upload")
    };
    let cache = RenderCache::new(1 << 26);
    let request = |frame: &Arc<GpuFrame>| {
        let g = graph(
            vec![node(
                1,
                NodeKind::GpuFrameRead(gpu_frame_read::GpuFrameRead {
                    key: "frame".into(),
                    colour: sdr(),
                }),
                &[],
            )],
            1,
        );
        let mut req = request_at(g, on(&s), Time::ZERO);
        req.resources
            .gpu_frames
            .insert("frame".into(), frame.clone());
        req.cache = Some(cache.clone());
        req
    };
    let (a, b) = (upload(0.25), upload(0.75));
    let n = (W * H * 3) as usize;
    assert_eq!(samples_of(request(&a)), (vec![0.25; n], vec![false]));
    assert_eq!(samples_of(request(&a)), (vec![0.25; n], vec![true]));
    assert_eq!(samples_of(request(&b)), (vec![0.75; n], vec![false]));
}

/// Uploads alternating with dispatches, past what a recording writes before it
/// submits (14 layers of 12 MiB): buffers the queued work has finished with are
/// written again, and no layer is read after another took its room.
#[test]
fn uploads_onto_reused_buffers_equal_the_cpu() {
    const SIDE: u32 = 1024;
    const LAYERS: u64 = 14;
    let Some(s) = open() else { return };
    let mut nodes = Vec::new();
    let mut under = 1;
    for k in 1..=LAYERS {
        nodes.push(node(
            k,
            NodeKind::PixelSource(PixelSource {
                key: format!("layer{k}"),
                colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            }),
            &[],
        ));
        if k > 1 {
            nodes.push(node(
                100 + k,
                NodeKind::Composite(composite::Composite {
                    blend: Blend {
                        mode: BlendMode::Normal,
                        space: GradeSpace::LinearWorking,
                    },
                    opacity: 0.5,
                }),
                &[("under", under), ("over", k)],
            ));
            under = 100 + k;
        }
    }
    let Placement::Gpu(gpu) = on(&s) else {
        panic!("on() is a whole-GPU placement");
    };
    let placement = Placement::PerNode {
        gpu,
        cpu_nodes: (1..=LAYERS).map(|k| Uid(u128::from(k))).collect(),
    };
    let mut req = request_at(graph(nodes, under), placement, Time::ZERO);
    for k in 1..=LAYERS {
        let samples = vec![k as f32 / LAYERS as f32; (SIDE * SIDE * 3) as usize];
        req.resources.pixels.insert(
            format!("layer{k}"),
            Arc::new(CallerPixels {
                width: SIDE,
                height: SIDE,
                channels: 3,
                samples: PixelSamples::F32(samples),
            }),
        );
    }
    check_requests(vec![("uploads_onto_reused_buffers".to_string(), req)]);
}

/// A value the cache keeps keeps its buffer: renders of the same sizes after it
/// take others.
#[test]
fn a_cached_value_is_not_written_over() {
    let Some(s) = open() else { return };
    let cache = RenderCache::new(1 << 24);
    // `over` laid half over 0.25.
    let request = |over: f32| {
        let nodes = vec![
            solid_node(1, [0.25; 3], 1.0, sdr()),
            solid_node(2, [over; 3], 1.0, sdr()),
            node(
                3,
                NodeKind::Composite(composite::Composite {
                    blend: Blend {
                        mode: BlendMode::Normal,
                        space: GradeSpace::LinearWorking,
                    },
                    opacity: 0.5,
                }),
                &[("under", 1), ("over", 2)],
            ),
        ];
        let mut req = request_at(graph(nodes, 3), on(&s), Time::ZERO);
        req.cache = Some(cache.clone());
        req
    };
    let n = (W * H * 3) as usize;
    assert_eq!(samples_of(request(0.75)).0, vec![0.5; n]);
    for over in [0.0, 1.0, 0.5] {
        let _ = samples_of(request(over));
    }
    let (kept, hits) = samples_of(request(0.75));
    assert_eq!(kept, vec![0.5; n]);
    assert!(hits.contains(&true), "{hits:?}");
}

/// Whether this build checks every GPU node as it is made: `device`'s
/// validation gate, restated.
fn validated() -> bool {
    cfg!(debug_assertions) || std::env::var("PIXL_GPU_VALIDATE").as_deref() == Ok("1")
}

/// Node 2, a solid of 4.0 and alpha `alpha` with `weight` of its red and of its
/// green mixed into red, laid at `opacity` over 0.25 by node 4.
fn graded_layer(weight: f32, alpha: f32, opacity: f32) -> Vec<Node> {
    let mixer = GradeOp::ChannelMixer(ChannelMixer {
        red: Rgb {
            r: weight,
            g: weight,
            b: 0.0,
        },
        ..ChannelMixer::IDENTITY
    });
    vec![
        solid_node(1, [4.0; 3], alpha, sdr()),
        node(
            2,
            NodeKind::GradeOps(grade_ops::GradeOps {
                space: GradeSpace::LinearWorking,
                ops: vec![mixer],
            }),
            &[("image", 1)],
        ),
        solid_node(3, [0.25; 3], 1.0, sdr()),
        node(
            4,
            NodeKind::Composite(composite::Composite {
                blend: Blend {
                    mode: BlendMode::Normal,
                    space: GradeSpace::LinearWorking,
                },
                opacity,
            }),
            &[("under", 3), ("over", 2)],
        ),
    ]
}

/// A value kept unchecked is checked by the first render that reads it from the
/// cache, and by no later one.
#[test]
fn a_cached_value_is_checked_once() {
    let Some(s) = open() else { return };
    let cache = RenderCache::new(1 << 24);
    let grade = format!("nodes[{}]", Uid(2));
    // Whether node 2 was a hit, and the checks it had.
    let run = |opacity: f32| {
        let nodes = graded_layer(0.5, 1.0, opacity);
        let mut req = request_at(graph(nodes, 4), on(&s), Time::ZERO);
        req.cache = Some(cache.clone());
        let report = pixl_engine::graph::render(req).expect("renders");
        (
            report.nodes.iter().any(|n| n.uid == Uid(2) && n.cache_hit),
            report.checks.iter().filter(|c| c.stage == grade).count(),
        )
    };
    // Made and kept, and no check is due yet.
    assert_eq!(run(0.5), (false, usize::from(validated())));
    // Another layer over the same grade: its first reader from the cache.
    assert_eq!(run(0.25), (true, usize::from(!validated())));
    assert_eq!(run(0.75), (true, 0));
}

/// A bad value kept by a render whose output hides it is refused by each render
/// that reads it from the cache.
#[test]
fn a_bad_cached_value_is_refused_when_read() {
    let Some(s) = open() else { return };
    let cache = RenderCache::new(1 << 24);
    // 3e38 × 4 is infinite; a clear layer lays none of it.
    let run = |out: u64| {
        let nodes = graded_layer(3e38, 0.0, 0.5);
        let mut req = request_at(graph(nodes, out), on(&s), Time::ZERO);
        req.cache = Some(cache.clone());
        pixl_engine::graph::render(req)
    };
    let refused = |out: u64| match run(out) {
        Err(PixlError::Invariant { stage, .. }) => {
            assert_eq!(stage, format!("nodes[{}]", Uid(2)))
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("node {out} renders an infinity"),
    };
    // With validation on, the render that makes it refuses it.
    if validated() {
        refused(4);
        return;
    }
    run(4).expect("hidden under a clear layer");
    refused(2);
    refused(2);
}

/// A render refused by what its counts say is not kept: the same request is
/// refused again, not answered from the cache.
#[test]
fn a_refused_gpu_render_is_refused_again() {
    use serde_json::{Value, json};
    let Some(s) = open() else { return };
    let of = |kind: Value| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let nodes = vec![
        node(
            1,
            of(
                json!({"Transform3": {"translate": [0.0, 0.0, -5.0], "rotate": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        ),
        node(
            2,
            of(
                json!({"SceneMesh": {"geometry": {"Primitive": {"Plane": {"width": 3.0, "height": 3.0}}},
                "morph": [], "skin": "AsBound", "material": {"base_colour": [0.8, 0.6, 0.4],
                "alpha": 1.0, "base_colour_texture": "Untextured",
                "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                    "occlusion": "Untextured", "emissive": "Untextured"},
                "shading": "Unlit", "alpha_mode": "Opaque", "faces": "Both"}}}),
            ),
            &[("transform", 1)],
        ),
        node(
            3,
            of(
                json!({"Transform3": {"translate": [0.0, 0.0, 0.0], "rotate": [0.0, 0.0, 0.0],
                "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        ),
        node(
            4,
            of(
                json!({"Camera": {"projection": {"Orthographic": {"height": 4.0,
                "depth": "Unclipped"}}, "depth_of_field": "Off",
                "frame": {"x": 0, "y": 0, "width": 16, "height": 16}}}),
            ),
            &[("transform", 3)],
        ),
        // Ten stops over an SDR render: far past its headroom.
        node(
            5,
            of(
                json!({"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": "None", "reflections": "None",
                "exposure_stops": 10.0, "colour": {"headroom_nits": null,
                "referred": "Display", "unbounded": false}}}),
            ),
            &[("scene", 2), ("camera", 4)],
        ),
    ];
    let cache = RenderCache::new(1 << 26);
    for attempt in 0..2 {
        let mut req = request_at(graph(nodes.clone(), 5), on(&s), Time::ZERO);
        req.cache = Some(cache.clone());
        match pixl_engine::graph::render(req) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert!(field.contains("colour.headroom_nits"), "{field}")
            }
            other => panic!("attempt {attempt}: {other:?}"),
        }
    }
}

/// A render left on the device goes into a texture and comes back as a frame,
/// each value rounded to a half once.
#[test]
fn a_render_passes_through_a_texture() {
    let Some(s) = open() else { return };
    let on = Placement::Gpu(GpuTarget {
        session: s.clone(),
        device_outputs: vec!["out".into()],
        fast: Vec::new(),
    });
    let g = graph(vec![gradient_node(1)], 1);
    let report = pixl_engine::graph::render(request_at(g, on, Time::ZERO)).expect("render");
    let Value::Image(image) = &report.outputs[0].1 else {
        panic!("a gradient renders an image");
    };
    let pixl_engine::graph::Pixels::Gpu(rgb) = &image.rgb else {
        panic!("the output left the device");
    };
    let spec = GpuTextureSpec {
        width: W,
        height: H,
        sample: GpuTexel::F16,
    };
    let texture = GpuTexture::own(s.clone(), spec).expect("texture");
    texture.write(image).expect("write");
    let frame = texture.frame().expect("frame");
    let bytes = frame.read_back().expect("read back");
    let halves: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(half::f16::from_le_bytes([b[0], b[1]])))
        .collect();
    let want = rgb.read_back().expect("the render");
    assert_eq!(halves.len(), want.len() / 3 * 4);
    for (got, want) in halves
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<3>().0)
    {
        for (g, w) in got.iter().zip(want) {
            // Half a step of a half below 1.
            assert!((g - w).abs() <= 0.5 / 2048.0, "{g} for {w}");
        }
        assert_eq!(got[3], 1.0);
    }
}

/// A retouch starts from the picture the device kept: every render equals the
/// same render with no cache, and the steps that picture has had are not run
/// again.
#[test]
fn a_retouch_starts_from_the_picture_the_device_kept() {
    use serde_json::json;
    let Some(s) = open() else { return };
    let step = |kind: &str, x: f32| {
        json!({kind: {
            "shape": {"Circle": {"centre": {"x": x, "y": 0.5}, "radius": 0.08}},
            "source_offset": {"x": 0.1, "y": 0.0},
            "feather": {"radius": 0.02, "edge": "Extend"},
            "refine": null,
            "opacity": 1.0,
        }})
    };
    let all = [
        step("Clone", 0.3),
        step("Heal", 0.4),
        step("Clone", 0.5),
        step("Clone", 0.6),
    ];
    // One picture: another of the same samples is another input.
    let given = picture(3, 0.0);
    let run = |count: usize, cache: Option<Arc<RenderCache>>| {
        let source = node(
            1,
            NodeKind::PixelSource(PixelSource {
                key: "in".into(),
                colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            }),
            &[],
        );
        let retouch: NodeKind = serde_json::from_value(json!({"Retouch": {
            "retouch": {"space": "LinearWorking", "steps": &all[..count]}, "channels": 3}}))
        .expect("a retouch");
        let nodes = vec![source, node(2, retouch, &[("image", 1)])];
        let Placement::Gpu(gpu) = on(&s) else {
            panic!("on() is a whole-GPU placement");
        };
        let placement = Placement::PerNode {
            gpu,
            cpu_nodes: vec![Uid(1)],
        };
        let mut req = request_at(graph(nodes, 2), placement, Time::ZERO);
        req.resources.pixels.insert("in".into(), Arc::clone(&given));
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let bits: Vec<u32> = img
            .rgb
            .cpu()
            .expect("read back")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let reused = report
            .nodes
            .iter()
            .filter_map(|n| n.detail.as_deref())
            .map(|d| d.matches("the cache kept").count())
            .sum::<usize>();
        (bits, reused)
    };
    let cache = RenderCache::new(1 << 28);
    for (count, want) in [(2, 0), (3, 0), (4, 2)] {
        let (got, reused) = run(count, Some(Arc::clone(&cache)));
        assert_eq!((reused, got), (want, run(count, None).0), "{count} steps");
    }
}

/// A `GradeOps` with a cache keeps its picture before the op being dragged
/// and starts there the next time, bit for bit what an uncached render makes;
/// a change to an op before it makes it again.
#[test]
fn a_grade_starts_from_the_picture_kept_before_the_dragged_op() {
    use serde_json::json;
    let Some(s) = open() else { return };
    // One picture: another of the same samples is another input.
    let given = picture(3, 0.0);
    let primary = |exposure: f32, saturation: f32| {
        json!({"Primary": {"exposure": exposure, "lift": {"r": 0.0, "g": 0.0, "b": 0.0},
            "gamma": {"r": 1.0, "g": 1.0, "b": 1.0}, "gain": {"r": 1.0, "g": 1.0, "b": 1.0},
            "contrast": 1.0, "contrast_pivot": 0.4, "saturation": saturation,
            "hue_shift": 0.0}})
    };
    let blur = json!({"GaussianBlur": {"sigma": 1.5}});
    let mask = json!({"edge": null, "invert": false, "components": [{"mode": "Add",
        "opacity": 1.0, "invert": false, "refine": null, "smooth": 0.0, "contrast": 0.0,
        "shift": 0.0, "feather": {"radius": 0.05, "edge": "Zero"},
        "shape": {"RadialGradient": {"centre": {"x": 0.5, "y": 0.5},
            "radii": {"x": 0.7, "y": 0.4}, "rotation": 15.0, "feather": 0.4,
            "ramp": "Smoothstep"}}}]});
    let masked = json!({"Masked": {"mask": mask, "opacity": 1.0, "ops": [blur]}});
    let dehaze = json!({"Dehaze": {"amount": 0.4, "radius": 0.05, "smoothing": null}});
    let run = |exposure: f32, saturation: f32, cache: Option<Arc<RenderCache>>| {
        let source = node(
            1,
            NodeKind::PixelSource(PixelSource {
                key: "in".into(),
                colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            }),
            &[],
        );
        let ops = json!([
            primary(exposure, 1.0),
            blur,
            masked,
            dehaze,
            primary(0.0, saturation)
        ]);
        let grade: NodeKind =
            serde_json::from_value(json!({"GradeOps": {"space": "LinearWorking", "ops": ops}}))
                .expect("grade ops");
        let nodes = vec![source, node(2, grade, &[("image", 1)])];
        let mut req = request_at(graph(nodes, 2), on(&s), Time::ZERO);
        req.resources.pixels.insert("in".into(), Arc::clone(&given));
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let bits: Vec<u32> = img
            .rgb
            .cpu()
            .expect("read back")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let resumed = report
            .nodes
            .iter()
            .filter_map(|n| n.detail.as_deref())
            .any(|d| d.contains("the cache kept"));
        (bits, resumed)
    };
    let cache = RenderCache::new(1 << 28);
    // The first render, the drag's first frame (which keeps), its second
    // (which starts there), an early op changed, and the drag again.
    for (k, (exposure, saturation, want)) in [
        (0.2, 1.0, false),
        (0.2, 1.1, false),
        (0.2, 1.2, true),
        (0.5, 1.2, false),
        (0.5, 1.3, false),
        (0.5, 1.4, true),
    ]
    .into_iter()
    .enumerate()
    {
        let (got, resumed) = run(exposure, saturation, Some(Arc::clone(&cache)));
        assert_eq!(resumed, want, "render {k}");
        assert_eq!(got, run(exposure, saturation, None).0, "render {k}");
    }
}

/// A long grade dropped at any moment ends cancelled or as the whole, and the
/// next render, on the cache the dropped one shared, has the bits of one made
/// before any was dropped.
#[test]
fn a_dropped_long_grade_leaves_the_next_one_its_bits() {
    use serde_json::json;
    use std::time::Duration;
    let Some(s) = open() else { return };
    // Enough pixels and ops that the render is handed over in many parts.
    let canvas = [2048u32, 1536];
    let run = |exposure: f32,
               cache: Option<Arc<RenderCache>>,
               cancel: Option<Arc<CancelToken>>|
     -> Result<Vec<u32>, PixlError> {
        let stop = |position, colour| GradientStopPaint { position, colour };
        let source = node(
            1,
            NodeKind::LinearGradientFill(linear_gradient_fill::LinearGradientFill {
                canvas,
                stops: vec![stop(0.0, [0.05, 0.2, 0.6]), stop(1.0, [0.9, 0.6, 0.1])],
                start: [0.0, 0.0],
                end: canvas.map(|side| side as f32),
            }),
            &[],
        );
        let primary = |exposure: f32| {
            json!({"Primary": {"exposure": exposure, "lift": {"r": 0.0, "g": 0.0, "b": 0.0},
                "gamma": {"r": 1.0, "g": 1.0, "b": 1.0}, "gain": {"r": 1.0, "g": 1.0, "b": 1.0},
                "contrast": 1.1, "contrast_pivot": 0.4, "saturation": 1.1,
                "hue_shift": 0.0}})
        };
        let blur = json!({"GaussianBlur": {"sigma": 3.0}});
        let dehaze = json!({"Dehaze": {"amount": 0.4, "radius": 0.02, "smoothing": null}});
        let denoise = json!({"Denoise": {"luminance": 0.5, "luminance_detail": 0.5,
            "colour": 0.5, "colour_detail": 0.5, "reach": 0.1}});
        let ops = json!([
            primary(exposure),
            blur,
            primary(0.1),
            denoise,
            blur,
            primary(-0.1),
            dehaze,
            blur,
            primary(0.05),
            blur,
            primary(-0.05),
            blur
        ]);
        let grade: NodeKind =
            serde_json::from_value(json!({"GradeOps": {"space": "LinearWorking", "ops": ops}}))
                .expect("grade ops");
        let nodes = vec![source, node(2, grade, &[("image", 1)])];
        let mut req = request_at(graph(nodes, 2), on(&s), Time::ZERO);
        req.cache = cache;
        req.cancel = cancel;
        let report = pixl_engine::graph::render(req)?;
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let samples = img.rgb.cpu().expect("read back");
        Ok(samples.iter().map(|v| v.to_bits()).collect())
    };
    // An exposure each moment, so that every dropped render has its work to do.
    let moments = [0u64, 1, 2, 5, 10, 20]
        .into_iter()
        .zip([0.1f32, 0.15, 0.2, 0.25, 0.3, 0.35]);
    let wants: Vec<Vec<u32>> = moments
        .clone()
        .map(|(_, exposure)| run(exposure, None, None).expect("renders"))
        .collect();
    let cache = RenderCache::new(1 << 29);
    for ((delay, exposure), want) in moments.zip(&wants) {
        let token = CancelToken::new();
        let got = std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(delay));
                token.cancel();
            });
            run(exposure, Some(Arc::clone(&cache)), Some(Arc::clone(&token)))
        });
        match got {
            Ok(got) => assert!(got == *want, "dropped after {delay} ms: other bits"),
            Err(e) => assert!(
                matches!(e, PixlError::Cancelled { .. }),
                "dropped after {delay} ms: {e}"
            ),
        }
        let next = run(exposure, Some(Arc::clone(&cache)), None).expect("renders");
        assert!(next == *want, "the render after one dropped at {delay} ms");
    }
}

/// A masked group runs only over the rectangle its mask can mark, grown by
/// its ops' reaches. It holds parity with the CPU, and its bytes are those of
/// the ops run over the whole canvas and mixed through the same mask
/// (`LayerMix`, the group's own kernel), at the picture's middle and edges,
/// whole and over a region. The grain shows that the part knows its place.
#[test]
fn a_masked_group_runs_where_its_mask_is_and_gives_the_whole_canvass_bytes() {
    use serde_json::json;
    let Some(s) = open() else { return };
    let component = |shape: serde_json::Value, invert: bool| {
        json!({"edge": null, "invert": false, "components": [{"mode": "Add",
            "opacity": 1.0, "invert": invert, "refine": null, "smooth": 0.0,
            "contrast": 0.0, "shift": 0.0,
            "feather": {"radius": 0.02, "edge": "Zero"}, "shape": shape}]})
    };
    let radial = |x: f32, y: f32| {
        json!({"RadialGradient": {"centre": {"x": x, "y": y},
            "radii": {"x": 0.15, "y": 0.12}, "rotation": 20.0, "feather": 0.4,
            "ramp": "Smoothstep"}})
    };
    let linear = json!({"LinearGradient": {"from": {"x": 1.0, "y": 0.5},
        "to": {"x": 0.8, "y": 0.45}, "ramp": "Linear"}});
    let brush = |a: [f32; 2], b: [f32; 2]| {
        let dab = |p: [f32; 2]| json!({"x": p[0], "y": p[1], "radius": 0.1, "pressure": 1.0});
        json!({"Strokes": {"strokes": [{"dabs": [dab(a), dab(b)],
            "softness": 0.5, "flow": 1.0}]}})
    };
    let masks = [
        ("radial_middle", component(radial(0.5, 0.5), false)),
        ("radial_corner", component(radial(0.02, 0.03), false)),
        ("gradient_edge", component(linear, false)),
        (
            "brush_middle",
            component(brush([0.45, 0.5], [0.55, 0.55]), false),
        ),
        (
            "brush_edge",
            component(brush([1.0, 0.2], [0.9, -0.05]), false),
        ),
        ("inverted", component(radial(0.5, 0.5), true)),
    ];
    let ops = [
        GradeOp::GaussianBlur(GaussianBlur { sigma: 1.0 }),
        GradeOp::LocalContrast(LocalContrast {
            amount: 0.6,
            radius: 0.02,
            midtones: 0.3,
        }),
        GradeOp::Grain(Grain {
            amount: 0.18,
            size: 0.01,
            roughness: 0.4,
            seed: 12_345,
            response: GrainResponse::Midtones,
            chroma: ChromaGrain::NONE,
        }),
    ];
    let given = picture(3, 0.0);
    let source = node(
        1,
        NodeKind::PixelSource(PixelSource {
            key: "in".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::None,
        }),
        &[],
    );
    let graded = |ops: Vec<GradeOp>| {
        node(
            2,
            NodeKind::GradeOps(grade_ops::GradeOps {
                space: GradeSpace::LinearWorking,
                ops,
            }),
            &[("image", 1)],
        )
    };
    let request = |nodes: Vec<Node>, out: u64, roi: Option<Rect>| {
        let mut req = request_at(graph(nodes, out), on(&s), Time::ZERO);
        req.roi = roi;
        req.resources.pixels.insert("in".into(), Arc::clone(&given));
        req
    };
    let bits = |req: RenderRequest| -> Vec<u32> {
        samples_of(req).0.iter().map(|v| v.to_bits()).collect()
    };
    let opacity = 0.8;
    let mut parities = Vec::new();
    for (name, mask) in masks {
        let group: GradeOp = serde_json::from_value(
            json!({"Masked": {"mask": mask, "opacity": opacity, "ops": ops}}),
        )
        .expect("a masked group");
        // The ops over the whole canvas, mixed over the picture.
        let mut whole = vec![source.clone(), graded(ops.to_vec())];
        let mask: Mask = serde_json::from_value(mask).expect("a mask");
        let plane =
            pixl_engine::graph::lower::masks::mask_to_nodes(&mask, Uid(9), Uid(1), &mut whole)
                .expect("mask nodes");
        let mut mix = node(
            3,
            NodeKind::LayerMix(composite::LayerMix {
                blend: Blend::NORMAL,
                opacity,
            }),
            &[("under", 1), ("over", 2)],
        );
        mix.inputs.push(Input {
            port: "mask".into(),
            from: plane,
        });
        whole.push(mix);
        for roi in [None, Some(Rect::new(20, 8, 70, 48))] {
            let grouped = vec![source.clone(), graded(vec![group.clone()])];
            let got = bits(request(grouped.clone(), 2, roi));
            assert!(
                got == bits(request(whole.clone(), 3, roi)),
                "{name} {roi:?}: the part differs from the whole canvas"
            );
            parities.push((format!("{name} {roi:?}"), request(grouped, 2, roi)));
        }
    }
    check_requests(parities);
}

/// A Dehaze inside an `Adjustment`, alone and in a masked group, keeps the
/// light it measured, until what stands under it changes.
#[test]
fn an_adjustments_kept_light_is_the_measured_one() {
    use serde_json::json;
    let Some(s) = open() else { return };
    let given = picture(3, 0.0);
    let dehaze = json!({"Dehaze": {"amount": 0.4, "radius": 0.05, "smoothing": null}});
    let mask = json!({"edge": null, "invert": false, "components": [{"mode": "Add",
        "opacity": 1.0, "invert": false, "refine": null, "smooth": 0.0, "contrast": 0.0,
        "shift": 0.0, "feather": {"radius": 0.05, "edge": "Zero"},
        "shape": {"RadialGradient": {"centre": {"x": 0.5, "y": 0.5},
            "radii": {"x": 0.7, "y": 0.4}, "rotation": 15.0, "feather": 0.4,
            "ramp": "Smoothstep"}}}]});
    let run = |sigma: f32, cache: Option<Arc<RenderCache>>| {
        let source = node(
            1,
            NodeKind::PixelSource(PixelSource {
                key: "in".into(),
                colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                range: SignalRange::Full,
                alpha: PixelAlpha::None,
            }),
            &[],
        );
        let blur = json!({"GaussianBlur": {"sigma": sigma}});
        let masked = json!({"Masked": {"mask": mask, "opacity": 0.8, "ops": [blur, dehaze]}});
        let layer = json!({"name": "", "enabled": true, "opacity": 1.0, "mask": null,
            "blend": {"mode": "Normal", "space": "LinearWorking"},
            "stages": [{"space": "LinearWorking", "ops": [blur, dehaze, masked]}]});
        let adjustment: NodeKind = serde_json::from_value(json!({"Adjustment": {"layer": layer,
            "opacity": 1.0, "blend": {"mode": "Normal", "space": "LinearWorking"}}}))
        .expect("an adjustment");
        let nodes = vec![source, node(2, adjustment, &[("backdrop", 1)])];
        let mut req = request_at(graph(nodes, 2), on(&s), Time::ZERO);
        req.resources.pixels.insert("in".into(), Arc::clone(&given));
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let samples = img.rgb.cpu().expect("read back");
        samples.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    let cache = RenderCache::new(1 << 28);
    // Measured, then kept; then another picture under the Dehaze.
    for sigma in [1.5, 1.5, 3.0, 3.0] {
        assert_eq!(
            run(sigma, Some(Arc::clone(&cache))),
            run(sigma, None),
            "sigma {sigma}"
        );
    }
}

/// With Dehaze's light and Denoise's noise kept and not, every part the device
/// makes is its own whole render's bits, cut.
#[test]
fn a_part_is_the_devices_whole_cut_with_the_measure_kept_and_not() {
    let Some(s) = open() else { return };
    measured::every_part_is_the_whole_cut(on(&s));
}

/// A camera that moved draws what it draws with no cache, and does not send
/// the scene's table of faces (nor, with shadows, its maps' views) again.
#[test]
fn a_moved_camera_reuses_the_scenes_faces_and_maps() {
    use serde_json::{Value as Json, json};
    let Some(s) = open() else { return };
    let of = |kind: Json| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let pose = |id, translate: [f64; 3], rotate: [f64; 3]| {
        node(
            id,
            of(
                json!({"Transform3": {"translate": translate, "rotate": rotate,
                "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        )
    };
    let mesh = |id, geometry: Json, at: u64| {
        node(
            id,
            of(
                json!({"SceneMesh": {"geometry": {"Primitive": geometry}, "morph": [],
                "skin": "AsBound", "material": {"base_colour": [0.8, 0.6, 0.4], "alpha": 1.0,
                "base_colour_texture": "Untextured",
                "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                    "occlusion": "Untextured", "emissive": "Untextured"},
                "shading": {"MetallicRoughness": {"metallic": 0.5, "roughness": 0.3,
                    "emissive": [0.0, 0.0, 0.0]}},
                "alpha_mode": "Opaque", "faces": "Both"}}}),
            ),
            &[("transform", at)],
        )
    };
    let run = |x: f64, shadows: &Json, reflections: &Json, cache: Option<Arc<RenderCache>>| {
        let nodes = vec![
            pose(1, [0.0, 0.0, -5.0], [25.0, 35.0, 0.0]),
            pose(2, [0.0, -1.0, -5.0], [-80.0, 0.0, 0.0]),
            pose(3, [x, 0.2, 0.0], [0.0, 0.0, 0.0]),
            pose(4, [1.0, 2.0, -2.0], [-60.0, 20.0, 0.0]),
            mesh(5, json!({"Box": {"size": [1.0, 1.0, 1.0]}}), 1),
            mesh(6, json!({"Plane": {"width": 6.0, "height": 5.0}}), 2),
            node(
                7,
                of(json!({"SceneLight": {"light": {"colour": [1.0, 0.9, 0.8],
                    "kind": {"Directional": {"illuminance_lux": 300.0}}}}})),
                &[("transform", 4)],
            ),
            node(
                8,
                of(json!({"SceneMerge": {}})),
                &[("scenes", 5), ("scenes", 6), ("scenes", 7)],
            ),
            node(
                9,
                of(json!({"Camera": {"projection": {"Perspective": {
                    "field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 0.5,
                    "far": "Infinite"}}, "depth_of_field": "Off",
                    "frame": {"x": 0, "y": 0, "width": 64, "height": 48}}})),
                &[("transform", 3)],
            ),
            node(
                10,
                of(
                    json!({"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": shadows,
                    "reflections": reflections, "exposure_stops": 0.0,
                    "colour": {"headroom_nits": 10000.0, "referred": "Display",
                        "unbounded": true}}}),
                ),
                &[("scene", 8), ("camera", 9)],
            ),
        ];
        let mut req = request_at(graph(nodes, 10), on(&s), Time::ZERO);
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let bits: Vec<u32> = img
            .rgb
            .cpu()
            .expect("read back")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let sent: u64 = report
            .transfers
            .iter()
            .filter(|t| t.direction == TransferDirection::Upload)
            .map(|t| t.bytes)
            .sum();
        (bits, sent)
    };
    // The box's 12 triangles and the plane's 2, 21 words each.
    let table = (12 + 2) * 21 * 4;
    // Two materials of 89 words, made anew only where a traced tree follows them.
    let materials = 2 * 89 * 4;
    // The card's meshes: the box's 24 vertices and the plane's 4 at 4 words,
    // 14 triangles at 5.
    let meshes = ((24 + 4) * 4 + (12 + 2) * 5) * 4;
    let none = json!("None");
    let maps = json!({"Maps": {"size": 128, "bias": 0.01, "softness": 1}});
    let traced = json!({"Traced": {"samples": 4, "max_roughness": 1.0, "bias": 0.01}});
    for (name, shadows, reflections, kept) in [
        ("plain", &none, &none, table + meshes + materials),
        ("shadows", &maps, &none, table + meshes + materials),
        ("reflections", &none, &traced, table + meshes),
    ] {
        let cache = RenderCache::new(1 << 28);
        run(0.0, shadows, reflections, Some(Arc::clone(&cache)));
        for x in [0.4, -0.3] {
            let (got, sent) = run(x, shadows, reflections, Some(Arc::clone(&cache)));
            let (want, whole) = run(x, shadows, reflections, None);
            assert!(got == want, "{name} at {x}");
            if name == "shadows" {
                assert!(whole - sent > kept, "{name} at {x}: {whole} then {sent}");
            } else {
                assert_eq!(whole - sent, kept, "{name} at {x}");
            }
        }
    }
}

/// A mesh moved, turned, recoloured, hidden and added again, a light turned
/// and dimmed: each frame with one cache is the frame with none, to the bit,
/// on both executors, with and without shadows and reflections; on the device
/// what the edit does not read is not sent again.
#[test]
fn an_edited_scene_keeps_what_the_edit_does_not_read() {
    use serde_json::{Value as Json, json};
    let Some(s) = open() else { return };
    let of = |kind: Json| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let pose = |id, translate: [f64; 3], rotate: [f64; 3]| {
        node(
            id,
            of(
                json!({"Transform3": {"translate": translate, "rotate": rotate,
                "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        )
    };
    let mesh = |id, geometry: Json, colour: [f64; 3], at: u64| {
        node(
            id,
            of(
                json!({"SceneMesh": {"geometry": {"Primitive": geometry}, "morph": [],
                "skin": "AsBound", "material": {"base_colour": colour, "alpha": 1.0,
                "base_colour_texture": "Untextured",
                "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                    "occlusion": "Untextured", "emissive": "Untextured"},
                "shading": {"MetallicRoughness": {"metallic": 0.5, "roughness": 0.3,
                    "emissive": [0.0, 0.0, 0.0]}},
                "alpha_mode": "Opaque", "faces": "Both"}}}),
            ),
            &[("transform", at)],
        )
    };
    #[derive(Clone, Copy)]
    struct Frame {
        at: f64,
        turn: f64,
        green: f64,
        shown: bool,
        sun: f64,
        lux: f64,
    }
    let base = Frame {
        at: 0.0,
        turn: 35.0,
        green: 0.6,
        shown: true,
        sun: -60.0,
        lux: 300.0,
    };
    let run = |f: Frame,
               shadows: &Json,
               reflections: &Json,
               placement: Placement,
               cache: Option<Arc<RenderCache>>| {
        let mut merged = vec![("scenes", 6), ("scenes", 7)];
        if f.shown {
            merged.insert(0, ("scenes", 5));
        }
        let nodes = vec![
            pose(1, [f.at, 0.0, -5.0], [25.0, f.turn, 0.0]),
            pose(2, [0.0, -1.0, -5.0], [-80.0, 0.0, 0.0]),
            pose(3, [0.0, 0.2, 0.0], [0.0, 0.0, 0.0]),
            pose(4, [1.0, 2.0, -2.0], [f.sun, 20.0, 0.0]),
            mesh(
                5,
                json!({"Box": {"size": [1.0, 1.0, 1.0]}}),
                [0.8, f.green, 0.4],
                1,
            ),
            mesh(
                6,
                json!({"Plane": {"width": 6.0, "height": 5.0}}),
                [0.8, 0.6, 0.4],
                2,
            ),
            node(
                7,
                of(json!({"SceneLight": {"light": {"colour": [1.0, 0.9, 0.8],
                    "kind": {"Directional": {"illuminance_lux": f.lux}}}}})),
                &[("transform", 4)],
            ),
            node(8, of(json!({"SceneMerge": {}})), &merged),
            node(
                9,
                of(json!({"Camera": {"projection": {"Perspective": {
                    "field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 0.5,
                    "far": "Infinite"}}, "depth_of_field": "Off",
                    "frame": {"x": 0, "y": 0, "width": 64, "height": 48}}})),
                &[("transform", 3)],
            ),
            node(
                10,
                of(
                    json!({"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": shadows,
                    "reflections": reflections, "exposure_stops": 0.0,
                    "colour": {"headroom_nits": 10000.0, "referred": "Display",
                        "unbounded": true}}}),
                ),
                &[("scene", 8), ("camera", 9)],
            ),
        ];
        let mut req = request_at(graph(nodes, 10), placement, Time::ZERO);
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let bits: Vec<u32> = img
            .rgb
            .cpu()
            .expect("read back")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let sent: u64 = report
            .transfers
            .iter()
            .filter(|t| t.direction == TransferDirection::Upload)
            .map(|t| t.bytes)
            .sum();
        (bits, sent)
    };
    let moved = Frame { at: 0.4, ..base };
    let recoloured = Frame { green: 0.2, ..base };
    let edits = [
        base,
        moved,
        Frame {
            turn: 50.0,
            ..moved
        },
        recoloured,
        Frame { lux: 120.0, ..base },
        Frame { sun: -40.0, ..base },
        Frame {
            shown: false,
            ..base
        },
        base,
    ];
    // The box's 12 triangles and the plane's 2, 21 words each; two materials
    // of 89 words; the card's meshes.
    let table = (12 + 2) * 21 * 4;
    let materials = 2 * 89 * 4;
    let meshes = ((24 + 4) * 4 + (12 + 2) * 5) * 4;
    let none = json!("None");
    let maps = json!({"Maps": {"size": 128, "bias": 0.01, "softness": 1}});
    let traced = json!({"Traced": {"samples": 4, "max_roughness": 1.0, "bias": 0.01}});
    for (name, shadows, reflections) in [
        ("plain", &none, &none),
        ("shadows", &maps, &none),
        ("reflections", &none, &traced),
    ] {
        for placement in [Placement::Cpu, on(&s)] {
            let cache = RenderCache::new(1 << 28);
            for (k, f) in edits.into_iter().enumerate() {
                let kept = Some(Arc::clone(&cache));
                let (got, _) = run(f, shadows, reflections, placement.clone(), kept);
                let (want, _) = run(f, shadows, reflections, placement.clone(), None);
                assert!(got == want, "{name}, frame {k}");
            }
        }
        if name == "reflections" {
            continue;
        }
        for (edit, f, kept) in [
            ("moved", moved, table + meshes + materials),
            ("recoloured", recoloured, table + meshes),
        ] {
            let cache = RenderCache::new(1 << 28);
            run(base, shadows, reflections, on(&s), Some(Arc::clone(&cache)));
            let (_, sent) = run(f, shadows, reflections, on(&s), Some(cache));
            let (_, whole) = run(f, shadows, reflections, on(&s), None);
            if name == "plain" {
                assert_eq!(whole - sent, kept, "{edit}");
            } else {
                assert!(whole - sent >= kept, "{edit}: {whole} then {sent}");
            }
        }
    }
}

/// Held shadow maps are copied where the kernel reads them: one render of two
/// scenes under their own lights, one with its maps kept and one not, is the
/// render with no cache to the bit; so is the next, with both kept, and the one
/// after a light then turns.
#[test]
fn two_scenes_in_one_render_one_with_kept_maps() {
    use serde_json::{Value as Json, json};
    let Some(s) = open() else { return };
    let of = |kind: Json| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let pose = |id, translate: [f64; 3], rotate: [f64; 3]| {
        node(
            id,
            of(
                json!({"Transform3": {"translate": translate, "rotate": rotate,
                "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        )
    };
    let mesh = |id, geometry: Json, at: u64| {
        node(
            id,
            of(
                json!({"SceneMesh": {"geometry": {"Primitive": geometry}, "morph": [],
                "skin": "AsBound", "material": {"base_colour": [0.8, 0.6, 0.4], "alpha": 1.0,
                "base_colour_texture": "Untextured",
                "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                    "occlusion": "Untextured", "emissive": "Untextured"},
                "shading": {"MetallicRoughness": {"metallic": 0.5, "roughness": 0.3,
                    "emissive": [0.0, 0.0, 0.0]}},
                "alpha_mode": "Opaque", "faces": "Both"}}}),
            ),
            &[("transform", at)],
        )
    };
    let sun = |id, at: u64| {
        node(
            id,
            of(json!({"SceneLight": {"light": {"colour": [1.0, 0.9, 0.8],
                "kind": {"Directional": {"illuminance_lux": 300.0}}}}})),
            &[("transform", at)],
        )
    };
    let drawn = |id, scene: u64| {
        node(
            id,
            of(json!({"SceneRender": {"antialiasing": "RotatedGrid4",
                "shadows": {"Maps": {"size": 128, "bias": 0.01, "softness": 1}},
                "reflections": "None", "exposure_stops": 0.0,
                "colour": {"headroom_nits": 10000.0, "referred": "Display",
                    "unbounded": true}}})),
            &[("scene", scene), ("camera", 9)],
        )
    };
    // The outputs named, each scene under its own sun.
    let run = |x: f64, second: f64, names: &[&str], cache: Option<Arc<RenderCache>>| {
        let nodes = vec![
            pose(1, [0.0, 0.0, -5.0], [25.0, 35.0, 0.0]),
            pose(2, [0.0, -1.0, -5.0], [-80.0, 0.0, 0.0]),
            pose(3, [x, 0.2, 0.0], [0.0, 0.0, 0.0]),
            pose(4, [1.0, 2.0, -2.0], [-60.0, 20.0, 0.0]),
            pose(14, [1.0, 2.0, -2.0], [second, -20.0, 0.0]),
            mesh(5, json!({"Box": {"size": [1.0, 1.0, 1.0]}}), 1),
            mesh(6, json!({"Plane": {"width": 6.0, "height": 5.0}}), 2),
            sun(7, 4),
            sun(17, 14),
            node(
                8,
                of(json!({"SceneMerge": {}})),
                &[("scenes", 5), ("scenes", 6), ("scenes", 7)],
            ),
            node(
                18,
                of(json!({"SceneMerge": {}})),
                &[("scenes", 5), ("scenes", 6), ("scenes", 17)],
            ),
            node(
                9,
                of(json!({"Camera": {"projection": {"Perspective": {
                    "field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 0.5,
                    "far": "Infinite"}}, "depth_of_field": "Off",
                    "frame": {"x": 0, "y": 0, "width": 64, "height": 48}}})),
                &[("transform", 3)],
            ),
            drawn(10, 8),
            drawn(20, 18),
        ];
        let mut graph = graph(nodes, 10);
        graph.outputs.push(Output {
            name: "second".into(),
            from: Uid(20),
        });
        let mut req = request_at(graph, on(&s), Time::ZERO);
        req.outputs = names.iter().map(|&n| n.into()).collect();
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        report
            .outputs
            .iter()
            .map(|(_, value)| {
                let Value::Image(img) = value else {
                    panic!("an image");
                };
                let rgb = img.rgb.cpu().expect("read back");
                rgb.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
            })
            .collect::<Vec<_>>()
    };
    let cache = RenderCache::new(1 << 28);
    run(0.0, -40.0, &["out"], Some(Arc::clone(&cache)));
    for (name, x, second) in [
        ("one kept", 0.4, -40.0),
        ("both kept", -0.3, -40.0),
        ("a light turned", -0.3, -50.0),
    ] {
        let both = ["out", "second"];
        let got = run(x, second, &both, Some(Arc::clone(&cache)));
        assert!(got == run(x, second, &both, None), "{name}");
    }
}

/// A shadow map's opaque casters found by the card give the map the kernel's
/// own tiles give it (`SceneShadow`'s `Where { cutoff: 0 }` casts the same
/// surfaces as a mask, which the card draws none of), to the bit: for a flat
/// map and a point light's six (most of which no caster's box reaches), with a
/// masked caster, which the kernel lists, a caster the camera does not see,
/// casters gone far enough to leave most of a map empty, and casters dragged
/// with a cache and then left, so that a map is drawn and not kept, then kept,
/// then loaded.
#[test]
fn a_shadow_maps_card_casters_are_the_tiles_own() {
    use serde_json::{Value as Json, json};
    let Some(s) = open() else { return };
    let of = |kind: Json| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let pose = |id, translate: [f64; 3], rotate: [f64; 3]| {
        node(
            id,
            of(
                json!({"Transform3": {"translate": translate, "rotate": rotate,
                "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        )
    };
    let mesh = |id, geometry: Json, mode: Json, at: u64| {
        node(
            id,
            of(
                json!({"SceneMesh": {"geometry": {"Primitive": geometry}, "morph": [],
                "skin": "AsBound", "material": {"base_colour": [0.8, 0.6, 0.4], "alpha": 1.0,
                "base_colour_texture": "Untextured",
                "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                    "occlusion": "Untextured", "emissive": "Untextured"},
                "shading": {"MetallicRoughness": {"metallic": 0.1, "roughness": 0.8,
                    "emissive": [0.0, 0.0, 0.0]}},
                "alpha_mode": mode, "faces": "Both"}}}),
            ),
            &[("transform", at)],
        )
    };
    let light = |id, kind: Json, at: u64| {
        node(
            id,
            of(json!({"SceneLight": {"light": {"colour": [1.0, 0.9, 0.8], "kind": kind}}})),
            &[("transform", at)],
        )
    };
    // `(the box's x, its turn)`; `casts` is what every node is given.
    let run = |(x, turn): (f64, f64),
               casts: Json,
               placement: Placement,
               cache: Option<Arc<RenderCache>>| {
        let solid = json!("Opaque");
        let box_of = json!({"Box": {"size": [0.7, 0.7, 0.7]}});
        let nodes = vec![
            pose(1, [x, 0.0, -5.0], [20.0, turn, 0.0]),
            pose(2, [0.0, -1.0, -5.0], [-80.0, 0.0, 0.0]),
            // Above what the camera sees.
            pose(3, [x, 3.5, -5.5], [0.0, turn, 0.0]),
            pose(4, [1.0, 2.0, -2.0], [-60.0, 20.0, 0.0]),
            pose(11, [-1.2, -0.2, -4.8], [0.0, 30.0, 0.0]),
            pose(12, [0.3, 1.2, -4.0], [0.0, 0.0, 0.0]),
            // The camera's.
            pose(17, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            mesh(5, box_of.clone(), solid.clone(), 1),
            mesh(
                6,
                json!({"Plane": {"width": 6.0, "height": 5.0}}),
                solid.clone(),
                2,
            ),
            mesh(13, box_of.clone(), solid, 3),
            mesh(14, box_of, json!({"Mask": {"cutoff": 0.5}}), 11),
            light(7, json!({"Directional": {"illuminance_lux": 200.0}}), 4),
            light(
                15,
                json!({"Point": {"intensity_candela": 300.0, "range": "Unbounded"}}),
                12,
            ),
            node(
                8,
                of(json!({"SceneMerge": {}})),
                &[5, 6, 13, 14, 7, 15].map(|k| ("scenes", k)),
            ),
            node(
                16,
                of(json!({"SceneShadow": {"shadow": {"casts": casts, "receives": true}}})),
                &[("scene", 8)],
            ),
            node(
                9,
                of(json!({"Camera": {"projection": {"Perspective": {
                    "field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 0.5,
                    "far": "Infinite"}}, "depth_of_field": "Off",
                    "frame": {"x": 0, "y": 0, "width": 96, "height": 64}}})),
                &[("transform", 17)],
            ),
            node(
                10,
                of(json!({"SceneRender": {"antialiasing": "RotatedGrid4",
                    "shadows": {"Maps": {"size": 256, "bias": 0.01, "softness": 1}},
                    "reflections": "None", "exposure_stops": 0.0,
                    "colour": {"headroom_nits": 10000.0, "referred": "Display",
                        "unbounded": true}}})),
                &[("scene", 16), ("camera", 9)],
            ),
        ];
        let mut req = request_at(graph(nodes, 10), placement, Time::ZERO);
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let line = report.nodes.iter().find(|n| n.uid == Uid(10));
        let line = line.and_then(|n| n.detail.clone()).unwrap_or_default();
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        (img.rgb.cpu().expect("read back").to_vec(), line)
    };
    let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let cache = RenderCache::new(1 << 28);
    let frames = [
        (0.0, 35.0),
        (0.4, 35.0),
        (0.4, 50.0),
        (0.0, 35.0),
        (6.0, 35.0),
        (6.0, 35.0),
        (6.0, 35.0),
    ];
    for (k, frame) in frames.into_iter().enumerate() {
        let (card, line) = run(frame, json!("AsMaterial"), on(&s), None);
        assert!(
            line.contains("shadow maps by the card"),
            "frame {k}: {line}"
        );
        let tiles = json!({"Where": {"cutoff": 0.0}});
        let (walked, line) = run(frame, tiles, on(&s), None);
        assert!(
            !line.contains("shadow maps by the card"),
            "frame {k}: {line}"
        );
        assert!(bits(&card) == bits(&walked), "frame {k}: the card's maps");
        let kept = Some(Arc::clone(&cache));
        let (dragged, _) = run(frame, json!("AsMaterial"), on(&s), kept);
        assert!(bits(&card) == bits(&dragged), "frame {k}: with a cache");
        let (cpu, _) = run(frame, json!("AsMaterial"), Placement::Cpu, None);
        let differ = cpu
            .iter()
            .zip(&card)
            .filter(|(a, b)| (*a - *b).abs() > 1e-3)
            .count();
        assert!(
            differ * 200 < cpu.len(),
            "frame {k}: {differ} samples differ"
        );
    }
}

// ── Kinds over textured pictures ────────────────────────────────────────────

const PW: u32 = 97;
const PH: u32 = 61;

/// Smooth colour under a fine texture, bright and dark enough to clip a
/// curve, `phase` telling one picture from another; the last channel is
/// alpha, a soft disc.
fn picture(channels: u8, phase: f32) -> Arc<CallerPixels> {
    let samples = (0..PW * PH)
        .flat_map(|i| {
            let (x, y) = ((i % PW) as f32, (i / PW) as f32);
            let fine = 0.5 + 0.5 * (0.9 * x + phase).sin() * (0.7 * y - phase).cos();
            let edge = if x + 0.6 * y > 60.0 + 9.0 * phase {
                0.35
            } else {
                0.0
            };
            let r = ((x - 48.0).powi(2) + (y - 30.0).powi(2)).sqrt();
            let rgb = [
                0.05 + 0.9 * x / PW as f32 * fine + edge,
                0.10 + 0.5 * y / PH as f32 + 0.3 * fine,
                0.70 - 0.6 * fine * x / PW as f32,
            ];
            let alpha = ((26.0 + 3.0 * phase - r) / 6.0).clamp(0.0, 1.0);
            match channels {
                1 => vec![rgb[1]],
                3 => rgb.to_vec(),
                _ => vec![rgb[0], rgb[1], rgb[2], alpha],
            }
        })
        .collect();
    Arc::new(CallerPixels {
        width: PW,
        height: PH,
        channels,
        samples: PixelSamples::F32(samples),
    })
}

/// `case` over the three pictures (nodes 1 and 2 RGBA, 3 grey, uploaded from
/// the CPU) and their planes (4 and 5 the alphas of 1 and 2, 6 the luma of
/// 1); its last node is the output, whole and over a region.
fn over_pictures(
    session: &Arc<GpuSession>,
    name: &str,
    case: Vec<Node>,
) -> [(String, RenderRequest); 2] {
    let source = |id: u64, key: &str, alpha| {
        node(
            id,
            NodeKind::PixelSource(PixelSource {
                key: key.into(),
                colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
                range: SignalRange::Full,
                alpha,
            }),
            &[],
        )
    };
    let alpha = |id, of| {
        node(
            id,
            NodeKind::AlphaToPlane(alpha_to_plane::AlphaToPlane {}),
            &[("image", of)],
        )
    };
    let mut nodes = vec![
        source(1, "a", PixelAlpha::Straight),
        source(2, "b", PixelAlpha::Straight),
        source(3, "grey", PixelAlpha::None),
        alpha(4, 1),
        alpha(5, 2),
        node(
            6,
            NodeKind::LumaToPlane(luma_to_plane::LumaToPlane {}),
            &[("image", 1)],
        ),
    ];
    nodes.extend(case);
    let out = nodes[nodes.len() - 1].uid.0 as u64;
    [None, Some(Rect::new(31, 14, 40, 29))].map(|roi| {
        let Placement::Gpu(gpu) = on(session) else {
            panic!("on() is a whole-GPU placement");
        };
        let placement = Placement::PerNode {
            gpu,
            cpu_nodes: [1, 2, 3].map(Uid).to_vec(),
        };
        let mut req = request_at(graph(nodes.clone(), out), placement, Time::ZERO);
        req.roi = roi;
        for (key, channels, phase) in [("a", 4, 0.0), ("b", 4, 1.0), ("grey", 1, 0.5)] {
            req.resources
                .pixels
                .insert(key.into(), picture(channels, phase));
        }
        let part = roi.map_or("", |_| "_region");
        (format!("{name}{part}"), req)
    })
}

/// `Place`'s sampler, each resampler at each way a layer can lie: half a
/// pixel off (unstretched taps), turned, whole pixels over at scale 1, shrunk
/// (the stretched taps) and mostly off the canvas (points whose every tap is
/// clear). The pictures have alpha, so its border is gathered too.
#[test]
fn placed_layers_hold_parity() {
    let Some(s) = open() else { return };
    let moves = [
        ("half_pixel", [0.5, 0.5], 0.0, 1.0),
        ("turned", [0.0, 0.0], 17.0, 1.0),
        ("whole_pixels", [3.0, -2.0], 0.0, 1.0),
        ("shrunk", [0.0, 0.0], 0.0, 0.3),
        ("mostly_off", [60.0, 38.0], 11.0, 1.0),
    ];
    let mut cases = Vec::new();
    for resampler in [
        Resampler::Nearest,
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        for (name, [x, y], turn, scale) in moves {
            let transform = node(
                7,
                NodeKind::Transform3(transform3::Transform3 {
                    translate: [x, y, 0.0],
                    rotate: [0.0, 0.0, turn],
                    scale: [scale, scale, 1.0],
                    anchor: [f64::from(PW) * 0.5, f64::from(PH) * 0.5, 0.0],
                }),
                &[],
            );
            let placed = node(
                8,
                NodeKind::Place(place::Place { resampler }),
                &[("image", 1), ("transform", 7)],
            );
            // Seen on a ground: of a pixel all but clear, the straight colour
            // is one tiny number over another, and is not seen.
            let ground = node(
                9,
                NodeKind::Solid(solid::Solid {
                    // Under all of a moved picture.
                    rect: Rect::new(-200, -200, 600, 600),
                    rgb: [0.2, 0.3, 0.4],
                    alpha: 1.0,
                    colour: ColourState {
                        headroom_nits: Some(1000.0),
                        ..sdr()
                    },
                }),
                &[],
            );
            let laid = node(
                10,
                NodeKind::Composite(composite::Composite {
                    blend: Blend {
                        mode: BlendMode::Normal,
                        space: GradeSpace::LinearWorking,
                    },
                    opacity: 1.0,
                }),
                &[("under", 9), ("over", 8)],
            );
            cases.extend(over_pictures(
                &s,
                &format!("place_{name}_{resampler:?}"),
                vec![transform, placed, ground, laid],
            ));
        }
    }
    check_requests(cases);
}

/// A layer of [`sprite_request`]: which source it places (node 1 or 2), where
/// the source's centre lands, its turn in degrees, its size, and its blend.
struct Sprite {
    source: u64,
    at: [f64; 2],
    turn: f64,
    scale: f64,
    mode: BlendMode,
}

/// `layers` over an opaque picture (node 3): layer `k` is transform `100 + k`,
/// `Place` `200 + k` and `Composite` `300 + k`, whose output is the last.
fn sprite_request(
    session: &Arc<GpuSession>,
    resampler: Resampler,
    layers: &[Sprite],
) -> RenderRequest {
    let sources = [
        (1, "a", PixelAlpha::Straight, 4, 0.0),
        (2, "b", PixelAlpha::Straight, 4, 1.0),
        (3, "under", PixelAlpha::None, 3, 0.5),
    ];
    let mut nodes: Vec<Node> = sources
        .iter()
        .map(|&(id, key, alpha, ..)| {
            let kind = NodeKind::PixelSource(PixelSource {
                key: key.into(),
                colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
                range: SignalRange::Full,
                alpha,
            });
            node(id, kind, &[])
        })
        .collect();
    let mut top = 3;
    for (k, layer) in (0..).zip(layers) {
        nodes.push(node(
            100 + k,
            NodeKind::Transform3(transform3::Transform3 {
                translate: [layer.at[0], layer.at[1], 0.0],
                rotate: [0.0, 0.0, layer.turn],
                scale: [layer.scale, layer.scale, 1.0],
                anchor: [f64::from(PW) * 0.5, f64::from(PH) * 0.5, 0.0],
            }),
            &[],
        ));
        nodes.push(node(
            200 + k,
            NodeKind::Place(place::Place { resampler }),
            &[("image", layer.source), ("transform", 100 + k)],
        ));
        nodes.push(node(
            300 + k,
            NodeKind::Composite(composite::Composite {
                blend: Blend {
                    mode: layer.mode,
                    space: GradeSpace::LinearWorking,
                },
                opacity: 0.8,
            }),
            &[("under", top), ("over", 200 + k)],
        ));
        top = 300 + k;
    }
    let Placement::Gpu(gpu) = on(session) else {
        panic!("on() is a whole-GPU placement");
    };
    let placement = Placement::PerNode {
        gpu,
        cpu_nodes: [1, 2, 3].map(Uid).to_vec(),
    };
    let mut req = request_at(graph(nodes, top), placement, Time::ZERO);
    for (_, key, _, channels, phase) in sources {
        req.resources
            .pixels
            .insert(key.into(), picture(channels, phase));
    }
    req
}

/// The first output's colour and alpha as bits, and each node's report line
/// and cache hit.
#[allow(clippy::type_complexity)]
fn drawn(req: RenderRequest) -> (Vec<u32>, Vec<u32>, Vec<(Uid, bool, bool)>) {
    let report = pixl_engine::graph::render(req).expect("renders");
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("an image");
    };
    let bits = |p: &Pixels| -> Vec<u32> {
        let samples = p.cpu().expect("read back");
        samples.iter().map(|v| v.to_bits()).collect()
    };
    let nodes = report.nodes.iter().map(|n| {
        let stamped = n.detail.as_deref() == Some("drawn with its reader");
        (n.uid, stamped, n.cache_hit)
    });
    (
        bits(&img.rgb),
        bits(img.alpha.as_ref().expect("alpha")),
        nodes.collect(),
    )
}

/// `region` of a canvas-wide picture's `channels` samples a pixel.
fn cut_to(v: &[u32], channels: usize, region: Rect) -> Vec<u32> {
    v.chunks(PW as usize * channels)
        .skip(region.y as usize)
        .take(region.height as usize)
        .flat_map(|row| &row[region.x as usize * channels..region.right() as usize * channels])
        .copied()
        .collect()
}

/// A picture left on the device and pinned on a `Solid` of its size is moved where
/// it lies, into the very bits its own graph moved gives, and nothing goes up: how
/// a page is stretched while a hand moves it.
#[test]
fn a_kept_picture_is_moved_where_it_lies() {
    use serde_json::json;
    let Some(s) = open() else { return };
    let moved = |mut request: RenderRequest, from: Uid| {
        let Uid(from) = from;
        std::sync::Arc::make_mut(&mut request.graph).nodes.extend([
            node(
                900,
                NodeKind::Transform3(transform3::Transform3 {
                    translate: [-20.25, -9.5, 0.0],
                    rotate: [0.0; 3],
                    scale: [1.5; 3],
                    anchor: [0.0; 3],
                }),
                &[],
            ),
            node(
                901,
                serde_json::from_value(json!({"Place": {"resampler": "Bilinear"}}))
                    .expect("a kind"),
                &[("image", from as u64), ("transform", 900)],
            ),
        ]);
        Arc::make_mut(&mut request.graph).outputs[0].from = Uid(901);
        request.roi = Some(Rect::new(0, 0, PW, PH));
        pixl_engine::graph::render(request).expect("renders")
    };
    let layers = [0, 1, 2].map(|k: u32| Sprite {
        source: u64::from(1 + k % 2),
        at: [f64::from(20 * k) + 0.25, 10.5],
        turn: f64::from(15 * k),
        scale: 0.7,
        mode: BlendMode::Normal,
    });
    let request = || sprite_request(&s, Resampler::Bilinear, &layers);
    let bits = |report: &pixl_engine::graph::RenderReport| -> Vec<Vec<u32>> {
        let Value::Image(i) = &report.outputs[0].1 else {
            panic!("an image");
        };
        [Some(&i.rgb), i.alpha.as_ref()]
            .into_iter()
            .flatten()
            .map(|p| {
                p.cpu()
                    .expect("read back")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect()
    };
    let at = request().graph.outputs[0].from;
    let want = bits(&moved(request(), at));

    let mut whole = request();
    let (Placement::Gpu(gpu) | Placement::PerNode { gpu, .. }) = &mut whole.placement else {
        panic!("placed on the device");
    };
    gpu.device_outputs = whole.outputs.clone();
    let mut kept = pixl_engine::graph::render(whole).expect("renders").outputs;
    let cache = RenderCache::new(1 << 26);
    cache.pin(Uid(1), kept.remove(0).1);
    let mut held = request();
    let solid = json!({"Solid": {"rect": {"x": 0, "y": 0, "width": PW, "height": PH},
        "rgb": [0.0, 0.0, 0.0], "alpha": 1.0,
        "colour": {"headroom_nits": 203.0, "referred": "Display", "unbounded": true}}});
    Arc::make_mut(&mut held.graph).nodes =
        vec![node(1, serde_json::from_value(solid).expect("a kind"), &[])];
    held.cache = Some(cache);
    held.placement = on(&s);
    let report = moved(held, Uid(1));
    assert!(
        bits(&report) == want,
        "not the picture its graph gives, moved"
    );
    assert!(
        report
            .transfers
            .iter()
            .all(|t| matches!(t.direction, TransferDirection::Readback)),
        "{:?}",
        report.transfers
    );
}

/// Thirty overlapping layers, turned and scaled, whose sources and blends
/// change along the stack, are stamped (with validation off) into the very
/// bits their places make when each is made by itself, being an output too;
/// a region is that picture, cut.
#[test]
fn stamped_layers_are_the_placed_ones() {
    let Some(s) = open() else { return };
    let layers: Vec<Sprite> = (0..30u32)
        .map(|k| Sprite {
            source: u64::from(1 + k / 3 % 2),
            at: [f64::from(k * 29 % PW) + 0.25, f64::from(k * 17 % PH) + 0.5],
            turn: f64::from(k * 37 % 360),
            scale: 0.3 + 0.15 * f64::from(k % 7),
            mode: [BlendMode::Normal, BlendMode::Multiply, BlendMode::Dissolve][(k / 10) as usize],
        })
        .collect();
    let (canvas, region) = (Rect::new(0, 0, PW, PH), Rect::new(31, 14, 40, 29));
    let stamps = if validated() { 0 } else { layers.len() };
    for resampler in [
        Resampler::Nearest,
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        let request = |roi| {
            let mut req = sprite_request(&s, resampler, &layers);
            req.roi = Some(roi);
            req
        };
        let mut alone = request(canvas);
        for k in 0..layers.len() as u64 {
            let name = format!("place{k}");
            Arc::make_mut(&mut alone.graph).outputs.push(Output {
                name: name.clone(),
                from: Uid(u128::from(200 + k)),
            });
            alone.outputs.push(name);
        }
        let (rgb, alpha, nodes) = drawn(alone);
        assert!(!nodes.iter().any(|n| n.1), "{resampler:?}");
        for (roi, want) in [
            (canvas, (rgb.clone(), alpha.clone())),
            (region, (cut_to(&rgb, 3, region), cut_to(&alpha, 1, region))),
        ] {
            let (rgb, alpha, nodes) = drawn(request(roi));
            assert!((rgb, alpha) == want, "{resampler:?} {roi:?}");
            assert_eq!(
                nodes.iter().filter(|n| n.1).count(),
                stamps,
                "{resampler:?} {roi:?}"
            );
        }
        // Of this many points `f32` puts some on the other side of a pixel's
        // edge, where `Nearest` reads the pixel beside the CPU's: its bits are
        // held to its places' alone.
        match resampler {
            Resampler::Nearest => {}
            Resampler::Bilinear | Resampler::CatmullRom | Resampler::Lanczos3 => {
                check_requests(vec![(format!("stamps_{resampler:?}"), request(canvas))]);
            }
            other => panic!("{other:?} is not in the list"),
        }
    }
}

/// Layers of every sort over a picture with no alpha: placed or read where
/// they lie, masked by a feathered ellipse that stands on the picture so far,
/// in linear and encoded blends, one of them opaque over whole tiles and part
/// of one. Seven need more pictures than one run binds. Layer `k` is transform
/// `100 + k`, `Place` `200 + k`, `Composite` `300 + k`, its mask `400 + k` and
/// `500 + k`.
fn mixed_request(session: &Arc<GpuSession>) -> RenderRequest {
    let sources = [
        (1, "a", PixelAlpha::Straight, 4, 0.0),
        (2, "b", PixelAlpha::Straight, 4, 1.0),
        (3, "under", PixelAlpha::None, 3, 0.5),
        (4, "cover", PixelAlpha::None, 3, 2.0),
    ];
    let mut nodes: Vec<Node> = sources
        .iter()
        .map(|&(id, key, alpha, ..)| {
            let kind = NodeKind::PixelSource(PixelSource {
                key: key.into(),
                colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
                range: SignalRange::Full,
                alpha,
            });
            node(id, kind, &[])
        })
        .collect();
    nodes.push(node(
        5,
        NodeKind::Crop(crop_node::Crop {
            rect: Rect::new(0, 0, 70, 45),
        }),
        &[("image", 4)],
    ));
    let linear = GradeSpace::LinearWorking;
    // (source, placed at (x, turn), mode, space, opacity, masked)
    let layers = [
        (
            1,
            Some((30.0, 20.0)),
            BlendMode::Normal,
            linear.clone(),
            0.8,
            true,
        ),
        (2, None, BlendMode::Multiply, enc_srgb(), 0.7, true),
        (
            2,
            Some((60.0, 200.0)),
            BlendMode::Screen,
            linear.clone(),
            0.9,
            false,
        ),
        (5, None, BlendMode::Normal, linear.clone(), 1.0, false),
        (1, None, BlendMode::Overlay, enc_srgb(), 0.6, false),
        (
            1,
            Some((45.0, 75.0)),
            BlendMode::Dissolve,
            linear,
            0.5,
            false,
        ),
        (
            2,
            Some((70.0, 310.0)),
            BlendMode::SoftLight,
            enc_srgb(),
            0.8,
            true,
        ),
    ];
    let mut top = 3;
    for (k, (source, placed, mode, space, opacity, masked)) in (0..).zip(layers) {
        let over = match placed {
            Some((x, turn)) => {
                nodes.push(node(
                    100 + k,
                    NodeKind::Transform3(transform3::Transform3 {
                        translate: [x, 30.0, 0.0],
                        rotate: [0.0, 0.0, turn],
                        scale: [0.7, 0.7, 1.0],
                        anchor: [f64::from(PW) * 0.5, f64::from(PH) * 0.5, 0.0],
                    }),
                    &[],
                ));
                nodes.push(node(
                    200 + k,
                    NodeKind::Place(place::Place {
                        resampler: Resampler::Bilinear,
                    }),
                    &[("image", source), ("transform", 100 + k)],
                ));
                200 + k
            }
            None => source,
        };
        let mut inputs = vec![("under", top), ("over", over)];
        if masked {
            nodes.push(node(
                400 + k,
                NodeKind::MaskRadialGradient(mask_radial_gradient::MaskRadialGradient {
                    gradient: RadialGradient {
                        centre: Point { x: 0.45, y: 0.55 },
                        radii: Radii { x: 0.6, y: 0.4 },
                        rotation: 17.0,
                        feather: 0.35,
                        ramp: Ramp::Smoothstep,
                    },
                }),
                &[("frame", top)],
            ));
            nodes.push(node(
                500 + k,
                NodeKind::PlaneFeather(plane_feather::PlaneFeather {
                    feather: Feather {
                        radius: 0.05,
                        edge: FeatherEdge::Zero,
                    },
                }),
                &[("plane", 400 + k)],
            ));
            inputs.push(("mask", 500 + k));
        }
        nodes.push(node(
            300 + k,
            NodeKind::Composite(composite::Composite {
                blend: Blend { mode, space },
                opacity,
            }),
            &inputs,
        ));
        top = 300 + k;
    }
    let Placement::Gpu(gpu) = on(session) else {
        panic!("on() is a whole-GPU placement");
    };
    let placement = Placement::PerNode {
        gpu,
        cpu_nodes: [1, 2, 3, 4].map(Uid).to_vec(),
    };
    let mut req = request_at(graph(nodes, top), placement, Time::ZERO);
    for (_, key, _, channels, phase) in sources {
        req.resources
            .pixels
            .insert(key.into(), picture(channels, phase));
    }
    req
}

/// The run of [`mixed_request`] (with validation off) has the very bits of its
/// layers composited one at a time, each an output of its own; a region is
/// that picture, cut; and both hold to the CPU's.
#[test]
fn a_run_of_mixed_layers_is_the_layers_made_alone() {
    let Some(s) = open() else { return };
    let (canvas, region) = (Rect::new(0, 0, PW, PH), Rect::new(31, 14, 40, 29));
    let stamps = if validated() { 0 } else { 4 };
    let request = |roi| {
        let mut req = mixed_request(&s);
        req.roi = Some(roi);
        req
    };
    let mut alone = request(canvas);
    for uid in [200, 202, 205, 206, 300, 301, 302, 303, 304, 305] {
        let name = format!("alone{uid}");
        Arc::make_mut(&mut alone.graph).outputs.push(Output {
            name: name.clone(),
            from: Uid(uid),
        });
        alone.outputs.push(name);
    }
    let (rgb, alpha, nodes) = drawn(alone);
    assert!(!nodes.iter().any(|n| n.1));
    for (roi, want) in [
        (canvas, (rgb.clone(), alpha.clone())),
        (region, (cut_to(&rgb, 3, region), cut_to(&alpha, 1, region))),
    ] {
        let (rgb, alpha, nodes) = drawn(request(roi));
        assert!((rgb, alpha) == want, "{roi:?}");
        assert_eq!(nodes.iter().filter(|n| n.1).count(), stamps, "{roi:?}");
    }
    check_requests(vec![("mixed".into(), request(canvas))]);
}

/// Path `k` of the run: a star about a point of its own, closed but for every
/// third.
fn star_of(k: u32) -> VectorPath {
    let (x, y) = ((k * 29 % PW) as f32 + 0.25, (k * 17 % PH) as f32 + 0.5);
    let r = 5.0 + 3.0 * (k % 7) as f32;
    let knots = (0..5)
        .map(|i| {
            let turn = (i * 2 % 5) as f32 * std::f32::consts::TAU / 5.0 + 0.1 * k as f32;
            let at = [x + r * turn.cos(), y + r * turn.sin()];
            Knot {
                anchor: at,
                in_ctrl: at,
                out_ctrl: at,
            }
        })
        .collect();
    VectorPath {
        subpaths: vec![Subpath {
            closed: k % 3 != 0,
            knots,
            op: PathOp::Combine,
        }],
        fill_rule: if k % 2 == 0 {
            FillRule::NonZero
        } else {
            FillRule::EvenOdd
        },
        // Two of them fill everything but themselves.
        inverted: k == 12 || k == 47,
    }
}

/// Sixty layers (`200 + k`: fills and strokes of path `100 + k`, every sixth a
/// ramp fill, two gradients over the canvas), each laid by its composite `300 + k` over a ramp, in six
/// blends: some through a clip (an inverted path's alpha, two such
/// intersected, a white layer's alpha over nothing), some as a group (`500 +
/// k`) with a stroke (`400 + k`) on them; `plain` has no ramp fill and no
/// group. With the request, the nodes whose
/// pictures a run draws that can be asked for as outputs.
fn paths_request(session: &Arc<GpuSession>, plain: bool) -> (RenderRequest, Vec<u64>) {
    let stops = vec![
        GradientStopPaint {
            position: 0.0,
            colour: [0.9, 0.2, 0.05],
        },
        GradientStopPaint {
            position: 0.4,
            colour: [0.1, 0.8, 0.3],
        },
        GradientStopPaint {
            position: 1.0,
            colour: [0.05, 0.1, 0.7],
        },
    ];
    let mut nodes = vec![node(
        3,
        NodeKind::LinearGradientFill(linear_gradient_fill::LinearGradientFill {
            canvas: [PW, PH],
            stops: stops.clone(),
            start: [0.0, 0.0],
            end: [PW as f32, PH as f32],
        }),
        &[],
    )];
    let white = || {
        NodeKind::VectorFill(vector_fill::VectorFill {
            canvas: [PW, PH],
            paint: VectorPaint::Solid([1.0; 3]),
        })
    };
    let literal = |id, path| {
        node(
            id,
            NodeKind::PathLiteral(path_literal::PathLiteral { path }),
            &[],
        )
    };
    let alpha = || NodeKind::AlphaToPlane(alpha_to_plane::AlphaToPlane {});
    let normal = Blend {
        mode: BlendMode::Normal,
        space: GradeSpace::LinearWorking,
    };
    // Planes 12 (a clip), 16 (two, nested) and 21 (a white layer's, as the
    // SVG importer cuts a ramp to a shape).
    nodes.extend([
        literal(10, star_of(12)),
        node(11, white(), &[("geometry", 10)]),
        node(12, alpha(), &[("image", 11)]),
        literal(13, star_of(47)),
        node(14, white(), &[("geometry", 13)]),
        node(15, alpha(), &[("image", 14)]),
        node(
            16,
            NodeKind::PlaneCombine(plane_combine::PlaneCombine {
                mode: MaskMode::Intersect,
            }),
            &[("base", 12), ("layer", 15)],
        ),
        node(
            17,
            NodeKind::Solid(solid::Solid {
                rect: Rect::new(0, 0, PW, PH),
                rgb: [0.0; 3],
                alpha: 0.0,
                colour: sdr(),
            }),
            &[],
        ),
        literal(20, star_of(6)),
        node(19, white(), &[("geometry", 20)]),
        node(
            18,
            NodeKind::Composite(composite::Composite {
                blend: normal.clone(),
                opacity: 1.0,
            }),
            &[("under", 17), ("over", 19)],
        ),
        node(21, alpha(), &[("image", 18)]),
    ]);
    let mut asked = vec![11, 14, 19];
    let mut top = 3;
    for k in 0..60u32 {
        let paint = match k % 3 {
            0 => VectorPaint::Solid([0.1 + 0.014 * k as f32, 0.5, 0.9 - 0.014 * k as f32]),
            1 => VectorPaint::LinearGradient {
                stops: stops.clone(),
                start: [(k % 11) as f32, 0.0],
                end: [60.0, (k % 13) as f32 * 4.0],
            },
            _ => VectorPaint::RadialGradient {
                stops: stops.clone(),
                centre: [(k * 29 % PW) as f32, (k * 17 % PH) as f32],
                radius: 4.0 + (k % 9) as f32 * 3.0,
            },
        };
        let kind = if k % 4 < 2 {
            NodeKind::VectorFill(vector_fill::VectorFill {
                canvas: [PW, PH],
                paint,
            })
        } else {
            NodeKind::VectorStroke(vector_stroke::VectorStroke {
                canvas: [PW, PH],
                stroke: VectorStroke {
                    width: 1.5 + (k % 5) as f32,
                    paint,
                    opacity: 0.9,
                    align: [
                        StrokeAlign::Inside,
                        StrokeAlign::Centre,
                        StrokeAlign::Outside,
                    ][(k / 4 % 3) as usize],
                    cap: [LineCap::Butt, LineCap::Round, LineCap::Square][(k / 3 % 3) as usize],
                    join: LineJoin::Round,
                    miter_limit: 4.0,
                    dashes: if k % 8 == 2 {
                        vec![2.0, 1.0]
                    } else {
                        Vec::new()
                    },
                    dash_offset: 0.0,
                    width_profile: (k % 5 == 0).then(|| WidthProfile {
                        points: vec![(0.0, 0.4), (0.5, 1.5), (1.0, 0.6)],
                    }),
                },
            })
        };
        let (mode, space) = [
            (BlendMode::Normal, GradeSpace::LinearWorking),
            (BlendMode::Multiply, GradeSpace::LinearWorking),
            (BlendMode::Dissolve, GradeSpace::LinearWorking),
            (BlendMode::SoftLight, enc_srgb()),
            (BlendMode::Screen, enc_srgb()),
            (BlendMode::Colour, enc_srgb()),
        ][(k % 7 % 6) as usize]
            .clone();
        let (path, drawn, laid) = (u64::from(100 + k), u64::from(200 + k), u64::from(300 + k));
        nodes.push(literal(path, star_of(k)));
        if !plain && k % 6 == 4 {
            // Opaque every other time: a ramp with no alpha plane.
            let alpha = |a: f32| if k % 12 == 4 { 1.0 } else { a };
            let stops = [
                (0.0, [0.7, 0.2, 0.1], alpha(0.3)),
                (0.6, [0.1, 0.6, 0.8], alpha(1.0)),
                (1.0, [0.9, 0.9, 0.2], alpha(0.7)),
            ];
            let shape = if k % 4 == 0 {
                ramp_fill::RampShape::Linear {
                    from: [0.0, 3.0],
                    to: [31.0, 17.0],
                }
            } else {
                ramp_fill::RampShape::Radial {
                    centre: [40.0, 30.0],
                    radius: 25.0,
                    focus: [45.0, 28.0],
                    focus_radius: 2.0,
                }
            };
            let ramp = NodeKind::RampFill(ramp_fill::RampFill {
                canvas: [PW, PH],
                to_ramp: [[1.0, 0.2, -1.0], [-0.1, 0.8, 2.0]],
                shape,
                spread: ramp_fill::RampSpread::Reflect,
                stops: stops
                    .map(|(position, colour, alpha)| ramp_fill::RampStop {
                        position,
                        colour,
                        alpha,
                    })
                    .to_vec(),
            });
            nodes.push(node(drawn, ramp, &[]));
        } else if k == 7 {
            let gradient = linear_gradient_fill::LinearGradientFill {
                canvas: [PW, PH],
                stops: stops.clone(),
                start: [3.0, 5.0],
                end: [80.0, 50.0],
            };
            nodes.push(node(drawn, NodeKind::LinearGradientFill(gradient), &[]));
        } else if k == 31 {
            let gradient = radial_gradient_fill::RadialGradientFill {
                canvas: [PW, PH],
                stops: stops.clone(),
                centre: [40.0, 22.0],
                radius: 33.0,
            };
            nodes.push(node(drawn, NodeKind::RadialGradientFill(gradient), &[]));
        } else {
            nodes.push(node(drawn, kind, &[("geometry", path)]));
        }
        asked.push(drawn);
        let mut over = drawn;
        if !plain && k % 8 == 4 {
            let (line, group) = (u64::from(400 + k), u64::from(500 + k));
            let stroke = NodeKind::VectorStroke(vector_stroke::VectorStroke {
                canvas: [PW, PH],
                stroke: VectorStroke {
                    width: 2.0,
                    paint: VectorPaint::Solid([0.2, 0.9, 0.4]),
                    opacity: 0.8,
                    align: StrokeAlign::Centre,
                    cap: LineCap::Round,
                    join: LineJoin::Round,
                    miter_limit: 4.0,
                    dashes: Vec::new(),
                    dash_offset: 0.0,
                    width_profile: None,
                },
            });
            nodes.push(node(line, stroke, &[("geometry", path)]));
            nodes.push(node(
                group,
                NodeKind::Composite(composite::Composite {
                    blend: normal.clone(),
                    opacity: 1.0,
                }),
                &[("under", drawn), ("over", line)],
            ));
            asked.extend([line, group]);
            over = group;
        }
        let mut inputs = vec![("under", top), ("over", over)];
        inputs.extend(
            [(1, 12), (2, 16), (3, 21)]
                .iter()
                .find(|m| m.0 == k % 5)
                .map(|m| ("mask", m.1)),
        );
        nodes.push(node(
            laid,
            NodeKind::Composite(composite::Composite {
                blend: Blend { mode, space },
                opacity: 0.4 + 0.1 * (k % 7) as f32,
            }),
            &inputs,
        ));
        top = laid;
    }
    let request = request_at(graph(nodes, top), on(session), Time::ZERO);
    (request, asked)
}

/// A run where nothing blends is drawn by a build without the blend formulas,
/// and one layer that does brings the others to the whole one: theirs is the
/// same picture.
#[test]
fn a_blended_layer_moves_none_of_the_others() {
    let Some(s) = open() else { return };
    let [mut req, mut blended] = [(), ()].map(|()| paths_request(&s, false).0);
    let normal = Blend {
        mode: BlendMode::Normal,
        space: GradeSpace::LinearWorking,
    };
    for node in Arc::make_mut(&mut req.graph)
        .nodes
        .iter_mut()
        .chain(&mut Arc::make_mut(&mut blended.graph).nodes)
    {
        if let NodeKind::Composite(c) = &*node.kind {
            let laid = composite::Composite {
                blend: normal.clone(),
                opacity: c.opacity,
            };
            node.kind = NodeKind::Composite(laid).into();
        }
    }
    let white = NodeKind::VectorFill(vector_fill::VectorFill {
        canvas: [PW, PH],
        paint: VectorPaint::Solid([1.0; 3]),
    });
    let multiply = NodeKind::Composite(composite::Composite {
        blend: Blend {
            mode: BlendMode::Multiply,
            space: GradeSpace::LinearWorking,
        },
        opacity: 0.5,
    });
    let under = blended.graph.outputs[0].from.0 as u64;
    Arc::make_mut(&mut blended.graph).nodes.extend([
        path_rect(900),
        node(901, white, &[("geometry", 900)]),
        node(902, multiply, &[("under", under), ("over", 901)]),
    ]);
    Arc::make_mut(&mut blended.graph).outputs[0].from = Uid(902);
    let ((rgb, alpha, _), (with_rgb, with_alpha, _)) = (drawn(req), drawn(blended));
    for i in 0..(PW * PH) as usize {
        // `path_rect`'s own pixels.
        let (x, y) = (i as u32 % PW, i as u32 / PW);
        if !((2..13).contains(&x) && (2..10).contains(&y)) {
            assert_eq!(
                rgb[3 * i..3 * i + 3],
                with_rgb[3 * i..3 * i + 3],
                "{x}, {y}"
            );
            assert_eq!(alpha[i], with_alpha[i], "{x}, {y}");
        }
    }
}

/// Sixty layers of paths and clips drawn as their composites lay them
/// (validation off) are the very bits of each made by itself, being an output
/// too. With ramps and groups among them, and for all of them on Metal (pitfall
/// 83), they are that within a rounding: a driver may fuse a product and a sum
/// in one shader and not in another. A region is the run's picture, cut; a cache keeps none of them.
#[test]
fn a_run_of_paths_is_the_paths_made_alone() {
    let Some(s) = open() else { return };
    let (canvas, region) = (Rect::new(0, 0, PW, PH), Rect::new(31, 14, 40, 29));
    let cut = |v: &[u32], channels: usize| -> Vec<u32> {
        v.chunks(PW as usize * channels)
            .skip(region.y as usize)
            .take(region.height as usize)
            .flat_map(|row| &row[region.x as usize * channels..region.right() as usize * channels])
            .copied()
            .collect()
    };
    let far = |a: &[u32], b: &[u32]| {
        let apart = |(a, b): (&u32, &u32)| (f32::from_bits(*a) - f32::from_bits(*b)).abs();
        a.iter().zip(b).map(apart).fold(0f32, f32::max)
    };
    for plain in [true, false] {
        let request = |roi| {
            let mut req = paths_request(&s, plain).0;
            req.roi = Some(roi);
            req
        };
        let asked = paths_request(&s, plain).1;
        // Past those, the planes 12, 15, 16 and 21, the solid 17 and the layer
        // 18 are not made either.
        let runs = if validated() { 0 } else { asked.len() + 6 };
        let mut alone = request(canvas);
        for id in asked {
            let name = format!("node{id}");
            Arc::make_mut(&mut alone.graph).outputs.push(Output {
                name: name.clone(),
                from: Uid(u128::from(id)),
            });
            alone.outputs.push(name);
        }
        let (made_rgb, made_alpha, nodes) = drawn(alone);
        assert!(!nodes.iter().any(|n| n.1));
        let (rgb, alpha, _) = drawn(request(canvas));
        if plain && s.backend() == GpuBackend::Vulkan {
            assert!((&rgb, &alpha) == (&made_rgb, &made_alpha), "plain paths");
        } else {
            let most = far(&rgb, &made_rgb).max(far(&alpha, &made_alpha));
            assert!(most < 1e-6, "{most} apart");
        }
        let cache = RenderCache::new(1 << 24);
        let cases = [
            (canvas, (rgb.clone(), alpha.clone())),
            (region, (cut(&rgb, 3), cut(&alpha, 1))),
        ];
        for cached in [false, true] {
            for (roi, want) in &cases {
                let mut req = request(*roi);
                req.cache = cached.then(|| cache.clone());
                let (rgb, alpha, nodes) = drawn(req);
                assert!((&rgb, &alpha) == (&want.0, &want.1), "{roi:?} {cached}");
                assert_eq!(
                    nodes.iter().filter(|n| n.1).count(),
                    runs,
                    "{roi:?} {cached}"
                );
            }
        }
        check_requests(vec![("paths".into(), request(canvas))]);
    }
}

/// A cache keeps paths' words on the device: once its shelf has grown to the
/// frames' size, a frame that moves one path uploads that path's words alone.
/// Every picture is the one made without a cache, bit for bit, also while the
/// shelf grows within a frame and with a cache too small for the run's words.
#[test]
fn a_run_of_paths_uploads_only_what_moved() {
    let Some(s) = open() else { return };
    // Path 101 (layer 1's alone), `by` pixels along.
    let request = |by: f32, cache: Option<&Arc<RenderCache>>| {
        let mut req = paths_request(&s, true).0;
        let mut path = star_of(1);
        for knot in path.subpaths.iter_mut().flat_map(|p| &mut p.knots) {
            for at in [&mut knot.anchor, &mut knot.in_ctrl, &mut knot.out_ctrl] {
                at[0] += by;
            }
        }
        let moved = Arc::make_mut(&mut req.graph)
            .nodes
            .iter_mut()
            .find(|n| n.uid == Uid(101));
        moved.expect("path 101").kind =
            NodeKind::PathLiteral(path_literal::PathLiteral { path }).into();
        req.cache = cache.cloned();
        req
    };
    // The picture, and the uploads its composites made.
    let run = |by: f32, cache: Option<&Arc<RenderCache>>| {
        let report = pixl_engine::graph::render(request(by, cache)).expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let bits: Vec<u32> = img
            .rgb
            .cpu()
            .expect("read back")
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let up: Vec<(Uid, u64)> = report
            .transfers
            .iter()
            .filter(|t| t.direction == TransferDirection::Upload && t.uid.0 >= 300)
            .map(|t| (t.uid, t.bytes))
            .collect();
        (bits, up)
    };
    let cache = RenderCache::new(1 << 26);
    // 16 KiB: no words are kept between frames, and the shelf is small.
    let small = RenderCache::new(1 << 14);
    let (mut first, mut alone) = (0, false);
    // A shelf starts at one step's words and doubles, each new one empty, so
    // the first frames still put words the last held: eight are past that.
    for frame in 0..8 {
        let by = frame as f32 * 1.5;
        let (want, _) = run(by, None);
        let (bits, up) = run(by, Some(&cache));
        assert!(bits == want, "frame {frame}");
        assert!(run(by, Some(&small)).0 == want, "frame {frame}, small");
        let total: u64 = up.iter().map(|u| u.1).sum();
        if frame == 0 {
            first = total;
        } else {
            // One path of sixty, and nothing else.
            alone |= up.iter().map(|u| u.0).eq([Uid(301)]) && total < first / 8;
        }
    }
    // Validation makes every layer by itself, outside any run.
    assert!(
        validated() || alone,
        "no frame uploaded the moved path alone"
    );
}

/// `Sprites` on the device holds its parity: more pictures than one dispatch
/// binds, so runs split in order, over a picture and over nothing, whole
/// pictures and parts of them, copied, moved, turned and scaled. (`Nearest`
/// is left to the CPU's own test: see `stamped_layers_are_the_placed_ones`.)
#[test]
fn sprites_hold_parity() {
    use pixl_engine::graph::nodes::sprites::{Sprite, Sprites};
    let Some(s) = open() else { return };
    const PICTURES: u64 = 8;
    let sprites: Vec<Sprite> = (0..60u32)
        .map(|k| {
            let (sin, cos) = (f64::from(k % 9) * 0.7).sin_cos();
            let scale = 0.3 + 0.15 * f64::from(k % 5);
            let at = [f64::from(k * 29 % PW) - 10.0, f64::from(k * 17 % PH) - 10.0];
            Sprite {
                picture: k % PICTURES as u32,
                part: (k % 3 == 0).then_some(Rect::new(20, 12, 31, 23)),
                transform: match k % 4 {
                    0 => [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                    1 => [1.0, 0.0, 0.0, 1.0, at[0], at[1]],
                    _ => [
                        scale * cos,
                        scale * sin,
                        -scale * sin,
                        scale * cos,
                        at[0] + 0.25,
                        at[1] + 0.5,
                    ],
                },
                opacity: [1.0, 0.8, 0.35][k as usize % 3],
            }
        })
        .collect();
    let mut cases = Vec::new();
    for resampler in [
        Resampler::Bilinear,
        Resampler::CatmullRom,
        Resampler::Lanczos3,
    ] {
        for under in [false, true] {
            let source = |id: u64, key: String, alpha| {
                let kind = NodeKind::PixelSource(PixelSource {
                    key,
                    colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
                    range: SignalRange::Full,
                    alpha,
                });
                node(id, kind, &[])
            };
            let mut nodes: Vec<Node> = (1..=PICTURES)
                .map(|id| source(id, format!("p{id}"), PixelAlpha::Straight))
                .collect();
            let mut inputs: Vec<(&str, u64)> = (1..=PICTURES).map(|id| ("pictures", id)).collect();
            if under {
                nodes.push(source(20, "under".into(), PixelAlpha::None));
                inputs.push(("under", 20));
            }
            let kind = NodeKind::Sprites(Sprites {
                width: PW,
                height: PH,
                resampler,
                sprites: sprites.clone(),
            });
            nodes.push(node(30, kind, &inputs));
            let mut req = request_at(graph(nodes, 30), on(&s), Time::ZERO);
            for id in 1..=PICTURES {
                req.resources
                    .pixels
                    .insert(format!("p{id}"), picture(4, id as f32 * 0.4));
            }
            req.resources.pixels.insert("under".into(), picture(3, 0.5));
            cases.push((format!("sprites_{resampler:?}_{under}"), req));
        }
    }
    check_requests(cases);
}

/// With a cache, a layer is stamped the first time it is seen, made and kept
/// the second time it stands still, and a hit the third; one that moves is
/// stamped each time. Validation makes every layer by itself.
#[test]
fn a_still_layer_is_kept_and_a_moving_one_stamped() {
    let Some(s) = open() else { return };
    let cache = RenderCache::new(1 << 24);
    let sprite = |source, x| Sprite {
        source,
        at: [x, 30.0],
        turn: 11.0,
        scale: 0.7,
        mode: BlendMode::Normal,
    };
    let still = if validated() {
        [(false, false), (false, true), (false, true)]
    } else {
        [(true, false), (false, false), (false, true)]
    };
    let pixels = sprite_request(&s, Resampler::Bilinear, &[])
        .resources
        .pixels;
    for (k, want) in still.into_iter().enumerate() {
        let layers = [sprite(1, 20.0 + 5.0 * k as f64), sprite(2, 60.0)];
        let request = || {
            let mut req = sprite_request(&s, Resampler::Bilinear, &layers);
            // The same pictures each time: the cache knows one by its address.
            req.resources.pixels = pixels.clone();
            req
        };
        let mut cached = request();
        cached.cache = Some(cache.clone());
        let (rgb, alpha, nodes) = drawn(cached);
        let of = |uid: u128| {
            let n = nodes.iter().find(|n| n.0 == Uid(uid)).expect("reported");
            (n.1, n.2)
        };
        assert_eq!(of(200), (!validated(), false), "render {k}");
        assert_eq!(of(201), want, "render {k}");
        let (fresh_rgb, fresh_alpha, _) = drawn(request());
        assert!((rgb, alpha) == (fresh_rgb, fresh_alpha), "render {k}");
    }
}

/// A picture wholly under an opaque one is not made on the device either.
#[test]
fn a_picture_under_an_opaque_one_is_not_made() {
    let Some(s) = open() else { return };
    covered::a_covered_picture_is_not_made(&on(&s));
}

/// A change on a top layer draws what is under it once, whole, on the device.
#[test]
fn the_layers_under_a_change_are_drawn_once() {
    let Some(s) = open() else { return };
    under::a_change_on_top_leaves_the_layers_under_it(&on(&s));
}

/// A cache keeps paths' words over a zoom inside an octave of tiles (1 and 5/4:
/// 16 canvas pixels; 3/2: 8), and what it draws is what no cache draws.
#[test]
fn a_zoom_draws_the_same_with_a_cache_as_without() {
    let Some(s) = open() else { return };
    let cache = RenderCache::new(1 << 24);
    for (num, den) in [(1, 1), (5, 4), (3, 2)] {
        let request = || {
            let mut req = paths_request(&s, true).0;
            req.scale = Rational { num, den };
            req
        };
        let mut cached = request();
        cached.cache = Some(cache.clone());
        let (rgb, alpha, _) = drawn(cached);
        let (fresh_rgb, fresh_alpha, _) = drawn(request());
        assert!((rgb, alpha) == (fresh_rgb, fresh_alpha), "{num}/{den}");
    }
}

#[test]
fn a_stack_is_made_on_one_rectangle() {
    let Some(s) = open() else { return };
    under::a_stack_is_made_on_one_rectangle(&on(&s));
}

/// One node a case: its name, itself, and its inputs by port.
type Inputs = Vec<(&'static str, u64)>;
type Case = (&'static str, NodeKind, Inputs);

fn check_over_pictures<N: AsRef<str>>(
    session: &Arc<GpuSession>,
    cases: Vec<(N, NodeKind, Inputs)>,
) {
    check_requests(
        cases
            .into_iter()
            .flat_map(|(name, kind, inputs)| {
                over_pictures(session, name.as_ref(), vec![node(7, kind, &inputs)])
            })
            .collect(),
    );
}

fn case_shapers() -> Vec<Case> {
    let plane = |name, kind| (name, kind, vec![("plane", 4)]);
    let luma = |name, kind| (name, kind, vec![("plane", 6)]);
    let band = |width, align| {
        NodeKind::PlaneStrokeBand(plane_stroke_band::PlaneStrokeBand { width, align })
    };
    let bevel = |side| {
        NodeKind::PlaneBevel(plane_bevel::PlaneBevel {
            size: 2.0,
            angle_degrees: 250.0,
            side,
        })
    };
    vec![
        luma(
            "mask_from_plane",
            NodeKind::MaskFromPlane(mask_from_plane::MaskFromPlane { invert: false }),
        ),
        luma(
            "mask_from_plane_inverted",
            NodeKind::MaskFromPlane(mask_from_plane::MaskFromPlane { invert: true }),
        ),
        luma(
            "plane_grow",
            NodeKind::PlaneGrow(plane_grow::PlaneGrow { grow: 0.12 }),
        ),
        luma(
            "plane_shrink",
            NodeKind::PlaneGrow(plane_grow::PlaneGrow { grow: -0.05 }),
        ),
        plane(
            "plane_smooth",
            NodeKind::PlaneSmooth(plane_smooth::PlaneSmooth { smooth: 0.05 }),
        ),
        luma(
            "plane_shift_out",
            NodeKind::PlaneShift(plane_shift::PlaneShift { shift: 0.05 }),
        ),
        luma(
            "plane_shift_in",
            NodeKind::PlaneShift(plane_shift::PlaneShift { shift: -0.031 }),
        ),
        plane("stroke_inside", band(3.5, StrokeAlign::Inside)),
        plane("stroke_centre", band(5.0, StrokeAlign::Centre)),
        plane("stroke_outside", band(9.0, StrokeAlign::Outside)),
        (
            "bevel_highlight",
            bevel(plane_bevel::BevelSide::Highlight),
            vec![("plane", 4), ("blurred", 5)],
        ),
        (
            "bevel_shadow",
            bevel(plane_bevel::BevelSide::Shadow),
            vec![("plane", 4), ("blurred", 5)],
        ),
        plane(
            "plane_image",
            NodeKind::PlaneImage(plane_image::PlaneImage {}),
        ),
    ]
}

/// `n / per` seconds.
fn part(n: i64, per: u32) -> Time {
    Time {
        ticks: n,
        timescale: per,
    }
}

/// A clip from `start`, two seconds long, that comes in by `transition_in`.
fn clip(start: Time, transition_in: sequence::EdgeTransition) -> sequence::SequenceClip {
    sequence::SequenceClip {
        start,
        duration: part(2, 1),
        opacity: 0.9,
        transition_in,
        transition_out: sequence::EdgeTransition::Cut,
    }
}

fn track(clips: Vec<sequence::SequenceClip>) -> NodeKind {
    NodeKind::Sequence(sequence::Sequence {
        canvas: [PW, PH],
        colour: hdr(1000.0, Referred::Display),
        clips,
    })
}

/// The ways one picture comes in over another, a third of the way through;
/// what measures light in its code values; and a cell laid askew.
fn case_moved() -> Vec<Case> {
    let coming = |name, transition| {
        let under = clip(part(-1, 1), sequence::EdgeTransition::Cut);
        (
            name,
            track(vec![under, clip(part(-1, 3), transition)]),
            vec![("clip0", 1), ("clip1", 2)],
        )
    };
    let duration = part(1, 1);
    let tiled = |name, resampler| {
        let node = tile_image::TileImage {
            canvas: [PW, PH],
            origin: [3.25, -2.5],
            steps: [[61.5, 7.0], [-11.0, 47.25]],
            resampler,
        };
        (name, NodeKind::TileImage(node), vec![("image", 1)])
    };
    vec![
        coming(
            "wipe",
            sequence::EdgeTransition::Wipe {
                duration,
                degrees: 30.0,
                softness: 12.0,
            },
        ),
        coming(
            "slide",
            sequence::EdgeTransition::Slide {
                duration,
                side: Side::Right,
            },
        ),
        coming(
            "zoom",
            sequence::EdgeTransition::Zoom {
                duration,
                scale: 0.4,
                resampler: Resampler::CatmullRom,
            },
        ),
        (
            "encoded_luma_to_plane",
            NodeKind::EncodedLumaToPlane(encoded_luma_to_plane::EncodedLumaToPlane {
                weights: [0.2125, 0.7154, 0.0721],
            }),
            vec![("image", 1)],
        ),
        tiled("tile_image", Resampler::Lanczos3),
        tiled("tile_image_nearest", Resampler::Nearest),
    ]
}

/// A frame a third of the way between two of a picture that slides.
fn cases_between(session: &Arc<GpuSession>) -> Vec<(String, RenderRequest)> {
    let slide = sequence::EdgeTransition::Slide {
        duration: part(1, 1),
        side: Side::Left,
    };
    let still = sequence::SequenceClip {
        duration: part(1, 1),
        ..clip(Time::ZERO, sequence::EdgeTransition::Cut)
    };
    let nodes = vec![
        // At 1 s the slide is a 32nd of the canvas from home.
        node(
            7,
            track(vec![still, clip(part(1, 32), slide)]),
            &[("clip0", 1), ("clip1", 1)],
        ),
        node(
            8,
            NodeKind::FlowFrames(flow_frames::FlowFrames {
                rate: FrameRate {
                    fps: Rational { num: 1, den: 1 },
                },
                last: part(1, 1),
                block: 16,
                search: 6,
            }),
            &[("source", 7)],
        ),
    ];
    let mut cases = over_pictures(session, "flow_frames", nodes);
    for (_, req) in &mut cases {
        req.at = part(1, 3);
    }
    cases.into()
}

fn case_frames() -> Vec<Case> {
    let image = |name, kind| (name, kind, vec![("image", 1)]);
    let glow = |colour| {
        NodeKind::Glow(glow::Glow {
            radius: 3.3,
            strength: 0.7,
            colour,
        })
    };
    let keyer = |edge_cleanup, light_wrap, grain_sigma| {
        NodeKind::Keyer(keyer::Keyer {
            settings: keyer::KeyerSettings {
                key_colour: [0.2, 0.6, 0.3],
                tolerance: 0.15,
                softness: 0.4,
                spill_suppression: 0.8,
                edge_cleanup,
                light_wrap,
                grain_sigma,
                seed: 77,
            },
        })
    };
    let bracket = |exposure_ev, shift_px| merge_hdr::HdrExposure {
        exposure_ev,
        shift_px,
    };
    vec![
        (
            "channels",
            NodeKind::Channels(channels::Channels { channels: 3 }),
            vec![("image", 3)],
        ),
        image(
            "chroma_key",
            NodeKind::ChromaKey(chroma_key::ChromaKey {
                key: [0.2, 0.6, 0.3],
                tolerance: 0.2,
                softness: 0.3,
            }),
        ),
        image("keyer", keyer(0.0, None, 0.0)),
        image(
            "keyer_whole_stack",
            keyer(0.6, Some(([0.1, 0.2, 0.9], 0.5)), 0.04),
        ),
        (
            "temporal_denoise",
            NodeKind::TemporalDenoise(temporal_denoise::TemporalDenoise {
                strength: 0.8,
                sigma: 0.2,
                step: Time {
                    ticks: 1,
                    timescale: 24,
                },
            }),
            vec![("current", 1), ("previous", 2)],
        ),
        (
            "merge_hdr",
            NodeKind::MergeHdr(merge_hdr::MergeHdr {
                frames: vec![bracket(0.0, [0, 0]), bracket(1.5, [3, -2])],
                headroom_nits: 1000.0,
            }),
            vec![("frames", 1), ("frames", 2)],
        ),
        (
            "focus_stack",
            NodeKind::FocusStack(focus_stack::FocusStack {}),
            vec![("frames", 1), ("frames", 2)],
        ),
        image(
            "fractal_noise",
            NodeKind::FractalNoise(fractal_noise::FractalNoise {
                seed: 5,
                octaves: 6,
                scale: 17.3,
                gain: 0.55,
                animation: fractal_noise::NoiseAnimation::Still,
            }),
        ),
        image(
            "glitch",
            NodeKind::Glitch(glitch::Glitch {
                amount: 0.5,
                seed: 9,
            }),
        ),
        image(
            "light_rays",
            NodeKind::LightRays(light_rays::LightRays {
                direction: [0.8, -0.5],
                length: 11.4,
                strength: 0.6,
            }),
        ),
        image(
            "lens_flare",
            NodeKind::LensFlare(lens_flare::LensFlare {
                centre: [0.3, 0.4],
                strength: 0.5,
                ghosts: 4,
            }),
        ),
        image("glow", glow(None)),
        image("glow_tinted", glow(Some([1.0, 0.6, 0.3]))),
        ("glow_grey", glow(None), vec![("image", 3)]),
    ]
}

/// A grey PNG at twice the pictures' size, for the masks a file holds.
fn grey_png() -> Vec<u8> {
    let (w, h) = (2 * PW, 2 * PH);
    let samples: Vec<u8> = (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            (127.5 + 127.0 * (0.05 * x).sin() * (0.07 * y).cos()) as u8
        })
        .collect();
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, w, h);
    e.set_color(png::ColorType::Grayscale);
    e.set_depth(png::BitDepth::Eight);
    let mut writer = e.write_header().expect("a PNG header");
    writer.write_image_data(&samples).expect("a PNG's samples");
    writer.finish().expect("a PNG's end");
    bytes
}

fn case_masks() -> Vec<Case> {
    let frame = |name, kind| (name, kind, vec![("frame", 1)]);
    let p3 = || GradeSpace::Encoded {
        space: ColourSpaceRef::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
    };
    let band = |centre, width, softness| {
        Some(KeyBand {
            centre,
            width,
            softness,
        })
    };
    let range = |hue, saturation, luma, space| {
        NodeKind::MaskRange(mask_range::MaskRange {
            key: HslKey {
                hue,
                saturation,
                luma,
                blur_radius: 0,
                invert: false,
            },
            space,
        })
    };
    let edges = |low, high| {
        NodeKind::MaskEdges(mask_edges::MaskEdges {
            key: EdgeKey {
                sigma: 0.02,
                low,
                high,
            },
            space: p3(),
        })
    };
    let dab = |x, y, radius, pressure| Dab {
        x,
        y,
        radius,
        pressure,
    };
    let stroke = |flow, softness, dabs| BrushStroke {
        dabs,
        softness,
        flow,
    };
    let refine_by = |refine| {
        NodeKind::PlaneRefine(plane_refine::PlaneRefine {
            refine,
            space: p3(),
        })
    };
    let refine = |radius, epsilon, guide| {
        refine_by(Refine::Guided(GuidedRefine {
            radius,
            epsilon,
            guide,
        }))
    };
    let refined = |name, kind| (name, kind, vec![("plane", 5), ("image", 1)]);
    vec![
        frame(
            "range_all_bands",
            range(
                band(40.0, 60.0, 40.0),
                band(0.6, 0.5, 0.2),
                band(0.5, 0.4, 0.3),
                p3(),
            ),
        ),
        frame(
            "range_working",
            range(None, None, band(0.4, 0.2, 0.2), GradeSpace::LinearWorking),
        ),
        (
            "range_grey",
            range(None, None, band(0.4, 0.2, 0.2), GradeSpace::LinearWorking),
            vec![("frame", 3)],
        ),
        frame("edges", edges(0.05, 0.3)),
        frame("edges_hard", edges(0.101, 0.101)),
        frame(
            "strokes",
            NodeKind::MaskStrokes(mask_strokes::MaskStrokes {
                strokes: BrushStrokes {
                    strokes: vec![
                        stroke(
                            0.7,
                            0.8,
                            vec![
                                dab(0.1, 0.2, 0.1, 1.0),
                                dab(0.5, 0.7, 0.2, 0.4),
                                dab(0.9, 0.3, 0.05, 0.9),
                            ],
                        ),
                        stroke(0.5, 0.0, vec![dab(0.52, 0.48, 0.3, 1.0)]),
                        stroke(
                            1.0,
                            0.3,
                            vec![dab(-0.1, 0.9, 0.12, 0.8), dab(1.1, 0.6, 0.12, 0.6)],
                        ),
                    ],
                },
            }),
        ),
        frame(
            "raster",
            NodeKind::MaskRaster(mask_raster::MaskRaster {
                raster: RasterMask {
                    source: RasterRef::PngBytes(grey_png()),
                    resampler: Resampler::Lanczos3,
                },
            }),
        ),
        frame(
            "depth_range",
            NodeKind::MaskDepthRange(mask_depth_range::MaskDepthRange {
                depth: DepthRange {
                    depth: DepthSource::Raster(RasterRef::PngBytes(grey_png())),
                    quantity: DepthQuantity::Depth,
                    near: 0.3,
                    far: 0.6,
                    softness: 0.1,
                    resampler: Resampler::Bilinear,
                },
            }),
        ),
        refined(
            "refine_edge_snap",
            refine_by(Refine::EdgeSnap(EdgeSnap { distance: 0.04 })),
        ),
        refined(
            "refine_bilateral",
            refine_by(Refine::BilateralSolver(BilateralSolver {
                sigma_spatial: 0.03,
                sigma_luma: 0.1,
                sigma_chroma: 0.1,
                lambda: 8.0,
                iterations: 10,
            })),
        ),
        refined(
            "refine_matting",
            refine_by(Refine::Matting(Matting {
                band: 0.04,
                epsilon: 1e-5,
                iterations: 40,
            })),
        ),
        refined("refine_luma", refine(0.05, 1e-3, RefineGuide::Luma)),
        refined("refine_colour", refine(0.05, 1e-3, RefineGuide::Colour)),
        refined(
            "refine_colour_tight",
            refine(0.05, 1e-5, RefineGuide::Colour),
        ),
    ]
}

/// A mask carried over four frames of a picture moving three pixels right
/// and one down a second.
fn cases_carried(session: &Arc<GpuSession>) -> Vec<(String, RenderRequest)> {
    let second = Time {
        ticks: 1,
        timescale: 1,
    };
    let moving = |path: &str, speed: f64| ParamCurve {
        path: path.into(),
        curve: Curve::Keys(
            [-4.0, 4.0]
                .map(|t| Key {
                    at: Time {
                        ticks: t as i64,
                        timescale: 1,
                    },
                    value: speed * t,
                    interp: Interp::Linear,
                })
                .to_vec(),
        ),
    };
    let still = [0.0; 3];
    let picture = || {
        vec![
            node_curves(
                7,
                NodeKind::Transform3(transform3::Transform3 {
                    translate: still,
                    rotate: still,
                    scale: [1.0; 3],
                    anchor: still,
                }),
                &[],
                vec![moving("/translate/0", 3.0), moving("/translate/1", 1.0)],
            ),
            node(
                8,
                NodeKind::Place(place::Place {
                    resampler: Resampler::Nearest,
                }),
                &[("image", 1), ("transform", 7)],
            ),
            node(
                9,
                NodeKind::Crop(crop_node::Crop {
                    // Taller than wide: more blocks down than across.
                    rect: Rect::new(10, 0, 40, 56),
                }),
                &[("image", 8)],
            ),
            node(
                10,
                NodeKind::AlphaToPlane(alpha_to_plane::AlphaToPlane {}),
                &[("image", 9)],
            ),
        ]
    };
    let carried = |name: &str, kind: NodeKind, mask: &str| {
        let mut nodes = picture();
        nodes.push(node(11, kind, &[("frames", 9), (mask, 10)]));
        over_pictures(session, name, nodes)
    };
    [
        carried(
            "mask_stabilise",
            NodeKind::MaskStabilise(mask_stabilise::MaskStabilise {
                frames: 4,
                step: second,
                search: 5,
                flow_block: 9,
                blend: 0.6,
            }),
            "masks",
        ),
        carried(
            "mask_transport",
            NodeKind::MaskTransport(mask_transport::MaskTransport {
                frames: 4,
                step: second,
                flow_block: 8,
                search: 4,
                alpha_pass: 0.8,
                alpha_cut: 0.3,
            }),
            "mask",
        ),
    ]
    .into_iter()
    .flatten()
    .collect()
}

fn case_paint() -> Vec<Case> {
    let canvas = [PW, PH];
    let dab = |x, y, radius, pressure| Dab {
        x,
        y,
        radius,
        pressure,
    };
    let strokes = || BrushStrokes {
        strokes: vec![
            BrushStroke {
                dabs: vec![
                    dab(0.1, 0.2, 0.12, 1.0),
                    dab(0.45, 0.6, 0.2, 0.6),
                    dab(0.6, 0.3, 0.08, 0.9),
                    dab(1.05, 0.7, 0.15, 0.8),
                ],
                softness: 0.7,
                flow: 0.8,
            },
            BrushStroke {
                dabs: vec![dab(0.55, 0.55, 0.25, 0.7)],
                softness: 0.2,
                flow: 0.6,
            },
        ],
    };
    let bitmap = PaintTip::Bitmap(BitmapTip {
        source: RasterRef::PngBytes(grey_png()),
        ink: TipInk::Light,
        angle_degrees: 25.0,
        grain: Some(TipGrain {
            source: RasterRef::PngBytes(grey_png()),
            ink: TipInk::Dark,
            scale: 0.6,
            depth: 0.5,
        }),
    });
    // A picture tip has no falloff of its own.
    let hard = |kind| match kind {
        NodeKind::PaintStrokes(mut n) => {
            n.strokes.strokes.iter_mut().for_each(|s| s.softness = 0.0);
            NodeKind::PaintStrokes(n)
        }
        other => other,
    };
    let painted = |tip, size_jitter| {
        NodeKind::PaintStrokes(paint_strokes::PaintStrokes {
            canvas,
            colour: [0.8, 0.3, 0.1],
            strokes: strokes(),
            pen: Pen::Unstated,
            dynamics: PaintDynamics {
                seed: 3,
                size_jitter,
                opacity_jitter: size_jitter,
                scatter: 0.1 * size_jitter,
            },
            tip,
        })
    };
    let erase = |opacity| {
        NodeKind::EraseStrokes(erase_strokes::EraseStrokes {
            canvas,
            strokes: strokes(),
            opacity,
        })
    };
    vec![
        ("paint_round", painted(PaintTip::Round, 0.0), vec![]),
        ("paint_jittered", painted(PaintTip::Round, 0.5), vec![]),
        (
            "paint_square",
            painted(
                PaintTip::Square {
                    angle_degrees: 30.0,
                },
                0.0,
            ),
            vec![],
        ),
        (
            "paint_flat",
            painted(
                PaintTip::Flat {
                    angle_degrees: -20.0,
                },
                0.2,
            ),
            vec![],
        ),
        ("paint_bitmap", hard(painted(bitmap, 0.2)), vec![]),
        ("erase", erase(1.0), vec![("backdrop", 1)]),
        (
            "erase_masked",
            erase(0.6),
            vec![("backdrop", 1), ("mask", 6)],
        ),
        (
            "pattern_paint",
            NodeKind::PatternPaint(pattern_paint::PatternPaint {
                canvas,
                source: RasterRef::PngBytes(grey_png()),
                strokes: strokes(),
                scale: 0.37,
            }),
            vec![],
        ),
        (
            "smudge",
            NodeKind::Smudge(smudge::Smudge {
                canvas,
                strokes: strokes(),
                strength: 0.4,
            }),
            vec![("backdrop", 1)],
        ),
        (
            "mixer",
            NodeKind::Mixer(mixer::Mixer {
                canvas,
                colour: [0.1, 0.5, 0.9],
                strokes: strokes(),
                mix_strength: 0.5,
            }),
            vec![("backdrop", 1)],
        ),
    ]
}

/// Glyphs in their font's colours and one it draws without colour. No
/// outline edge lies exactly half a pixel from a pixel's centre: there the
/// coverage is 0 on one device and 1e-7 on the other, and the straight colour
/// under it is the ground's or the layer's.
/// The grade ops that read past a pixel, key it or leave for ICtCp, smoothed
/// ones among them, in the working space and an encoded one; and every kind of
/// stage space.
fn case_grade_neighbours() -> Vec<(String, NodeKind, Inputs)> {
    use serde_json::json;
    let smoothing = json!({"radius": 0.06, "strength": 0.8});
    let band = |hue: f32, saturation: f32, luminance: f32| json!({"hue": hue, "saturation": saturation, "luminance": luminance});
    let bands = |smoothing: &serde_json::Value| {
        json!({
            "red": band(12.0, 0.3, -0.2), "orange": band(0.0, -0.4, 0.1),
            "yellow": band(-8.0, 0.2, 0.0), "green": band(15.0, 0.5, 0.25),
            "aqua": band(0.0, 0.0, -0.3), "blue": band(-20.0, -0.6, 0.2),
            "purple": band(5.0, 0.1, 0.0), "magenta": band(0.0, 0.4, -0.1),
            "smoothing": smoothing,
        })
    };
    let none = serde_json::Value::Null;
    let key = |blur: u32, invert: bool| {
        json!({
            "hue": {"centre": 40.0, "width": 90.0, "softness": 60.0},
            "saturation": {"centre": 0.5, "width": 0.7, "softness": 0.3},
            "luma": {"centre": 0.4, "width": 0.5, "softness": 0.4},
            "blur_radius": blur, "invert": invert,
        })
    };
    let primary = json!({
        "exposure": 0.6, "lift": {"r": 0.02, "g": 0.0, "b": 0.01},
        "gamma": {"r": 1.1, "g": 1.0, "b": 0.95}, "gain": {"r": 1.1, "g": 1.0, "b": 0.9},
        "contrast": 1.1, "contrast_pivot": 0.4, "saturation": 1.2, "hue_shift": 10.0,
    });
    let red = json!({"r": 1.0, "g": 0.35, "b": 0.1});
    let tone = |smoothing: &serde_json::Value, base: serde_json::Value| {
        json!({"Tone": {"highlights": -0.5, "shadows": 0.4, "whites": 0.2, "blacks": -0.15,
            "smoothing": smoothing, "base": base}})
    };
    let fringe = |centre: f32| json!({"hue": {"centre": centre, "width": 70.0, "softness": 40.0}, "amount": 0.8});
    let ops = [
        ("blur", json!({"GaussianBlur": {"sigma": 1.7}})),
        ("high_pass", json!({"HighPass": {"sigma": 2.4}})),
        (
            "motion",
            json!({"MotionBlur": {"distance": 9.5, "angle_degrees": 33.0}}),
        ),
        (
            "sharpen",
            json!({"Sharpen": {"amount": 1.2, "radius": 1.1, "detail": 0.4, "masking": 0.0}}),
        ),
        (
            "sharpen_masked",
            json!({"Sharpen": {"amount": 0.9, "radius": 0.8, "detail": 0.7, "masking": 0.6}}),
        ),
        (
            "local_contrast",
            json!({"LocalContrast": {"amount": 0.7, "radius": 0.08, "midtones": 0.6}}),
        ),
        (
            "halation",
            json!({"Halation": {"amount": 0.6, "threshold": 0.4, "softness": 0.3, "radius": 0.04, "colour": red, "space": "LinearSrgb"}}),
        ),
        (
            "bloom_all",
            json!({"Bloom": {"amount": 0.4, "radius": 0.05, "source": "All", "colour": red, "space": "LinearSrgb"}}),
        ),
        (
            "bloom_highlights",
            json!({"Bloom": {"amount": 0.5, "radius": 0.03, "source": {"Highlights": {"threshold": 0.3, "softness": 0.4}}, "colour": red, "space": "LinearSrgb"}}),
        ),
        (
            "defringe",
            json!({"Defringe": {"purple": fringe(290.0), "green": fringe(110.0), "edges": {"sigma": 0.02, "low": 0.01, "high": 0.2}}}),
        ),
        (
            "qualifier",
            json!({"Qualifier": {"key": key(0, false), "correction": primary, "smoothing": null}}),
        ),
        (
            "qualifier_blurred",
            json!({"Qualifier": {"key": key(3, true), "correction": primary, "smoothing": null}}),
        ),
        (
            "qualifier_smoothed",
            json!({"Qualifier": {"key": key(2, false), "correction": primary, "smoothing": smoothing}}),
        ),
        ("perceptual_hsl", json!({"PerceptualHsl": bands(&none)})),
        (
            "perceptual_hsl_smoothed",
            json!({"PerceptualHsl": bands(&smoothing)}),
        ),
        ("hsl_smoothed", json!({"HslBands": bands(&smoothing)})),
        (
            "density",
            json!({"Density": {"amount": 0.8, "bands": {"red": 1.0, "orange": 0.5, "yellow": 0.2, "green": 0.9, "aqua": 1.0, "blue": 0.7, "purple": 0.0, "magenta": 0.3}}}),
        ),
        (
            "denoise",
            json!({"Denoise": {"luminance": 0.7, "luminance_detail": 0.3, "colour": 1.0, "colour_detail": 0.5, "reach": 0.1}}),
        ),
        (
            "tone_guided",
            tone(&none, json!({"Guided": {"radius": 0.07, "epsilon": 0.01}})),
        ),
        ("tone_smoothed", tone(&smoothing, json!(null))),
        (
            "dehaze_smoothed",
            json!({"Dehaze": {"amount": 0.5, "radius": 0.03, "smoothing": smoothing}}),
        ),
        (
            "dehaze",
            json!({"Dehaze": {"amount": 0.6, "radius": 0.02, "smoothing": null}}),
        ),
        (
            "dehaze_veil",
            json!({"Dehaze": {"amount": -0.5, "radius": 0.02, "smoothing": null}}),
        ),
        (
            "tone_laplacian",
            json!({"Tone": {"highlights": -1.0, "shadows": 1.0, "whites": 0.0, "blacks": 0.0,
                "smoothing": null,
                "base": {"LocalLaplacian": {"radius": 0.05, "sigma": 0.1, "spacing": 0.05}}}}),
        ),
    ];
    let encoded = |space: serde_json::Value| json!({"Encoded": {"space": space, "intent": "RelativeColorimetric", "black_point_compensation": false}});
    let graded = |name: String, space: &serde_json::Value, op: &serde_json::Value| {
        let read = |v: serde_json::Value| {
            serde_json::from_value(v).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let kind: NodeKind = read(json!({"GradeOps": {"space": space, "ops": [op]}}));
        (name, kind, vec![("image", 1)])
    };
    let spaces = [
        ("working", json!("LinearWorking")),
        ("srgb", encoded(json!("Srgb"))),
    ];
    let mut cases = Vec::new();
    for (name, op) in &ops {
        for (at, space) in &spaces {
            cases.push(graded(format!("{name}_{at}"), space, op));
        }
    }
    for (at, space) in [
        ("AcesCct", json!("AcesCct")),
        ("DavinciIntermediate", json!("DavinciIntermediate")),
        ("PixlLog", json!("PixlLog")),
        ("Rec2100Pq", json!("Rec2100Pq")),
        ("Rec2100Hlg", json!("Rec2100Hlg")),
        ("AppleLog", json!({"Camera": "AppleLog"})),
        ("SLog3", json!({"Camera": "SLog3SGamut3"})),
        ("VLog", json!({"Camera": "VLog"})),
        (
            "LogC3",
            json!({"Camera": {"LogC3": {"exposure_index": "Ei800"}}}),
        ),
        ("LogC4", json!({"Camera": "LogC4"})),
        ("CanonLog3", json!({"Camera": "CanonLog3"})),
    ] {
        for (name, op) in [
            ("tone", tone(&none, json!(null))),
            (
                "grain",
                json!({"Grain": {"amount": 0.3, "size": 0.01, "roughness": 0.5, "seed": 7,
                "chroma": {"amount": 0.2, "size": 2.0}, "response": "Midtones"}}),
            ),
        ] {
            let space = encoded(space.clone());
            cases.push(graded(format!("{name}_in_{at}"), &space, &op));
        }
    }
    cases
}

/// Masked groups and adjustment layers: a drawn mask, one keyed on the
/// picture, one refined and shaped, inside a stage of plain ops; a layer's
/// own mask, blend and opacity under the node's.
fn case_groups() -> Vec<(String, NodeKind, Inputs)> {
    use serde_json::{Value, json};
    let srgb = json!({"Encoded": {"space": "Srgb", "intent": "RelativeColorimetric", "black_point_compensation": false}});
    let radial = json!({"RadialGradient": {"centre": {"x": 0.45, "y": 0.55}, "radii": {"x": 0.4, "y": 0.3},
        "rotation": 17.0, "feather": 0.35, "ramp": "Smoothstep"}});
    let range = json!({"Range": {"hue": {"centre": 40.0, "width": 90.0, "softness": 60.0}, "saturation": null,
        "luma": {"centre": 0.5, "width": 0.5, "softness": 0.3}, "blur_radius": 0, "invert": false}});
    let part = |shape: &Value, mode: &str, feather: f32, refine: Value| {
        json!({"shape": shape, "mode": mode, "opacity": 0.9, "invert": false,
            "feather": {"radius": feather, "edge": "Zero"}, "refine": refine,
            "smooth": 0.0, "contrast": 0.0, "shift": 0.0})
    };
    let mask = |parts: Vec<Value>, space: &Value| json!({"components": parts, "edge": null, "invert": false, "space": space});
    let none = Value::Null;
    let guided = json!({"Guided": {"radius": 0.04, "epsilon": 0.01, "guide": "Colour"}});
    let drawn = mask(vec![part(&radial, "Add", 0.05, json!(null))], &none);
    let keyed = |space| {
        mask(
            vec![
                part(&range, "Add", 0.0, json!(null)),
                part(&radial, "Subtract", 0.02, json!(null)),
            ],
            space,
        )
    };
    let refined = mask(vec![part(&radial, "Add", 0.0, guided)], &srgb);
    let tone = json!({"Tone": {"highlights": -0.5, "shadows": 0.4, "whites": 0.2, "blacks": -0.15, "smoothing": null, "base": null}});
    let blur = json!({"GaussianBlur": {"sigma": 1.5}});
    let group =
        |mask: &Value| json!({"Masked": {"mask": mask, "opacity": 0.8, "ops": [tone, blur]}});
    let mut cases = Vec::new();
    let mut add = |name: String, inputs: Inputs, kind: Value| {
        let kind = serde_json::from_value(kind).unwrap_or_else(|e| panic!("{name}: {e}"));
        cases.push((name, kind, inputs));
    };
    for (at, space) in [("working", json!("LinearWorking")), ("srgb", srgb.clone())] {
        for (name, ops) in [
            ("drawn", vec![group(&drawn)]),
            (
                "keyed",
                vec![tone.clone(), group(&keyed(&srgb)), blur.clone()],
            ),
            ("refined", vec![group(&refined), group(&drawn)]),
        ] {
            add(
                format!("group_{name}_{at}"),
                vec![("image", 1)],
                json!({"GradeOps": {"space": space, "ops": ops}}),
            );
        }
    }
    let qualifier = |blur: u32, smoothing: Value| {
        json!({"Qualifier": {"key": {"hue": {"centre": 40.0, "width": 90.0, "softness": 60.0}, "saturation": null,
            "luma": null, "blur_radius": blur, "invert": false},
            "correction": {"exposure": 0.6, "lift": {"r": 0.0, "g": 0.0, "b": 0.0}, "gamma": {"r": 1.0, "g": 1.0, "b": 1.0},
                "gain": {"r": 1.0, "g": 1.0, "b": 1.0}, "contrast": 1.0, "contrast_pivot": 0.4, "saturation": 1.0, "hue_shift": 0.0},
            "smoothing": smoothing}})
    };
    // Groups 0 and 1; qualifiers 0 (smoothed), 1 and 2 (in a group), 3.
    let smoothed = qualifier(0, json!({"radius": 0.05, "strength": 0.5}));
    let stages = json!([
        {"space": srgb, "ops": [smoothed, group(&drawn)]},
        {"space": "LinearWorking", "ops": [
            {"Masked": {"mask": keyed(&srgb), "opacity": 0.5, "ops": [tone, qualifier(2, json!(null)), qualifier(0, json!(null))]}},
            qualifier(3, json!(null))]},
    ]);
    for (name, plane) in (0..2)
        .map(|n| (format!("probe_group_{n}"), json!({"Group": {"group": n}})))
        .chain((0..4).map(|n| {
            (
                format!("probe_qualifier_{n}"),
                json!({"Qualifier": {"qualifier": n}}),
            )
        }))
    {
        add(
            name,
            vec![("image", 1)],
            json!({"GradeProbe": {"stages": stages, "plane": plane}}),
        );
    }
    let blend = |mode: &str| json!({"mode": mode, "space": srgb});
    for (name, mask, opacity, inner, outer) in [
        ("plain", &none, 1.0, "Normal", "Normal"),
        ("masked", &refined, 0.7, "Normal", "Overlay"),
        ("keyed", &keyed(&srgb), 1.0, "Multiply", "Normal"),
        ("dissolve", &drawn, 0.6, "Dissolve", "Luminosity"),
        ("dissolve_outer", &drawn, 0.6, "Normal", "Dissolve"),
        ("off", &none, 0.0, "Normal", "Screen"),
    ] {
        let layer = json!({"name": name, "enabled": true, "opacity": opacity, "mask": mask, "blend": blend(inner),
            "stages": [{"space": "LinearWorking", "ops": [blur]}, {"space": srgb, "ops": [tone, group(&drawn)]}]});
        add(
            format!("adjustment_{name}"),
            vec![("backdrop", 1), ("mask", 5)],
            json!({"Adjustment": {"layer": layer, "opacity": 0.85, "blend": blend(outer)}}),
        );
    }
    cases
}

/// A room of the scene's every part: lit and unlit, cut out and see-through,
/// textured by each wrap, under each light, through each camera; its shadows,
/// a mesh with every map and the light of a panorama; its depth; and one
/// picture alone, which is placed.
fn cases_scene(session: &Arc<GpuSession>) -> Vec<(String, RenderRequest)> {
    use serde_json::{Value, json};
    let of = |kind: Value| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let pose = |id, translate: [f64; 3], rotate: [f64; 3]| {
        node(
            id,
            of(
                json!({"Transform3": {"translate": translate, "rotate": rotate, "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        )
    };
    let lit = |metallic: f32, roughness: f32| json!({"MetallicRoughness": {"metallic": metallic, "roughness": roughness, "emissive": [0.01, 0.0, 0.02]}});
    let as_is =
        json!({"set": "First", "offset": [0.0, 0.0], "rotate_degrees": 0.0, "scale": [1.0, 1.0]});
    let sampled = |resampler: &str, u: &str, v: &str| json!({"Port": {"sampler": {"resampler": resampler, "wrap": [u, v], "coordinates": as_is}}});
    let mesh = |id,
                geometry: Value,
                texture: Value,
                shading: Value,
                mode: Value,
                alpha: f32,
                edges: &[(&str, u64)]| {
        let geometry = match geometry.get("Resource") {
            Some(_) => geometry,
            None => json!({"Primitive": geometry}),
        };
        let kind = json!({"SceneMesh": {"geometry": geometry, "morph": [], "skin": "AsBound", "material": {
            "base_colour": [0.8, 0.6, 0.4], "alpha": alpha, "base_colour_texture": texture,
            "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                "occlusion": "Untextured", "emissive": "Untextured"},
            "shading": shading, "alpha_mode": mode, "faces": "Both"}}});
        node(id, of(kind), edges)
    };
    let light = |id, kind: Value, at| {
        node(
            id,
            of(json!({"SceneLight": {"light": {"colour": [1.0, 0.9, 0.8], "kind": kind}}})),
            &[("transform", at)],
        )
    };
    let plain = json!("Untextured");
    let room = vec![
        pose(20, [-1.1, 0.1, -5.0], [20.0, 35.0, 5.0]),
        pose(21, [0.9, 0.2, -4.5], [0.0, 0.0, 0.0]),
        pose(22, [0.0, -0.9, -5.0], [-80.0, 0.0, 10.0]),
        pose(23, [0.1, 0.1, -3.2], [10.0, -25.0, 15.0]),
        pose(24, [0.3, 0.0, -3.4], [0.0, 30.0, 0.0]),
        pose(25, [1.0, 2.0, -2.0], [-60.0, 20.0, 0.0]),
        pose(26, [-1.0, 1.0, -2.5], [0.0, 0.0, 0.0]),
        pose(27, [0.0, 1.5, -3.0], [-50.0, 0.0, 0.0]),
        mesh(
            30,
            json!({"Box": {"size": [1.2, 1.0, 0.8]}}),
            sampled("Lanczos3", "ClampToEdge", "Repeat"),
            lit(0.1, 0.6),
            json!("Opaque"),
            1.0,
            &[("transform", 20), ("base_colour_texture", 2)],
        ),
        mesh(
            31,
            json!({"Sphere": {"radius": 0.7, "segments": 24, "rings": 12}}),
            plain.clone(),
            lit(0.9, 0.35),
            json!("Opaque"),
            1.0,
            &[("transform", 21)],
        ),
        mesh(
            32,
            json!({"Plane": {"width": 6.0, "height": 5.0}}),
            sampled("Bilinear", "Repeat", "MirroredRepeat"),
            lit(0.0, 0.9),
            json!("Opaque"),
            1.0,
            &[("transform", 22), ("base_colour_texture", 3)],
        ),
        mesh(
            33,
            json!({"Cylinder": {"radius": 0.4, "height": 1.0, "segments": 16}}),
            sampled("CatmullRom", "MirroredRepeat", "ClampToEdge"),
            lit(0.0, 0.5),
            json!({"Mask": {"cutoff": 0.5}}),
            1.0,
            &[("transform", 23), ("base_colour_texture", 1)],
        ),
        mesh(
            34,
            json!({"Plane": {"width": 1.4, "height": 1.2}}),
            plain.clone(),
            json!("Unlit"),
            json!("Blend"),
            0.4,
            &[("transform", 24)],
        ),
        mesh(
            35,
            json!({"Plane": {"width": 1.0, "height": 1.6}}),
            sampled("Nearest", "ClampToEdge", "ClampToEdge"),
            json!("Unlit"),
            json!("Blend"),
            0.7,
            &[("transform", 23), ("base_colour_texture", 1)],
        ),
        light(40, json!({"Directional": {"illuminance_lux": 300.0}}), 25),
        light(
            41,
            json!({"Point": {"intensity_candela": 400.0, "range": {"Window": {"distance": 6.0}}}}),
            26,
        ),
        light(
            42,
            json!({"Spot": {"intensity_candela": 900.0, "range": "Unbounded", "inner_cone_degrees": 15.0, "outer_cone_degrees": 40.0}}),
            27,
        ),
        light(43, json!({"Ambient": {"luminance_nits": 25.0}}), 26),
        node(
            50,
            of(json!({"SceneMerge": {}})),
            &[30, 31, 32, 33, 34, 35, 40, 41, 42, 43].map(|k| ("scenes", k)),
        ),
    ];
    let frame = json!({"x": 0, "y": 0, "width": PW, "height": PH});
    let camera = |id, projection: Value, dof: Value, at: u64| {
        node(
            id,
            of(
                json!({"Camera": {"projection": projection, "depth_of_field": dof, "frame": frame}}),
            ),
            &[("transform", at)],
        )
    };
    let wide = json!({"Perspective": {"field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 0.5, "far": {"At": {"distance": 7.0}}}});
    let flat = json!({"Orthographic": {"height": 4.0, "depth": "Unclipped"}});
    let lens =
        json!({"ThinLens": {"aperture_diameter": 0.15, "focus_distance": 4.5, "samples": 6}});
    // The room, a sphere with every map, and a panorama round them.
    let sampler =
        json!({"resampler": "Bilinear", "wrap": ["Repeat", "ClampToEdge"], "coordinates": as_is});
    let scaled = |scale: f32| json!({"Port": {"sampler": sampler, "scale": scale}});
    let mapped = [
        node(
            36,
            of(json!({"SceneMesh": {
                "geometry": {"Primitive": {"Sphere": {"radius": 0.5, "segments": 24, "rings": 12}}},
                "morph": [], "skin": "AsBound", "material": {
                    "base_colour": [0.8, 0.7, 0.6], "alpha": 1.0, "base_colour_texture": "Untextured",
                    "maps": {"metallic_roughness": {"Port": {"sampler": sampler}}, "normal": scaled(0.7),
                        "occlusion": scaled(0.8), "emissive": {"Port": {"sampler": sampler}}},
                    "shading": lit(0.8, 0.9), "alpha_mode": "Opaque", "faces": "Both"}}})),
            &[
                ("transform", 24),
                ("metallic_roughness_texture", 3),
                ("normal_texture", 1),
                ("occlusion_texture", 3),
                ("emissive_texture", 2),
            ],
        ),
        node(
            44,
            of(json!({"SceneEnvironment": {"brightness": 0.6, "background": "Hidden"}})),
            &[("image", 2), ("transform", 25)],
        ),
        node(
            51,
            of(json!({"SceneMerge": {}})),
            &[50, 36, 44].map(|k| ("scenes", k)),
        ),
    ];
    let maps = |size: u32, softness: u32| json!({"Maps": {"size": size, "bias": 0.01, "softness": softness}});
    let drawn = |antialiasing: Value, shadows: Value| {
        of(
            json!({"SceneRender": {"antialiasing": antialiasing, "shadows": shadows, "reflections": "None", "exposure_stops": 0.5,
            "colour": {"headroom_nits": 10000.0, "referred": "Display", "unbounded": true}}}),
        )
    };
    let render = |antialiasing: Value| drawn(antialiasing, json!("None"));
    let shone = |name: &str, projection: &Value, shadows: Value| {
        let mut nodes = room.clone();
        nodes.extend(mapped.clone());
        nodes.push(pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]));
        nodes.push(camera(61, projection.clone(), json!("Off"), 60));
        let last = drawn(json!("Centre"), shadows);
        nodes.push(node(70, last, &[("scene", 51), ("camera", 61)]));
        over_pictures(session, &format!("scene_{name}"), nodes)
    };
    // A quad read at its second coordinates, moved, its normal map's another way;
    // clear of the panel it is posed with.
    let moved = {
        let read = |rotate: f32| {
            json!({"resampler": "Bilinear", "wrap": ["Repeat", "MirroredRepeat"], "coordinates":
                {"set": "Second", "offset": [0.3, -0.2], "rotate_degrees": rotate, "scale": [1.5, -0.75]}})
        };
        let quad = node(
            37,
            of(json!({"SceneMesh": {
                "geometry": {"Resource": {"key": "quad"}}, "morph": [], "skin": "AsBound", "material": {
                    "base_colour": [0.8, 0.7, 0.6], "alpha": 1.0,
                    "base_colour_texture": {"Port": {"sampler": read(33.0)}},
                    "maps": {"metallic_roughness": "Untextured",
                        "normal": {"Port": {"sampler": read(-70.0), "scale": 1.0}},
                        "occlusion": "Untextured", "emissive": "Untextured"},
                    "shading": lit(0.2, 0.5), "alpha_mode": "Opaque", "faces": "Both"}}})),
            &[
                ("transform", 24),
                ("base_colour_texture", 1),
                ("normal_texture", 2),
            ],
        );
        let mut nodes = room.clone();
        nodes.push(quad);
        nodes.push(node(
            52,
            of(json!({"SceneMerge": {}})),
            &[50, 37].map(|k| ("scenes", k)),
        ));
        nodes.push(pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]));
        nodes.push(camera(61, wide.clone(), json!("Off"), 60));
        nodes.push(node(
            70,
            render(json!("Centre")),
            &[("scene", 52), ("camera", 61)],
        ));
        let uvs = vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let mesh = Arc::new(MeshGeometry {
            positions: vec![
                [-0.8, -0.7, 0.25],
                [0.8, -0.7, 0.25],
                [0.8, 0.7, 0.25],
                [-0.8, 0.7, 0.25],
            ],
            normals: vec![[0.0, 0.0, 1.0]; 4],
            uvs: vec![[0.0; 2]; 4],
            second_uvs: uvs,
            indices: vec![0, 1, 2, 0, 2, 3],
            skin: Vec::new(),
            targets: Vec::new(),
        });
        over_pictures(session, "scene_moved_coordinates", nodes).map(|(name, mut request)| {
            request.resources.meshes.insert("quad".into(), mesh.clone());
            (name, request)
        })
    };
    let seen = |name: &str, projection: &Value, dof: Value, last: NodeKind| {
        let mut nodes = room.clone();
        nodes.push(pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]));
        nodes.push(camera(61, projection.clone(), dof, 60));
        nodes.push(node(70, last, &[("scene", 50), ("camera", 61)]));
        over_pictures(session, &format!("scene_{name}"), nodes)
    };
    // The room in front of a shown panorama, mirrored: sharp, rough, shadowed
    // and through a lens.
    let traced = |name: &str, max_roughness: f32, sphere: f32, shadows: Value, dof: Value| {
        let mut nodes = room.clone();
        nodes.extend([
            mesh(
                36,
                json!({"Sphere": {"radius": 0.5, "segments": 24, "rings": 12}}),
                plain.clone(),
                lit(0.9, sphere),
                json!("Opaque"),
                1.0,
                &[("transform", 24)],
            ),
            node(
                44,
                of(json!({"SceneEnvironment": {"brightness": 0.6, "background": "Shown"}})),
                &[("image", 2), ("transform", 25)],
            ),
            node(
                51,
                of(json!({"SceneMerge": {}})),
                &[50, 36, 44].map(|k| ("scenes", k)),
            ),
            pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]),
            camera(61, wide.clone(), dof, 60),
            node(
                70,
                of(
                    json!({"SceneRender": {"antialiasing": "Centre", "shadows": shadows,
                    "reflections": {"Traced": {"samples": 8, "max_roughness": max_roughness,
                        "bias": 0.01}},
                    "exposure_stops": 0.0,
                    "colour": {"headroom_nits": 10000.0, "referred": "Display",
                        "unbounded": true}}}),
                ),
                &[("scene", 51), ("camera", 61)],
            ),
        ]);
        over_pictures(session, &format!("scene_{name}"), nodes)
    };
    // One picture in the canvas's own frame.
    let alone = |name: &str, tilt: f64, opacity: f32, shading: Value| {
        let nodes = vec![
            pose(20, [4.0, 2.0, 0.0], [0.0, 0.0, tilt]),
            node(
                30,
                of(
                    json!({"SceneImagePlane": {"resampler": "Bilinear", "opacity": opacity, "shading": shading}}),
                ),
                &[("image", 1), ("transform", 20)],
            ),
            pose(
                60,
                [f64::from(PW) / 2.0, -f64::from(PH) / 2.0, 0.0],
                [0.0, 0.0, 0.0],
            ),
            camera(
                61,
                json!({"Orthographic": {"height": PH, "depth": "Unclipped"}}),
                json!("Off"),
                60,
            ),
            node(
                70,
                render(json!("RotatedGrid4")),
                &[("scene", 30), ("camera", 61)],
            ),
        ];
        over_pictures(session, &format!("scene_{name}"), nodes)
    };
    // The room deep, a layer over a picture and one that blends.
    let flattened = {
        let mut nodes = room.clone();
        nodes.push(pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]));
        nodes.push(camera(61, wide.clone(), json!("Off"), 60));
        nodes.extend([
            node(
                62,
                of(json!({"SceneDeep": {"antialiasing": "RotatedGrid4", "shadows": "None", "reflections": "None"}})),
                &[("scene", 50), ("camera", 61)],
            ),
            node(
                63,
                of(json!({"DeepLayer": {"opacity": 0.7,
                    "blend": {"mode": "Multiply", "space": "LinearWorking"}}})),
                &[("deep", 62)],
            ),
            node(
                70,
                of(json!({"DeepFlatten": {
                    "colour": {"headroom_nits": 10000.0, "referred": "Display", "unbounded": true}}})),
                &[("deep", 63), ("under", 2)],
            ),
        ]);
        over_pictures(session, "deep_flatten", nodes)
    };
    // Triangles with corners at integer and half pixels, seen through: a pixel
    // centre on a shared edge is one triangle's.
    let halves = {
        let nodes = vec![
            mesh(
                38,
                json!({"Resource": {"key": "halves"}}),
                plain.clone(),
                json!("Unlit"),
                json!("Blend"),
                0.5,
                &[],
            ),
            pose(
                60,
                [f64::from(PW) / 2.0, -f64::from(PH) / 2.0, 0.0],
                [0.0, 0.0, 0.0],
            ),
            camera(
                61,
                json!({"Orthographic": {"height": PH, "depth": "Unclipped"}}),
                json!("Off"),
                60,
            ),
            node(
                70,
                render(json!("Centre")),
                &[("scene", 38), ("camera", 61)],
            ),
        ];
        // Two squares split along a diagonal, the second half a pixel over.
        let positions: Vec<[f32; 3]> = [[8.0, 8.0], [48.5, 8.5]]
            .into_iter()
            .flat_map(|[u, v]: [f32; 2]| {
                [[u, v], [u + 32.0, v], [u + 32.0, v + 32.0], [u, v + 32.0]]
            })
            .map(|[u, v]| [u, -v, -5.0])
            .collect();
        let mesh = Arc::new(MeshGeometry {
            normals: vec![[0.0, 0.0, 1.0]; positions.len()],
            uvs: vec![[0.0; 2]; positions.len()],
            second_uvs: Vec::new(),
            indices: [0, 4]
                .into_iter()
                .flat_map(|a| [a, a + 1, a + 2, a, a + 2, a + 3])
                .collect(),
            positions,
            skin: Vec::new(),
            targets: Vec::new(),
        });
        over_pictures(session, "scene_halves", nodes).map(|(name, mut request)| {
            request
                .resources
                .meshes
                .insert("halves".into(), mesh.clone());
            (name, request)
        })
    };
    // Only solid surfaces: every tile's blended list is empty.
    let solid = |name: &str| {
        let mut nodes = room.clone();
        nodes.push(node(
            52,
            of(json!({"SceneMerge": {}})),
            &[30, 31, 32, 40, 41, 42, 43].map(|k| ("scenes", k)),
        ));
        nodes.push(pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]));
        nodes.push(camera(61, wide.clone(), json!("Off"), 60));
        nodes.push(node(
            70,
            render(json!("RotatedGrid4")),
            &[("scene", 52), ("camera", 61)],
        ));
        over_pictures(session, &format!("scene_{name}"), nodes)
    };
    // Twenty see-through layers, more than one walk of the device's keeps,
    // nearer first: the first two lie in one plane, as do the sixteenth and
    // seventeenth; a solid one stands in the middle of the stack on the left,
    // and two see-through ones cross through it and each other. Untextured,
    // bilinear, nearest and cubic by turns.
    let stacked = {
        let layers = (0..20).map(|i| {
            let plane = match i {
                1 => 0,
                16 => 15,
                i => i,
            };
            let at = [0.0, 0.0, -3.0 - 0.1 * f64::from(plane)];
            let alpha = if i < 2 { 0.5 } else { 0.2 };
            (at, 0.0, [8.0, 6.0], "Blend", alpha)
        });
        let others = [
            ([-1.5, 0.0, -3.95], 0.0, [3.0, 6.0], "Opaque", 1.0),
            ([0.0, 0.0, -4.0], 50.0, [3.0, 6.0], "Blend", 0.3),
            ([0.0, 0.0, -4.0], -50.0, [3.0, 6.0], "Blend", 0.3),
        ];
        let mut nodes = Vec::new();
        let mut merged = Vec::new();
        for (k, (at, turn, [width, height], mode, alpha)) in (0..).zip(layers.chain(others)) {
            let (posed, id) = (100 + k, 200 + k);
            nodes.push(pose(posed, at, [0.0, turn, 0.0]));
            let mut edges = vec![("transform", posed)];
            let texture = match k % 4 {
                0 => plain.clone(),
                source => {
                    edges.push(("base_colour_texture", source));
                    let resampler = ["Bilinear", "Nearest", "CatmullRom"][source as usize - 1];
                    sampled(resampler, "ClampToEdge", "ClampToEdge")
                }
            };
            nodes.push(mesh(
                id,
                json!({"Plane": {"width": width, "height": height}}),
                texture,
                json!("Unlit"),
                json!(mode),
                alpha,
                &edges,
            ));
            merged.push(("scenes", id));
        }
        nodes.push(node(59, of(json!({"SceneMerge": {}})), &merged));
        nodes.push(pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]));
        nodes.push(camera(61, wide.clone(), json!("Off"), 60));
        nodes.push(node(
            70,
            render(json!("RotatedGrid4")),
            &[("scene", 59), ("camera", 61)],
        ));
        over_pictures(session, "scene_stacked", nodes)
    };
    // The card's triangles, beside the CPU's: a sphere of triangles under a
    // pixel each, two boxes through each other, and a box through the near
    // plane beside a sphere that stands clear of it. (The room itself mixes
    // opaque, cut out and blended.)
    let beside = |name: &str, added: &[Node], merged: &[u64], projection: &Value, aa: Value| {
        let mut nodes = room.clone();
        nodes.extend_from_slice(added);
        let edges: Vec<(&str, u64)> = merged.iter().map(|&k| ("scenes", k)).collect();
        nodes.push(node(59, of(json!({"SceneMerge": {}})), &edges));
        nodes.push(pose(60, [0.1, 0.2, 0.3], [-3.0, 4.0, 1.0]));
        nodes.push(camera(61, projection.clone(), json!("Off"), 60));
        nodes.push(node(70, render(aa), &[("scene", 59), ("camera", 61)]));
        over_pictures(session, &format!("scene_{name}"), nodes)
    };
    let solid_mesh = |id, geometry: Value, at| {
        mesh(
            id,
            geometry,
            plain.clone(),
            lit(0.2, 0.4),
            json!("Opaque"),
            1.0,
            &[("transform", at)],
        )
    };
    let dense = beside(
        "dense_sphere",
        &[solid_mesh(
            53,
            json!({"Sphere": {"radius": 1.2, "segments": 200, "rings": 100}}),
            24,
        )],
        &[53, 40, 41, 42, 43],
        &wide,
        json!("Centre"),
    );
    let cube = json!({"Box": {"size": [1.0, 1.0, 1.0]}});
    let crossing = beside(
        "crossing",
        &[
            pose(28, [0.3, 0.0, -3.4], [35.0, -20.0, 10.0]),
            solid_mesh(54, cube.clone(), 24),
            solid_mesh(55, cube.clone(), 28),
        ],
        &[54, 55, 40, 43],
        &wide,
        json!("RotatedGrid4"),
    );
    let close = json!({"Perspective": {"field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 3.1, "far": {"At": {"distance": 7.0}}}});
    let near_beside = beside(
        "near_beside",
        &[
            solid_mesh(
                56,
                json!({"Sphere": {"radius": 0.4, "segments": 24, "rings": 12}}),
                21,
            ),
            solid_mesh(57, cube, 23),
        ],
        &[56, 57, 40, 43],
        &close,
        json!({"OrderedGrid": {"per_side": 2}}),
    );
    // Planes that cross the room: triangles are clipped at both.
    let cut = json!({"Perspective": {"field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 4.4, "far": {"At": {"distance": 5.4}}}});
    [
        dense,
        crossing,
        near_beside,
        moved,
        halves,
        stacked,
        flattened,
        solid("solid_only"),
        seen("clipped", &cut, json!("Off"), render(json!("RotatedGrid4"))),
        shone("clipped_shadows", &cut, maps(256, 1)),
        seen("centre", &wide, json!("Off"), render(json!("Centre"))),
        seen(
            "rotated_grid",
            &wide,
            json!("Off"),
            render(json!("RotatedGrid4")),
        ),
        seen(
            "ordered_grid_flat",
            &flat,
            json!("Off"),
            render(json!({"OrderedGrid": {"per_side": 3}})),
        ),
        // 64 samples in one dispatch: both words of the mask of the covered.
        seen(
            "ordered_grid_full",
            &wide,
            json!("Off"),
            render(json!({"OrderedGrid": {"per_side": 8}})),
        ),
        seen(
            "thin_lens",
            &wide,
            lens.clone(),
            render(json!("RotatedGrid4")),
        ),
        shone("maps_and_panorama", &wide, json!("None")),
        shone("shadows", &wide, maps(256, 0)),
        shone("soft_shadows_flat", &flat, maps(128, 2)),
        seen(
            "depth",
            &wide,
            json!("Off"),
            of(json!({"SceneDepth": {"empty_depth": 7.0}})),
        ),
        seen(
            "depth_flat",
            &flat,
            json!("Off"),
            of(json!({"SceneDepth": {"empty_depth": -1.0}})),
        ),
        traced("background", 0.0, 0.4, json!("None"), json!("Off")),
        traced("mirrors", 1.0, 0.0, maps(128, 0), json!("Off")),
        traced("rough_mirrors", 1.0, 0.4, json!("None"), json!("Off")),
        traced("lens_mirrors", 0.6, 0.2, json!("None"), lens),
        alone("placed", 12.0, 0.6, json!("Unlit")),
        alone("placed_square", 0.0, 1.0, json!("Unlit")),
        alone("lit_plane", 12.0, 0.6, lit(0.0, 1.0)),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// Layers made on the device stand in a depth-sorted scene where they lie:
/// nothing is read back, the picture is the CPU's within its budget, a second
/// frame takes the scene and its texels from the cache, and a `SceneRender` on
/// the CPU still gets host pixels, from the same cache.
#[test]
fn layers_on_the_device_stay_there_in_a_scene() {
    use serde_json::{Value as Json, json};
    let Some(s) = open() else { return };
    let of = |kind: Json| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let pose = |id, translate: [f64; 3], rotate: [f64; 3]| {
        let kind = json!({"Transform3": {"translate": translate, "rotate": rotate,
            "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}});
        node(id, of(kind), &[])
    };
    let plane = |id, image: u64, at: u64, shading: Json| {
        let kind = json!({"SceneImagePlane": {"resampler": "Bilinear", "opacity": 0.8,
            "shading": shading}});
        node(id, of(kind), &[("image", image), ("transform", at)])
    };
    let lit = json!({"MetallicRoughness": {"metallic": 0.0, "roughness": 0.9,
        "emissive": [0.2, 0.2, 0.2]}});
    // `x`: where the camera stands, so a second frame differs by it alone.
    let scene = |x: f64| {
        let camera = json!({"Camera": {
            "projection": {"Orthographic": {"height": H, "depth": "Unclipped"}},
            "depth_of_field": "Off",
            "frame": {"x": 0, "y": 0, "width": W, "height": H}}});
        let render = json!({"SceneRender": {"antialiasing": "RotatedGrid4",
            "shadows": "None", "reflections": "None", "exposure_stops": 0.0,
            "colour": {"headroom_nits": 10000.0, "referred": "Display", "unbounded": true}}});
        let nodes = vec![
            gradient_node(1),
            solid_node(2, [0.9, 0.2, 0.1], 0.5, sdr()),
            pose(20, [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]),
            pose(21, [3.0, 2.0, 1.0], [0.0, 25.0, 10.0]),
            pose(22, [-4.0, 1.0, 2.0], [0.0, 0.0, -15.0]),
            pose(23, [0.5, 0.25, 0.0], [0.0, 0.0, 3.0]),
            plane(30, 1, 20, json!("Unlit")),
            plane(31, 2, 21, json!("Unlit")),
            plane(32, 1, 22, lit.clone()),
            node(
                50,
                of(json!({"SceneMerge": {}})),
                &[30, 31, 32].map(|k| ("scenes", k)),
            ),
            node(
                51,
                of(json!({"SceneTransform": {}})),
                &[("scene", 50), ("transform", 23)],
            ),
            pose(
                60,
                [f64::from(W) / 2.0 + x, -f64::from(H) / 2.0, 0.0],
                [0.0, 0.0, 0.0],
            ),
            node(61, of(camera), &[("transform", 60)]),
            node(70, of(render), &[("scene", 51), ("camera", 61)]),
        ];
        graph(nodes, 70)
    };
    let gpu = |device_outputs: Vec<String>| GpuTarget {
        session: s.clone(),
        device_outputs,
        fast: Vec::new(),
    };
    let on_host = || Placement::PerNode {
        gpu: gpu(Vec::new()),
        cpu_nodes: vec![Uid(70)],
    };
    let run = |x: f64, placement: Placement, cache: Option<&Arc<RenderCache>>| {
        let mut request = request_at(scene(x), placement, Time::ZERO);
        request.cache = cache.cloned();
        pixl_engine::graph::render(request).expect("renders")
    };
    let samples = |r: &pixl_engine::graph::RenderReport| {
        let Value::Image(i) = &r.outputs[0].1 else {
            panic!("a picture");
        };
        i.rgb.cpu().expect("on the host").to_vec()
    };
    let read_back = |r: &pixl_engine::graph::RenderReport| -> Vec<Uid> {
        r.transfers
            .iter()
            .filter(|t| t.direction == TransferDirection::Readback)
            .map(|t| t.uid)
            .collect()
    };

    check_requests(vec![
        (
            "layers_in_a_scene".into(),
            request_at(scene(0.0), on(&s), Time::ZERO),
        ),
        (
            "layers_in_a_host_scene".into(),
            request_at(scene(0.0), on_host(), Time::ZERO),
        ),
    ]);

    // Left on the device, nothing at all comes back.
    let cache = RenderCache::new(1 << 24);
    let stays = || Placement::Gpu(gpu(vec!["out".into()]));
    let first = run(0.0, stays(), Some(&cache));
    assert_eq!(read_back(&first), []);
    // What the `SceneRender` itself sends.
    let uploaded = |r: &pixl_engine::graph::RenderReport| -> u64 {
        let own = r.transfers.iter().filter(|t| t.uid == Uid(70));
        own.filter(|t| t.direction == TransferDirection::Upload)
            .map(|t| t.bytes)
            .sum()
    };
    let second = run(1.5, on(&s), Some(&cache));
    assert_eq!(read_back(&second), [Uid(70)]);
    let scene_hit = second.nodes.iter().any(|n| n.uid == Uid(51) && n.cache_hit);
    assert!(scene_hit, "the scene is the camera's no more than before");
    // Its materials (three records of 89 words) are not written again.
    let moved = run(3.0, stays(), Some(&cache));
    assert!(uploaded(&first) >= uploaded(&moved) + 3 * 89 * 4);
    assert_eq!(samples(&second), samples(&run(1.5, on(&s), None)));

    // The same cache, read on the host: the layers come back for it, and no
    // scene that holds them on the device is handed over.
    let host = run(0.0, on_host(), Some(&cache));
    let back = read_back(&host);
    assert!(back.contains(&Uid(1)) && back.contains(&Uid(2)), "{back:?}");
    assert_eq!(samples(&host), samples(&run(0.0, on_host(), None)));
}

/// Each retouch step, alone and one after another; the last over a grey
/// picture, whose steps are all the host's.
fn cases_retouch(session: &Arc<GpuSession>) -> Vec<(String, RenderRequest)> {
    use serde_json::{Value, json};
    let point = |x: f32, y: f32| json!({"x": x, "y": y});
    let feather = |radius: f32| json!({"radius": radius, "edge": "Zero"});
    let circle = |x: f32, y: f32, r: f32| json!({"Circle": {"centre": point(x, y), "radius": r}});
    let spot = |shape: Value, dx: f32, soft: f32, opacity: f32| json!({"shape": shape, "source_offset": point(dx, 0.05), "feather": feather(soft), "refine": null, "opacity": opacity});
    let refined = |mut s: Value| {
        s["refine"] = json!({"Guided": {"radius": 0.03, "epsilon": 0.001, "guide": "Luma"}});
        s
    };
    let pupils = json!([{"centre": point(0.5, 0.5), "radius_x": 0.12, "radius_y": 0.08, "rotate_degrees": 20.0}]);
    let stroke = json!({"Stroke": {"points": [point(0.35, 0.4), point(0.5, 0.6)], "radius": 0.06}});
    let steps = [
        (
            "clone_hard",
            json!({"Clone": spot(circle(0.5, 0.5, 0.15), 0.2, 0.0, 1.0)}),
        ),
        ("clone_soft", json!({"Clone": spot(stroke, 0.2, 0.03, 0.8)})),
        (
            "clone_refined",
            json!({"Clone": refined(spot(circle(0.5, 0.5, 0.15), 0.2, 0.02, 1.0))}),
        ),
        (
            "heal",
            json!({"Heal": spot(circle(0.45, 0.5, 0.14), 0.25, 0.02, 1.0)}),
        ),
        (
            "patch",
            json!({"Patch": {"spot": spot(circle(0.45, 0.5, 0.12), 0.2, 0.01, 1.0), "feather": 0.03}}),
        ),
        (
            "move",
            json!({"Move": {"shape": circle(0.4, 0.45, 0.08), "offset": point(0.2, 0.1), "feather": 0.02}}),
        ),
        (
            "fill",
            json!({"Fill": {"shape": circle(0.5, 0.5, 0.1), "feather": feather(0.02), "refine": null, "opacity": 1.0,
            "source_area": null, "patch": 5, "iterations": 3, "seed": 7}}),
        ),
        (
            "red_eye",
            json!({"RedEye": {"pupils": pupils, "feather": feather(0.02), "refine": null, "desaturate": 0.9, "darken": 0.3}}),
        ),
        (
            "pet_eye",
            json!({"PetEye": {"pupils": pupils, "feather": feather(0.02), "refine": null, "amount": 0.8, "pupil_level": 0.05,
            "catchlights": [{"centre": point(0.53, 0.46), "radius": 0.03, "level": 0.95, "feather": feather(0.01)}]}}),
        ),
    ];
    let srgb = json!({"Encoded": {"space": "Srgb", "intent": "RelativeColorimetric", "black_point_compensation": false}});
    let spaces = [("working", json!("LinearWorking")), ("srgb", srgb)];
    let mut cases: Vec<(String, Value, u8)> = Vec::new();
    for (space, stated) in &spaces {
        let retouch = |steps: &[Value]| json!({"space": stated, "steps": steps});
        for (name, step) in &steps {
            cases.push((
                format!("{name}_{space}"),
                retouch(std::slice::from_ref(step)),
                3,
            ));
        }
        let all: Vec<Value> = steps.iter().map(|s| s.1.clone()).collect();
        cases.push((format!("all_{space}"), retouch(&all), 3));
    }
    let grey: Vec<Value> = [0, 3, 8].map(|k: usize| steps[k].1.clone()).to_vec();
    cases.push((
        "grey".into(),
        json!({"space": "LinearWorking", "steps": grey}),
        1,
    ));
    // The source also read whole, by a second output: the retouch's input
    // is wider than its need.
    let kind: NodeKind = serde_json::from_value(json!({"Retouch": {
        "retouch": {"space": "LinearWorking", "steps": [steps[0].1]}, "channels": 3}}))
    .unwrap_or_else(|e| panic!("shared source: {e}"));
    let crop = NodeKind::Crop(crop_node::Crop {
        rect: Rect::new(20, 15, 16, 16),
    });
    let shared = over_pictures(
        session,
        "retouch_shared_source",
        vec![
            node(7, kind, &[("image", 1)]),
            node(8, crop, &[("image", 7)]),
        ],
    )
    .map(|(name, mut req)| {
        std::sync::Arc::make_mut(&mut req.graph)
            .outputs
            .push(Output {
                name: "source".into(),
                from: Uid(1),
            });
        req.outputs.push("source".into());
        (name, req)
    });
    cases
        .into_iter()
        .flat_map(|(name, retouch, channels)| {
            let kind: NodeKind = serde_json::from_value(
                json!({"Retouch": {"retouch": retouch, "channels": channels}}),
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let of = if channels == 1 { 3 } else { 1 };
            over_pictures(
                session,
                &format!("retouch_{name}"),
                vec![node(7, kind, &[("image", of)])],
            )
        })
        .chain(shared)
        .collect()
}

/// A lens's maps, gains and flat field; the last pictures are sRGB's, whose
/// red and blue the warp places in sRGB's own primaries.
fn cases_lens(session: &Arc<GpuSession>) -> Vec<(String, RenderRequest)> {
    use serde_json::{Value, json};
    let none = Value::Null;
    let at = |unit: Value| json!({"centre": {"x": 0.47, "y": 0.52}, "unit": unit});
    let half = at(json!("HalfShorterSide"));
    let distortion = |model: Value, amount: f32, scale: f32| json!({"model": model, "geometry": half, "amount": amount, "scale": scale});
    let rectilinear = |k: [f32; 6]| json!({"k0": k[0], "k1": k[1], "k2": k[2], "k3": k[3], "p1": k[4], "p2": k[5]});
    let dng = |k1: f32| json!({"kr0": 1.0, "kr1": k1, "kr2": 0.01, "kr3": 0.0});
    let fisheye = |projection: Value, polynomial: Value| {
        distortion(
            json!({"Fisheye": {"projection": projection, "focal": 1.6, "polynomial": polynomial}}),
            1.0,
            1.1,
        )
    };
    let ca = json!({"model": {"Scale": {"red": 1.012, "blue": 0.991}}, "geometry": half, "amount": 1.0, "planes": "Frame"});
    let ca_poly = json!({"model": {"Poly3": {"red": {"v": 1.004, "c": 0.002, "b": -0.003}, "blue": {"v": 0.998, "c": 0.0, "b": 0.002}}},
        "geometry": at(json!("HalfDiagonal")), "amount": 0.9, "planes": "Frame"});
    let vignetting = |apply: &str, place: &str| json!({"k": [-0.3, 0.08, -0.02], "apply": apply, "at": place, "geometry": at(json!({"Focal": {"x": 0.7, "y": 0.8}})), "amount": 0.9});
    let flat = json!({"plane": {"PngBytes": grey_png()}, "resampler": "Bilinear", "apply": "Divide",
        "full_scale": 3.0, "amount": 0.4, "planes": "Frame"});
    let lens = |distortion: &Value,
                lateral_ca: &Value,
                vignetting: &Value,
                flat_field: &Value,
                warp: Option<(&str, &str)>| {
        json!({"distortion": distortion, "lateral_ca": lateral_ca, "vignetting": vignetting, "flat_field": flat_field,
            "outside": warp.map(|w| w.0), "resampler": warp.map(|w| w.1)})
    };
    let warps = [
        (
            "poly3",
            distortion(json!({"Poly3": {"k1": -0.06}}), 1.0, 1.0),
            "Transparent",
            "Bilinear",
        ),
        (
            "poly5",
            distortion(json!({"Poly5": {"k1": 0.05, "k2": -0.02}}), 0.7, 1.05),
            "Crop",
            "Lanczos3",
        ),
        (
            "ptlens",
            distortion(
                json!({"PtLens": {"a": 0.01, "b": -0.04, "c": 0.02}}),
                1.0,
                1.0,
            ),
            "Transparent",
            "CatmullRom",
        ),
        (
            "rectilinear",
            distortion(
                json!({"Rectilinear": rectilinear([1.0, -0.04, 0.01, 0.0, 0.004, -0.003])}),
                1.0,
                1.0,
            ),
            "Transparent",
            "Lanczos3",
        ),
        (
            "rectilinear_planes",
            distortion(
                json!({"RectilinearPlanes": {
            "red": rectilinear([1.004, -0.04, 0.01, 0.0, 0.0, 0.0]),
            "green": rectilinear([1.0, -0.04, 0.01, 0.0, 0.0, 0.0]),
            "blue": rectilinear([0.997, -0.04, 0.01, 0.0, 0.002, 0.0])}}),
                1.0,
                1.0,
            ),
            "Transparent",
            "Bilinear",
        ),
        (
            "dng_fisheye",
            distortion(json!({"WarpFisheye": dng(-0.05)}), 1.0, 1.0),
            "Transparent",
            "Bilinear",
        ),
        (
            "dng_fisheye_planes",
            distortion(
                json!({"WarpFisheyePlanes": {"red": dng(-0.05), "green": dng(-0.052), "blue": dng(-0.054)}}),
                1.0,
                1.0,
            ),
            "Transparent",
            "Bilinear",
        ),
        (
            "fisheye_equidistant",
            fisheye(json!("Equidistant"), json!(null)),
            "Transparent",
            "Bilinear",
        ),
        (
            "fisheye_equisolid",
            fisheye(json!("Equisolid"), json!({"Poly3": {"k1": 0.02}})),
            "Transparent",
            "Bilinear",
        ),
        (
            "fisheye_orthographic",
            fisheye(
                json!("Orthographic"),
                json!({"Poly5": {"k1": 0.01, "k2": 0.01}}),
            ),
            "Transparent",
            "Nearest",
        ),
        (
            "fisheye_stereographic",
            fisheye(
                json!("Stereographic"),
                // At b = 0.02 one pixel gathers an alpha of 1.4e-5, beside
                // the 1/65535 under which its colour is 0 by definition:
                // rounding alone says which side.
                json!({"PtLens": {"a": 0.0, "b": 0.025, "c": 0.01}}),
            ),
            "Transparent",
            "Bilinear",
        ),
        (
            "fisheye_thoby",
            fisheye(json!({"Thoby": {"k1": 1.47, "k2": 0.713}}), json!(null)),
            "Transparent",
            "Bilinear",
        ),
    ];
    let mut lenses: Vec<(String, Value, bool)> = warps
        .iter()
        .map(|(name, model, outside, kernel)| {
            (
                name.to_string(),
                lens(model, &none, &none, &none, Some((outside, kernel))),
                false,
            )
        })
        .collect();
    let warp = Some(("Transparent", "Lanczos3"));
    for srgb in [false, true] {
        let of = if srgb { "srgb" } else { "working" };
        for (name, l) in [
            ("ca", lens(&none, &ca, &none, &none, warp)),
            (
                "ca_poly",
                lens(
                    &warps[0].1,
                    &ca_poly,
                    &vignetting("Multiply", "Corrected"),
                    &none,
                    warp,
                ),
            ),
            ("flat", lens(&none, &none, &none, &flat, None)),
            (
                "vignetting",
                lens(&none, &none, &vignetting("Divide", "Source"), &none, None),
            ),
            (
                "all",
                lens(
                    &warps[1].1,
                    &ca,
                    &vignetting("Divide", "Source"),
                    &flat,
                    Some(("Crop", "Bilinear")),
                ),
            ),
        ] {
            lenses.push((format!("{name}_{of}"), l, srgb));
        }
    }
    // Kernels with negative lobes over a picture with no thin alpha to divide by.
    let opaque = [
        ("dng_fisheye", "Lanczos3"),
        ("fisheye_stereographic", "CatmullRom"),
    ]
    .map(|(name, kernel)| {
        let model = warps.iter().find(|w| w.0 == name).map(|w| &w.1);
        let l = lens(
            model.unwrap_or(&none),
            &none,
            &none,
            &none,
            Some(("Crop", kernel)),
        );
        (format!("{name}_grey"), l, 3, 1)
    });
    lenses
        .into_iter()
        .map(|(name, lens, srgb)| (name, lens, if srgb { 10 } else { 1 }, 3))
        .chain(opaque)
        .flat_map(|(name, lens, of, channels)| {
            let kind: NodeKind = serde_json::from_value(
                json!({"LensCorrection": {"lens": lens, "channels": channels}}),
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let encoded = NodeKind::PixelSource(PixelSource {
                key: "a".into(),
                colour: PixelColour::Space {
                    space: ColourSpaceRef::Srgb,
                },
                range: SignalRange::Full,
                alpha: PixelAlpha::Straight,
            });
            let nodes = vec![node(10, encoded, &[]), node(7, kind, &[("image", of)])];
            over_pictures(session, &format!("lens_{name}"), nodes).map(|(name, mut req)| {
                if let Placement::PerNode { cpu_nodes, .. } = &mut req.placement {
                    cpu_nodes.push(Uid(10));
                }
                (name, req)
            })
        })
        .collect()
}

fn cases_glyphs(session: &Arc<GpuSession>) -> Vec<(String, RenderRequest)> {
    let glyph = |glyph_id, origin, size_px, rotation_radians| glyph_run::RunGlyph {
        font: "colour".into(),
        glyph_id,
        origin,
        size_px,
        rotation_radians,
    };
    let nodes = vec![
        node(
            7,
            NodeKind::GlyphRun(glyph_run::GlyphRun {
                glyphs: vec![
                    glyph(3, [4.0, 40.3], 36.0, 0.0),
                    glyph(3, [25.0, 45.5], 40.0, 0.4),
                    glyph(1, [60.0, 30.0], 22.0, -0.2),
                ],
            }),
            &[],
        ),
        node(
            8,
            NodeKind::GlyphColourLayers(glyph_colour_layers::GlyphColourLayers {
                canvas: [PW, PH],
                palette: 0,
                foreground: [0.2, 0.7, 0.4],
                resampler: Resampler::Bilinear,
            }),
            &[("glyphs", 7)],
        ),
    ];
    [
        ("glyph_colour_layers", font::colour_font()),
        ("glyph_colour_gradients", font::layered_font()),
    ]
    .into_iter()
    .flat_map(|(name, bytes)| {
        let font =
            Arc::new(FontData::parse(bytes, FontFormat::OpenType, 0).expect("the made font"));
        let mut cases = over_pictures(session, name, nodes.clone());
        for (_, req) in &mut cases {
            req.resources.fonts.insert("colour".into(), font.clone());
        }
        cases
    })
    .collect()
}

/// A composite on the device reads a paint and a mask smaller than itself.
#[test]
fn shapes_painted_through_a_mask_hold_parity() {
    let Some(session) = open() else { return };
    let requests = zoomed::cases().into_iter().flat_map(|(name, g)| {
        let session = session.clone();
        [1, 3].into_iter().map(move |num| {
            let request = RenderRequest {
                outputs: vec!["picture".into()],
                scale: Rational { num, den: 1 },
                ..request_at(g.clone(), on(&session), Time::ZERO)
            };
            (format!("{name}_{num}x"), request)
        })
    });
    check_requests(requests.collect());
}

#[test]
fn lenses_hold_parity() {
    let Some(session) = open() else { return };
    check_requests(cases_lens(&session));
}

#[test]
fn documents_comps_and_timelines_hold_parity() {
    let Some(session) = open() else { return };
    let requests = documents::cases().into_iter().map(|case| {
        let placement = Placement::PerNode {
            gpu: GpuTarget {
                session: session.clone(),
                device_outputs: Vec::new(),
                fast: Vec::new(),
            },
            cpu_nodes: documents::sources(&case.graph, None),
        };
        let request = RenderRequest {
            outputs: vec![case.output.into()],
            resources: documents::resources(),
            ..request_at(case.graph, placement, case.at)
        };
        (case.name, request)
    });
    check_requests(requests.collect());
}

#[test]
fn scenes_hold_parity() {
    let Some(session) = open() else { return };
    check_requests(cases_scene(&session));
}

/// A triangle as its three corners in the world.
type Corners = [[f32; 3]; 3];

/// `FastPath::HardwareEdges` is nearly the exact picture, says that it ran, and is
/// never what a render that did not state it finds in the cache.
#[test]
fn the_hardwares_edges_are_nearly_ours() {
    use serde_json::{Value as Json, json};
    let Some(s) = open() else { return };
    let of = |kind: Json| -> NodeKind { serde_json::from_value(kind).expect("a kind") };
    let mut nodes = Vec::new();
    let mut merged = Vec::new();
    for k in 0..40u64 {
        let (x, y) = ((k % 8) as f64 - 3.5, (k / 8) as f64 - 2.0);
        let shape = match k % 2 {
            0 => json!({"Sphere": {"radius": 0.6, "segments": 24, "rings": 12}}),
            _ => json!({"Box": {"size": [0.8, 0.8, 0.8]}}),
        };
        nodes.push(node(
            100 + k,
            of(
                json!({"Transform3": {"translate": [x, y, -7.0 - 0.3 * x], "scale": [1.0, 1.0, 1.0],
                "rotate": [20.0 * x, 30.0 * y, 10.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        ));
        nodes.push(node(
            200 + k,
            of(json!({"SceneMesh": {"geometry": {"Primitive": shape}, "morph": [], "skin": "AsBound",
                "material": {"base_colour": [0.7, 0.5, 0.3], "alpha": 1.0,
                    "base_colour_texture": "Untextured",
                    "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                        "occlusion": "Untextured", "emissive": "Untextured"},
                    "shading": {"MetallicRoughness": {"metallic": 0.1, "roughness": 0.6,
                        "emissive": [0.0, 0.0, 0.0]}},
                    "alpha_mode": "Opaque", "faces": "Both"}}})),
            &[("transform", 100 + k)],
        ));
        merged.push(("scenes", 200 + k));
    }
    nodes.push(node(
        5,
        of(
            json!({"Transform3": {"translate": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0],
            "rotate": [0.0, 0.0, 0.0], "anchor": [0.0, 0.0, 0.0]}}),
        ),
        &[],
    ));
    let light = json!({"SceneLight": {"light": {"colour": [1.0, 1.0, 1.0],
        "kind": {"Directional": {"illuminance_lux": 400.0}}}}});
    nodes.push(node(1, of(light), &[("transform", 100)]));
    merged.push(("scenes", 1));
    nodes.push(node(2, of(json!({"SceneMerge": {}})), &merged));
    let (width, height) = (320u32, 200u32);
    for (projection, name) in [
        (
            json!({"Perspective": {"field_of_view": {"VerticalDegrees": {"degrees": 40.0}},
            "near": 0.1, "far": "Infinite"}}),
            "perspective",
        ),
        (
            json!({"Orthographic": {"height": 5.5, "depth": "Unclipped"}}),
            "flat",
        ),
    ] {
        let mut nodes = nodes.clone();
        nodes.push(node(
            3,
            of(
                json!({"Camera": {"projection": projection, "depth_of_field": "Off",
                "frame": {"x": 0, "y": 0, "width": width, "height": height}}}),
            ),
            &[("transform", 5)],
        ));
        nodes.push(node(
            4,
            of(
                json!({"SceneRender": {"antialiasing": "RotatedGrid4", "shadows": "None",
                "reflections": "None", "exposure_stops": 0.0,
                "colour": {"headroom_nits": 10000.0, "referred": "Display", "unbounded": true}}}),
            ),
            &[("scene", 2), ("camera", 3)],
        ));
        let cache = RenderCache::new(1 << 26);
        let drawn = |fast: Vec<FastPath>, cache: Option<Arc<RenderCache>>| {
            let placement = Placement::Gpu(GpuTarget {
                session: s.clone(),
                device_outputs: Vec::new(),
                fast,
            });
            let mut request = request_at(graph(nodes.clone(), 4), placement, Time::ZERO);
            request.cache = cache;
            let report = pixl_engine::graph::render(request).expect("renders");
            let Value::Image(i) = &report.outputs[0].1 else {
                panic!("an image")
            };
            let line = report.nodes.iter().find(|n| n.kind == "SceneRender");
            let line = line.and_then(|n| n.detail.clone()).unwrap_or_default();
            (i.rgb.cpu().expect("read back").to_vec(), line)
        };
        let (exact, said) = drawn(Vec::new(), None);
        assert!(!said.contains("hardware"), "{said}");
        let (fast, said) = drawn(vec![FastPath::HardwareEdges], Some(cache.clone()));
        assert!(said.ends_with("the hardware's edges"), "{said}");
        let far =
            |(a, b): (&[f32], &[f32])| a.iter().zip(b).any(|(a, b)| (a - b).abs() > 1.0 / 64.0);
        let off = fast
            .chunks(3)
            .zip(exact.chunks(3))
            .filter(|p| far(*p))
            .count();
        assert!(
            off * 1000 < (width * height) as usize,
            "{name}: {off} pixels off"
        );
        let (after, _) = drawn(Vec::new(), Some(cache));
        assert!(after == exact, "{name}: a fast picture came from the cache");
    }
}

/// Which triangle each sample shows, the card's choice against the CPU's, for
/// every sample pattern (four samples taken by one pass where there are four):
/// every triangle reads a texel of its own, unlit, so another triangle at any
/// sample is another colour. Where corners lie at integer and half pixels and
/// samples at binary fractions, shared edges and coincident planes included, the
/// two agree at every pixel. Elsewhere one may differ where a sample is within
/// f32 of an edge, or two depths of each other: two pixels.
#[test]
fn the_cards_choice_is_the_cpus_triangle() {
    use serde_json::{Value as Json, json};
    let Some(s) = open() else { return };
    let of = |kind: Json| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let (width, height) = (96u32, 64u32);
    let mut seed = 1u32;
    // In `-1..1`.
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.0
    };
    let mut many = |n: usize, shape: &dyn Fn([f32; 9]) -> Corners| -> Vec<Corners> {
        (0..n)
            .map(|_| shape(std::array::from_fn(|_| noise())))
            .collect()
    };
    // World units are pixels in the flat view, whose camera looks at the
    // frame's middle; `z` is each corner's own, so triangles cross.
    let scattered = many(80, &|r| {
        std::array::from_fn(|k| [48.0 * r[3 * k], 32.0 * r[3 * k + 1], -5.0 + r[3 * k + 2]])
    });
    let tiny = many(200, &|r| {
        std::array::from_fn(|k| {
            [
                40.0 * r[0] + 1.5 * r[3 * k + 1],
                25.0 * r[1] + 1.5 * r[3 * k + 2],
                -5.0 + r[2],
            ]
        })
    });
    let huge = many(12, &|r| {
        std::array::from_fn(|k| {
            [
                4000.0 * r[3 * k],
                4000.0 * r[3 * k + 1],
                -5.0 + r[3 * k + 2],
            ]
        })
    });
    let slivers = many(60, &|r| {
        let (a, b) = ([45.0 * r[0], 30.0 * r[1]], [45.0 * r[2], 30.0 * r[3]]);
        let c = [0, 1].map(|i| (a[i] + b[i]) / 2.0 + 0.3 * r[4 + i]);
        [a, b, c].map(|[x, y]| [x, y, -5.0 + r[6]])
    });
    // Two squares split along a diagonal, corners on integer and half pixels.
    let square = |x: f32, y: f32, side: f32| -> [Corners; 2] {
        let at = |u: f32, v: f32| [x + u * side, y + v * side, -5.0];
        [
            [at(0.0, 0.0), at(1.0, 0.0), at(1.0, 1.0)],
            [at(0.0, 0.0), at(1.0, 1.0), at(0.0, 1.0)],
        ]
    };
    let halves: Vec<Corners> = [square(-40.0, -16.0, 32.0), square(0.5, -15.5, 32.0)].concat();
    let coincident: Vec<Corners> = [square(-16.0, -16.0, 32.0); 2].concat();
    let turned: Vec<Corners> = scattered
        .iter()
        .enumerate()
        .map(|(k, &[a, b, c])| if k % 2 == 0 { [a, b, c] } else { [a, c, b] })
        .collect();
    // In front of the perspective camera, across its view.
    let deep = many(80, &|r| {
        std::array::from_fn(|k| {
            [
                4.0 * r[3 * k],
                3.0 * r[3 * k + 1],
                -5.0 + 2.0 * r[3 * k + 2],
            ]
        })
    });

    let flat = json!({"Orthographic": {"height": 64.0, "depth": "Unclipped"}});
    let wide = json!({"Perspective": {"field_of_view": {"VerticalDegrees": {"degrees": 60.0}},
        "near": 1.0, "far": {"At": {"distance": 20.0}}}});
    let region = Some(Rect::new(23, 11, 41, 37));
    let exact = 0;
    // A sample within f32 of an edge, or of two depths, may go either way.
    let close = 2;
    let cases = [
        ("scattered", &scattered, "Both", &flat, None, close),
        ("a region", &scattered, "Both", &flat, region, close),
        ("tiny", &tiny, "Both", &flat, None, close),
        ("huge", &huge, "Both", &flat, None, close),
        ("slivers", &slivers, "Both", &flat, None, close),
        ("shared edges", &halves, "Both", &flat, None, exact),
        ("coincident", &coincident, "Both", &flat, None, exact),
        ("front faces", &turned, "Front", &flat, None, close),
        ("perspective", &deep, "Both", &wide, None, close),
    ];
    // With each, whether its places are binary fractions, and how many times a
    // picture of four samples' close calls it may have.
    let grid = |n: u32| json!({"OrderedGrid": {"per_side": n}});
    let patterns = [
        (json!("Centre"), true, 1),
        (json!("RotatedGrid4"), true, 1),
        (grid(2), true, 1),
        (grid(3), false, 2),
        (grid(4), true, 2),
    ];
    for ((name, triangles, faces, projection, roi, allowed), (pattern, binary, more)) in cases
        .into_iter()
        .flat_map(|case| patterns.iter().map(move |p| (case, p.clone())))
    {
        // A sixth is not the same number in the card's f32 as in the CPU's f64,
        // so a sample that lies on an edge may go to either side of it.
        if !binary && allowed == exact {
            continue;
        }
        let allowed = more * allowed;
        let name = &format!("{name}, {pattern}");
        let n = triangles.len();
        // Texel `k` is triangle `k`'s: its number in red and green.
        let texels: Vec<f32> = (1..=n)
            .flat_map(|k| [(k % 16) as f32 / 16.0, (k / 16) as f32 / 16.0, 1.0])
            .collect();
        let mesh = Arc::new(MeshGeometry {
            positions: triangles.iter().flatten().copied().collect(),
            normals: vec![[0.0, 0.0, 1.0]; 3 * n],
            uvs: (0..n)
                .flat_map(|k| [[(k as f32 + 0.5) / n as f32, 0.5]; 3])
                .collect(),
            second_uvs: Vec::new(),
            indices: (0..3 * n as u32).collect(),
            skin: Vec::new(),
            targets: Vec::new(),
        });
        let nodes = vec![
            node(
                1,
                NodeKind::PixelSource(PixelSource {
                    key: "numbers".into(),
                    colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
                    range: SignalRange::Full,
                    alpha: PixelAlpha::None,
                }),
                &[],
            ),
            node(
                2,
                of(
                    json!({"SceneMesh": {"geometry": {"Resource": {"key": "mesh"}},
                    "morph": [], "skin": "AsBound", "material": {
                        "base_colour": [1.0, 1.0, 1.0], "alpha": 1.0,
                        "base_colour_texture": {"Port": {"sampler": {"resampler": "Nearest",
                            "wrap": ["ClampToEdge", "ClampToEdge"], "coordinates": {"set": "First",
                            "offset": [0.0, 0.0], "rotate_degrees": 0.0, "scale": [1.0, 1.0]}}}},
                        "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                            "occlusion": "Untextured", "emissive": "Untextured"},
                        "shading": "Unlit", "alpha_mode": "Opaque", "faces": faces}}}),
                ),
                &[("base_colour_texture", 1)],
            ),
            node(
                3,
                of(
                    json!({"Camera": {"projection": projection, "depth_of_field": "Off",
                    "frame": {"x": 0, "y": 0, "width": width, "height": height}}}),
                ),
                &[("transform", 5)],
            ),
            node(
                5,
                of(
                    json!({"Transform3": {"translate": [0.0, 0.0, 0.0], "rotate": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
                ),
                &[],
            ),
            node(
                4,
                of(
                    json!({"SceneRender": {"antialiasing": pattern, "shadows": "None",
                    "reflections": "None", "exposure_stops": 0.0,
                    "colour": {"headroom_nits": 10000.0, "referred": "Display",
                        "unbounded": true}}}),
                ),
                &[("scene", 2), ("camera", 3)],
            ),
        ];
        let drawn = |placement: Placement| {
            let mut req = request_at(graph(nodes.clone(), 4), placement, Time::ZERO);
            req.roi = roi;
            req.resources.meshes.insert("mesh".into(), mesh.clone());
            req.resources.pixels.insert(
                "numbers".into(),
                Arc::new(CallerPixels {
                    width: n as u32,
                    height: 1,
                    channels: 3,
                    samples: PixelSamples::F32(texels.clone()),
                }),
            );
            let report = pixl_engine::graph::render(req).expect(name);
            let line = report.nodes.iter().find(|n| n.uid == Uid(4));
            let line = line.and_then(|n| n.detail.clone()).unwrap_or_default();
            let Value::Image(img) = &report.outputs[0].1 else {
                panic!("{name}: an image");
            };
            (img.rgb.cpu().expect("read back").to_vec(), line)
        };
        let (want, _) = drawn(Placement::Cpu);
        let Placement::Gpu(gpu) = on(&s) else {
            panic!("on() is a whole-GPU placement");
        };
        let (got, line) = drawn(Placement::PerNode {
            gpu,
            cpu_nodes: vec![Uid(1)],
        });
        assert!(
            line.ends_with(&format!("; {n} triangles by the card, 0 listed")),
            "{name}: {line}"
        );
        assert!(want.iter().any(|&v| v != 0.0), "{name}: nothing seen");
        let differ = want
            .as_chunks::<3>()
            .0
            .iter()
            .zip(got.as_chunks::<3>().0)
            .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| (a - b).abs() > 1e-4))
            .count();
        assert_eq!(want.len(), got.len(), "{name}");
        assert!(differ <= allowed, "{name}: {differ} pixels differ");
    }
}

#[test]
fn retouches_hold_parity() {
    let Some(session) = open() else { return };
    check_requests(cases_retouch(&session));
}

#[test]
fn grade_neighbours_hold_parity() {
    let Some(session) = open() else { return };
    check_over_pictures(&session, case_grade_neighbours());
    check_over_pictures(&session, case_groups());
}

#[test]
fn paint_and_glyphs_hold_parity() {
    let Some(s) = open() else { return };
    check_over_pictures(&s, case_paint());
    check_requests(cases_glyphs(&s));
}

/// Strokes thinner than a pixel, and text 10 px high as outlines filled and
/// as colour layers: where two edges share a pixel both devices cover its area.
#[test]
fn hairlines_and_small_text_hold_parity() {
    let Some(session) = open() else { return };
    let knot = |p: [f32; 2]| Knot {
        anchor: p,
        in_ctrl: p,
        out_ctrl: p,
    };
    let line = |pts: &[[f32; 2]]| Subpath {
        closed: false,
        knots: pts.iter().map(|&p| knot(p)).collect(),
        op: PathOp::Combine,
    };
    let hairline = |width, align| {
        vec![
            node(
                7,
                NodeKind::PathLiteral(path_literal::PathLiteral {
                    path: VectorPath {
                        subpaths: vec![
                            line(&[[3.3, 2.0], [3.55, 40.0]]),
                            line(&[[6.0, 8.125], [60.0, 8.125]]),
                            line(&[[8.0, 40.0], [20.4, 11.7], [33.1, 39.2], [58.9, 12.3]]),
                        ],
                        fill_rule: FillRule::NonZero,
                        inverted: false,
                    },
                }),
                &[],
            ),
            node(
                8,
                NodeKind::VectorStroke(vector_stroke::VectorStroke {
                    canvas: [PW, PH],
                    stroke: VectorStroke {
                        width,
                        paint: VectorPaint::Solid([0.9, 0.8, 0.2]),
                        opacity: 1.0,
                        align,
                        cap: LineCap::Round,
                        join: LineJoin::Round,
                        miter_limit: 4.0,
                        dashes: Vec::new(),
                        dash_offset: 0.0,
                        width_profile: None,
                    },
                }),
                &[("geometry", 7)],
            ),
        ]
    };
    // The font's glyph 3 is a colour glyph, 1 and 2 plain.
    let run = |wide| {
        node(
            7,
            NodeKind::GlyphRun(glyph_run::GlyphRun {
                glyphs: [(wide, 4.3), (1, 15.6), (wide, 27.1)]
                    .map(|(glyph_id, x)| glyph_run::RunGlyph {
                        font: "colour".into(),
                        glyph_id,
                        origin: [x, 20.4],
                        size_px: 10.0,
                        rotation_radians: 0.0,
                    })
                    .to_vec(),
            }),
            &[],
        )
    };
    let filled = vec![
        run(2),
        node(
            8,
            NodeKind::GlyphOutlines(glyph_outlines::GlyphOutlines {}),
            &[("glyphs", 7)],
        ),
        node(
            9,
            NodeKind::VectorFill(vector_fill::VectorFill {
                canvas: [PW, PH],
                paint: VectorPaint::Solid([0.6, 0.3, 0.1]),
            }),
            &[("geometry", 8)],
        ),
    ];
    let layered = vec![
        run(3),
        node(
            8,
            NodeKind::GlyphColourLayers(glyph_colour_layers::GlyphColourLayers {
                canvas: [PW, PH],
                palette: 0,
                foreground: [0.2, 0.7, 0.4],
                resampler: Resampler::Bilinear,
            }),
            &[("glyphs", 7)],
        ),
    ];
    let font = Arc::new(
        FontData::parse(font::colour_font(), FontFormat::OpenType, 0).expect("the made font"),
    );
    let requests = [
        ("hairline_centre", hairline(0.25, StrokeAlign::Centre)),
        ("hairline_half", hairline(0.5, StrokeAlign::Centre)),
        ("text_10px_filled", filled),
        ("text_10px_layered", layered),
    ]
    .into_iter()
    .flat_map(|(name, nodes)| {
        let mut cases = over_pictures(&session, name, nodes);
        for (_, req) in &mut cases {
            req.resources.fonts.insert("colour".into(), font.clone());
        }
        cases
    })
    .collect();
    check_requests(requests);
}

/// A page of small text laid as one run of paths, drawn with one cache from
/// frame to frame: still, the region scrolled, the letters moved by whole
/// pixels and by a fraction, and letters that overlap inside the one path. Each
/// frame is bit for bit the one an empty cache draws.
#[test]
fn a_page_of_text_draws_the_same_with_a_cache_as_without() {
    let Some(s) = open() else { return };
    let font = Arc::new(
        FontData::parse(font::colour_font(), FontFormat::OpenType, 0).expect("the made font"),
    );
    // Three lines of the font's two plain glyphs, `step` apart and `by` moved.
    let request = |step: f32, by: [f32; 2], roi| {
        let glyphs = (0..30u16)
            .map(|k| glyph_run::RunGlyph {
                font: "colour".into(),
                glyph_id: 1 + k % 2,
                origin: [
                    4.3 + step * f32::from(k % 10) + by[0],
                    14.4 + 15.3 * f32::from(k / 10) + by[1],
                ],
                size_px: 10.0,
                rotation_radians: 0.0,
            })
            .collect();
        let stops = [(0.0, 0.9), (1.0, 0.1)]
            .map(|(position, v)| GradientStopPaint {
                position,
                colour: [v, 0.5, 1.0 - v],
            })
            .to_vec();
        let nodes = vec![
            node(
                3,
                NodeKind::LinearGradientFill(linear_gradient_fill::LinearGradientFill {
                    canvas: [PW, PH],
                    stops,
                    start: [0.0, 0.0],
                    end: [PW as f32, PH as f32],
                }),
                &[],
            ),
            node(7, NodeKind::GlyphRun(glyph_run::GlyphRun { glyphs }), &[]),
            node(
                8,
                NodeKind::GlyphOutlines(glyph_outlines::GlyphOutlines {}),
                &[("glyphs", 7)],
            ),
            node(
                9,
                NodeKind::VectorFill(vector_fill::VectorFill {
                    canvas: [PW, PH],
                    paint: VectorPaint::Solid([0.05, 0.03, 0.02]),
                }),
                &[("geometry", 8)],
            ),
            node(
                10,
                NodeKind::Composite(composite::Composite {
                    blend: Blend {
                        mode: BlendMode::Normal,
                        space: GradeSpace::LinearWorking,
                    },
                    opacity: 1.0,
                }),
                &[("under", 3), ("over", 9)],
            ),
        ];
        let mut req = request_at(graph(nodes, 10), on(&s), Time::ZERO);
        req.roi = roi;
        req.resources.fonts.insert("colour".into(), font.clone());
        req
    };
    let view = |y| Some(Rect::new(0, y, PW, 40));
    let cache = RenderCache::new(1 << 24);
    for (name, step, by, roi) in [
        ("first", 9.0, [0.0, 0.0], view(0)),
        ("still", 9.0, [0.0, 0.0], view(0)),
        ("region scrolled", 9.0, [0.0, 0.0], view(7)),
        ("letters moved whole pixels", 9.0, [3.0, 5.0], view(7)),
        ("letters moved a fraction", 9.0, [3.3, 5.7], view(7)),
        ("overlapping", 2.0, [0.0, 0.0], None),
        ("overlapping, scrolled", 2.0, [0.0, 0.0], view(7)),
    ] {
        let mut kept = request(step, by, roi);
        kept.cache = Some(cache.clone());
        let (rgb, alpha, _) = drawn(kept);
        let (fresh_rgb, fresh_alpha, _) = drawn(request(step, by, roi));
        assert!((rgb, alpha) == (fresh_rgb, fresh_alpha), "{name}");
    }
}

/// The last stroke of every brush drawn dab by dab on a canvas of four pages:
/// what the device shows after each dab against what the CPU does.
#[test]
fn live_strokes_hold_parity() {
    let Some(session) = open() else { return };
    let canvas = Rect::new(0, 0, 300, 270);
    let ramp = |per: usize| -> Vec<f32> {
        let n = canvas.pixels() * per;
        (0..n).map(|k| 0.1 + 0.8 * k as f32 / n as f32).collect()
    };
    let backdrop = Arc::new(ImageValue::new(
        canvas,
        3,
        Pixels::Cpu(ramp(3)),
        Some(Pixels::Cpu(ramp(1))),
        sdr(),
    ));
    let threads = Threads::Scoped(2);
    let bar = ParityClass::Spatial.tolerance();
    let mut drawn = 0;
    for (name, kind, _) in case_paint() {
        let size = [canvas.width, canvas.height];
        let (brush, strokes) = match kind {
            NodeKind::PaintStrokes(mut n) => {
                n.canvas = size;
                let strokes = std::mem::take(&mut n.strokes.strokes);
                (LiveBrush::Paint(n), strokes)
            }
            NodeKind::EraseStrokes(mut node) => {
                node.canvas = size;
                let strokes = std::mem::take(&mut node.strokes.strokes);
                let (backdrop, mask) = (backdrop.clone(), None);
                (
                    LiveBrush::Erase {
                        node,
                        backdrop,
                        mask,
                    },
                    strokes,
                )
            }
            NodeKind::Smudge(mut node) => {
                node.canvas = size;
                let strokes = std::mem::take(&mut node.strokes.strokes);
                let backdrop = backdrop.clone();
                (LiveBrush::Smudge { node, backdrop }, strokes)
            }
            NodeKind::Mixer(mut node) => {
                node.canvas = size;
                let strokes = std::mem::take(&mut node.strokes.strokes);
                let backdrop = backdrop.clone();
                (LiveBrush::Mixer { node, backdrop }, strokes)
            }
            _ => continue,
        };
        drawn += 1;
        // The first stroke lives; the second is already finished.
        let (live, finished) = (&strokes[0], strokes[1].clone());
        let brush = match brush {
            LiveBrush::Paint(mut n) => {
                n.strokes.strokes.push(finished);
                LiveBrush::Paint(n)
            }
            LiveBrush::Erase {
                mut node,
                backdrop,
                mask,
            } => {
                node.strokes.strokes.push(finished);
                LiveBrush::Erase {
                    node,
                    backdrop,
                    mask,
                }
            }
            LiveBrush::Smudge { mut node, backdrop } => {
                node.strokes.strokes.push(finished);
                LiveBrush::Smudge { node, backdrop }
            }
            LiveBrush::Mixer { mut node, backdrop } => {
                node.strokes.strokes.push(finished);
                LiveBrush::Mixer { node, backdrop }
            }
        };
        let begin = |on: &LiveDevice| {
            LiveStroke::begin(brush.clone(), live.softness, live.flow, on, None, &threads).unwrap()
        };
        let mut oracle = begin(&LiveDevice::Cpu);
        let mut device = begin(&LiveDevice::Gpu(session.clone()));
        for (k, dab) in live.dabs.iter().enumerate() {
            let dab = std::slice::from_ref(dab);
            let want = oracle.stamp(dab, &[], &threads, None).unwrap();
            let got = device.stamp(dab, &[], &threads, None).unwrap();
            assert_eq!(want.dirty, got.dirty, "{name}: dab {k}");
            let read = |image: &ImageValue| {
                let samples = |p: &Pixels| match p {
                    Pixels::Cpu(v) => v.clone(),
                    Pixels::Gpu(g) => g.read_back().unwrap(),
                };
                let alpha = match &image.alpha {
                    Some(a) => samples(a),
                    None => vec![1.0; image.rect.pixels()],
                };
                // Paint of its own colour at each dab: where a brush's edge
                // covers 1e-8 of a pixel on one side and none on the other,
                // the straight colour is no picture's. What it adds is.
                let mut all = samples(&image.rgb);
                for (px, a) in all.as_chunks_mut::<3>().0.iter_mut().zip(&alpha) {
                    px.iter_mut().for_each(|v| *v *= a);
                }
                all.extend(alpha);
                all
            };
            let (want, got) = (read(&want.image), read(&got.image));
            assert_eq!(want.len(), got.len(), "{name}: dab {k}");
            let errors = want.iter().zip(&got).map(|(a, b)| f64::from((a - b).abs()));
            let (max, sum) = errors.fold((0f64, 0f64), |(m, s), e| (m.max(e), s + e));
            assert!(
                max <= bar.max_f32 && sum <= bar.mean_f32 * want.len() as f64,
                "{name}: dab {k} is off by {max}, {} on average",
                sum / want.len() as f64
            );
        }
    }
    assert_eq!(drawn, 9);
}

#[test]
fn masks_that_read_hold_parity() {
    let Some(s) = open() else { return };
    check_over_pictures(&s, case_masks());
    check_requests(cases_carried(&s));
}

/// `PlaneFeather` is the CPU's bit for bit (its class is Exact): radii of 1, a
/// run's worth and more, one whose window is past a stretch of 256, sides no
/// multiple of a run, each edge rule, whole and over a region.
#[test]
fn a_feathered_plane_is_the_cpus_exactly() {
    let Some(s) = open() else { return };
    let sizes: [(u32, u32, &[u16]); 2] = [(331, 203, &[1, 7, 100]), (700, 420, &[200])];
    for (w, h, radii) in sizes {
        // Hard blocks against the edges, and noise between them.
        let samples = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let noise = (i.wrapping_mul(2_654_435_761) >> 12) as f32 / (1u32 << 20) as f32;
                let alpha = match (x / 53 + y / 41) % 3 {
                    0 => 0.0,
                    1 => 1.0,
                    _ => noise,
                };
                [0.2, 0.4, 0.6, alpha]
            })
            .collect();
        let pixels = Arc::new(CallerPixels {
            width: w,
            height: h,
            channels: 4,
            samples: PixelSamples::F32(samples),
        });
        for &radius in radii {
            for edge in [FeatherEdge::Zero, FeatherEdge::Extend] {
                for roi in [None, Some(Rect::new(37, 21, 150, 91))] {
                    let nodes = vec![
                        node(
                            1,
                            NodeKind::PixelSource(PixelSource {
                                key: "a".into(),
                                colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
                                range: SignalRange::Full,
                                alpha: PixelAlpha::Straight,
                            }),
                            &[],
                        ),
                        node(
                            2,
                            NodeKind::AlphaToPlane(alpha_to_plane::AlphaToPlane {}),
                            &[("image", 1)],
                        ),
                        node(
                            3,
                            NodeKind::PlaneFeather(plane_feather::PlaneFeather {
                                feather: Feather {
                                    radius: f32::from(radius) / h as f32,
                                    edge,
                                },
                            }),
                            &[("plane", 2)],
                        ),
                    ];
                    let Placement::Gpu(gpu) = on(&s) else {
                        panic!("on() is a whole-GPU placement");
                    };
                    let placement = Placement::PerNode {
                        gpu,
                        cpu_nodes: [1, 2].map(Uid).to_vec(),
                    };
                    let mut req = request_at(graph(nodes, 3), placement, Time::ZERO);
                    req.roi = roi;
                    req.resources.pixels.insert("a".into(), pixels.clone());
                    let gpu = req.placement.clone();
                    let p = parity(req, gpu).unwrap();
                    assert_eq!(p.budget, ParityClass::Exact);
                    assert!(
                        p.within,
                        "{w}×{h} r {radius} {edge:?} roi {roi:?}: {:?}",
                        p.outputs
                    );
                }
            }
        }
    }
}

#[test]
fn plane_shapers_hold_parity() {
    let Some(s) = open() else { return };
    check_over_pictures(&s, case_shapers());
}

/// A proxy's scaled lengths and placement, and a warp over a path's box.
#[test]
fn proxy_lengths_and_warp_boxes_hold_parity() {
    let Some(s) = open() else { return };
    let half = |name: &str, mut nodes: Vec<Node>, kind: NodeKind, ports: &[(&str, u64)]| {
        nodes.extend([gradient_node(1), node(2, kind, ports)]);
        let request = RenderRequest {
            scale: Rational { num: 1, den: 2 },
            ..request_at(graph(nodes, 2), on(&s), Time::ZERO)
        };
        (name.to_string(), request)
    };
    let image: &[(&str, u64)] = &[("image", 1)];
    let mut cases = vec![
        half(
            "proxy glow",
            Vec::new(),
            NodeKind::Glow(glow::Glow {
                radius: 3.0,
                strength: 0.7,
                colour: None,
            }),
            image,
        ),
        half(
            "proxy light rays",
            Vec::new(),
            NodeKind::LightRays(light_rays::LightRays {
                direction: [0.8, -0.5],
                length: 6.0,
                strength: 0.6,
            }),
            image,
        ),
        half(
            "proxy noise",
            Vec::new(),
            NodeKind::FractalNoise(fractal_noise::FractalNoise {
                seed: 3,
                octaves: 2,
                scale: 6.0,
                gain: 0.5,
                animation: fractal_noise::NoiseAnimation::Still,
            }),
            image,
        ),
        half(
            "proxy displacement",
            Vec::new(),
            NodeKind::Displacement(displacement::Displacement { scale: 4.0 }),
            &[("image", 1), ("map", 1)],
        ),
        half(
            "proxy place",
            vec![node(
                3,
                NodeKind::Transform3(transform3::Transform3 {
                    translate: [3.0, 2.0, 0.0],
                    rotate: [0.0; 3],
                    scale: [1.0; 3],
                    anchor: [0.0; 3],
                }),
                &[],
            )],
            NodeKind::Place(place::Place {
                resampler: Resampler::Bilinear,
            }),
            &[("image", 1), ("transform", 3)],
        ),
        half(
            "proxy crop",
            Vec::new(),
            NodeKind::Crop(crop_node::Crop {
                rect: Rect::new(2, 2, 10, 8),
            }),
            image,
        ),
    ];
    let warp = NodeKind::WarpGrid(warp_grid::WarpGrid {
        grid: pixl_engine::WarpGrid {
            cols: 2,
            rows: 2,
            offsets: vec![[0.0, 0.0], [2.5, 0.0], [0.0, -1.0], [0.5, 0.5]],
        },
        resampler: Resampler::Bilinear,
    });
    let push = NodeKind::Liquify(liquify::Liquify {
        strokes: vec![LiquifyStroke {
            dabs: vec![LiquifyDab {
                x: 0.5,
                y: 0.5,
                radius: 0.6,
                push: [2.0, -1.4],
            }],
        }],
        resampler: Resampler::Bilinear,
    });
    for (name, kind) in [("warp over a path", warp), ("push over a path", push)] {
        let nodes = vec![
            gradient_node(1),
            path_rect(3),
            node(2, kind, &[("image", 1), ("box", 3)]),
        ];
        let request = request_at(graph(nodes, 2), on(&s), Time::ZERO);
        cases.push((name.to_string(), request));
    }
    check_requests(cases);
}

#[test]
fn frame_effects_and_keys_hold_parity() {
    let Some(s) = open() else { return };
    check_over_pictures(&s, case_frames());
    check_over_pictures(&s, case_moved());
    check_requests(cases_between(&s));
}

// ── The RAW develop ─────────────────────────────────────────────────────────

/// A sensor and how it is developed: one row of [`case_raws`].
struct Raw {
    /// The filter array, its side, and where on it the frame starts.
    cfa: (&'static [u8], usize, (usize, usize)),
    size: (usize, usize),
    /// EXIF's.
    orientation: u16,
    highlights: Highlights,
    resolution: RawResolution,
    colour: CameraColour,
    demosaic: SceneDemosaic,
    roi: Option<Rect>,
}

/// A bright disc past the white level on textured colour, with a lone hot
/// photosite every so often for the defect repair.
fn raw_scene(row: usize, col: usize) -> [f64; 3] {
    let (x, y) = (col as f64, row as f64);
    let ring = (0.35 * x).sin() * (0.27 * y).cos();
    if row % 23 == 11 && col % 29 == 13 {
        return [1.0; 3];
    }
    let gain = if (x - 40.0).powi(2) + (y - 30.0).powi(2) < 150.0 {
        5.0
    } else {
        1.0
    };
    [
        gain * (0.24 + 0.10 * ring),
        gain * (0.17 + 0.05 * ring + 0.0006 * x),
        gain * (0.08 + 0.02 * ring + 0.0008 * y),
    ]
}

/// The develop as nodes 1 and 2, then `edits`, each reading the last.
fn raw_request(session: &Arc<GpuSession>, raw: &Raw, edits: Vec<GradeOp>) -> RenderRequest {
    let (tile, side, (x, y)) = raw.cfa;
    let file = dng::dng(
        side,
        &dng::shifted(tile, side, x, y),
        raw.orientation,
        raw.size.0,
        raw.size.1,
        raw_scene,
    );
    let mut nodes = vec![
        node(
            1,
            NodeKind::RawDecode(RawDecode {
                source: FileSource::Key("raw".into()),
                dng_opcodes: DngOpcodes::APPLY,
                frame: RawFrame {
                    crop: DngCrop::Best,
                    resolution: raw.resolution,
                    upright: true,
                },
            }),
            &[],
        ),
        node(
            2,
            NodeKind::RawDevelop(RawDevelop {
                mode: RawDevelopMode::Scene {
                    white_balance: RawWhiteBalance::AsShot,
                    highlights: raw.highlights,
                    denoise: None,
                    colour: raw.colour.clone(),
                    demosaic: raw.demosaic.clone(),
                },
                colour: SourceColour::Embedded,
            }),
            &[("mosaic", 1)],
        ),
    ];
    for op in edits {
        let last = nodes.len() as u64;
        nodes.push(node(
            last + 1,
            NodeKind::GradeOps(grade_ops::GradeOps {
                space: enc_srgb(),
                ops: vec![op],
            }),
            &[("image", last)],
        ));
    }
    let last = nodes.len() as u64;
    let mut req = request_at(graph(nodes, last), on(session), Time::ZERO);
    req.roi = raw.roi;
    req.resources.files.insert("raw".into(), Arc::new(file));
    req
}

fn bayer() -> Raw {
    Raw {
        cfa: (&dng::RGGB, 2, (0, 0)),
        size: (96, 64),
        orientation: 1,
        highlights: Highlights::InpaintOpposed,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        demosaic: SceneDemosaic::Classic,
        roi: None,
    }
}

fn x_trans() -> Raw {
    Raw {
        cfa: (&dng::XTRANS, 6, (0, 0)),
        ..bayer()
    }
}

/// A DCP whose two tables turn, saturate and lighten by hue, saturation and
/// value: one on each value axis.
fn tabled() -> CameraColour {
    let table = |val: u32| HueSatTable {
        hue_divisions: 6,
        sat_divisions: 3,
        val_divisions: val,
        entries: (0..18 * val)
            .map(|i| {
                let k = i as f32;
                [k - 9.0, 1.0 + 0.01 * k, 1.1 - 0.004 * k]
            })
            .collect(),
    };
    let m = dng::XYZ_TO_CAMERA;
    CameraColour::Dcp(Box::new(DcpProfile {
        name: None,
        unique_camera_model: Some("PIXL Synthetic".into()),
        calibration_signature: None,
        copyright: None,
        camera: CameraProfile {
            illuminants: vec![ProfileIlluminant {
                light: ProfileLight::D65,
                color_matrix: std::array::from_fn(|r| std::array::from_fn(|c| m[3 * r + c])),
                camera_calibration: None,
                forward_matrix: None,
            }],
            analog_balance: None,
        },
        hue_sat_maps: vec![table(1)],
        hue_sat_map_encoding: TableEncoding::Linear,
        look_table: Some(table(4)),
        look_table_encoding: TableEncoding::Srgb,
        tone_curve: None,
        baseline_exposure_offset: 0.0,
    }))
}

/// Every demosaic, highlight step, resolution and turn, and regions.
fn case_raws() -> Vec<(String, Raw)> {
    let mut cases = vec![
        ("bayer_ppg".to_string(), bayer()),
        ("xtrans_markesteijn".to_string(), x_trans()),
        (
            // Two of Markesteijn's tiles a row.
            "xtrans_two_tiles".to_string(),
            Raw {
                size: (560, 48),
                ..x_trans()
            },
        ),
        (
            "xtrans_shifted".to_string(),
            Raw {
                cfa: (&dng::XTRANS, 6, (1, 2)),
                ..x_trans()
            },
        ),
        (
            // All border.
            "xtrans_small".to_string(),
            Raw {
                size: (48, 20),
                ..x_trans()
            },
        ),
        (
            // More than one of the device's AHD windows.
            "bayer_ahd".to_string(),
            Raw {
                size: (64, 300),
                demosaic: SceneDemosaic::Ahd,
                ..bayer()
            },
        ),
        (
            "bayer_profile_tables".to_string(),
            Raw {
                colour: tabled(),
                ..bayer()
            },
        ),
        (
            "xtrans_cell".to_string(),
            Raw {
                resolution: RawResolution::Cell,
                ..x_trans()
            },
        ),
        (
            "bayer_binned_diffused".to_string(),
            Raw {
                resolution: RawResolution::Binned { factor: 4 },
                highlights: Highlights::Diffused,
                ..bayer()
            },
        ),
    ];
    for highlights in [
        Highlights::Clip,
        Highlights::Unclipped,
        Highlights::Blend,
        Highlights::Diffused,
    ] {
        for (sensor, raw) in [("bayer", bayer()), ("xtrans", x_trans())] {
            cases.push((
                format!("{sensor}_{highlights:?}"),
                Raw { highlights, ..raw },
            ));
        }
    }
    for (x, y) in [(1, 0), (0, 1), (1, 1)] {
        cases.push((
            format!("bayer_phase_{x}{y}"),
            Raw {
                cfa: (&dng::RGGB, 2, (x, y)),
                ..bayer()
            },
        ));
    }
    for orientation in 2..=8 {
        cases.push((
            format!("bayer_turned_{orientation}"),
            Raw {
                orientation,
                ..bayer()
            },
        ));
    }
    for (name, raw) in [
        ("ppg", bayer()),
        ("markesteijn", x_trans()),
        (
            "ahd",
            Raw {
                demosaic: SceneDemosaic::Ahd,
                ..bayer()
            },
        ),
        (
            "turned",
            Raw {
                orientation: 6,
                highlights: Highlights::Diffused,
                ..bayer()
            },
        ),
    ] {
        cases.push((
            format!("region_{name}"),
            Raw {
                roi: Some(Rect::new(21, 17, 30, 25)),
                ..raw
            },
        ));
    }
    #[cfg(feature = "enhance")]
    for (name, highlights, orientation, roi) in [
        ("opposed", Highlights::InpaintOpposed, 1, None),
        ("diffused", Highlights::Diffused, 1, None),
        (
            "region",
            Highlights::Clip,
            6,
            Some(Rect::new(21, 17, 30, 25)),
        ),
    ] {
        cases.push((
            format!("model_{name}"),
            Raw {
                demosaic: SceneDemosaic::Model(DemosaicModel {
                    model: models::model_ref(models::synthetic("planes3_identity_curve")),
                    cfa: RawCfa::Bayer,
                    input: "mosaic".into(),
                    output: "rgb".into(),
                    tiling: ModelInput::Dynamic {
                        tile: 128,
                        overlap: 8,
                        multiple: 2,
                    },
                    // The graph's own curve (tests/models/synthetic/make.py).
                    encoding: MosaicEncoding::Curve {
                        encoding: ModelEncoding::Log {
                            gain: 16.0,
                            peak: 8.0,
                        },
                    },
                    noise: DemosaicNoise::None,
                }),
                highlights,
                orientation,
                roi,
                ..bayer()
            },
        ));
    }
    cases
}

#[test]
fn raw_develops_hold_parity() {
    let Some(s) = open() else { return };
    let requests = case_raws()
        .into_iter()
        .map(|(name, raw)| (name, raw_request(&s, &raw, Vec::new())))
        .collect();
    check_requests(requests);
}

/// By hand: the cameras' own files (`tests/raws/fetch.sh`), whole, against
/// the CPU, and how long each executor takes to develop and make three edits.
#[test]
#[ignore = "by hand: needs a GPU and tests/raws/fetch.sh"]
fn camera_files_hold_parity_and_are_timed() {
    let Some(s) = open() else { return };
    let edits = || {
        vec![
            GradeOp::LumaPrimary(LumaPrimary {
                lift: 0.02,
                gamma: 1.1,
                gain: 1.05,
                mix: 0.7,
            }),
            GradeOp::HslBands(bands()),
            GradeOp::LumaPrimary(LumaPrimary {
                lift: 0.0,
                gamma: 0.95,
                gain: 1.0,
                mix: 1.0,
            }),
        ]
    };
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/raws");
    let mut cases = Vec::new();
    for (name, demosaic) in [
        ("canon_r5.CR3", SceneDemosaic::Classic),
        ("canon_r5.CR3", SceneDemosaic::Ahd),
        ("sony_a7r4.ARW", SceneDemosaic::Classic),
        ("nikon_df_portrait.NEF", SceneDemosaic::Classic),
    ] {
        let file = Arc::new(std::fs::read(dir.join(name)).expect("run tests/raws/fetch.sh"));
        let raw = || Raw {
            demosaic: demosaic.clone(),
            ..bayer()
        };
        let request = |edits| {
            let mut req = raw_request(&s, &raw(), edits);
            req.resources.files.insert("raw".into(), file.clone());
            req
        };
        for placement in [Placement::Cpu, on(&s), on(&s)] {
            let t = std::time::Instant::now();
            let r = pixl_engine::graph::render(RenderRequest {
                placement: placement.clone(),
                threads: pixl_engine::Threads::Scoped(8),
                ..request(edits())
            })
            .expect("renders");
            let whole = t.elapsed().as_millis();
            let decode: u64 = r
                .nodes
                .iter()
                .filter(|n| n.kind == "RawDecode")
                .map(|n| n.micros / 1000)
                .sum();
            let on = if matches!(placement, Placement::Cpu) {
                "CPU"
            } else {
                "GPU"
            };
            eprintln!("{name} {demosaic:?} {on}: {whole} ms, {decode} ms of it the decode");
        }
        cases.push((format!("{name} {demosaic:?}"), request(Vec::new())));
    }
    check_requests(cases);
}

/// A RAW with edits on three nodes: the mosaic and its levels go up, the
/// finished picture comes back, and nothing crosses in between; the develop
/// counts what the CPU's does.
#[test]
fn a_raws_edits_stay_on_the_device() {
    let Some(s) = open() else { return };
    let edits = || {
        vec![
            GradeOp::LumaPrimary(LumaPrimary {
                lift: 0.02,
                gamma: 1.1,
                gain: 1.05,
                mix: 0.7,
            }),
            GradeOp::Tone(Tone {
                highlights: -0.4,
                shadows: 0.3,
                whites: 0.15,
                blacks: -0.1,
                smoothing: None,
                base: None,
            }),
            GradeOp::HslBands(bands()),
        ]
    };
    check_requests(vec![(
        "raw_and_edits".into(),
        raw_request(&s, &bayer(), edits()),
    )]);
    let run = |placement| {
        pixl_engine::graph::render(RenderRequest {
            placement,
            ..raw_request(&s, &bayer(), edits())
        })
        .expect("renders")
    };
    let (cpu, gpu) = (run(Placement::Cpu), run(on(&s)));
    let moved: Vec<_> = gpu.transfers.iter().map(|t| (t.uid, t.direction)).collect();
    assert_eq!(
        moved,
        [
            (Uid(2), TransferDirection::Upload),
            (Uid(2), TransferDirection::Upload),
            (Uid(5), TransferDirection::Readback),
        ]
    );
    let line = |r: &pixl_engine::graph::RenderReport| {
        r.nodes
            .iter()
            .find(|n| n.kind == "RawDevelop")
            .and_then(|n| n.detail.clone())
    };
    assert!(line(&cpu).is_some());
    assert_eq!(line(&gpu), line(&cpu));
}

// ── Over the caller's own samples ───────────────────────────────────────────

/// `nodes` over the caller's linear RGB `samples` (node 1, read on the CPU),
/// the rest on the device; `out` is the output node.
fn caller_request(
    session: &Arc<GpuSession>,
    samples: &[f32],
    (width, height): (u32, u32),
    nodes: Vec<Node>,
    out: u64,
) -> RenderRequest {
    let source = node(
        1,
        NodeKind::PixelSource(PixelSource {
            key: "in".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::None,
        }),
        &[],
    );
    let Placement::Gpu(gpu) = on(session) else {
        panic!("on() is a whole-GPU placement");
    };
    let placement = Placement::PerNode {
        gpu,
        cpu_nodes: vec![Uid(1)],
    };
    let nodes = std::iter::once(source).chain(nodes).collect();
    let mut req = request_at(graph(nodes, out), placement, Time::ZERO);
    req.resources.pixels.insert(
        "in".into(),
        Arc::new(CallerPixels {
            width,
            height,
            channels: 3,
            samples: PixelSamples::F32(samples.to_vec()),
        }),
    );
    req
}

/// The output's samples and each `MasterGuard`'s line.
fn linear_and_pulls(req: RenderRequest) -> (Vec<f32>, Vec<Option<String>>) {
    let report = pixl_engine::graph::render(req).expect("renders");
    let Value::Image(img) = &report.outputs[0].1 else {
        panic!("an image");
    };
    (
        img.rgb.cpu().expect("read back").to_vec(),
        report
            .nodes
            .iter()
            .filter(|n| n.kind == "MasterGuard")
            .map(|n| n.detail.clone())
            .collect(),
    )
}

fn p3() -> GradeSpace {
    GradeSpace::Encoded {
        space: ColourSpaceRef::DisplayP3,
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

/// The look a drag changes: exposure and contrast, highlights and shadows,
/// blue and aqua luminance.
fn look() -> Vec<GradeOp> {
    let band = BandAdjust {
        luminance: -0.6,
        ..BandAdjust::IDENTITY
    };
    vec![
        GradeOp::Primary(Primary {
            exposure: 0.3,
            contrast: 1.12,
            contrast_pivot: 0.435,
            ..Primary::IDENTITY
        }),
        GradeOp::Tone(Tone {
            highlights: -0.5,
            shadows: 0.4,
            whites: 0.0,
            blacks: 0.0,
            smoothing: None,
            base: None,
        }),
        GradeOp::HslBands(HslBands {
            red: BandAdjust::IDENTITY,
            orange: BandAdjust::IDENTITY,
            yellow: BandAdjust::IDENTITY,
            green: BandAdjust::IDENTITY,
            aqua: band,
            blue: band,
            purple: BandAdjust::IDENTITY,
            magenta: BandAdjust::IDENTITY,
            smoothing: None,
        }),
    ]
}

/// Negative inputs through the grade kernels, Dehaze and the local Laplacian
/// among them: parity, and the same device twice to the bit.
#[test]
fn negative_inputs_hold_parity_and_the_device_repeats_itself() {
    let Some(s) = open() else { return };
    let Some(picture) = Arc::into_inner(picture(3, 0.0)) else {
        panic!("a picture of one owner");
    };
    let PixelSamples::F32(mut samples) = picture.samples else {
        panic!("an F32 picture");
    };
    for (i, px) in samples.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        if i % 3 == 1 {
            px[2] -= 0.08;
        }
        if i % 7 == 3 {
            px[0] = -px[0] * 0.5;
        }
    }
    let hue_shift = GradeOp::Primary(Primary {
        hue_shift: 25.0,
        saturation: 1.15,
        gamma: Rgb {
            r: 1.1,
            g: 1.0,
            b: 0.9,
        },
        ..Primary::IDENTITY
    });
    let dehaze = GradeOp::Dehaze(Dehaze {
        amount: 0.6,
        radius: 0.02,
        smoothing: None,
    });
    let laplacian = GradeOp::Tone(Tone {
        highlights: -1.0,
        shadows: 1.0,
        whites: 0.0,
        blacks: 0.0,
        smoothing: None,
        base: Some(ToneBase::LocalLaplacian(LocalLaplacianBase {
            radius: 0.05,
            sigma: 0.1,
            spacing: 0.05,
        })),
    });
    for (name, space, ops) in [
        ("look_p3", p3(), look()),
        ("look_working", GradeSpace::LinearWorking, look()),
        ("hue_shift", p3(), vec![hue_shift]),
        ("bands", p3(), vec![GradeOp::HslBands(bands())]),
        ("dehaze", GradeSpace::LinearWorking, vec![dehaze]),
        ("laplacian", p3(), vec![laplacian]),
    ] {
        let request = || {
            let grade = node(
                2,
                NodeKind::GradeOps(grade_ops::GradeOps {
                    space: space.clone(),
                    ops: ops.clone(),
                }),
                &[("image", 1)],
            );
            caller_request(&s, &samples, (PW, PH), vec![grade], 2)
        };
        check_requests(vec![(name.to_string(), request())]);
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        assert_eq!(
            bits(linear_and_pulls(request()).0),
            bits(linear_and_pulls(request()).0),
            "{name}: the same device twice"
        );
    }
}

/// The master's guard on the device against the CPU's: colours from grey to
/// past every edge of the gamut, grades that move them across the tolerance
/// line, far out, and out by one stage after another. The pulls are counted
/// alike and each pixel is within 1e-5 of its size.
#[test]
fn the_masters_guard_holds_parity() {
    let Some(s) = open() else { return };
    let mut samples = Vec::new();
    for lum in [1e-4f32, 0.18, 1.0, 4.0] {
        for end in [
            [1.0f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [-0.1, -0.1, 0.5],
            [0.0, 0.0, 0.0],
        ] {
            for t in [0.0f32, 0.3, 0.6, 0.8, 0.9, 0.95, 1.0, 1.2] {
                samples.extend(end.map(|e| lum * (1.0 + t * (e - 1.0))));
            }
        }
    }
    let saturation = |s: f32| {
        vec![GradeOp::Primary(Primary {
            saturation: s,
            ..Primary::IDENTITY
        })]
    };
    let working = GradeSpace::LinearWorking;
    for (name, stages) in [
        ("nudged", vec![(working.clone(), saturation(1.0001))]),
        ("far_out", vec![(working.clone(), saturation(2.0))]),
        (
            "out_by_the_second_stage",
            vec![
                (working.clone(), saturation(0.99995)),
                (working.clone(), saturation(2.0)),
            ],
        ),
        ("far_out_through_p3", vec![(p3(), saturation(2.0))]),
        ("look", vec![(p3(), look())]),
    ] {
        let mut nodes = Vec::new();
        let mut last = 1;
        for (space, ops) in stages {
            let (graded, guarded) = (last + 1, last + 2);
            nodes.push(node(
                graded,
                NodeKind::GradeOps(grade_ops::GradeOps { space, ops }),
                &[("image", last)],
            ));
            nodes.push(node(
                guarded,
                NodeKind::MasterGuard(master_guard::MasterGuard {}),
                &[("before", last), ("image", graded)],
            ));
            last = guarded;
        }
        let request = || caller_request(&s, &samples, (16, 16), nodes.clone(), last);
        check_requests(vec![(name.to_string(), request())]);
        let (cpu, cpu_pulls) = linear_and_pulls(RenderRequest {
            placement: Placement::Cpu,
            ..request()
        });
        let (gpu, gpu_pulls) = linear_and_pulls(request());
        assert_eq!(cpu_pulls, gpu_pulls, "{name}: the pulls counted apart");
        if name == "far_out" {
            assert_ne!(cpu_pulls, [Some("0 pulled back".to_string())], "{name}");
        }
        for (i, (c, g)) in cpu
            .as_chunks::<3>()
            .0
            .iter()
            .zip(gpu.as_chunks::<3>().0)
            .enumerate()
        {
            let size = c.iter().chain(g).fold(1f32, |m, v| m.max(v.abs()));
            for k in 0..3 {
                assert!(
                    (c[k] - g[k]).abs() <= 1e-5 * size,
                    "{name}: pixel {i}: CPU {c:?}, GPU {g:?}"
                );
            }
        }
        let (again, _) = linear_and_pulls(request());
        assert!(
            gpu.iter()
                .zip(&again)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}: the same device twice"
        );
    }
}

/// A source that holds one frame.
struct Held(Frame);

impl FrameProvider for Held {
    fn frame(&self, _at: Time) -> Result<Frame, PixlError> {
        Ok(self.0.clone())
    }

    fn duration(&self) -> Time {
        Time::ZERO
    }

    fn size(&self) -> (u32, u32) {
        match &self.0 {
            Frame::Picture(picture) => (picture.width, picture.height),
            Frame::Memory { frame, .. } => (frame.width, frame.height),
        }
    }

    fn describes(&self) -> Option<MemoryFrame> {
        match &self.0 {
            Frame::Picture(_) => None,
            Frame::Memory { frame, .. } => Some(frame.clone()),
        }
    }
}

/// [`Held`], counting what is asked of it.
struct Asked(Held, Arc<AtomicUsize>);

impl FrameProvider for Asked {
    fn frame(&self, at: Time) -> Result<Frame, PixlError> {
        self.1.fetch_add(1, Ordering::SeqCst);
        self.0.frame(at)
    }

    fn duration(&self) -> Time {
        self.0.duration()
    }

    fn size(&self) -> (u32, u32) {
        self.0.size()
    }

    fn describes(&self) -> Option<MemoryFrame> {
        self.0.describes()
    }
}

/// A source read on the device is read once for every proxy scale and the full
/// size, each to the bits of a render without a cache.
#[test]
fn a_source_is_read_once_over_zooms_on_the_device() {
    let Some(s) = open() else { return };
    let layout = FrameLayout::Rgb {
        order: RgbOrder::Rgb,
        sample: FrameSample::U8,
        range: SignalRange::Full,
        alpha: PixelAlpha::None,
    };
    let colour = PixelColour::Space {
        space: ColourSpaceRef::Srgb,
    };
    let frame = memory_frame((W, H), layout, colour);
    let reads = Arc::new(AtomicUsize::new(0));
    let asked: Arc<dyn FrameProvider> = Arc::new(Asked(Held(frame.clone()), reads.clone()));
    let cache = RenderCache::new(1 << 20);
    let run = |(num, den): (i64, i64), cache: Option<Arc<RenderCache>>| {
        let read =
            NodeKind::FrameSourceRead(frame_source_read::FrameSourceRead { key: "f".into() });
        let luma = NodeKind::LumaToPlane(luma_to_plane::LumaToPlane {});
        let g = graph(vec![node(1, read, &[]), node(2, luma, &[("image", 1)])], 2);
        let mut req = request_at(g, on(&s), Time::ZERO);
        req.scale = Rational { num, den };
        let source = match &cache {
            Some(_) => asked.clone(),
            None => Arc::new(Held(frame.clone())),
        };
        req.resources.frame_sources.insert("f".into(), source);
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Plane(p) = &report.outputs[0].1 else {
            panic!("a plane");
        };
        p.data.iter().map(|v| v.to_bits()).collect::<Vec<u32>>()
    };
    for scale in [(1, 2), (1, 4), (3, 4), (1, 1)] {
        assert_eq!(
            run(scale, Some(cache.clone())),
            run(scale, None),
            "{scale:?}"
        );
        assert_eq!(reads.load(Ordering::SeqCst), 1, "{scale:?}");
    }
}

/// A still read on the CPU whose reader is on the device goes up once for every proxy scale, each to the bits of a
/// render without a cache and within the resize's budget of the CPU's.
#[test]
fn a_still_read_on_the_cpu_is_uploaded_once_over_zooms() {
    let Some(s) = open() else { return };
    let image = Arc::new(Image {
        width: W,
        height: H,
        channels: 3,
        depth: Depth::Eight,
        data: (0..W * H * 3).map(|i| (i * 37 % 251) as u8).collect(),
        meta: Meta {
            cicp: ColourSpaceRef::Srgb.cicp(),
            ..Meta::default()
        },
    });
    let run = |(num, den): (i64, i64), on_device: bool, cache: Option<Arc<RenderCache>>| {
        let still = NodeKind::Still(still::Still { key: "s".into() });
        let luma = NodeKind::LumaToPlane(luma_to_plane::LumaToPlane {});
        let g = graph(vec![node(1, still, &[]), node(2, luma, &[("image", 1)])], 2);
        let placed = match on_device {
            true => {
                let Placement::Gpu(gpu) = on(&s) else {
                    panic!("on() is a whole-GPU placement");
                };
                Placement::PerNode {
                    gpu,
                    cpu_nodes: vec![Uid(1)],
                }
            }
            false => Placement::Cpu,
        };
        let mut req = request_at(g, placed, Time::ZERO);
        req.scale = Rational { num, den };
        req.resources.stills.insert("s".into(), image.clone());
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Plane(p) = &report.outputs[0].1 else {
            panic!("a plane");
        };
        let up = |t: &&Transfer| t.direction == TransferDirection::Upload;
        let uploads = report.transfers.iter().filter(up).count();
        (p.data.to_vec(), uploads)
    };
    let cache = RenderCache::new(1 << 20);
    for (k, scale) in [(1, 2), (1, 4), (3, 4)].into_iter().enumerate() {
        let (kept, uploads) = run(scale, true, Some(cache.clone()));
        assert_eq!(uploads, usize::from(k == 0), "{scale:?}");
        assert!(kept == run(scale, true, None).0, "{scale:?}");
        for (d, c) in kept.iter().zip(&run(scale, false, None).0) {
            assert!((d - c).abs() < 1e-5, "{scale:?}: {d} {c}");
        }
    }
}

/// A frame of made-up samples, its planes a byte off the start and three
/// bytes of padding to a row, so words are read at every alignment: integer
/// codes are any bytes, float samples lie in `0..1`.
fn memory_frame((width, height): (u32, u32), layout: FrameLayout, colour: PixelColour) -> Frame {
    let sample = layout.sample();
    let mut bytes = vec![0u8];
    let mut planes = Vec::new();
    let mut n = 0u32;
    let mut noise = move || {
        n += 1;
        n.wrapping_mul(2_654_435_761) >> 13
    };
    // v210's rows are whole groups of 16 bytes, as `plane_sizes` says.
    for size in layout.plane_sizes(width, height) {
        let stride = size.row_bytes + 3;
        planes.push(PlaneAt {
            offset: bytes.len() as u64,
            stride,
        });
        for _ in 0..size.rows {
            let from = bytes.len();
            match sample {
                FrameSample::U8 | FrameSample::Low { .. } | FrameSample::High { .. } => {
                    bytes.extend((0..size.row_bytes).map(|_| noise() as u8));
                }
                FrameSample::F16 => bytes.extend((0..size.row_bytes / 2).flat_map(|_| {
                    half::f16::from_f32((noise() % 997) as f32 / 996.0).to_le_bytes()
                })),
                FrameSample::F32 => bytes.extend(
                    (0..size.row_bytes / 4)
                        .flat_map(|_| ((noise() % 997) as f32 / 996.0).to_le_bytes()),
                ),
            }
            bytes.resize(from + stride as usize, 0xab);
        }
    }
    Frame::Memory {
        frame: MemoryFrame {
            width,
            height,
            layout,
            planes,
            fields: FrameFields::Progressive,
            colour,
        },
        bytes: Arc::new(bytes),
    }
}

/// A render of `frame` as node 1.
fn frame_request(frame: Frame, placement: Placement) -> RenderRequest {
    let read = NodeKind::FrameSourceRead(frame_source_read::FrameSourceRead { key: "f".into() });
    let mut req = request_at(graph(vec![node(1, read, &[])], 1), placement, Time::ZERO);
    req.resources
        .frame_sources
        .insert("f".into(), Arc::new(Held(frame)));
    req
}

/// Every kind of layout a decoder and an encoder state, both ranges and each
/// siting, each with a kind of colour.
fn frame_layouts() -> Vec<(&'static str, FrameLayout, PixelColour)> {
    use FrameChroma::{Yuv420, Yuv422, Yuv444};
    use PixelAlpha::{None as Opaque, Premultiplied, Straight};
    use SignalRange::{Full, Limited};
    let space = |space| PixelColour::Space { space };
    let video = || space(ColourSpaceRef::Rec709);
    let yuv = |planes, sample, range, matrix, alpha| FrameLayout::Yuv {
        planes,
        sample,
        range,
        matrix,
        alpha,
    };
    let planar_rgb = |order, sample, range, alpha| FrameLayout::Planar {
        order,
        sample,
        range,
        alpha,
    };
    let rgb = |order, sample, range, alpha| FrameLayout::Rgb {
        order,
        sample,
        range,
        alpha,
    };
    let grey = |sample, range| FrameLayout::Grey { sample, range };
    let (u8s, low10, high10) = (
        FrameSample::U8,
        FrameSample::Low { bits: 10 },
        FrameSample::High { bits: 10 },
    );
    let nv12 = |siting| YuvPlanes::CbCr {
        chroma: Yuv420 { siting },
    };
    let planar = |chroma| YuvPlanes::Planar { chroma };
    let (left, middle) = (RowSiting::Left, RowSiting::Middle);
    vec![
        (
            "nv12_left_limited",
            yuv(
                nv12(FrameSiting::Left),
                u8s,
                Limited,
                YuvMatrix::Bt709,
                Opaque,
            ),
            video(),
        ),
        (
            "nv12_centre_full",
            yuv(
                nv12(FrameSiting::Centre),
                u8s,
                Full,
                YuvMatrix::Bt601,
                Opaque,
            ),
            space(ColourSpaceRef::Srgb),
        ),
        (
            "nv12_top_left",
            yuv(
                nv12(FrameSiting::TopLeft),
                u8s,
                Limited,
                YuvMatrix::Bt2020,
                Opaque,
            ),
            space(ColourSpaceRef::Rec2020),
        ),
        (
            "nv21",
            yuv(
                YuvPlanes::CrCb {
                    chroma: Yuv420 {
                        siting: FrameSiting::Left,
                    },
                },
                u8s,
                Full,
                YuvMatrix::Bt709,
                Opaque,
            ),
            video(),
        ),
        (
            "p010_pq",
            yuv(
                nv12(FrameSiting::TopLeft),
                high10,
                Limited,
                YuvMatrix::Bt2020,
                Opaque,
            ),
            space(ColourSpaceRef::Rec2100Pq),
        ),
        (
            "p010_hlg",
            yuv(
                nv12(FrameSiting::Left),
                high10,
                Full,
                YuvMatrix::Bt2020,
                Opaque,
            ),
            PixelColour::Hlg {
                display_peak_nits: 1000.0,
            },
        ),
        (
            "planar_422_left",
            yuv(
                planar(Yuv422 { siting: left }),
                low10,
                Limited,
                YuvMatrix::Bt709,
                Opaque,
            ),
            video(),
        ),
        (
            "planar_422_middle",
            yuv(
                planar(Yuv422 { siting: middle }),
                u8s,
                Full,
                YuvMatrix::Bt709,
                Opaque,
            ),
            video(),
        ),
        (
            "planar_444_full",
            yuv(planar(Yuv444), low10, Full, YuvMatrix::Bt709, Opaque),
            video(),
        ),
        (
            "planar_444_limited",
            yuv(planar(Yuv444), u8s, Limited, YuvMatrix::Bt601, Straight),
            video(),
        ),
        (
            "planar_420_premultiplied",
            yuv(
                planar(Yuv420 {
                    siting: FrameSiting::Centre,
                }),
                u8s,
                Limited,
                YuvMatrix::Bt709,
                Premultiplied,
            ),
            video(),
        ),
        (
            "yuyv",
            yuv(
                YuvPlanes::Yuyv { siting: middle },
                u8s,
                Limited,
                YuvMatrix::Bt601,
                Opaque,
            ),
            video(),
        ),
        (
            "uyvy",
            yuv(
                YuvPlanes::Uyvy { siting: left },
                u8s,
                Full,
                YuvMatrix::Bt709,
                Opaque,
            ),
            video(),
        ),
        (
            "v210",
            yuv(
                YuvPlanes::V210 { siting: left },
                low10,
                Limited,
                YuvMatrix::Bt709,
                Opaque,
            ),
            video(),
        ),
        (
            "uyva",
            yuv(
                YuvPlanes::Uyva,
                FrameSample::High { bits: 16 },
                Limited,
                YuvMatrix::Bt2020,
                Straight,
            ),
            space(ColourSpaceRef::Rec2020),
        ),
        (
            "rgb8",
            rgb(RgbOrder::Rgb, u8s, Full, Opaque),
            space(ColourSpaceRef::Srgb),
        ),
        (
            "bgra8_straight",
            rgb(RgbOrder::Bgra, u8s, Full, Straight),
            space(ColourSpaceRef::Srgb),
        ),
        (
            "rgba8_limited_premultiplied",
            rgb(RgbOrder::Rgba, u8s, Limited, Premultiplied),
            space(ColourSpaceRef::DisplayP3),
        ),
        (
            "argb16",
            rgb(
                RgbOrder::Argb,
                FrameSample::High { bits: 16 },
                Full,
                Straight,
            ),
            space(ColourSpaceRef::AdobeRgb),
        ),
        (
            "abgr_10",
            rgb(RgbOrder::Abgr, low10, Limited, Straight),
            video(),
        ),
        (
            "rgb_f16",
            rgb(RgbOrder::Rgb, FrameSample::F16, Full, Opaque),
            space(ColourSpaceRef::PixlRgb),
        ),
        (
            "rgba_f32_working",
            rgb(RgbOrder::Rgba, FrameSample::F32, Full, Premultiplied),
            PixelColour::WorkingLinear { peak_nits: 1000.0 },
        ),
        (
            "rgba_f32_pq",
            rgb(RgbOrder::Rgba, FrameSample::F32, Full, Straight),
            space(ColourSpaceRef::Rec2100Pq),
        ),
        ("grey8", grey(u8s, Full), space(ColourSpaceRef::Srgb)),
        ("grey10", grey(low10, Limited), video()),
        (
            "grey12_pq",
            grey(FrameSample::High { bits: 12 }, Full),
            space(ColourSpaceRef::Rec2100Pq),
        ),
        (
            "grey_hlg",
            grey(low10, Full),
            PixelColour::Hlg {
                display_peak_nits: 600.0,
            },
        ),
        (
            "grey_f32",
            grey(FrameSample::F32, Full),
            space(ColourSpaceRef::LinearSrgb),
        ),
        (
            "planar_rgb8",
            planar_rgb(PlanarOrder::Rgb, u8s, Full, Opaque),
            space(ColourSpaceRef::Srgb),
        ),
        (
            "planar_gbr10_straight",
            planar_rgb(PlanarOrder::Gbr, low10, Limited, Straight),
            video(),
        ),
        (
            "planar_gbr12",
            planar_rgb(
                PlanarOrder::Gbr,
                FrameSample::Low { bits: 12 },
                Full,
                Opaque,
            ),
            space(ColourSpaceRef::Rec2020),
        ),
        (
            "planar_rgb_f32",
            planar_rgb(PlanarOrder::Rgb, FrameSample::F32, Full, Opaque),
            space(ColourSpaceRef::LinearSrgb),
        ),
        ("r210", FrameLayout::R210 { range: Limited }, video()),
        (
            "y410",
            yuv(YuvPlanes::Y410, low10, Limited, YuvMatrix::Bt2020, Straight),
            space(ColourSpaceRef::Rec2020),
        ),
        (
            "p210_slog3",
            yuv(
                YuvPlanes::CbCr {
                    chroma: Yuv422 { siting: left },
                },
                FrameSample::High { bits: 10 },
                Full,
                YuvMatrix::Bt709,
                Opaque,
            ),
            space(ColourSpaceRef::Camera(CameraLog::SLog3SGamut3Cine)),
        ),
    ]
}

/// Every layout a decoder states at odd sizes, whole and as a region.
#[test]
fn frame_source_reads_hold_parity() {
    let Some(s) = open() else { return };
    let request = |layout, colour| frame_request(memory_frame((17, 11), layout, colour), on(&s));
    let layouts = frame_layouts();
    let (_, nv12, video) = layouts[0].clone();
    let mut region = request(nv12, video);
    region.roi = Some(Rect::new(3, 2, 7, 5));
    let mut cases: Vec<(String, RenderRequest)> = layouts
        .into_iter()
        .map(|(name, layout, colour)| (name.to_string(), request(layout, colour)))
        .collect();
    cases.push(("nv12_region".into(), region));
    // Each field of an interlaced frame, and the two woven.
    let interlaced = ["bgra8_straight", "planar_gbr10_straight", "v210"];
    for (name, layout, colour) in frame_layouts() {
        if !interlaced.contains(&name) {
            continue;
        }
        for deinterlace in [Deinterlace::First, Deinterlace::Second, Deinterlace::Weave] {
            let mut frame = memory_frame((17, 11), layout, colour.clone());
            if let Frame::Memory { frame, .. } = &mut frame {
                frame.fields = FrameFields::Interlaced {
                    first: Field::Top,
                    deinterlace,
                };
            }
            cases.push((
                format!("{name}_{deinterlace:?}"),
                frame_request(frame, on(&s)),
            ));
        }
    }
    check_requests(cases);
}

/// The samples of a frame's bytes as numbers, codes for an integer one, and how
/// far one of the device's may be from the CPU's.
fn codes_of(layout: FrameLayout, bytes: &[u8]) -> (Vec<f32>, f32) {
    let sample = layout.sample();
    let halves = || {
        let all = bytes.as_chunks::<2>().0.iter();
        all.map(|b| u16::from_le_bytes(*b))
    };
    let words = || {
        let all = bytes.as_chunks::<4>().0.iter();
        all.map(|b| u32::from_le_bytes(*b))
    };
    let v210 = matches!(
        layout,
        FrameLayout::Yuv {
            planes: YuvPlanes::V210 { .. },
            ..
        }
    );
    let r210 = matches!(layout, FrameLayout::R210 { .. });
    let y410 = matches!(
        layout,
        FrameLayout::Yuv {
            planes: YuvPlanes::Y410,
            ..
        }
    );
    // A float picture's bar, in codes.
    let apart = |bits: u8| (((1u32 << bits) as f32) * 1e-4).ceil();
    match sample {
        _ if r210 => {
            let codes =
                words().flat_map(|w| [20, 10, 0].map(|n| ((w.swap_bytes() >> n) & 0x3ff) as f32));
            (codes.collect(), 1.0)
        }
        _ if y410 => {
            let codes = words().flat_map(|w| {
                let colour = [0, 10, 20].map(|n| (w >> n) & 0x3ff);
                [colour[0], colour[1], colour[2], w >> 30].map(|c| c as f32)
            });
            (codes.collect(), 1.0)
        }
        _ if v210 => {
            let codes = words().flat_map(|w| [0, 10, 20].map(|n| ((w >> n) & 0x3ff) as f32));
            (codes.collect(), 1.0)
        }
        FrameSample::U8 => (bytes.iter().map(|b| f32::from(*b)).collect(), 1.0),
        FrameSample::Low { bits } => (halves().map(f32::from).collect(), apart(bits)),
        FrameSample::High { bits } => {
            let codes = halves().map(|h| f32::from(h >> (16 - bits)));
            (codes.collect(), apart(bits))
        }
        FrameSample::F16 => {
            let all = halves().map(|h| half::f16::from_bits(h).to_f32());
            (all.collect(), 1e-3)
        }
        FrameSample::F32 => (words().map(f32::from_bits).collect(), 1e-4),
    }
}

/// An encoder's frame made on the device is the CPU's: every layout, each
/// signal, with and without dither, at odd sizes, from colour and from grey.
/// Of 8 and 10 bits a code is at most one from the CPU's, and few are that.
#[test]
fn encoded_frames_are_the_cpus() {
    let Some(s) = open() else { return };
    let sdr = |space, gamut| {
        OutputSignal::Sdr(SdrSignal {
            space,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
            gamut,
        })
    };
    let noise = Dither::TriangularNoise {
        seed: 0x9f3a_5511_0c0d_e0f7,
    };
    let linear_p3 = OutputSignal::Linear {
        space: LinearSpace::DisplayP3,
    };
    // Each, and whether only a colour picture takes it.
    let signals = [
        (sdr(SdrSpace::Srgb, GamutMap::Clip), Dither::None, false),
        (sdr(SdrSpace::DisplayP3, GamutMap::Clip), noise, false),
        (sdr(SdrSpace::Rec709, GamutMap::Compress), noise, true),
        (linear_p3, Dither::None, true),
        (
            OutputSignal::Camera {
                curve: CameraLog::LogC4,
            },
            noise,
            true,
        ),
    ];
    let request = |channels, layout, signal: &OutputSignal, dither, placement| {
        let source = PixelSource {
            key: "a".into(),
            colour: PixelColour::Space {
                space: ColourSpaceRef::LinearPixlRgb,
            },
            range: SignalRange::Full,
            alpha: match channels {
                1 => PixelAlpha::None,
                _ => PixelAlpha::Straight,
            },
        };
        let crop = crop_node::Crop {
            rect: Rect::new(0, 0, PW - 1, PH - 1),
        };
        let encode = EncodeFrame {
            layout,
            signal: signal.clone(),
            dither,
        };
        let nodes = vec![
            node(1, NodeKind::PixelSource(source), &[]),
            node(2, NodeKind::Crop(crop), &[("image", 1)]),
            node(3, NodeKind::EncodeFrame(encode), &[("image", 2)]),
        ];
        let mut req = request_at(graph(nodes, 3), placement, Time::ZERO);
        req.resources
            .pixels
            .insert("a".into(), picture(channels, 0.0));
        req
    };
    let bytes = |req: RenderRequest| {
        let report = pixl_engine::graph::render(req).unwrap();
        let node = report.nodes.into_iter().find(|n| n.uid == Uid(3)).unwrap();
        match &report.outputs[0].1 {
            Value::Encoded(bytes) => (bytes.as_ref().clone(), node.device, node.detail),
            other => panic!("{other:?}"),
        }
    };
    let (mut codes, mut moved) = (0usize, 0usize);
    for (name, layout, _) in frame_layouts() {
        let grey = matches!(layout, FrameLayout::Grey { .. });
        for (signal, dither, coloured) in &signals {
            let takes_grey = !coloured && !matches!(layout, FrameLayout::Yuv { .. });
            let pictures = [(1, takes_grey), (4, !grey)];
            for channels in pictures.into_iter().filter(|p| p.1).map(|p| p.0) {
                let made = |on| bytes(request(channels, layout, signal, *dither, on));
                let (want, _, said) = made(Placement::Cpu);
                let (got, device, told) = made(on(&s));
                let at = format!("{name}, {channels} channels, {signal:?}, {dither:?}");
                assert_eq!(device, pixl_engine::graph::NodeDevice::Gpu, "{at}");
                assert_eq!(told, said, "{at}");
                assert_eq!(got.len(), want.len(), "{at}");
                let ((want, apart), (got, _)) = (codes_of(layout, &want), codes_of(layout, &got));
                for (i, (w, g)) in want.iter().zip(&got).enumerate() {
                    let unit = if apart < 1.0 { w.abs().max(1.0) } else { 1.0 };
                    assert!(
                        (w - g).abs() <= apart * unit,
                        "{at}: sample {i}: {g} for {w}"
                    );
                    if apart == 1.0 {
                        codes += 1;
                        moved += usize::from(w != g);
                    }
                }
            }
        }
    }
    eprintln!("{moved} of {codes} codes moved by one");
    assert!(moved * 200 < codes, "{moved} of {codes}");
}

/// The x with `m x = v`, by Cramer's rule, `m` given by its columns.
fn solve(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    let det = |[a, b, c]: [[f64; 3]; 3]| {
        a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1])
            + c[0] * (a[1] * b[2] - a[2] * b[1])
    };
    std::array::from_fn(|k| {
        let mut with = m;
        with[k] = v;
        det(with) / det(m)
    })
}

/// The columns of a space's RGB → XYZ from its chromaticities, D65 white.
fn to_xyz(primaries: [[f64; 2]; 3]) -> [[f64; 3]; 3] {
    let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
    let columns = primaries.map(xyz);
    let scale = solve(columns, xyz([0.3127, 0.3290]));
    std::array::from_fn(|k| columns[k].map(|v| v * scale[k]))
}

/// One BT.709 limited-range NV12 colour, worked out here: the codes' range,
/// BT.709's luma weights, the 2.4 display curve and the move from BT.709's
/// primaries to PixlRGB's.
#[test]
fn a_bt709_nv12_frame_is_the_colour_its_numbers_say() {
    let Some(s) = open() else { return };
    let (y, cb, cr) = (120u8, 100u8, 170u8);
    let bytes = vec![y, y, y, y, cb, cr];
    let frame = Frame::Memory {
        frame: MemoryFrame {
            width: 2,
            height: 2,
            layout: FrameLayout::Yuv {
                planes: YuvPlanes::CbCr {
                    chroma: FrameChroma::Yuv420 {
                        siting: FrameSiting::Left,
                    },
                },
                sample: FrameSample::U8,
                range: SignalRange::Limited,
                matrix: YuvMatrix::Bt709,
                alpha: PixelAlpha::None,
            },
            planes: vec![
                PlaneAt {
                    offset: 0,
                    stride: 2,
                },
                PlaneAt {
                    offset: 4,
                    stride: 2,
                },
            ],
            fields: FrameFields::Progressive,
            colour: PixelColour::Space {
                space: ColourSpaceRef::Rec709,
            },
        },
        bytes: Arc::new(bytes),
    };
    let (kr, kb) = (0.2126, 0.0722);
    let luma = (f64::from(y) - 16.0) / 219.0;
    let [pb, pr] = [cb, cr].map(|c| (f64::from(c) - 128.0) / 224.0);
    let r = luma + 2.0 * (1.0 - kr) * pr;
    let b = luma + 2.0 * (1.0 - kb) * pb;
    let g = (luma - kr * r - kb * b) / (1.0 - kr - kb);
    let light = [r, g, b].map(|v| v.clamp(0.0, 1.0).powf(2.4));
    let from = to_xyz([[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]]);
    let xyz: [f64; 3] = std::array::from_fn(|i| (0..3).map(|k| from[k][i] * light[k]).sum());
    let want = solve(
        to_xyz([[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]]),
        xyz,
    );
    for placement in [Placement::Cpu, on(&s)] {
        let (got, _) = samples_of(frame_request(frame.clone(), placement.clone()));
        assert_eq!(got.len(), 12);
        for (i, v) in got.iter().enumerate() {
            assert!(
                (f64::from(*v) - want[i % 3]).abs() < 3e-4,
                "{placement:?}: sample {i}: {v} != {}",
                want[i % 3]
            );
        }
    }
}

/// A picture's own profile and a stated ICC profile are the CPU's: refused on
/// the device, never run elsewhere behind the caller.
#[test]
fn a_frame_the_device_cannot_read_is_refused_not_run_elsewhere() {
    let Some(s) = open() else { return };
    let picture = Frame::Picture(Image {
        width: 2,
        height: 2,
        channels: 3,
        depth: Depth::Eight,
        data: vec![128; 12],
        meta: Meta {
            icc: Some(vec![0; 128]),
            ..Meta::default()
        },
    });
    let stated = memory_frame(
        (4, 2),
        FrameLayout::Grey {
            sample: FrameSample::U8,
            range: SignalRange::Full,
        },
        PixelColour::Space {
            space: ColourSpaceRef::Icc(vec![0; 128]),
        },
    );
    for frame in [picture, stated] {
        let refused =
            pixl_engine::graph::render(frame_request(frame, on(&s))).expect_err("refused");
        assert!(refused.to_string().contains("cpu_nodes"), "{refused}");
    }
}

// ── Picture sources ─────────────────────────────────────────────────────────

/// A `PW × PH` picture of `channels` samples a pixel in `0..=1`
/// ([`picture`]'s colour and alpha disc, held to range).
fn codes(channels: u8) -> Vec<f32> {
    let PixelSamples::F32(v) = &picture(channels, 0.3).samples else {
        panic!("picture() is f32");
    };
    v.iter().map(|s| s.clamp(0.0, 1.0)).collect()
}

fn eight(channels: u8) -> Vec<u8> {
    let full = codes(channels).into_iter();
    full.map(|s| (s * 255.0).round() as u8).collect()
}

fn sixteen(channels: u8) -> Vec<u16> {
    let full = codes(channels).into_iter();
    full.map(|s| (s * 65535.0).round() as u16).collect()
}

fn caller(channels: u8, samples: PixelSamples) -> Arc<CallerPixels> {
    Arc::new(CallerPixels {
        width: PW,
        height: PH,
        channels,
        samples,
    })
}

fn png_of(colour: png::ColorType, depth: png::BitDepth, data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut e = png::Encoder::new(&mut bytes, PW, PH);
    e.set_color(colour);
    e.set_depth(depth);
    let mut writer = e.write_header().expect("a PNG header");
    writer.write_image_data(data).expect("a PNG's samples");
    writer.finish().expect("a PNG's end");
    bytes
}

/// Each picture source with what it reads, by name; a name ending `_8` holds
/// 8-bit samples.
fn source_cases() -> Vec<(&'static str, NodeKind, Resources)> {
    let pixels = |name, colour, range, alpha, held: Arc<CallerPixels>| {
        let mut res = Resources::empty();
        res.pixels.insert("p".into(), held);
        let kind = NodeKind::PixelSource(PixelSource {
            key: "p".into(),
            colour,
            range,
            alpha,
        });
        (name, kind, res)
    };
    let space = |space| PixelColour::Space { space };
    let still = |name, channels: u8, depth, data: Vec<u8>, primaries, transfer| {
        let mut res = Resources::empty();
        let image = Image {
            width: PW,
            height: PH,
            channels,
            depth,
            data,
            meta: Meta {
                cicp: Some(Cicp {
                    primaries,
                    transfer,
                    ..Cicp::SRGB
                }),
                ..Meta::default()
            },
        };
        res.stills.insert("s".into(), Arc::new(image));
        let kind = NodeKind::Still(still::Still { key: "s".into() });
        (name, kind, res)
    };
    let raster = |name, bytes: Vec<u8>| {
        let kind = NodeKind::RasterImage(raster_image::RasterImage {
            source: RasterRef::PngBytes(bytes),
            size: [PW, PH],
        });
        (name, kind, Resources::empty())
    };
    let words = |v: Vec<u16>| {
        v.into_iter()
            .flat_map(u16::to_ne_bytes)
            .collect::<Vec<u8>>()
    };
    let big = |v: Vec<u16>| {
        v.into_iter()
            .flat_map(u16::to_be_bytes)
            .collect::<Vec<u8>>()
    };
    let opaque = eight(3)
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect::<Vec<u8>>();
    let premultiplied = eight(4)
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| {
            let by = |c: u8| (u32::from(c) * u32::from(p[3]) / 255) as u8;
            [by(p[0]), by(p[1]), by(p[2]), p[3]]
        })
        .collect::<Vec<u8>>();
    vec![
        pixels(
            "pixels_srgb_8",
            space(ColourSpaceRef::Srgb),
            SignalRange::Full,
            PixelAlpha::None,
            caller(3, PixelSamples::U8(eight(3))),
        ),
        pixels(
            "pixels_limited_8",
            space(ColourSpaceRef::Srgb),
            SignalRange::Limited,
            PixelAlpha::None,
            caller(3, PixelSamples::U8(eight(3))),
        ),
        pixels(
            "pixels_premultiplied_8",
            space(ColourSpaceRef::Srgb),
            SignalRange::Full,
            PixelAlpha::Premultiplied,
            caller(4, PixelSamples::U8(premultiplied)),
        ),
        pixels(
            "pixels_p3_16_alpha",
            space(ColourSpaceRef::DisplayP3),
            SignalRange::Full,
            PixelAlpha::Straight,
            caller(4, PixelSamples::U16(sixteen(4))),
        ),
        pixels(
            "pixels_linear_f32",
            PixelColour::WorkingLinear { peak_nits: 1000.0 },
            SignalRange::Full,
            PixelAlpha::None,
            picture(3, 0.3),
        ),
        still("still_srgb_8", 3, Depth::Eight, eight(3), 1, 13),
        still(
            "still_p3_16_alpha",
            4,
            Depth::Sixteen,
            words(sixteen(4)),
            12,
            13,
        ),
        still(
            "still_linear_f32",
            3,
            Depth::F32,
            codes(3).into_iter().flat_map(f32::to_ne_bytes).collect(),
            1,
            8,
        ),
        raster(
            "raster_rgb_8",
            png_of(png::ColorType::Rgb, png::BitDepth::Eight, &eight(3)),
        ),
        raster(
            "raster_grey_8",
            png_of(png::ColorType::Grayscale, png::BitDepth::Eight, &eight(1)),
        ),
        raster(
            "raster_opaque_8",
            png_of(png::ColorType::Rgba, png::BitDepth::Eight, &opaque),
        ),
        raster(
            "raster_alpha_16",
            png_of(
                png::ColorType::Rgba,
                png::BitDepth::Sixteen,
                &big(sixteen(4)),
            ),
        ),
    ]
}

/// A source's kernel holds parity with the CPU at its own size, shrunk, grown
/// and over a region.
#[test]
fn picture_sources_hold_parity() {
    let Some(s) = open() else { return };
    let views = [
        ("", (1, 1), None),
        ("_half", (1, 2), None),
        ("_up", (3, 2), None),
        ("_region", (1, 1), Some(Rect::new(31, 14, 40, 29))),
    ];
    let mut cases = Vec::new();
    for (name, kind, resources) in source_cases() {
        for (view, (num, den), roi) in views {
            let source = graph(vec![node(1, kind.clone(), &[])], 1);
            let mut req = request_at(source, on(&s), Time::ZERO);
            req.scale = Rational { num, den };
            req.roi = roi;
            req.resources = resources.clone();
            cases.push((format!("{name}{view}"), req));
        }
    }
    check_requests(cases);
}

/// A JPEG shown under half its size is decoded small where that is stated, and
/// lies near the exact picture; shown larger it is the exact one.
#[test]
fn a_reduced_still_is_nearly_the_exact_one() {
    let Some(s) = open() else { return };
    let file = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/images/jpeg_test.jpeg"
    ))
    .expect("the test photograph");
    let kind = NodeKind::DecodeFile(decode_file::DecodeFile {
        source: FileSource::Key("photo".into()),
        input: InputFormat::Jpeg,
        colour: SourceColour::Stated {
            space: ColourSpaceRef::Srgb,
        },
        gain_map: None,
        scale: DecodeScale::Full,
    });
    let mut res = Resources::empty();
    res.files.insert("photo".into(), Arc::new(file));
    let cache = RenderCache::new(1 << 30);
    let drawn = |(num, den): (i64, i64), fast: Vec<FastPath>| {
        let placement = Placement::PerNode {
            gpu: GpuTarget {
                session: s.clone(),
                device_outputs: Vec::new(),
                fast,
            },
            cpu_nodes: vec![Uid(1)],
        };
        let mut req = request_at(
            graph(vec![node(1, kind.clone(), &[])], 1),
            placement,
            Time::ZERO,
        );
        req.scale = Rational { num, den };
        req.resources = res.clone();
        req.cache = Some(cache.clone());
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(i) = &report.outputs[0].1 else {
            panic!("a picture");
        };
        let line = report.nodes[0].detail.clone().unwrap_or_default();
        (i.rgb.cpu().expect("read back").to_vec(), line)
    };
    let (fast, said) = drawn((1, 5), vec![FastPath::ReducedStills]);
    assert!(said.contains("ReducedStills"), "{said}");
    // After the fast one, with its cache: never handed its picture.
    let (exact, said) = drawn((1, 5), Vec::new());
    assert!(!said.contains("ReducedStills"), "{said}");
    assert_eq!(fast.len(), exact.len());
    let mean = fast
        .iter()
        .zip(&exact)
        .map(|(a, b)| f64::from((a - b).abs()))
        .sum::<f64>()
        / exact.len() as f64;
    assert!(mean > 0.0 && mean < 0.02, "a mean of {mean}");
    let half = drawn((1, 2), vec![FastPath::ReducedStills]);
    assert_eq!(half.0, drawn((1, 2), Vec::new()).0);
}

/// A still's 8-bit codes under a profile are converted on the device, through
/// the CPU's own tables and matrix; on the CPU a cache, which keeps the
/// profile's tables, changes no bit.
#[test]
fn a_still_s_profile_is_read_on_the_device() {
    let Some(s) = open() else { return };
    let d65 = lcms2::CIExyY {
        x: 0.3127,
        y: 0.3290,
        Y: 1.0,
    };
    let xy = |x, y| lcms2::CIExyY { x, y, Y: 1.0 };
    let rgb = |green: lcms2::CIExyY, red: lcms2::CIExyY, curve: &lcms2::ToneCurve| {
        let primaries = lcms2::CIExyYTRIPLE {
            Red: red,
            Green: green,
            Blue: xy(0.150, 0.060),
        };
        lcms2::Profile::new_rgb(&d65, &primaries, &[curve, curve, curve]).expect("a profile")
    };
    let srgb = lcms2::ToneCurve::new_parametric(
        4,
        &[2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045],
    )
    .expect("a curve");
    let adobe = lcms2::ToneCurve::new(563.0 / 256.0);
    let spaces = [
        ("srgb", lcms2::Profile::new_srgb(), [3u8, 4]),
        ("p3", rgb(xy(0.265, 0.690), xy(0.680, 0.320), &srgb), [3, 4]),
        (
            "adobe",
            rgb(xy(0.210, 0.710), xy(0.640, 0.330), &adobe),
            [3, 4],
        ),
        (
            "grey",
            lcms2::Profile::new_gray(&d65, &lcms2::ToneCurve::new(2.2)).expect("a profile"),
            [1, 2],
        ),
    ];
    let mut cases = Vec::new();
    for (name, profile, channels) in spaces {
        let icc = profile.icc().expect("a profile's bytes");
        for channels in channels {
            let mut res = Resources::empty();
            let image = Image {
                width: PW,
                height: PH,
                channels,
                depth: Depth::Eight,
                data: match channels {
                    // A grey and its alpha, out of a picture of four.
                    2 => {
                        let four = eight(4);
                        let px = four.as_chunks::<4>().0.iter();
                        px.flat_map(|p| [p[0], p[3]]).collect()
                    }
                    _ => eight(channels),
                },
                meta: Meta {
                    icc: Some(icc.clone()),
                    ..Meta::default()
                },
            };
            res.stills.insert("s".into(), Arc::new(image));
            let kind = NodeKind::Still(still::Still { key: "s".into() });
            let cache = RenderCache::new(1 << 24);
            for (view, roi) in [("", None), ("_region", Some(Rect::new(31, 14, 40, 29)))] {
                let source = graph(vec![node(1, kind.clone(), &[])], 1);
                let asked = || {
                    let mut req = request_at(source.clone(), Placement::Cpu, Time::ZERO);
                    req.roi = roi;
                    req.resources = res.clone();
                    req
                };
                let samples = |req: RenderRequest| {
                    let report = pixl_engine::graph::render(req).expect("renders");
                    let Value::Image(i) = &report.outputs[0].1 else {
                        panic!("a picture");
                    };
                    i.rgb.cpu().expect("on the host").to_vec()
                };
                let mut kept = asked();
                kept.cache = Some(cache.clone());
                assert_eq!(samples(kept), samples(asked()), "{name} {channels}{view}");
                let mut req = asked();
                req.placement = on(&s);
                cases.push((format!("still_{name}_{channels}{view}"), req));
            }
        }
    }
    check_requests(cases);
}

/// A source's samples go up once, as they are stored: with no room to keep its
/// picture whole, another scale still uploads nothing, and makes the same
/// samples as a render with no cache.
#[test]
fn a_source_s_samples_are_uploaded_once() {
    let Some(s) = open() else { return };
    let bytes_of = [
        ("pixels_srgb_8", 3),
        ("still_srgb_8", 3),
        ("raster_rgb_8", 3),
    ];
    let cases = source_cases();
    for (name, channels) in bytes_of {
        let (_, kind, resources) = cases
            .iter()
            .find(|c| c.0 == name)
            .expect("a source case of that name");
        // Under the 32 bytes a pixel that would keep the picture whole.
        let cache = RenderCache::new((PW * PH * 30) as usize);
        let run = |den: i64, cache: Option<&Arc<RenderCache>>| {
            let source = graph(vec![node(1, kind.clone(), &[])], 1);
            let mut req = request_at(source, on(&s), Time::ZERO);
            req.scale = Rational { num: 1, den };
            req.cache = cache.cloned();
            req.resources = resources.clone();
            pixl_engine::graph::render(req).expect("renders")
        };
        let uploads = |r: &pixl_engine::graph::RenderReport| -> Vec<u64> {
            r.transfers
                .iter()
                .filter(|t| t.direction == TransferDirection::Upload)
                .map(|t| t.bytes)
                .collect()
        };
        let stored = u64::from((PW * PH * channels).div_ceil(4) * 4);
        assert_eq!(uploads(&run(1, Some(&cache))), [stored], "{name}");
        let zoomed = run(2, Some(&cache));
        assert!(
            uploads(&zoomed).is_empty(),
            "{name}: {:?}",
            zoomed.transfers
        );
        let samples = |r: &pixl_engine::graph::RenderReport| {
            let Value::Image(i) = &r.outputs[0].1 else {
                panic!("a picture");
            };
            i.rgb.cpu().expect("on the host").to_vec()
        };
        assert_eq!(samples(&zoomed), samples(&run(2, None)), "{name}");
    }
}

/// A profile's move past 8 bits is Little CMS's: such a still has no kernel,
/// and says so by its node.
#[test]
fn a_source_with_an_icc_profile_has_no_kernel() {
    let Some(s) = open() else { return };
    let mut res = Resources::empty();
    let image = Image {
        width: 1,
        height: 1,
        channels: 3,
        depth: Depth::Sixteen,
        data: vec![0; 6],
        meta: Meta {
            icc: Some(vec![0]),
            ..Meta::default()
        },
    };
    res.stills.insert("s".into(), Arc::new(image));
    let kind = NodeKind::Still(still::Still { key: "s".into() });
    let mut req = request_at(graph(vec![node(1, kind, &[])], 1), on(&s), Time::ZERO);
    req.resources = res;
    let refused = pixl_engine::graph::render(req).expect_err("refused");
    assert!(refused.to_string().contains("ICC"), "{refused}");
}

/// A device and queue as a host makes its own, asking `limits`; `None` where
/// `open` would skip.
fn host_device(limits: wgpu::Limits) -> Option<(wgpu::Device, wgpu::Queue)> {
    open()?;
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = match BACKEND {
        GpuBackend::Metal => wgpu::Backends::METAL,
        GpuBackend::Vulkan => wgpu::Backends::VULKAN,
        GpuBackend::WebGpu => wgpu::Backends::BROWSER_WEBGPU,
    };
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
        .expect("an adapter, as PIXL found one");
    let made = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: limits,
        ..Default::default()
    }));
    Some(made.expect("a device"))
}

/// A session on a host's device of WebGPU's default limits renders as PIXL's
/// own does; one short of a limit is refused by its name.
#[test]
fn a_session_on_the_hosts_device_renders_and_refuses_too_little_of_it() {
    let short = wgpu::Limits {
        max_compute_workgroup_storage_size: 1024,
        ..wgpu::Limits::default()
    };
    let Some((device, queue)) = host_device(short) else {
        return;
    };
    let refused = GpuSession::on_device(&device, &queue).expect_err("too little");
    assert!(
        matches!(&refused, PixlError::InvalidRequest { field, .. }
            if field == "device.limits.max_compute_workgroup_storage_size"),
        "{refused}"
    );

    let (device, queue) = host_device(wgpu::Limits::default()).expect("as above");
    let s = GpuSession::on_device(&device, &queue).expect("a session");
    let g = graph(vec![gradient_node(1)], 1);
    let report = parity(request_at(g, Placement::Cpu, Time::ZERO), on(&s)).expect("parity");
    assert!(report.within, "{report:?}");
}

/// The bytes a session hands out round `data`, as their format is stated:
/// `PIXLKRNL`, the engine's version and a zero, the length, the SHA-256, the
/// data.
fn kept(data: &[u8]) -> Vec<u8> {
    [
        b"PIXLKRNL".as_slice(),
        env!("CARGO_PKG_VERSION").as_bytes(),
        &[0],
        &(data.len() as u64).to_le_bytes(),
        &Sha256::digest(data),
        data,
    ]
    .concat()
}

/// Compiled kernels cut short, changed or not PIXL's are refused by
/// `compiled`, before any device is asked for.
#[test]
fn compiled_kernels_cut_or_changed_are_refused() {
    let whole = kept(b"what a driver compiled");
    let changed = |at: usize| {
        let mut bytes = whole.clone();
        bytes[at] ^= 1;
        bytes
    };
    let cases = [
        ("empty", Vec::new()),
        ("not PIXL's", changed(0)),
        ("cut in the header", whole[..20].to_vec()),
        ("cut in the data", whole[..whole.len() - 1].to_vec()),
        ("longer", [whole.as_slice(), &[0]].concat()),
        ("a changed byte", changed(whole.len() - 1)),
    ];
    for (name, bytes) in cases {
        let spec = GpuSpec {
            backend: BACKEND,
            adapter: GpuAdapter::HighPerformance,
        };
        // SAFETY: every case is refused before a driver reads it.
        match unsafe { GpuSession::open_compiled(spec, &bytes) } {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "compiled", "{name}"),
            Err(e) => panic!("{name}: refused, but not by field: {e}"),
            Ok(_) => panic!("{name}: opened"),
        }
    }
}

/// A session begun from another's compiled kernels draws the same bits, and
/// says whether it took them: not another version's, nor bytes wgpu does not
/// know.
#[test]
fn a_session_begun_from_compiled_kernels_draws_the_same_bits() {
    let Some(first) = open() else { return };
    let drawn = |session: &Arc<GpuSession>| {
        let g = graph(vec![gradient_node(1)], 1);
        let report =
            pixl_engine::graph::render(request_at(g, on(session), Time::ZERO)).expect("renders");
        let Value::Image(image) = &report.outputs[0].1 else {
            panic!("a gradient is a picture");
        };
        let Pixels::Cpu(rgb) = &image.rgb else {
            panic!("read back");
        };
        rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    let want = drawn(&first);
    assert!(!first.compiled_used());
    let Some(bytes) = first.compiled() else {
        assert_eq!(BACKEND, GpuBackend::Metal, "Vulkan keeps what it compiles");
        return;
    };
    let mut other_version = bytes.clone();
    other_version[8] ^= 1;
    let cases = [
        ("its own", bytes, true),
        ("another version's", other_version, false),
        ("not wgpu's", kept(&[7; 256]), false),
    ];
    for (name, bytes, used) in cases {
        let spec = GpuSpec {
            backend: BACKEND,
            adapter: GpuAdapter::HighPerformance,
        };
        // SAFETY: `compiled`'s own bytes, or ones the engine or wgpu turns away
        // before a driver reads them.
        let session = unsafe { GpuSession::open_compiled(spec, &bytes) }.expect(name);
        assert_eq!(session.compiled_used(), used, "{name}");
        assert_eq!(drawn(&session), want, "{name}");
    }
}

/// A half-clear grey written to a host's textures where a scrolled view shows
/// it: premultiplied,
/// in the display's curve for bytes and linear for halves, and nothing else
/// of the texture touched.
#[test]
fn a_display_write_is_premultiplied_and_lies_at_its_place() {
    let Some((device, queue)) = host_device(wgpu::Limits::default()) else {
        return;
    };
    let s = GpuSession::on_device(&device, &queue).expect("a session");
    let at = Rect::new(2, 3, 4, 2);
    let grey = node(
        1,
        NodeKind::Solid(solid::Solid {
            rect: at,
            rgb: [0.2; 3],
            alpha: 0.5,
            colour: sdr(),
        }),
        &[],
    );
    let report =
        pixl_engine::graph::render(request_at(graph(vec![grey], 1), Placement::Cpu, Time::ZERO))
            .expect("render");
    let Value::Image(image) = &report.outputs[0].1 else {
        panic!("a solid is a picture");
    };
    // sRGB's curve (IEC 61966-2-1); grey stays grey into any D65 space.
    let coded = 1.055 * 0.2f32.powf(1.0 / 2.4) - 0.055;
    let srgb: OutputSignal = serde_json::from_value(serde_json::json!({"Sdr": {
        "space": "Srgb",
        "intent": "RelativeColorimetric",
        "black_point_compensation": false,
        "gamut": "Clip",
    }}))
    .expect("a signal");
    let linear: OutputSignal =
        serde_json::from_value(serde_json::json!({"Linear": {"space": "PixlRgb"}}))
            .expect("a signal");
    for (format, signal, want, within) in [
        (
            wgpu::TextureFormat::Bgra8Unorm,
            srgb,
            [coded * 0.5, coded * 0.5, coded * 0.5, 0.5],
            1.0 / 255.0,
        ),
        (
            wgpu::TextureFormat::Rgba16Float,
            linear,
            [0.1, 0.1, 0.1, 0.5],
            1.0 / 2048.0,
        ),
    ] {
        let size = wgpu::Extent3d {
            width: 8,
            height: 8,
            depth_or_array_layers: 1,
        };
        // A new texture is clear.
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let held = GpuTexture::of_wgpu(s.clone(), texture.clone()).expect("the host's");
        let shown = TextureSignal::Display {
            signal,
            dither: Dither::None,
        };
        // The texture seen from canvas (1, 2), written more often than the two
        // copies left unfinished: none is waited for, all have landed by the
        // host's own submit.
        for _ in 0..4 {
            held.write_at(image, [1, 2], &shown).expect("written");
        }
        match held.write_at(image, [3, 0], &shown) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "image"),
            other => panic!("left of the texture: {other:?}"),
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 256 * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(256),
                    rows_per_image: Some(8),
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |r| {
            r.expect("mapped");
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("waited");
        let bytes = buffer.slice(..).get_mapped_range().expect("read");
        for (x, y) in (0..8).flat_map(|y| (0..8).map(move |x| (x, y))) {
            let got: [f32; 4] = std::array::from_fn(|c| match format {
                // Grey, so blue and red in either order read alike.
                wgpu::TextureFormat::Bgra8Unorm => {
                    f32::from(bytes[y as usize * 256 + x as usize * 4 + c]) / 255.0
                }
                _ => {
                    let o = y as usize * 256 + x as usize * 8 + c * 2;
                    f32::from(half::f16::from_le_bytes([bytes[o], bytes[o + 1]]))
                }
            });
            let (cx, cy) = (x + 1, y + 2);
            let inside = cx >= at.x && cy >= at.y && cx < at.right() && cy < at.bottom();
            let want = if inside { want } else { [0.0; 4] };
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (g - w).abs() <= within,
                    "{format:?} at {x},{y}: {got:?} for {want:?}"
                );
            }
        }
    }
}

/// Frames rendered side by side on one session and one cache, each thread an
/// edit ahead of the other, are the frames made alone, bit for bit: what a
/// host that shows one frame while it makes the next relies on.
#[test]
fn frames_in_flight_are_the_frames_made_alone() {
    let Some(s) = open() else { return };
    let drawn = |k: usize, cache: Option<Arc<RenderCache>>| {
        let (mut req, _) = paths_request(&s, false);
        let edit = pixl_engine::graph::Edit::SetParam {
            uid: Uid(3),
            path: "/start".into(),
            value: serde_json::json!([2.0 * k as f64, 3.0]),
        };
        pixl_engine::graph::edit_graph(Arc::make_mut(&mut req.graph), &[edit]).expect("applies");
        req.cache = cache;
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(image) = &report.outputs[0].1 else {
            panic!("a picture");
        };
        let Pixels::Cpu(rgb) = &image.rgb else {
            panic!("read back");
        };
        rgb.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    const FRAMES: usize = 24;
    let alone: Vec<_> = (0..FRAMES).map(|k| drawn(k, None)).collect();
    assert!(
        alone.windows(2).all(|w| w[0] != w[1]),
        "every frame differs"
    );
    let cache = RenderCache::new(64 << 20);
    let (alone, cache, drawn) = (&alone, &cache, &drawn);
    std::thread::scope(|scope| {
        for lane in 0..3 {
            scope.spawn(move || {
                for k in (lane..FRAMES).step_by(3) {
                    assert!(drawn(k, Some(cache.clone())) == alone[k], "frame {k}");
                }
            });
        }
    });
}

/// The shifts a device's flow found stay on the device: a second frame of one
/// pair searches nothing and makes the bits a render with no cache makes, as
/// does a window of masks under another follower.
#[test]
fn a_kept_flow_changes_no_sample() {
    let Some(s) = open() else { return };
    let second = Time {
        ticks: 1,
        timescale: 1,
    };
    let pictured = picture(4, 0.0);
    let cache = RenderCache::new(1 << 26);
    let half = |n: i64| Time {
        ticks: n,
        timescale: 4,
    };
    // A picture that slides 3 pixels over the first second.
    let request =
        |kind: NodeKind, inputs: &[(&str, u64)], at: Time, cache: Option<Arc<RenderCache>>| {
            let key = |at: i64, value: f64| Key {
                at: Time {
                    ticks: at,
                    timescale: 1,
                },
                value,
                interp: Interp::Linear,
            };
            let nodes = vec![
                node(
                    1,
                    NodeKind::PixelSource(PixelSource {
                        key: "a".into(),
                        colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
                        range: SignalRange::Full,
                        alpha: PixelAlpha::Straight,
                    }),
                    &[],
                ),
                node_curves(
                    2,
                    NodeKind::Transform3(transform3::Transform3 {
                        translate: [0.0; 3],
                        rotate: [0.0; 3],
                        scale: [1.0; 3],
                        anchor: [0.0; 3],
                    }),
                    &[],
                    vec![ParamCurve {
                        path: "/translate/0".into(),
                        curve: Curve::Keys(vec![key(0, 0.0), key(1, 3.0)]),
                    }],
                ),
                node(
                    3,
                    NodeKind::Place(place::Place {
                        resampler: Resampler::Nearest,
                    }),
                    &[("image", 1), ("transform", 2)],
                ),
                node(
                    4,
                    NodeKind::AlphaToPlane(alpha_to_plane::AlphaToPlane {}),
                    &[("image", 1)],
                ),
                // Over the still picture: every frame has its extent.
                node(
                    6,
                    NodeKind::Composite(composite::Composite {
                        blend: Blend::NORMAL,
                        opacity: 1.0,
                    }),
                    &[("under", 1), ("over", 3)],
                ),
                node(
                    7,
                    NodeKind::Crop(crop_node::Crop {
                        rect: Rect::new(0, 0, PW, PH),
                    }),
                    &[("image", 6)],
                ),
                node(5, kind, inputs),
            ];
            let Placement::Gpu(gpu) = on(&s) else {
                panic!("on() is a whole-GPU placement");
            };
            let placement = Placement::PerNode {
                gpu,
                cpu_nodes: vec![Uid(1)],
            };
            let mut req = request_at(graph(nodes, 5), placement, at);
            req.resources.pixels.insert("a".into(), pictured.clone());
            req.cache = cache;
            req
        };
    let made = |req: RenderRequest| {
        let report = pixl_engine::graph::render(req).expect("renders");
        let bits: Vec<u32> = match &report.outputs[0].1 {
            Value::Image(img) => img.rgb.cpu().expect("read back"),
            Value::Plane(p) => &p.data[..],
            other => panic!("{other:?}"),
        }
        .iter()
        .map(|v| v.to_bits())
        .collect();
        let line = report.nodes.iter().find(|n| n.uid == Uid(5));
        (bits, line.and_then(|n| n.detail.clone()))
    };
    let flow = || {
        NodeKind::FlowFrames(flow_frames::FlowFrames {
            rate: FrameRate::new(1, 1).expect("a rate"),
            last: second,
            block: 8,
            search: 4,
        })
    };
    let transport = |alpha_pass| {
        NodeKind::MaskTransport(mask_transport::MaskTransport {
            frames: 3,
            step: second,
            flow_block: 8,
            search: 4,
            alpha_pass,
            alpha_cut: 0.3,
        })
    };
    let rows = [
        (
            "flow",
            flow(),
            vec![("source", 7)],
            half(1),
            flow(),
            half(3),
            1,
        ),
        (
            "transport",
            transport(0.8),
            vec![("frames", 7), ("mask", 4)],
            half(4),
            transport(0.5),
            half(4),
            2,
        ),
    ];
    for (name, first, inputs, at, then, later, searches) in rows {
        let cold = made(request(first.clone(), &inputs, at, Some(cache.clone())));
        assert_eq!(cold, made(request(first, &inputs, at, None)), "{name}");
        let warm = made(request(then.clone(), &inputs, later, Some(cache.clone())));
        let fresh = made(request(then, &inputs, later, None));
        assert_eq!(warm.0, fresh.0, "{name}");
        let line = format!("the cache kept {searches} of {searches} searches");
        assert_eq!(warm.1, Some(line), "{name}");
    }
}

/// An opaque `Solid` that one node alone lays on is not made: that node's run
/// starts from its colour. The picture has the very bits of the one with the
/// ground made apart (being an output too), whole and in a region, under
/// paths, sprites, a placed picture, one wholly off the canvas and boxes.
#[test]
fn a_ground_not_made_draws_the_same() {
    use pixl_engine::graph::nodes::boxes::{BoxShape, Boxes};
    use pixl_engine::graph::nodes::sprites::{Sprite, Sprites};
    let Some(s) = open() else { return };
    let source = || {
        let kind = NodeKind::PixelSource(PixelSource {
            key: "a".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::Straight,
        });
        node(2, kind, &[])
    };
    let lay = |id, under, over| {
        let kind = NodeKind::Composite(composite::Composite {
            blend: Blend {
                mode: BlendMode::Normal,
                space: GradeSpace::LinearWorking,
            },
            opacity: 0.7,
        });
        node(id, kind, &[("under", under), ("over", over)])
    };
    let placed = |x: f64| {
        let transform = NodeKind::Transform3(transform3::Transform3 {
            translate: [x, 3.5, 0.0],
            rotate: [0.0, 0.0, 12.0],
            scale: [0.6, 0.6, 1.0],
            anchor: [0.0, 0.0, 0.0],
        });
        let place = NodeKind::Place(place::Place {
            resampler: Resampler::Bilinear,
        });
        vec![
            source(),
            node(3, transform, &[]),
            node(4, place, &[("image", 2), ("transform", 3)]),
            lay(9, 1, 4),
        ]
    };
    let fill = NodeKind::VectorFill(vector_fill::VectorFill {
        canvas: [PW, PH],
        paint: VectorPaint::Solid([0.9, 0.4, 0.1]),
    });
    let sprites = NodeKind::Sprites(Sprites {
        width: PW,
        height: PH,
        resampler: Resampler::Bilinear,
        sprites: vec![Sprite {
            picture: 0,
            part: None,
            transform: [0.5, 0.0, 0.0, 0.5, 7.25, 9.0],
            opacity: 0.8,
        }],
    });
    let boxes = NodeKind::Boxes(Boxes {
        width: PW,
        height: PH,
        boxes: vec![BoxShape {
            rect: [5.5, 6.25, 40.0, 25.0],
            radii: [4.0; 4],
            fill: Some([0.8, 0.1, 0.3, 0.6]),
            border: None,
            shadow: None,
        }],
    });
    // Each case: its ground's headroom, and its nodes over the ground (node 1),
    // the last node 9.
    let cases = [
        (
            "paths",
            None,
            vec![
                path_rect(2),
                node(3, fill.clone(), &[("geometry", 2)]),
                lay(4, 1, 3),
                node(
                    5,
                    NodeKind::PathLiteral(path_literal::PathLiteral { path: star_of(3) }),
                    &[],
                ),
                node(6, fill, &[("geometry", 5)]),
                lay(9, 4, 6),
            ],
        ),
        (
            "sprites",
            Some(1000.0),
            vec![source(), node(9, sprites, &[("under", 1), ("pictures", 2)])],
        ),
        ("placed", Some(1000.0), placed(11.0)),
        ("off", Some(1000.0), placed(4000.0)),
        ("boxes", None, vec![node(9, boxes, &[("under", 1)])]),
    ];
    for (name, headroom_nits, over) in cases {
        let colour = ColourState {
            headroom_nits,
            ..sdr()
        };
        let ground = node(
            1,
            NodeKind::Solid(solid::Solid {
                rect: Rect::new(0, 0, PW, PH),
                rgb: [0.2, 0.3, 0.4],
                alpha: 1.0,
                colour,
            }),
            &[],
        );
        let nodes: Vec<Node> = std::iter::once(ground).chain(over).collect();
        for roi in [None, Some(Rect::new(31, 14, 40, 29))] {
            let request = |apart: bool| {
                let mut req = request_at(graph(nodes.clone(), 9), on(&s), Time::ZERO);
                req.roi = roi;
                req.resources.pixels.insert("a".into(), picture(4, 0.4));
                if apart {
                    Arc::make_mut(&mut req.graph).outputs.push(Output {
                        name: "ground".into(),
                        from: Uid(1),
                    });
                    req.outputs.push("ground".into());
                }
                req
            };
            let folded = |nodes: &[(Uid, bool, bool)]| nodes.contains(&(Uid(1), true, false));
            let (rgb, alpha, made) = drawn(request(false));
            // A layer that lays nothing may hand the ground itself on.
            if name != "off" {
                assert_eq!(folded(&made), !validated(), "{name} {roi:?}");
            }
            let (apart_rgb, apart_alpha, made) = drawn(request(true));
            assert!(!folded(&made), "{name} {roi:?}");
            assert!((rgb, alpha) == (apart_rgb, apart_alpha), "{name} {roi:?}");
            check_requests(vec![(format!("ground_{name}"), request(false))]);
        }
    }
}

/// A `Shapes` node holds the paths' parity, over a picture and on clear, and a
/// pan over what a cache keeps of it draws what no cache draws.
#[test]
fn shapes_hold_parity_and_a_cached_pan_is_an_uncached_one() {
    use pixl_engine::graph::nodes::shapes::{Shape, Shapes};
    let Some(s) = open() else { return };
    let shapes: Vec<Shape> = (0..40u32)
        .map(|k| {
            let (x, y) = ((k * 29 % PW) as f32 - 10.0, (k * 17 % PH) as f32 - 8.0);
            let size = 9.0 + (k % 5) as f32 * 6.0;
            let corners = [[x, y], [x + size, y], [x + size, y + size], [x, y + size]];
            let knots = corners.iter().map(|&[x, y]| Knot {
                anchor: [x, y],
                in_ctrl: [x - 3.0, y + 3.0],
                out_ctrl: [x + 3.0, y - 3.0],
            });
            let solid = VectorPaint::Solid([0.9, (k % 7) as f32 / 7.0, 0.2]);
            let ramp = VectorPaint::LinearGradient {
                stops: vec![
                    GradientStopPaint {
                        position: 0.0,
                        colour: [0.9, 0.2, 0.05],
                    },
                    GradientStopPaint {
                        position: 1.0,
                        colour: [0.05, 0.1, 0.7],
                    },
                ],
                start: [x, y],
                end: [x + size, y + size],
            };
            let stroke = (k % 3 != 0).then(|| VectorStroke {
                width: 2.5,
                paint: ramp,
                opacity: 0.8,
                align: StrokeAlign::Centre,
                cap: LineCap::Round,
                join: LineJoin::Round,
                miter_limit: 4.0,
                dashes: Vec::new(),
                dash_offset: 0.0,
                width_profile: None,
            });
            Shape {
                path: VectorPath {
                    subpaths: vec![Subpath {
                        closed: true,
                        knots: knots.collect(),
                        op: PathOp::Combine,
                    }],
                    fill_rule: FillRule::NonZero,
                    inverted: false,
                },
                fill: (k % 4 != 1).then_some(solid),
                stroke,
                opacity: [1.0, 0.7, 0.35][k as usize % 3],
            }
        })
        .collect();
    let request = |shapes: &[Shape], under: bool, roi: Option<Rect>| {
        let kind = NodeKind::Shapes(Shapes {
            width: PW,
            height: PH,
            shapes: shapes.iter().cloned().map(Into::into).collect(),
        });
        let mut nodes = Vec::new();
        let mut inputs: Vec<(&str, u64)> = Vec::new();
        if under {
            let ground = NodeKind::Solid(solid::Solid {
                rect: Rect::new(0, 0, PW, PH),
                rgb: [0.2, 0.3, 0.4],
                alpha: 1.0,
                colour: sdr(),
            });
            nodes.push(node(1, ground, &[]));
            inputs.push(("under", 1));
        }
        nodes.push(node(2, kind, &inputs));
        let mut req = request_at(graph(nodes, 2), on(&s), Time::ZERO);
        req.roi = roi;
        req
    };
    check_requests(
        [false, true]
            .map(|under| (format!("shapes_{under}"), request(&shapes, under, None)))
            .into(),
    );
    let cache = RenderCache::new(1 << 24);
    for step in 0..4 {
        let pan = Some(Rect::new(step * 7, step * 3, 48, 40));
        let mut cached = request(&shapes, true, pan);
        cached.cache = Some(cache.clone());
        let (rgb, alpha, _) = drawn(cached);
        let (fresh_rgb, fresh_alpha, _) = drawn(request(&shapes, true, pan));
        assert!((rgb, alpha) == (fresh_rgb, fresh_alpha), "pan {step}");
    }
    // Lists that start from the one before: a shape changed, one put in the
    // middle, one taken out, and the first again.
    let mut changed = shapes.clone();
    changed[7].opacity = 0.5;
    let mut inserted = changed.clone();
    inserted.insert(3, shapes[20].clone());
    inserted[3].fill = Some(VectorPaint::Solid([0.1, 0.9, 0.9]));
    let mut removed = inserted.clone();
    removed.remove(11);
    for (k, list) in [&shapes, &changed, &inserted, &removed, &shapes]
        .into_iter()
        .enumerate()
    {
        let mut cached = request(list, true, None);
        cached.cache = Some(cache.clone());
        let (rgb, alpha, _) = drawn(cached);
        let (fresh_rgb, fresh_alpha, _) = drawn(request(list, true, None));
        assert!((rgb, alpha) == (fresh_rgb, fresh_alpha), "list {k}");
    }
}

/// With a cache, a picture left on the device starts from the last view of it:
/// scrolled down, up, sideways, diagonally, further than a screen and shrunk,
/// every view is the very bits of one rendered with no cache, and says what of
/// it was made. An edit between two views draws it all, and a picture handed
/// out is never written again.
#[test]
fn a_scrolled_page_starts_from_the_last_view() {
    use pixl_engine::graph::nodes::boxes::{BoxShape, Boxes};
    let Some(s) = open() else { return };
    let placed = picture(4, 0.4);
    let font = Arc::new(
        FontData::parse(font::colour_font(), FontFormat::OpenType, 0).expect("the made font"),
    );
    // A ground, boxes on it, a line of text filled, and a picture placed.
    let page = |red: f32| {
        let solid = NodeKind::Solid(solid::Solid {
            rect: Rect::new(0, 0, PW, PH),
            rgb: [0.2, 0.3, 0.4],
            alpha: 1.0,
            colour: sdr(),
        });
        let boxes = NodeKind::Boxes(Boxes {
            width: PW,
            height: PH,
            boxes: (0..6)
                .map(|k| BoxShape {
                    rect: [
                        4.5 + 11.0 * f64::from(k),
                        3.25 + 9.0 * f64::from(k),
                        30.0,
                        7.5,
                    ],
                    radii: [3.0; 4],
                    fill: Some([red, 0.1, 0.3, 0.6]),
                    border: None,
                    shadow: None,
                })
                .collect(),
        });
        let run = NodeKind::GlyphRun(glyph_run::GlyphRun {
            glyphs: (0..12)
                .map(|k| glyph_run::RunGlyph {
                    font: "colour".into(),
                    glyph_id: 1 + k % 2,
                    origin: [3.3 + 7.5 * k as f32, 14.4 + 3.5 * k as f32],
                    size_px: 11.0,
                    rotation_radians: 0.0,
                })
                .collect(),
        });
        let fill = NodeKind::VectorFill(vector_fill::VectorFill {
            canvas: [PW, PH],
            paint: VectorPaint::Solid([0.9, 0.6, 0.1]),
        });
        let source = NodeKind::PixelSource(PixelSource {
            key: "a".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::Straight,
        });
        let transform = NodeKind::Transform3(transform3::Transform3 {
            translate: [30.25, 20.5, 0.0],
            rotate: [0.0, 0.0, 9.0],
            scale: [0.5, 0.5, 1.0],
            anchor: [0.0; 3],
        });
        let place = NodeKind::Place(place::Place {
            resampler: Resampler::Bilinear,
        });
        let lay = |id, under, over| {
            let kind = NodeKind::Composite(composite::Composite {
                blend: Blend::NORMAL,
                opacity: 0.8,
            });
            node(id, kind, &[("under", under), ("over", over)])
        };
        let outlines = NodeKind::GlyphOutlines(glyph_outlines::GlyphOutlines {});
        graph(
            vec![
                node(1, solid, &[]),
                node(2, boxes, &[("under", 1)]),
                node(3, run, &[]),
                node(4, outlines, &[("glyphs", 3)]),
                node(5, fill, &[("geometry", 4)]),
                lay(6, 2, 5),
                node(7, source, &[]),
                node(8, transform, &[]),
                node(10, place, &[("image", 7), ("transform", 8)]),
                lay(9, 6, 10),
            ],
            9,
        )
    };
    let on = Placement::Gpu(GpuTarget {
        session: s.clone(),
        device_outputs: vec!["out".into()],
        fast: Vec::new(),
    });
    let view = |red: f32, roi: Rect, cache: Option<&Arc<RenderCache>>| {
        let mut req = request_at(page(red), on.clone(), Time::ZERO);
        req.roi = Some(roi);
        req.cache = cache.cloned();
        req.resources.pixels.insert("a".into(), placed.clone());
        req.resources.fonts.insert("colour".into(), font.clone());
        pixl_engine::graph::render(req).expect("renders")
    };
    let bits = |image: &ImageValue| -> Vec<u32> {
        let planes = [Some(&image.rgb), image.alpha.as_ref()];
        planes
            .into_iter()
            .flatten()
            .flat_map(|p| {
                let Pixels::Gpu(g) = p else {
                    panic!("left on the device");
                };
                g.read_back().expect("read back")
            })
            .map(f32::to_bits)
            .collect()
    };
    let image = |r: &pixl_engine::graph::RenderReport| {
        let Value::Image(image) = &r.outputs[0].1 else {
            panic!("an image");
        };
        image.clone()
    };
    let screen = |x, y| Rect::new(x, y, 40, 24);
    let views = [
        (0.8, screen(8, 8), None),
        (0.8, screen(8, 15), Some("moved: 7 rows made")),
        (0.8, screen(8, 8), Some("moved: 7 rows made")),
        (0.8, screen(13, 8), Some("moved: 5 columns made")),
        (
            0.8,
            screen(16, 12),
            Some("moved: 4 rows and 3 columns made"),
        ),
        // Further than a screen: nothing of the last view is in it.
        (0.8, screen(16, 37), None),
        (0.8, Rect::new(18, 39, 30, 16), Some("moved: 0 rows made")),
        // An edit.
        (0.3, Rect::new(18, 36, 30, 16), None),
        (0.3, Rect::new(18, 33, 30, 16), Some("moved: 3 rows made")),
    ];
    let cache = RenderCache::new(1 << 26);
    let mut handed = Vec::new();
    for (k, (red, roi, want)) in views.into_iter().enumerate() {
        let report = view(red, roi, Some(&cache));
        let of: Vec<_> = report.nodes.iter().filter(|n| n.uid == Uid(9)).collect();
        assert_eq!(of.len(), 1, "view {k}");
        let said = of[0].detail.as_deref().filter(|d| d.starts_with("moved:"));
        assert_eq!(said, want, "view {k}");
        let got = image(&report);
        assert_eq!(got.rect, roi, "view {k}");
        let fresh = bits(&image(&view(red, roi, None)));
        assert!(bits(&got) == fresh, "view {k}");
        handed.push((got, fresh));
    }
    for (k, (got, fresh)) in handed.iter().enumerate() {
        assert!(bits(got) == *fresh, "view {k} was written over");
    }
}

/// With a cache, a picture left on the device that is edited starts from the
/// last view of it: every view is the very bits of one rendered with no cache,
/// and says what of it was drawn where that was a part.
#[test]
fn an_edited_picture_starts_from_the_last_view() {
    use pixl_engine::graph::nodes::boxes::{BoxShape, Boxes};
    use pixl_engine::graph::nodes::shapes::{Shape, Shapes};
    use pixl_engine::graph::nodes::sprites::{Sprite, Sprites};
    let Some(s) = open() else { return };
    let placed = picture(4, 0.4);
    let small = |phase: usize| {
        Arc::new(CallerPixels {
            width: 20,
            height: 12,
            channels: 4,
            samples: PixelSamples::F32(
                (0..20 * 12 * 4)
                    .map(|i| ((i + phase) % 9) as f32 / 9.0)
                    .collect(),
            ),
        })
    };
    let (first, other) = (small(0), small(4));
    let card = |k: u32, red: f32| BoxShape {
        rect: [4.5 + 32.0 * f64::from(k), 3.25, 24.0, 12.0],
        radii: [3.0; 4],
        fill: Some([red, 0.1, 0.3, 0.8]),
        border: None,
        shadow: None,
    };
    let square = |x: f32, y: f32| {
        let corners = [[x, y], [x + 9.0, y], [x + 9.0, y + 9.0], [x, y + 9.0]];
        let knots = corners.map(|[x, y]| Knot {
            anchor: [x, y],
            in_ctrl: [x, y],
            out_ctrl: [x, y],
        });
        Shape {
            path: VectorPath {
                subpaths: vec![Subpath {
                    closed: true,
                    knots: knots.to_vec(),
                    op: PathOp::Combine,
                }],
                fill_rule: FillRule::NonZero,
                inverted: false,
            },
            fill: Some(VectorPaint::Solid([0.9, 0.6, 0.1])),
            stroke: None,
            opacity: 0.9,
        }
    };
    // A ground, cards, shapes, sprites and one small layer over them.
    let page = |cards: &[f32], sprite_x: f64, opacity: f32| {
        let solid = NodeKind::Solid(solid::Solid {
            rect: Rect::new(0, 0, PW, PH),
            rgb: [0.2, 0.3, 0.4],
            alpha: 1.0,
            colour: sdr(),
        });
        let boxes = NodeKind::Boxes(Boxes {
            width: PW,
            height: PH,
            boxes: (0..).zip(cards).map(|(k, &red)| card(k, red)).collect(),
        });
        let shapes = NodeKind::Shapes(Shapes {
            width: PW,
            height: PH,
            shapes: [square(6.0, 22.0), square(60.0, 22.0)]
                .into_iter()
                .map(Into::into)
                .collect(),
        });
        let source = |key: &str| {
            NodeKind::PixelSource(PixelSource {
                key: key.into(),
                colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                range: SignalRange::Full,
                alpha: PixelAlpha::Straight,
            })
        };
        let sprites = NodeKind::Sprites(Sprites {
            width: PW,
            height: PH,
            resampler: Resampler::Bilinear,
            sprites: vec![Sprite {
                picture: 0,
                part: None,
                transform: [0.25, 0.0, 0.0, 0.25, sprite_x, 38.5],
                opacity: 1.0,
            }],
        });
        let lay = NodeKind::Composite(composite::Composite {
            blend: Blend::NORMAL,
            opacity,
        });
        graph(
            vec![
                node(1, solid, &[]),
                node(2, boxes, &[("under", 1)]),
                node(3, shapes, &[("under", 2)]),
                node(4, source("a"), &[]),
                node(5, sprites, &[("under", 3), ("pictures", 4)]),
                node(6, source("b"), &[]),
                node(9, lay, &[("under", 5), ("over", 6)]),
            ],
            9,
        )
    };
    let on = Placement::Gpu(GpuTarget {
        session: s.clone(),
        device_outputs: vec!["out".into()],
        fast: Vec::new(),
    });
    let view = |graph: &Graph, over: &Arc<CallerPixels>, cache: Option<&Arc<RenderCache>>| {
        let mut req = request_at(graph.clone(), on.clone(), Time::ZERO);
        req.cache = cache.cloned();
        req.resources.pixels.insert("a".into(), placed.clone());
        req.resources.pixels.insert("b".into(), over.clone());
        pixl_engine::graph::render(req).expect("renders")
    };
    // The picture's bits, and what its node says it drew of it.
    let seen = |r: &pixl_engine::graph::RenderReport| {
        let Value::Image(image) = &r.outputs[0].1 else {
            panic!("an image");
        };
        let planes = [Some(&image.rgb), image.alpha.as_ref()];
        let bits: Vec<u32> = planes
            .into_iter()
            .flatten()
            .flat_map(|p| {
                let Pixels::Gpu(g) = p else {
                    panic!("left on the device");
                };
                g.read_back().expect("read back")
            })
            .map(f32::to_bits)
            .collect();
        let of = r.nodes.iter().find(|n| n.uid == Uid(9));
        let line = of.and_then(|n| n.detail.clone()).unwrap_or_default();
        (bits, line.starts_with("the last view but for "))
    };
    let cache = RenderCache::new(1 << 26);
    let check = |name: &str, graph: &Graph, over: &Arc<CallerPixels>, part: bool| {
        let (got, said) = seen(&view(graph, over, Some(&cache)));
        assert_eq!(said, part, "{name}");
        assert!(got == seen(&view(graph, over, None)).0, "{name}");
    };
    let start = page(&[0.2, 0.2], 20.0, 0.8);
    check("the first view", &start, &first, false);
    let lit = page(&[0.2, 0.9], 20.0, 0.8);
    check("a card lit", &lit, &first, true);
    let drag = |graph: &Graph, x: f32| {
        let edit = pixl_engine::graph::Edit::SetParam {
            uid: Uid(3),
            path: "/shapes/0/path/subpaths/0/knots/0/anchor".into(),
            value: serde_json::json!([x, 20.0]),
        };
        pixl_engine::graph::apply_edits(graph, &[edit])
            .expect("applied")
            .0
    };
    check("a shape dragged", &drag(&lit, 2.0), &first, true);
    // One edit each from here, the shape left where it was dragged.
    let at = |cards: &[f32], x: f64, opacity: f32| drag(&page(cards, x, opacity), 2.0);
    let two = [0.2, 0.9];
    check("a sprite moved", &at(&two, 27.5, 0.8), &first, true);
    check("a layer's opacity", &at(&two, 27.5, 0.3), &first, true);
    check(
        "a card added",
        &at(&[0.2, 0.9, 0.4], 27.5, 0.3),
        &first,
        true,
    );
    let one = at(&[0.2], 27.5, 0.3);
    check("cards removed", &one, &first, true);
    check("a resource replaced", &one, &other, true);
    // A picture the host holds is not written over, and an undo is an edit.
    let handed = view(&one, &other, Some(&cache));
    let bits = seen(&handed).0;
    check("the resource back", &one, &first, true);
    check("a card again", &at(&two, 27.5, 0.3), &first, true);
    check("an undo", &one, &first, true);
    assert!(seen(&handed).0 == bits, "a picture handed out was written");
    let mut graph = one;
    for step in 0..20u8 {
        graph = drag(&graph, 1.0 + f32::from(step) * 0.75);
        check(&format!("drag {step}"), &graph, &first, true);
    }
}

/// `graded_layer`'s composite on `s`, left on the device and stated to be
/// checked late.
fn checked_late(
    s: &Arc<GpuSession>,
    (weight, opacity): (f32, f32),
    cache: Option<&Arc<RenderCache>>,
    fast: Vec<FastPath>,
) -> Result<(Value, String), PixlError> {
    let placement = Placement::Gpu(GpuTarget {
        session: s.clone(),
        device_outputs: vec!["out".into()],
        fast,
    });
    let nodes = graded_layer(weight, 1.0, opacity);
    let mut request = request_at(graph(nodes, 4), placement, Time::ZERO);
    request.cache = cache.cloned();
    let mut report = pixl_engine::graph::render(request)?;
    let line = report.nodes.iter().find(|n| n.uid == Uid(4));
    let line = line.and_then(|n| n.detail.clone()).unwrap_or_default();
    Ok((report.outputs.remove(0).1, line))
}

fn bits_read_back(v: &Value) -> Result<Vec<u32>, PixlError> {
    let Value::Image(image) = v else {
        panic!("an image")
    };
    let Pixels::Gpu(rgb) = &image.rgb else {
        panic!("left on the device")
    };
    Ok(rgb.read_back()?.into_iter().map(f32::to_bits).collect())
}

/// Node 4 makes the infinity; with validation on, node 2 is checked and names
/// it first.
fn refuses_the_infinity<T>(got: Result<T, PixlError>) {
    match got {
        Err(PixlError::Invariant { stage, .. }) => {
            let bad = if validated() { 2 } else { 4 };
            assert_eq!(stage, format!("nodes[{}]", Uid(bad)))
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("an infinity passed"),
    }
}

/// `FastPath::CheckLate` makes the exact path's bits, says whether it ran, and
/// keeps at most two checks out.
#[test]
fn a_late_check_changes_no_bit_and_two_are_out_at_most() {
    let Some(s) = open() else { return };
    // At 0 the layer is not laid, and the picture under it is handed on.
    let opacity = |k: u8| f32::from(k + 1) / 20.0;
    // In a row: nothing between them waits for the card but the bound itself.
    let late: Vec<Value> = (0..20)
        .map(|k| {
            let fast = vec![FastPath::CheckLate];
            let (got, line) = checked_late(&s, (0.5, opacity(k)), None, fast).expect("renders");
            assert!(
                line.ends_with("checked late") && !line.contains("not checked"),
                "{line}"
            );
            assert!(s.checks_out() <= 2, "{} checks out", s.checks_out());
            got
        })
        .collect();
    for (k, got) in (0..20).zip(&late) {
        let (exact, line) = checked_late(&s, (0.5, opacity(k)), None, Vec::new()).expect("renders");
        assert!(!line.contains("checked late"), "{line}");
        assert_eq!(
            bits_read_back(got).unwrap(),
            bits_read_back(&exact).unwrap()
        );
    }
    s.settle().expect("every sample is a number");
    assert_eq!(s.checks_out(), 0);
}

/// A bad sample a late check found is refused by a read back, by a render
/// after it that states `CheckLate`, and by `settle`; an exact render is not
/// handed the picture.
#[test]
fn a_late_checks_bad_sample_is_refused() {
    let Some(s) = open() else { return };
    // 3e38 × 8 is infinite. With validation on, node 2's is found the same way.
    let bad = (3e38, 0.5);
    let late = || vec![FastPath::CheckLate];
    let run = |cache: Option<&Arc<RenderCache>>| checked_late(&s, bad, cache, late());

    let (got, _) = run(None).expect("returns before its check");
    refuses_the_infinity(bits_read_back(&got));
    // Read, it has arrived: the next render has it.
    refuses_the_infinity(run(None));
    s.settle().expect("given once");

    run(None).expect("returns before its check");
    refuses_the_infinity(s.settle());
    s.settle().expect("given once");

    // Of three, one of the later two is refused: the third waits for the first.
    run(None).expect("returns before its check");
    refuses_the_infinity(run(None).and_then(|_| run(None)));
    // The others' refusals, as far as they ran.
    while s.settle().is_err() {}
    assert_eq!(s.checks_out(), 0);

    let cache = RenderCache::new(1 << 24);
    run(Some(&cache)).expect("returns before its check");
    refuses_the_infinity(checked_late(&s, bad, Some(&cache), Vec::new()));
    refuses_the_infinity(s.settle());
    refuses_the_infinity(checked_late(&s, bad, Some(&cache), Vec::new()));
}

/// A render whose output is read back runs as ever, and says so.
#[test]
fn a_render_the_host_reads_is_not_checked_late() {
    let Some(s) = open() else { return };
    let placement = Placement::Gpu(GpuTarget {
        session: s.clone(),
        device_outputs: Vec::new(),
        fast: vec![FastPath::CheckLate],
    });
    let nodes = graded_layer(0.5, 1.0, 0.5);
    let report =
        pixl_engine::graph::render(request_at(graph(nodes, 4), placement, Time::ZERO)).unwrap();
    let line = report.nodes.iter().find(|n| n.uid == Uid(4));
    let line = line.and_then(|n| n.detail.clone()).unwrap_or_default();
    assert!(
        line.ends_with("not checked late: an output is read back"),
        "{line}"
    );
    assert_eq!(s.checks_out(), 0);
}

/// A `GpuView` shows the very bits of the whole window rendered and written
/// into an empty texture, frame after frame, and says what of it was drawn: a
/// part where it was scrolled or edited, all of it where nothing can be
/// compared.
#[test]
fn a_view_shows_what_a_whole_render_shows() {
    use pixl_engine::graph::Redrawn;
    use pixl_engine::graph::nodes::boxes::{BoxShape, Boxes};
    use pixl_engine::graph::nodes::shapes::{Shape, Shapes};
    let Some((device, queue)) = host_device(wgpu::Limits::default()) else {
        return;
    };
    let s = GpuSession::on_device(&device, &queue).expect("a session");
    let placed = picture(4, 0.4);
    let font = Arc::new(
        FontData::parse(font::colour_font(), FontFormat::OpenType, 0).expect("the made font"),
    );
    let square = |x: f32, y: f32| {
        let corners = [[x, y], [x + 9.0, y], [x + 9.0, y + 9.0], [x, y + 9.0]];
        let knots = corners.map(|[x, y]| Knot {
            anchor: [x, y],
            in_ctrl: [x, y],
            out_ctrl: [x, y],
        });
        Shape {
            path: VectorPath {
                subpaths: vec![Subpath {
                    closed: true,
                    knots: knots.to_vec(),
                    op: PathOp::Combine,
                }],
                fill_rule: FillRule::NonZero,
                inverted: false,
            },
            fill: Some(VectorPaint::Solid([0.9, 0.6, 0.1])),
            stroke: None,
            opacity: 0.9,
        }
    };
    // A ground, cards, shapes, a line of text and a picture placed; `red` is
    // the first card's, `knot` where the first shape's first knot is dragged.
    let page = |red: f32, knot: f32| {
        let solid = NodeKind::Solid(solid::Solid {
            rect: Rect::new(0, 0, PW, PH),
            rgb: [0.2, 0.3, 0.4],
            alpha: 0.75,
            colour: sdr(),
        });
        let boxes = NodeKind::Boxes(Boxes {
            width: PW,
            height: PH,
            boxes: (0..4)
                .map(|k| BoxShape {
                    rect: [
                        4.5 + 22.0 * f64::from(k),
                        3.25 + 11.0 * f64::from(k),
                        14.0,
                        9.0,
                    ],
                    radii: [3.0; 4],
                    fill: Some([if k == 0 { red } else { 0.2 }, 0.1, 0.3, 0.8]),
                    border: None,
                    shadow: None,
                })
                .collect(),
        });
        let shapes = NodeKind::Shapes(Shapes {
            width: PW,
            height: PH,
            shapes: [square(16.0, 18.0), square(60.0, 22.0)]
                .into_iter()
                .map(Into::into)
                .collect(),
        });
        let run = NodeKind::GlyphRun(glyph_run::GlyphRun {
            glyphs: (0..10)
                .map(|k| glyph_run::RunGlyph {
                    font: "colour".into(),
                    glyph_id: 1 + k % 2,
                    origin: [3.3 + 8.5 * k as f32, 14.4 + 4.5 * k as f32],
                    size_px: 11.0,
                    rotation_radians: 0.0,
                })
                .collect(),
        });
        let fill = NodeKind::VectorFill(vector_fill::VectorFill {
            canvas: [PW, PH],
            paint: VectorPaint::Solid([0.9, 0.6, 0.1]),
        });
        let source = NodeKind::PixelSource(PixelSource {
            key: "a".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::Straight,
        });
        let transform = NodeKind::Transform3(transform3::Transform3 {
            translate: [30.25, 20.5, 0.0],
            rotate: [0.0, 0.0, 9.0],
            scale: [0.5, 0.5, 1.0],
            anchor: [0.0; 3],
        });
        let place = NodeKind::Place(place::Place {
            resampler: Resampler::Bilinear,
        });
        let lay = |id, under, over| {
            let kind = NodeKind::Composite(composite::Composite {
                blend: Blend::NORMAL,
                opacity: 0.8,
            });
            node(id, kind, &[("under", under), ("over", over)])
        };
        let outlines = NodeKind::GlyphOutlines(glyph_outlines::GlyphOutlines {});
        let drawn = graph(
            vec![
                node(1, solid, &[]),
                node(2, boxes, &[("under", 1)]),
                node(3, shapes, &[("under", 2)]),
                node(4, run, &[]),
                node(5, outlines, &[("glyphs", 4)]),
                node(6, fill, &[("geometry", 5)]),
                lay(7, 3, 6),
                node(8, source, &[]),
                node(10, transform, &[]),
                node(11, place, &[("image", 8), ("transform", 10)]),
                lay(9, 7, 11),
            ],
            9,
        );
        let edit = pixl_engine::graph::Edit::SetParam {
            uid: Uid(3),
            path: "/shapes/0/path/subpaths/0/knots/0/anchor".into(),
            value: serde_json::json!([knot, 18.0]),
        };
        pixl_engine::graph::apply_edits(&drawn, &[edit])
            .expect("applied")
            .0
    };
    let on = Placement::Gpu(GpuTarget {
        session: s.clone(),
        device_outputs: vec!["out".into()],
        fast: Vec::new(),
    });
    let request = |red: f32, knot: f32, roi: Rect, scale: i64, cache: &Arc<RenderCache>| {
        let mut req = request_at(page(red, knot), on.clone(), Time::ZERO);
        req.roi = Some(roi);
        req.scale = Rational { num: scale, den: 1 };
        req.cache = Some(cache.clone());
        req.resources.pixels.insert("a".into(), placed.clone());
        req.resources.fonts.insert("colour".into(), font.clone());
        req
    };
    let (width, height) = (40u32, 24u32);
    let spec = |sample| GpuTextureSpec {
        width,
        height,
        sample,
    };
    let made = |format| {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let held = GpuTexture::of_wgpu(s.clone(), texture.clone()).expect("the host's");
        (held, texture)
    };
    let read = |texture: &wgpu::Texture| -> Vec<u8> {
        let row = (width * texture.format().block_copy_size(None).expect("colour"))
            .next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |r| {
            r.expect("mapped");
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .expect("waited");
        buffer.slice(..).get_mapped_range().expect("read").to_vec()
    };
    // The window rendered whole with no cache, into a new texture.
    let whole = |mut req: RenderRequest, format, sample: GpuTexel, signal: &TextureSignal| {
        req.cache = None;
        let roi = req.roi.expect("a window");
        let report = pixl_engine::graph::render(req).expect("renders");
        let Value::Image(image) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let (held, texture) = made(format);
        assert_eq!(held.spec(), spec(sample));
        held.write_at(image, [roi.x, roi.y], signal)
            .expect("written");
        read(&texture)
    };
    let tag = |drawn: &Redrawn| match drawn {
        Redrawn::Same => "same",
        Redrawn::Moved { changed: None, .. } => "moved",
        Redrawn::Moved { .. } => "moved and changed",
        Redrawn::Changed(_) => "changed",
        Redrawn::Whole => "whole",
    };
    let screen = |x, y| Rect::new(x, y, width, height);
    // What is drawn with no noise, and what is with it.
    let views = [
        (0.8, 16.0, screen(8, 8), 1, "whole", "whole"),
        (0.8, 16.0, screen(8, 8), 1, "same", "same"),
        (0.8, 16.0, screen(8, 15), 1, "moved", "whole"),
        (0.8, 16.0, screen(8, 8), 1, "moved", "whole"),
        (0.8, 16.0, screen(13, 8), 1, "moved", "whole"),
        (0.8, 16.0, screen(10, 6), 1, "moved", "whole"),
        // Past a screen.
        (0.8, 16.0, screen(57, 37), 1, "whole", "whole"),
        // Past the canvas's corner: what the picture does not reach is clear.
        (0.8, 16.0, screen(65, 44), 1, "moved", "whole"),
        (0.8, 16.0, screen(0, 0), 1, "whole", "whole"),
        // A card lit, a shape dragged, then a scroll and an edit at once.
        (0.3, 16.0, screen(0, 0), 1, "changed", "whole"),
        (0.3, 12.0, screen(0, 0), 1, "changed", "whole"),
        (0.6, 12.0, screen(0, 3), 1, "moved and changed", "whole"),
        // Zoomed.
        (0.6, 12.0, screen(0, 3), 2, "whole", "whole"),
    ];
    let shown: OutputSignal = serde_json::from_value(serde_json::json!({"Sdr": {
        "space": "Srgb",
        "intent": "RelativeColorimetric",
        "black_point_compensation": false,
        "gamut": "Clip",
    }}))
    .expect("a signal");
    let dithered = TextureSignal::Display {
        signal: shown,
        dither: Dither::TriangularNoise { seed: 7 },
    };
    for (format, sample, signal, noisy) in [
        (
            wgpu::TextureFormat::Rgba32Float,
            GpuTexel::F32,
            TextureSignal::Working,
            false,
        ),
        (
            wgpu::TextureFormat::Bgra8Unorm,
            GpuTexel::Bgra8,
            dithered,
            true,
        ),
    ] {
        let cache = RenderCache::new(1 << 26);
        let mut view = GpuView::new(s.clone(), spec(sample), signal.clone()).expect("a view");
        let (to, texture) = made(format);
        for (k, (red, knot, roi, scale, plain, with_noise)) in views.into_iter().enumerate() {
            let req = request(red, knot, roi, scale, &cache);
            let got = view.show(&req, &to).expect("shown");
            let want = if noisy { with_noise } else { plain };
            assert_eq!(tag(&got.drawn), want, "{format:?} view {k}");
            assert!(
                read(&texture) == whole(req, format, sample, &signal),
                "{format:?} view {k}"
            );
        }
        // A render that fails leaves the texture as it was, and the next
        // frame is drawn whole.
        let before = read(&texture);
        let mut cancelled = request(0.9, 12.0, screen(0, 3), 2, &cache);
        let token = CancelToken::new();
        token.cancel();
        cancelled.cancel = Some(token);
        assert!(view.show(&cancelled, &to).is_err());
        assert!(read(&texture) == before, "{format:?}: half drawn");
        let req = request(0.9, 12.0, screen(0, 3), 2, &cache);
        assert_eq!(view.show(&req, &to).expect("shown").drawn, Redrawn::Whole);
        assert!(read(&texture) == whole(req, format, sample, &signal));
    }
    let cache = RenderCache::new(1 << 26);
    let mut view =
        GpuView::new(s.clone(), spec(GpuTexel::F32), TextureSignal::Working).expect("a view");
    let (to, _) = made(wgpu::TextureFormat::Rgba32Float);
    let (other, _) = made(wgpu::TextureFormat::Rgba16Float);
    let good = || request(0.8, 16.0, screen(0, 0), 1, &cache);
    let mut refused = |req: RenderRequest, to: &GpuTexture, want: &str| match view.show(&req, to) {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
        other => panic!("{want}: {other:?}"),
    };
    refused(good(), &other, "to");
    let mut req = good();
    req.roi = None;
    refused(req, &to, "roi");
    let mut req = good();
    req.roi = Some(Rect::new(0, 0, width + 1, height));
    refused(req, &to, "roi");
    let mut req = good();
    req.outputs.push("out".into());
    refused(req, &to, "outputs");
    let mut req = good();
    req.placement = Placement::Cpu;
    refused(req, &to, "placement");
    let mut req = good();
    req.placement = Placement::Gpu(GpuTarget {
        session: s.clone(),
        device_outputs: Vec::new(),
        fast: Vec::new(),
    });
    refused(req, &to, "placement.device_outputs");
}

/// `SvgFilter` with the primitives the device has a pass for; one without
/// keeps the node on the CPU.
#[test]
fn svg_filters_hold_parity() {
    use pixl_engine::graph::nodes::effects::svg_filter::{
        EdgeMode, FilterBlend, FilterIn, FilterOp, FilterOperator, FilterSpace, FilterStep,
        SvgFilter, TransferFunction,
    };
    let Some(s) = open() else { return };
    let region = [4.0, 3.0, 85.0, 52.0];
    let step = |space, op| FilterStep {
        rect: region,
        space,
        op,
    };
    let filtered = |steps: Vec<FilterStep>| {
        let source = NodeKind::PixelSource(PixelSource {
            key: "p".into(),
            colour: PixelColour::WorkingLinear { peak_nits: 1000.0 },
            range: SignalRange::Full,
            alpha: PixelAlpha::Straight,
        });
        let filter = NodeKind::SvgFilter(SvgFilter { region, steps });
        let nodes = vec![node(1, source, &[]), node(2, filter, &[("source", 1)])];
        let mut req = request_at(graph(nodes, 2), on(&s), Time::ZERO);
        req.resources.pixels.insert("p".into(), picture(4, 0.3));
        req
    };
    let mut cases = Vec::new();
    for space in [FilterSpace::LinearRgb, FilterSpace::Srgb] {
        let blur = |input, sigma, edge| FilterOp::Blur { input, sigma, edge };
        for edge in [EdgeMode::None, EdgeMode::Duplicate, EdgeMode::Wrap] {
            let steps = vec![step(space, blur(FilterIn::Source, [2.5, 4.0], edge))];
            cases.push((format!("svg_blur_{space:?}_{edge:?}"), filtered(steps)));
        }
        let shadow = vec![
            step(
                space,
                blur(FilterIn::SourceAlpha, [3.0, 3.0], EdgeMode::None),
            ),
            step(
                space,
                FilterOp::Offset {
                    input: FilterIn::Step(0),
                    by: [4.25, 3.5],
                },
            ),
            step(
                space,
                FilterOp::Flood {
                    colour: [0.1, 0.2, 0.6, 0.7],
                },
            ),
            step(
                space,
                FilterOp::Composite {
                    input: FilterIn::Step(2),
                    under: FilterIn::Step(1),
                    operator: FilterOperator::In,
                },
            ),
            step(
                space,
                FilterOp::Merge {
                    inputs: vec![FilterIn::Step(3), FilterIn::Source],
                },
            ),
        ];
        cases.push((format!("svg_shadow_{space:?}"), filtered(shadow)));
        let matrix = FilterOp::ColourMatrix {
            input: FilterIn::Source,
            matrix: [
                0.5, 0.3, 0.1, 0.0, 0.05, 0.1, 0.7, 0.1, 0.0, 0.0, 0.2, 0.1, 0.6, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.9, 0.0,
            ],
        };
        let transfer = FilterOp::Transfer {
            input: FilterIn::Step(0),
            functions: [
                TransferFunction::Gamma {
                    amplitude: 1.0,
                    exponent: 2.0,
                    offset: 0.0,
                },
                TransferFunction::Table(vec![0.0, 0.7, 1.0]),
                TransferFunction::Linear {
                    slope: 0.8,
                    intercept: 0.1,
                },
                TransferFunction::Identity,
            ],
        };
        cases.push((
            format!("svg_matrix_transfer_{space:?}"),
            filtered(vec![step(space, matrix), step(space, transfer)]),
        ));
        let flood = || {
            step(
                space,
                FilterOp::Flood {
                    colour: [0.8, 0.5, 0.2, 0.6],
                },
            )
        };
        for mode in [
            FilterBlend::Normal,
            FilterBlend::Multiply,
            FilterBlend::Screen,
            FilterBlend::Overlay,
            FilterBlend::Darken,
            FilterBlend::Lighten,
            FilterBlend::ColorDodge,
            FilterBlend::ColorBurn,
            FilterBlend::HardLight,
            FilterBlend::SoftLight,
            FilterBlend::Difference,
            FilterBlend::Exclusion,
            FilterBlend::Hue,
            FilterBlend::Saturation,
            FilterBlend::Color,
            FilterBlend::Luminosity,
        ] {
            let blend = FilterOp::Blend {
                input: FilterIn::Step(0),
                under: FilterIn::Source,
                mode,
            };
            cases.push((
                format!("svg_blend_{mode:?}_{space:?}"),
                filtered(vec![flood(), step(space, blend)]),
            ));
        }
        for operator in [
            FilterOperator::Over,
            FilterOperator::Out,
            FilterOperator::Atop,
            FilterOperator::Xor,
            FilterOperator::Lighter,
            FilterOperator::Arithmetic([0.4, 0.3, 0.2, 0.05]),
        ] {
            let composite = FilterOp::Composite {
                input: FilterIn::Step(0),
                under: FilterIn::Source,
                operator,
            };
            cases.push((
                format!("svg_composite_{operator:?}_{space:?}"),
                filtered(vec![flood(), step(space, composite)]),
            ));
        }
    }
    let mut part = filtered(vec![step(
        FilterSpace::Srgb,
        FilterOp::Blur {
            input: FilterIn::Source,
            sigma: [2.0, 2.0],
            edge: EdgeMode::None,
        },
    )]);
    part.roi = Some(Rect::new(0, 20, 50, 41));
    cases.push(("svg_region".into(), part));
    check_requests(cases);
    let tile = step(
        FilterSpace::LinearRgb,
        FilterOp::Tile {
            input: FilterIn::Source,
        },
    );
    match pixl_engine::graph::render(filtered(vec![tile])) {
        Err(PixlError::InvalidRequest { field, .. }) => assert!(field.contains("nodes"), "{field}"),
        Err(e) => panic!("refused, but not by field: {e}"),
        Ok(_) => panic!("feTile rendered on the device"),
    }
}

/// A lit box and floor, a see-through ball and a textured one, on a black
/// ground the render may fold: the graph's node 12, over `Solid` 11.
fn shade_scene(
    antialiasing: serde_json::Value,
    shadows: serde_json::Value,
    reflections: serde_json::Value,
    lit: bool,
    textured: bool,
    see_through: bool,
) -> Vec<Node> {
    use serde_json::{Value as Json, json};
    let of = |kind: Json| -> NodeKind {
        serde_json::from_value(kind.clone()).unwrap_or_else(|e| panic!("{kind}: {e}"))
    };
    let pose = |id, translate: [f64; 3], rotate: [f64; 3]| {
        node(
            id,
            of(
                json!({"Transform3": {"translate": translate, "rotate": rotate,
                "scale": [1.0, 1.0, 1.0], "anchor": [0.0, 0.0, 0.0]}}),
            ),
            &[],
        )
    };
    let shading = match lit {
        true => json!({"MetallicRoughness": {"metallic": 0.4, "roughness": 0.25,
            "emissive": [0.0, 0.0, 0.0]}}),
        false => json!("Unlit"),
    };
    let mesh = |id: u64, geometry: Json, at: u64, alpha: f64, mode: &str, picture: bool| {
        let texture = match picture {
            true => json!({"Port": {"sampler": {"resampler": "Bilinear",
                "wrap": ["Repeat", "Repeat"], "coordinates": {"set": "First",
                "offset": [0.0, 0.0], "rotate_degrees": 0.0, "scale": [4.0, 4.0]}}}}),
            false => json!("Untextured"),
        };
        let mut inputs = vec![("transform", at)];
        if picture {
            inputs.push(("base_colour_texture", 30));
        }
        node(
            id,
            of(
                json!({"SceneMesh": {"geometry": {"Primitive": geometry}, "morph": [],
                "skin": "AsBound", "material": {"base_colour": [0.8, 0.6, 0.4], "alpha": alpha,
                "base_colour_texture": texture,
                "maps": {"metallic_roughness": "Untextured", "normal": "Untextured",
                    "occlusion": "Untextured", "emissive": "Untextured"},
                "shading": shading, "alpha_mode": mode, "faces": "Both"}}}),
            ),
            &inputs,
        )
    };
    let sphere = if see_through { "Blend" } else { "Opaque" };
    vec![
        pose(1, [-0.4, 0.0, -5.0], [25.0, 35.0, 0.0]),
        pose(2, [0.0, -1.0, -5.0], [-80.0, 0.0, 0.0]),
        pose(3, [0.0, 0.2, 0.0], [0.0, 0.0, 0.0]),
        pose(4, [1.0, 2.0, -2.0], [-60.0, 20.0, 0.0]),
        pose(13, [0.6, 0.1, -3.8], [0.0, 0.0, 0.0]),
        mesh(
            5,
            json!({"Box": {"size": [1.0, 1.0, 1.0]}}),
            1,
            1.0,
            "Opaque",
            textured,
        ),
        mesh(
            6,
            json!({"Plane": {"width": 5.0, "height": 4.0}}),
            2,
            1.0,
            "Opaque",
            textured,
        ),
        mesh(
            14,
            json!({"Sphere": {"radius": 0.5, "segments": 24, "rings": 12}}),
            13,
            0.5,
            sphere,
            false,
        ),
        node(
            7,
            of(json!({"SceneLight": {"light": {"colour": [1.0, 0.9, 0.8],
                "kind": {"Directional": {"illuminance_lux": 300.0}}}}})),
            &[("transform", 4)],
        ),
        node(
            8,
            of(json!({"SceneMerge": {}})),
            &[("scenes", 5), ("scenes", 6), ("scenes", 14), ("scenes", 7)],
        ),
        node(
            9,
            of(json!({"Camera": {"projection": {"Perspective": {
                "field_of_view": {"VerticalDegrees": {"degrees": 45.0}}, "near": 0.5,
                "far": "Infinite"}}, "depth_of_field": "Off",
                "frame": {"x": 0, "y": 0, "width": 96, "height": 64}}})),
            &[("transform", 3)],
        ),
        node(
            10,
            of(
                json!({"SceneRender": {"antialiasing": antialiasing, "shadows": shadows,
                "reflections": reflections, "exposure_stops": 0.0,
                "colour": {"headroom_nits": 10000.0, "referred": "Display",
                    "unbounded": true}}}),
            ),
            &[("scene", 8), ("camera", 9)],
        ),
        node(
            11,
            of(
                json!({"Solid": {"rect": {"x": 0, "y": 0, "width": 96, "height": 64},
                "rgb": [0.05, 0.1, 0.2], "alpha": 1.0,
                "colour": {"headroom_nits": 10000.0, "referred": "Display",
                    "unbounded": true}}}),
            ),
            &[],
        ),
        node(
            12,
            of(
                json!({"Composite": {"blend": {"mode": "Normal", "space": "LinearWorking"},
                "opacity": 0.75}}),
            ),
            &[("under", 11), ("over", 10)],
        ),
        gradient_node(30),
    ]
}

/// A scene laid on an opaque colour by its own last dispatch is the bits of
/// the composite drawn apart (the ground kept as an output), at one sample and
/// four, with shadows, see-through surfaces, reflections and in a region.
#[test]
fn a_scene_lays_itself_on_its_ground() {
    use serde_json::json;
    let Some(s) = open() else { return };
    let maps = json!({"Maps": {"size": 256, "bias": 0.02, "softness": 1}});
    let traced = json!({"Traced": {"samples": 4, "max_roughness": 0.5, "bias": 0.01}});
    for (antialiasing, shadows, reflections, roi) in [
        (json!("Centre"), json!("None"), json!("None"), None),
        (json!("RotatedGrid4"), maps, json!("None"), None),
        (
            json!("RotatedGrid4"),
            json!("None"),
            traced,
            Some(Rect::new(8, 4, 60, 40)),
        ),
    ] {
        let nodes = shade_scene(
            antialiasing.clone(),
            shadows,
            reflections,
            true,
            false,
            true,
        );
        let drawn = |apart: bool| {
            let mut g = graph(nodes.clone(), 12);
            if apart {
                g.outputs.push(Output {
                    name: "ground".into(),
                    from: Uid(11),
                });
            }
            let mut request = request_at(g, on(&s), Time::ZERO);
            if apart {
                request.outputs.push("ground".into());
            }
            request.roi = roi;
            let report = pixl_engine::graph::render(request).expect("renders");
            let Value::Image(i) = &report.outputs[0].1 else {
                panic!("an image")
            };
            let said = report.nodes.iter().find(|n| n.kind == "Composite");
            let said = said.and_then(|n| n.detail.clone()).unwrap_or_default();
            let alpha = i.alpha.as_ref().expect("an alpha").cpu().expect("read");
            (i.rgb.cpu().expect("read").to_vec(), alpha.to_vec(), said)
        };
        let (rgb, alpha, said) = drawn(false);
        let (apart_rgb, apart_alpha, apart_said) = drawn(true);
        assert!(validated() || said.starts_with("laid by"), "{said}");
        assert!(!apart_said.starts_with("laid by"), "{apart_said}");
        assert!(rgb == apart_rgb && alpha == apart_alpha, "{antialiasing}");
    }
}

/// `FastPath::ShadeOnce` and `MipTextures`, alone, together and with
/// `HardwareEdges`: each is near the exact picture of a lit, a textured and a
/// shadowed scene, with a see-through mesh and without, is the exact one of a flat unlit scene but for the
/// hardware's edges, and says that it ran.
#[test]
fn the_scenes_fast_paths_are_nearly_ours() {
    use serde_json::json;
    let Some(s) = open() else { return };
    let maps = json!({"Maps": {"size": 256, "bias": 0.02, "softness": 1}});
    // (name, shadows, lit, textured, see-through)
    let cases = [
        ("lit", json!("None"), true, false, true),
        ("textured", json!("None"), true, true, true),
        ("textured solid", json!("None"), true, true, false),
        ("shadowed", maps.clone(), true, false, true),
        ("shadowed solid", maps, true, false, false),
        ("flat", json!("None"), false, false, false),
    ];
    let paths = [
        vec![FastPath::ShadeOnce],
        vec![FastPath::MipTextures],
        vec![FastPath::ShadeOnce, FastPath::MipTextures],
        vec![
            FastPath::ShadeOnce,
            FastPath::MipTextures,
            FastPath::HardwareEdges,
        ],
    ];
    for (name, shadows, lit, textured, see_through) in cases {
        let nodes = shade_scene(
            json!("RotatedGrid4"),
            shadows,
            json!("None"),
            lit,
            textured,
            see_through,
        );
        let drawn = |fast: &[FastPath]| {
            let placement = Placement::Gpu(GpuTarget {
                session: s.clone(),
                device_outputs: Vec::new(),
                fast: fast.to_vec(),
            });
            let request = request_at(graph(nodes.clone(), 10), placement, Time::ZERO);
            let report = pixl_engine::graph::render(request).expect("renders");
            let Value::Image(i) = &report.outputs[0].1 else {
                panic!("an image")
            };
            let line = report.nodes.iter().find(|n| n.kind == "SceneRender");
            let line = line.and_then(|n| n.detail.clone()).unwrap_or_default();
            (i.rgb.cpu().expect("read back").to_vec(), line)
        };
        let (exact, said) = drawn(&[]);
        assert!(
            !said.contains("shaded once") && !said.contains("halved"),
            "{said}"
        );
        for fast in &paths {
            let (got, said) = drawn(fast);
            let has = |path| fast.contains(&path);
            assert_eq!(
                said.contains("shaded once"),
                has(FastPath::ShadeOnce),
                "{said}"
            );
            assert_eq!(
                said.contains("halved levels"),
                has(FastPath::MipTextures) && textured,
                "{said}"
            );
            if !lit && !has(FastPath::HardwareEdges) {
                assert!(got == exact, "{name} {fast:?}: a flat scene differs");
                continue;
            }
            let pixels = got.len() / 3;
            let mean = got
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / got.len() as f32;
            let far = got
                .chunks(3)
                .zip(exact.chunks(3))
                .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| (a - b).abs() > 1.0 / 32.0))
                .count();
            assert!(mean < 0.01, "{name} {fast:?}: a mean of {mean}");
            assert!(far * 10 < pixels, "{name} {fast:?}: {far} of {pixels} far");
        }
    }
}
