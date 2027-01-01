//! `Stabilise` and `MaskTransport` over frames whose motion is stated, and
//! what a tracker refuses. The tracking and corner-pin maths has its values in
//! `src/tracking.rs`.

#[path = "common/graph.rs"]
mod graph;

use std::sync::Arc;

use graph::*;
use pixl_engine::frame::MemoryFrame;
use pixl_engine::graph::nodes::comp::luma_to_plane::LumaToPlane;
use pixl_engine::graph::nodes::motion::mask_transport::MaskTransport;
use pixl_engine::graph::nodes::motion::planar_track::PlanarTrack;
use pixl_engine::graph::nodes::motion::stabilise::Stabilise;
use pixl_engine::graph::nodes::time::frame_source_read::FrameSourceRead;
use pixl_engine::graph::query::GraphView;
use pixl_engine::graph::{Frame, FrameProvider, Graph, NodeKind, Op, Resources, Uid, Value};
use pixl_engine::{Cicp, Depth, Image, Meta, PixlError, Time};

const SIDE_PX: u32 = 48;

/// Noise that has moved `shifts[second]` pixels right at each second.
struct Shaken {
    shifts: [i64; 3],
}

impl FrameProvider for Shaken {
    fn frame(&self, at: Time) -> Result<Frame, PixlError> {
        let shift = self.shifts[at.to_f64().round() as usize];
        let data = (0..i64::from(SIDE_PX * SIDE_PX))
            .flat_map(|i| {
                let (x, y) = (i % i64::from(SIDE_PX) - shift, i / i64::from(SIDE_PX));
                // A hash of the unmoved place.
                let h = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
                let h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                [(h >> 56) as u8; 3]
            })
            .collect();
        Ok(Frame::Picture(Image {
            width: SIDE_PX,
            height: SIDE_PX,
            channels: 3,
            depth: Depth::Eight,
            data,
            meta: Meta {
                cicp: Some(Cicp::SRGB),
                ..Meta::default()
            },
        }))
    }
    fn duration(&self) -> Time {
        Time {
            ticks: 3,
            timescale: 1,
        }
    }
    fn size(&self) -> (u32, u32) {
        (SIDE_PX, SIDE_PX)
    }
    fn describes(&self) -> Option<MemoryFrame> {
        None
    }
}

const SECOND: Time = Time {
    ticks: 1,
    timescale: 1,
};

/// The correction is the path's moving average less the path, at the
/// window's last frame: after a jolt of 3 that returns, (3 + 0)/2 − 0.
#[test]
fn stabilise_corrects_toward_the_moving_average_of_the_path() {
    for (shifts, want) in [([0, 3, 0], 1.5), ([0, 0, 0], 0.0), ([0, 0, 3], -1.5)] {
        let read = NodeKind::FrameSourceRead(FrameSourceRead { key: "f".into() });
        let steady = NodeKind::Stabilise(Stabilise {
            frames: 3,
            step: SECOND,
            block: 8,
            search: 4,
            smoothing: 3,
        });
        let graph = Graph {
            nodes: vec![node(1, read, &[]), node(2, steady, &[("frames", 1)])],
            outputs: Vec::new(),
        };
        let mut res = Resources::empty();
        res.frame_sources
            .insert("f".into(), Arc::new(Shaken { shifts }));
        let at = Time {
            ticks: 2,
            timescale: 1,
        };
        let Value::Transform(m) = GraphView::new(&graph, &res).value(Uid(2), at).unwrap() else {
            panic!("no transform");
        };
        assert_eq!((m[12], m[13]), (want, 0.0), "{shifts:?}");
    }
}

/// A transported mask steps from the previous one toward the warped one by
/// `alpha_cut + alpha_pass · |step|` of the way. The mask is the first
/// frame's luma, so the warped mask is the second's.
#[test]
fn a_transported_mask_moves_part_way_to_the_warped_one() {
    let read = NodeKind::FrameSourceRead(FrameSourceRead { key: "f".into() });
    let transport = NodeKind::MaskTransport(MaskTransport {
        frames: 2,
        step: SECOND,
        flow_block: 8,
        search: 4,
        alpha_pass: 0.2,
        alpha_cut: 0.3,
    });
    let graph = Graph {
        nodes: vec![
            node(1, read, &[]),
            node(2, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 1)]),
            node(3, transport, &[("frames", 1), ("mask", 2)]),
        ],
        outputs: Vec::new(),
    };
    let mut res = Resources::empty();
    let shaken = Shaken { shifts: [0, 3, 3] };
    res.frame_sources.insert("f".into(), Arc::new(shaken));
    let view = GraphView::new(&graph, &res);
    let plane = |uid, at| match view.value(Uid(uid), at).unwrap() {
        Value::Plane(p) => p.data.clone(),
        other => panic!("no plane: {other:?}"),
    };
    let (first, moved) = (plane(2, Time::ZERO), plane(2, SECOND));
    let got = plane(3, SECOND);
    // Away from the edges, where every block sees the whole move.
    let side = SIDE_PX as usize;
    for y in 8..side - 8 {
        for x in 8..side - 8 {
            let i = y * side + x;
            let step = moved[i] - first[i];
            let want = first[i] + (0.3 + 0.2 * step.abs()) * step;
            assert!((got[i] - want).abs() < 1e-6, "{x},{y}: {}, {want}", got[i]);
        }
    }
}

#[test]
fn a_negative_search_radius_is_refused_by_field() {
    let track = PlanarTrack {
        frames: 2,
        step: SECOND,
        initial: [[0.0; 2]; 4],
        search_radius: -1,
        template_inset: 0.0,
    };
    match track.validate() {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "search_radius"),
        other => panic!("{other:?}"),
    }
}
