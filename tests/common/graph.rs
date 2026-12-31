//! Small graphs for the value suites: a path through the path nodes, and what
//! they make.
#![allow(dead_code)]

use std::sync::Arc;

use pixl_engine::graph::nodes::document::path_literal::PathLiteral;
use pixl_engine::graph::nodes::document::vector_fill::VectorFill;
use pixl_engine::graph::query::GraphView;
use pixl_engine::graph::render::Resources;
use pixl_engine::graph::{Graph, Input, Node, NodeKind, Uid, Value};
use pixl_engine::*;

pub fn resources() -> Resources {
    Resources {
        stills: Default::default(),
        plugins: Default::default(),
        frame_sources: Default::default(),
        audio_sources: Default::default(),
        files: Default::default(),
        model_sessions: Vec::new(),
        fonts: Default::default(),
        gpu_frames: Default::default(),
        meshes: Default::default(),
        pixels: Default::default(),
    }
}

/// A picture of `w × h` to measure: layout reads only its size.
pub fn picture(w: u32, h: u32) -> Arc<Image> {
    Arc::new(Image {
        width: w,
        height: h,
        channels: 3,
        depth: Depth::Eight,
        data: vec![0; (w * h * 3) as usize],
        meta: Default::default(),
    })
}

pub fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
    Node {
        uid: Uid(uid),
        name: String::new(),
        kind,
        curves: Vec::new(),
        inputs: inputs
            .iter()
            .map(|&(port, from)| Input {
                port: port.to_string(),
                from: Uid(from),
            })
            .collect(),
    }
}

/// What node `uid` of `nodes` makes.
pub fn value(nodes: Vec<Node>, uid: u128) -> Result<Value, PixlError> {
    let graph = Graph {
        nodes,
        outputs: Vec::new(),
    };
    GraphView::new(&graph, &resources()).value(Uid(uid), Time::ZERO)
}

pub fn corner(x: f32, y: f32) -> Knot {
    Knot {
        anchor: [x, y],
        in_ctrl: [x, y],
        out_ctrl: [x, y],
    }
}

pub fn sub(points: &[[f32; 2]], closed: bool, op: PathOp) -> Subpath {
    Subpath {
        closed,
        knots: points.iter().map(|p| corner(p[0], p[1])).collect(),
        op,
    }
}

/// A clockwise (on screen) axis-aligned rectangle from `(x0, y0)` to `(x1, y1)`.
pub fn rect(x0: f32, y0: f32, x1: f32, y1: f32, op: PathOp) -> Subpath {
    sub(&[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], true, op)
}

pub fn path(subpaths: Vec<Subpath>) -> VectorPath {
    VectorPath {
        subpaths,
        fill_rule: FillRule::NonZero,
        inverted: false,
    }
}

pub fn literal(uid: u128, path: VectorPath) -> Node {
    node(uid, NodeKind::PathLiteral(PathLiteral { path }), &[])
}

pub fn geometry(nodes: Vec<Node>, uid: u128) -> Result<VectorPath, PixlError> {
    match value(nodes, uid)? {
        Value::Geometry(g) => Ok((*g).clone()),
        _ => panic!("node {uid} made no geometry"),
    }
}

/// The coverage of a picture over its `side × side` canvas.
pub fn alpha(nodes: Vec<Node>, uid: u128) -> Vec<f32> {
    match value(nodes, uid).unwrap() {
        Value::Image(img) => match &img.alpha {
            Some(a) => a.cpu().unwrap().to_vec(),
            None => vec![1.0; (img.rect.width * img.rect.height) as usize],
        },
        _ => panic!("node {uid} made no picture"),
    }
}

pub const SIDE: u32 = 128;

/// `nodes` (the path at `from`) filled white over a `SIDE²` canvas.
pub fn filled(mut nodes: Vec<Node>, from: u128) -> Vec<f32> {
    let fill = VectorFill {
        canvas: [SIDE; 2],
        paint: VectorPaint::Solid([1.0; 3]),
    };
    nodes.push(node(
        1000,
        NodeKind::VectorFill(fill),
        &[("geometry", from)],
    ));
    alpha(nodes, 1000)
}

pub fn at(plane: &[f32], x: u32, y: u32) -> f32 {
    plane[(y * SIDE + x) as usize]
}

pub fn area(plane: &[f32]) -> f64 {
    plane.iter().map(|&a| f64::from(a)).sum()
}

pub fn anchors(p: &VectorPath) -> Vec<Vec<[f32; 2]>> {
    p.subpaths
        .iter()
        .map(|s| s.knots.iter().map(|k| k.anchor).collect())
        .collect()
}
