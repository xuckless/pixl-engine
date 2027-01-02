//! An import's consecutive plain paints as one `Shapes` node.
//!
//! A plain paint is a `Composite` (Normal in linear light, no mask) of a
//! `VectorFill` or `VectorStroke` of a `PathLiteral`, read once; or of the two
//! of one path joined in a layer, laid at opacity 1. The importers build nodes
//! and this pass gathers them, so what a run is lies in one place.

use std::collections::{HashMap, HashSet};

use crate::color::grade::Blend;
use crate::document::{VectorPaint, VectorPath};
use crate::graph::nodes::document::DOCUMENT_COLOUR;
use crate::graph::nodes::shapes::{Shape, Shapes};
use crate::graph::{Graph, Input, Kind, Node, NodeKind, Rect, Uid};

/// The fewest paints one after another that become a `Shapes`. One or two are
/// few nodes, and who edits them has each path under an id of its own; from
/// three on, a drawing's cost is its node count.
const MIN_RUN: usize = 3;

/// The path a `VectorFill` or a `VectorStroke` draws, and which nodes do.
struct Leaf {
    canvas: [u32; 2],
    geometry: Uid,
    fill: Option<Uid>,
    stroke: Option<Uid>,
}

/// A `Composite` that lays a plain paint.
struct Paint {
    under: Option<Uid>,
    opacity: f32,
    drawn: Leaf,
    /// The nodes it lays, which go with it.
    made_of: [Option<Uid>; 3],
}

/// A `Shape` to be, by the nodes that hold its parts.
struct Item {
    geometry: Uid,
    fill: Option<Uid>,
    stroke: Option<Uid>,
    opacity: f32,
}

struct Seen<'a> {
    by: HashMap<Uid, &'a Node>,
    uses: HashMap<Uid, usize>,
}

impl<'a> Seen<'a> {
    fn of(nodes: &'a [Node]) -> Seen<'a> {
        let mut uses = HashMap::new();
        for input in nodes.iter().flat_map(|n| &n.inputs) {
            *uses.entry(input.from).or_insert(0) += 1;
        }
        Seen {
            by: nodes.iter().map(|n| (n.uid, n)).collect(),
            uses,
        }
    }

    /// The node `uid`, if one reader has it and nothing drives it.
    fn once(&self, uid: Uid) -> Option<&'a Node> {
        let node = self.by.get(&uid).copied()?;
        (self.uses.get(&uid) == Some(&1) && node.curves.is_empty()).then_some(node)
    }

    fn leaf(&self, uid: Uid) -> Option<Leaf> {
        let node = self.once(uid)?;
        let geometry = port(node, "geometry")?;
        let literal = self.by.get(&geometry).copied()?;
        if !matches!(*literal.kind, NodeKind::PathLiteral(_)) {
            return None;
        }
        let (canvas, fill, stroke, paint) = if let NodeKind::VectorFill(f) = &*node.kind {
            (f.canvas, Some(uid), None, &f.paint)
        } else if let NodeKind::VectorStroke(s) = &*node.kind {
            (s.canvas, None, Some(uid), &s.stroke.paint)
        } else {
            return None;
        };
        let plain = literal.curves.is_empty() && !matches!(paint, VectorPaint::Pattern { .. });
        plain.then_some(Leaf {
            canvas,
            geometry,
            fill,
            stroke,
        })
    }

    fn paint(&self, node: &'a Node) -> Option<Paint> {
        let (opacity, under, over) = laid(node)?;
        if let Some(drawn) = self.leaf(over) {
            return Some(Paint {
                under,
                opacity,
                drawn,
                made_of: [Some(over), None, None],
            });
        }
        // A layer's fill and stroke joined. Laid at opacity 1 that is the fill,
        // then the stroke, up to the rounding of a sample; below 1 it is not.
        let (inner, below, above) = laid(self.once(over)?)?;
        let below = below?;
        let (fill, stroke) = (self.leaf(below)?, self.leaf(above)?);
        let joined = inner == 1.0
            && opacity == 1.0
            && fill.geometry == stroke.geometry
            && fill.canvas == stroke.canvas
            && fill.fill.is_some()
            && stroke.stroke.is_some();
        joined.then_some(Paint {
            under,
            opacity,
            drawn: Leaf {
                stroke: stroke.stroke,
                ..fill
            },
            made_of: [Some(over), Some(below), Some(above)],
        })
    }
}

fn port(node: &Node, name: &str) -> Option<Uid> {
    node.inputs.iter().find(|i| i.port == name).map(|i| i.from)
}

/// The opacity, `under` and `over` of a `Composite` laid Normal in linear light
/// with no mask.
fn laid(node: &Node) -> Option<(f32, Option<Uid>, Uid)> {
    let NodeKind::Composite(c) = &*node.kind else {
        return None;
    };
    let plain = c.blend == Blend::NORMAL && node.curves.is_empty() && port(node, "mask").is_none();
    if !plain {
        return None;
    }
    Some((c.opacity, port(node, "under"), port(node, "over")?))
}

/// Whether `node` is the clear canvas a drawing starts on, which `Shapes` does
/// without.
fn clear(node: &Node, [width, height]: [u32; 2]) -> bool {
    let NodeKind::Solid(s) = &*node.kind else {
        return false;
    };
    node.curves.is_empty()
        && s.alpha == 0.0
        && s.rgb == [0.0; 3]
        && s.colour == DOCUMENT_COLOUR
        && s.rect == Rect::new(0, 0, width, height)
}

/// Replace each run of [`MIN_RUN`] or more plain paints, each the only reader of
/// the one under it, by a `Shapes`. It takes the id of the run's last
/// `Composite`, so its readers stand, and is named `first..last` by the run's
/// ends; its items are the paths in paint order, a fill and the stroke of the
/// same path after it being one where their opacity is.
pub(crate) fn gather(nodes: &mut Vec<Node>) {
    let mut made = HashMap::new();
    let mut gone = HashSet::new();
    {
        let seen = Seen::of(nodes);
        let paints: HashMap<Uid, Paint> = nodes
            .iter()
            .filter_map(|n| Some((n.uid, seen.paint(n)?)))
            .collect();
        // The paints another paint goes straight onto.
        let below: HashSet<Uid> = paints
            .values()
            .filter_map(|p| {
                let under = p.under?;
                let next = paints.get(&under)?;
                let alone = seen.uses.get(&under) == Some(&1);
                (alone && next.drawn.canvas == p.drawn.canvas).then_some(under)
            })
            .collect();
        // How many readers each path loses.
        let mut freed: HashMap<Uid, usize> = HashMap::new();
        for top in nodes.iter().filter(|n| !below.contains(&n.uid)) {
            let Some(paint) = paints.get(&top.uid) else {
                continue;
            };
            let mut run = vec![(top.uid, paint)];
            let mut under = paint.under;
            while let Some(uid) = under.filter(|u| below.contains(u))
                && let Some(next) = paints.get(&uid)
            {
                run.push((uid, next));
                under = next.under;
            }
            if run.len() < MIN_RUN {
                continue;
            }
            let canvas = paint.drawn.canvas;
            if let Some(uid) = under
                && seen.once(uid).is_some_and(|n| clear(n, canvas))
            {
                gone.insert(uid);
                under = None;
            }
            let mut items: Vec<Item> = Vec::with_capacity(run.len());
            for &(uid, p) in run.iter().rev() {
                let d = &p.drawn;
                if uid != top.uid {
                    gone.insert(uid);
                }
                gone.extend(p.made_of.iter().flatten());
                *freed.entry(d.geometry).or_insert(0) +=
                    usize::from(d.fill.is_some()) + usize::from(d.stroke.is_some());
                if let Some(s) = items.last_mut()
                    && s.stroke.is_none()
                    && d.fill.is_none()
                    && s.geometry == d.geometry
                    && s.opacity == p.opacity
                {
                    s.stroke = d.stroke;
                    continue;
                }
                items.push(Item {
                    geometry: d.geometry,
                    fill: d.fill,
                    stroke: d.stroke,
                    opacity: p.opacity,
                });
            }
            let first = run.last().and_then(|(uid, _)| seen.by.get(uid));
            let name = format!("{}..{}", first.map_or("", |n| n.name.as_str()), top.name);
            made.insert(top.uid, (name, canvas, items, under));
        }
        gone.extend(
            freed
                .iter()
                .filter(|(path, lost)| seen.uses.get(path) == Some(lost))
                .map(|(path, _)| *path),
        );
    }
    // The paints and paths move out of the nodes that go; a path more than one
    // item takes, or whose node stays, is copied for all but a last owner.
    let mut left: HashMap<Uid, usize> = HashMap::new();
    for item in made.values().flat_map(|m| &m.2) {
        *left.entry(item.geometry).or_insert(0) += 1;
    }
    let mut taken = HashMap::new();
    let mut paths: HashMap<Uid, VectorPath> = HashMap::new();
    for node in std::mem::take(nodes) {
        if !gone.contains(&node.uid) {
            if left.contains_key(&node.uid)
                && let NodeKind::PathLiteral(p) = &*node.kind
            {
                paths.insert(node.uid, p.path.clone());
            }
            nodes.push(node);
        } else if left.contains_key(&node.uid) {
            if let NodeKind::PathLiteral(p) = node.kind.into_inner() {
                paths.insert(node.uid, p.path);
            }
        } else {
            taken.insert(node.uid, node.kind);
        }
    }
    for node in nodes {
        let Some((name, [width, height], items, under)) = made.remove(&node.uid) else {
            continue;
        };
        let shapes = items.into_iter().filter_map(|item| {
            let uses = left.get_mut(&item.geometry)?;
            *uses -= 1;
            let path = match *uses {
                0 => paths.remove(&item.geometry),
                _ => paths.get(&item.geometry).cloned(),
            }?;
            let mut paint = |leaf: Option<Uid>| leaf.and_then(|uid| taken.remove(&uid));
            let fill = paint(item.fill).and_then(|kind| {
                if let NodeKind::VectorFill(f) = kind.into_inner() {
                    Some(f.paint)
                } else {
                    None
                }
            });
            let stroke = paint(item.stroke).and_then(|kind| {
                if let NodeKind::VectorStroke(s) = kind.into_inner() {
                    Some(s.stroke)
                } else {
                    None
                }
            });
            let opacity = item.opacity;
            Some(Shape {
                path,
                fill,
                stroke,
                opacity,
            })
        });
        node.name = name;
        node.kind = NodeKind::Shapes(Shapes {
            width,
            height,
            shapes: shapes.map(Into::into).collect(),
        })
        .into();
        node.inputs = under
            .map(|from| Input {
                port: "under".to_string(),
                from,
            })
            .into_iter()
            .collect();
    }
}

/// In an import report's words: the paths `graph` draws in `Shapes` nodes,
/// groups included, and how many of those.
pub(crate) fn said(graphs: &[&Graph]) -> String {
    fn count(graph: &Graph, held: &mut (usize, usize)) {
        for node in &graph.nodes {
            if let NodeKind::Shapes(s) = &*node.kind {
                held.0 += s.shapes.len();
                held.1 += 1;
            } else if let NodeKind::Subgraph(s) = &*node.kind {
                count(&s.graph, held);
            }
        }
    }
    let mut held = (0, 0);
    for graph in graphs {
        count(graph, &mut held);
    }
    format!("{} paths in {} Shapes", held.0, held.1)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::color::grade::BlendMode;
    use crate::document::{
        DocumentLayer, DocumentLayerKind, FillRule, Knot, LayerTransform, LineCap, LineJoin,
        PathOp, StrokeAlign, Subpath, VectorStroke,
    };
    use crate::graph::lower::LowerBuilder;
    use crate::graph::lower::document::layer_to_nodes;
    use crate::graph::nodes::composite::Composite;
    use crate::graph::nodes::document::path_literal::PathLiteral;
    use crate::graph::nodes::document::vector_fill::VectorFill;
    use crate::graph::nodes::document::vector_stroke::VectorStroke as StrokeNode;
    use crate::graph::{Placement, RenderRequest, RenderSpan, Resources, Value, render};
    use crate::{Rational, Threads, Time};

    const SIDE: u32 = 48;

    fn square(at: f32) -> VectorPath {
        let knots = [[0.0, 0.0], [20.3, 1.7], [18.1, 21.9], [1.2, 19.4]].map(|[x, y]| {
            let p = [x + at, y + at];
            Knot {
                anchor: p,
                in_ctrl: p,
                out_ctrl: p,
            }
        });
        VectorPath {
            subpaths: vec![Subpath {
                closed: true,
                knots: knots.to_vec(),
                op: PathOp::Combine,
            }],
            fill_rule: FillRule::NonZero,
            inverted: false,
        }
    }

    fn pencil() -> VectorStroke {
        VectorStroke {
            width: 3.0,
            paint: VectorPaint::Solid([0.1, 0.6, 0.3]),
            opacity: 0.7,
            align: StrokeAlign::Centre,
            cap: LineCap::Butt,
            join: LineJoin::Miter,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            width_profile: None,
        }
    }

    fn red() -> VectorPaint {
        VectorPaint::Solid([0.8, 0.2, 0.1])
    }

    /// As the SVG import lays its shapes.
    fn layered(items: &[(bool, bool, f32)]) -> LowerBuilder {
        let mut b = LowerBuilder::new(Uid(7));
        let mut top = None;
        for (k, &(fill, stroke, opacity)) in items.iter().enumerate() {
            let layer = DocumentLayer {
                name: String::new(),
                enabled: true,
                opacity,
                blend: Blend::NORMAL,
                mask: None,
                transform: LayerTransform {
                    offset: [0.0, 0.0],
                    scale: [1.0, 1.0],
                    rotation_degrees: 0.0,
                    anchor: [0.0, 0.0],
                    warp: None,
                },
                styles: Vec::new(),
                liquify: Vec::new(),
                kind: DocumentLayerKind::Vector {
                    path: square(4.0 * k as f32 + 0.4),
                    fill: fill.then(red),
                    stroke: stroke.then(pencil),
                },
            };
            let at = format!("e{k}");
            top = Some(layer_to_nodes(&layer, (SIDE, SIDE), top, &at, None, &mut b).expect("laid"));
        }
        b
    }

    /// As the PDF import paints a `B`: one path, filled then stroked.
    fn painted(count: u32) -> LowerBuilder {
        let mut b = LowerBuilder::new(Uid(8));
        let mut top: Option<Uid> = None;
        let canvas = [SIDE, SIDE];
        for k in 0..count {
            let path = square(5.0 * k as f32 + 0.25);
            let literal = NodeKind::PathLiteral(PathLiteral { path });
            let g = b.add(&format!("g{k}"), literal, &[], Vec::new());
            let fill = NodeKind::VectorFill(VectorFill {
                canvas,
                paint: red(),
            });
            let stroke = NodeKind::VectorStroke(StrokeNode {
                canvas,
                stroke: pencil(),
            });
            for (n, kind) in [fill, stroke].into_iter().enumerate() {
                let leaf = b.add(&format!("l{k}/{n}"), kind, &[("geometry", g)], Vec::new());
                let mut inputs = vec![("over", leaf)];
                inputs.extend(top.map(|u| ("under", u)));
                let over = NodeKind::Composite(Composite {
                    blend: Blend::NORMAL,
                    opacity: 0.5,
                });
                top = Some(b.add(&format!("c{k}/{n}"), over, &inputs, Vec::new()));
            }
        }
        b
    }

    /// The picture is the node added last.
    fn samples(mut b: LowerBuilder) -> Vec<f32> {
        let top = b.nodes_mut().last().expect("a node").uid;
        let report = render(RenderRequest {
            graph: Arc::new(b.finish(&[("picture", top)])),
            outputs: vec!["picture".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: Some(Rect::new(0, 0, SIDE, SIDE)),
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: Threads::Scoped(2),
            limits: None,
            cancel: None,
            cache: None,
            resources: Resources::empty(),
        })
        .expect("renders");
        let Value::Image(i) = &report.outputs[0].1 else {
            panic!("an image");
        };
        let alpha = i.alpha.as_ref().expect("alpha").cpu().expect("on the CPU");
        let mut out = i.rgb.cpu().expect("on the CPU").to_vec();
        out.extend_from_slice(alpha);
        out
    }

    fn gathered(mut b: LowerBuilder) -> (LowerBuilder, usize) {
        gather(b.nodes_mut());
        let nodes = b.nodes_mut().len();
        (b, nodes)
    }

    #[test]
    fn a_run_is_the_nodes_it_replaces() {
        let plain = [
            (true, false, 1.0),
            (false, true, 1.0),
            (true, false, 0.4),
            (false, true, 0.6),
        ];
        let (one, nodes) = gathered(layered(&plain));
        assert_eq!(nodes, 1);
        assert!(
            samples(one) == samples(layered(&plain)),
            "fills and strokes"
        );
        let (one, nodes) = gathered(painted(3));
        assert_eq!(nodes, 1);
        assert!(samples(one) == samples(painted(3)), "one path twice");
        // A stroke of another opacity than its fill: two shapes of one path.
        let apart = || {
            let mut b = painted(3);
            let top = b.nodes_mut().last_mut().expect("a node");
            top.kind = NodeKind::Composite(Composite {
                blend: Blend::NORMAL,
                opacity: 0.25,
            })
            .into();
            b
        };
        let (one, nodes) = gathered(apart());
        assert_eq!(nodes, 1);
        assert!(samples(one) == samples(apart()), "one path, two shapes");
    }

    #[test]
    fn a_joined_layer_rounds_alike_and_below_full_opacity_stays() {
        let joined = [(true, true, 1.0); 3];
        let (one, nodes) = gathered(layered(&joined));
        assert_eq!(nodes, 1);
        let (got, want) = (samples(one), samples(layered(&joined)));
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5));
        let faded = [(true, true, 0.5); 3];
        let built = layered(&faded).nodes_mut().len();
        assert_eq!(gathered(layered(&faded)).1, built);
    }

    #[test]
    fn a_short_run_and_a_blend_stay() {
        let two = [(true, false, 1.0); 2];
        let built = layered(&two).nodes_mut().len();
        assert_eq!(gathered(layered(&two)).1, built);
        let mut b = painted(1);
        let built = b.nodes_mut().len();
        assert_eq!(gathered(b).1, built);
        let mut b = painted(3);
        for node in b.nodes_mut() {
            if let NodeKind::Composite(c) = &*node.kind {
                let mut c = c.clone();
                c.blend.mode = BlendMode::Multiply;
                node.kind = NodeKind::Composite(c).into();
            }
        }
        let built = b.nodes_mut().len();
        assert_eq!(gathered(b).1, built);
    }
}
