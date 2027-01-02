//! The rectangle outside which two renders show the same pictures, so that a
//! host draws that part alone over the last frame, and a render starts from its
//! last view ([`super::moved`]). Nothing is rendered: a node is known by its
//! payload, what it names and what it reads, and what differs is carried
//! forward by each node's own reach.

use std::collections::HashMap;
use std::sync::Arc;

use super::{Extents, Facts, Inst, KindOf, Rows, Run, plan_cx, unseen_through};
use crate::error::PixlError;
use crate::graph::nodes::composite;
use crate::graph::render::RenderRequest;
use crate::graph::{Few, Graph, Ink, Kind, NodeKey, NodeKind, PlanIn, Reach, Rect, RenderCache};
use crate::time::Rational;

/// What the comparison needs of one node of a planned request.
struct Node {
    facts: Arc<Facts>,
    /// The graph's payload; [`Facts::kind_of`] may hold the one made.
    stated: Kind,
    /// What it names outside its payload (`RenderCache::outside`).
    outside: Vec<u8>,
    /// What its picture is; `None` where that cannot be known (a pinned node,
    /// or one that reads it).
    key: Option<NodeKey>,
    laid: bool,
    varies: bool,
    ext: Option<Rect>,
    /// Where its picture can be anything a reader sees.
    bound: Rect,
    /// Of each of `facts.srcs`: the place it reads, or the parameter's key.
    reads: Few<(Option<usize>, Option<NodeKey>)>,
}

/// One request planned, as far as the comparison asks: its nodes in its order.
/// It holds no picture and copies no payload.
pub(super) struct Side {
    nodes: Vec<Node>,
}

pub(super) const NOTHING: Rect = Rect {
    x: 0,
    y: 0,
    width: 0,
    height: 0,
};

impl Side {
    /// Of `order`, `named` giving a node's names and key, `param` the key of a
    /// parameter it reads; `marked` is taken where `narrow`, else the extent.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn of(
        graph: &Graph,
        order: &[Inst],
        places: &Rows<Option<usize>>,
        ext: &[Option<Rect>],
        marked: &[Option<Rect>],
        narrow: &[bool],
        named: impl Fn(usize) -> (Vec<u8>, Option<NodeKey>),
        param: impl Fn(&super::Src) -> Option<NodeKey>,
    ) -> Side {
        let nodes = order.iter().enumerate().map(|(n, i)| {
            let (outside, key) = named(n);
            let lies = if narrow[n] { marked[n] } else { ext[n] };
            let reads = i.srcs.iter().zip(&places[n]);
            Node {
                facts: i.facts.clone(),
                stated: graph.nodes[i.node].kind.clone(),
                outside,
                key,
                laid: i.op.ink() == Some(Ink::Laid),
                varies: i.op.time_varying(),
                ext: ext[n],
                bound: lies.unwrap_or(NOTHING),
                reads: reads
                    .map(|(s, m)| (*m, m.is_none().then(|| param(s)).flatten()))
                    .collect(),
            }
        });
        Side {
            nodes: nodes.collect(),
        }
    }

    /// The bytes it holds of its own.
    pub(super) fn bytes(&self) -> usize {
        size_of_val(self.nodes.as_slice())
    }

    fn key(&self, n: usize) -> Option<NodeKey> {
        self.nodes[n].key
    }

    fn payload(&self, n: usize) -> &NodeKind {
        let node = &self.nodes[n];
        match &node.facts.kind_of {
            KindOf::Stated => &node.stated,
            KindOf::Resolved(kind) => kind,
        }
    }

    /// Of each edge of node `n`: its port, the place it reads and the key of
    /// what it reads.
    fn edges(
        &self,
        n: usize,
    ) -> impl Iterator<Item = (usize, Option<usize>, Option<NodeKey>)> + '_ {
        let node = &self.nodes[n];
        node.facts
            .srcs
            .iter()
            .zip(&node.reads)
            .map(|(s, &(m, param))| (s.port, m, m.map_or(param, |m| self.key(m))))
    }

    /// The places on `port` of node `n`.
    fn on(&self, n: usize, port: usize) -> impl Iterator<Item = usize> + '_ {
        self.edges(n)
            .filter(move |e| e.0 == port)
            .filter_map(|e| e.1)
    }

    /// Where the composite at `n` can differ from what lies under it: where
    /// its layer, and its mask if it has one, both mark.
    fn laid(&self, n: usize) -> Rect {
        let on = |port| {
            self.on(n, port)
                .map(|m| self.nodes[m].bound)
                .reduce(Rect::union)
        };
        let over = on(composite::OVER).unwrap_or(NOTHING);
        on(composite::MASK).map_or(over, |mask| over.intersect(mask))
    }

    /// The place under the composite at `n`; `None` for any other node, and
    /// for a pinned one.
    fn under(&self, n: usize) -> Option<usize> {
        let lays = self.nodes[n].laid && self.key(n).is_some();
        lays.then(|| self.on(n, composite::UNDER).next()).flatten()
    }
}

/// How node `n` of the later picture is to be compared with node `m` of the
/// earlier.
enum How {
    /// They differ nowhere outside this.
    Within(Rect),
    /// The same node of the same pictures but for these, each a port and the
    /// places it reads in the two; by its payload it differs within the
    /// rectangle.
    Through(Rect, Vec<(usize, usize, usize)>),
}

fn compare(a: &Side, b: &Side, n: usize, m: usize, req: &RenderRequest) -> How {
    if a.key(n).is_some() && a.key(n) == b.key(m) {
        return How::Within(NOTHING);
    }
    let (i, j) = (&a.nodes[n], &b.nodes[m]);
    // A layer put on, or taken off, what is otherwise the same picture.
    if i.ext == j.ext {
        let same = |x: Option<NodeKey>, y: Option<NodeKey>| x.is_some() && x == y;
        if a.under(n).is_some_and(|u| same(a.key(u), b.key(m))) {
            return How::Within(a.laid(n));
        }
        if b.under(m).is_some_and(|u| same(a.key(n), b.key(u))) {
            return How::Within(b.laid(m));
        }
    }
    let whole = How::Within(i.bound.union(j.bound));
    let alike = i.facts.kind == j.facts.kind
        && i.outside == j.outside
        && i.key.is_some()
        && j.key.is_some()
        && (!i.varies || i.facts.at.1 == j.facts.at.1)
        && i.facts.srcs.len() == j.facts.srcs.len()
        && i.ext == j.ext;
    if !alike {
        return whole;
    }
    let mut through = Vec::new();
    for ((port, x, k), (other, y, l)) in a.edges(n).zip(b.edges(m)) {
        if port != other {
            return whole;
        }
        match (x, y) {
            // A picture on both sides: how it differs is carried forward.
            (Some(x), Some(y)) if a.nodes[x].ext.is_some() && b.nodes[y].ext.is_some() => {
                through.push((port, x, y));
            }
            // A value, a path or a scene: the same, or the node is another.
            _ => {
                if k.is_none() || k != l {
                    return whole;
                }
            }
        }
    }
    let payload = match i.facts.payload == j.facts.payload {
        true => Some(NOTHING),
        false => payloads(a, b, n, m, req),
    };
    match payload {
        Some(rect) => How::Through(rect, through),
        None => whole,
    }
}

/// Where two nodes that read alike differ by their payloads; `None`: anywhere.
fn payloads(a: &Side, b: &Side, n: usize, m: usize, req: &RenderRequest) -> Option<Rect> {
    let (later, earlier) = (a.payload(n), b.payload(m));
    // Past where its layer lies a composite keeps `under` as it is, at any
    // opacity.
    if let (NodeKind::Composite(x), NodeKind::Composite(y)) = (later, earlier) {
        return (x.blend == y.blend).then(|| a.laid(n).union(b.laid(m)));
    }
    let node = &a.nodes[n];
    let inputs: Few<PlanIn> = a
        .edges(n)
        .map(|(port, place, _)| PlanIn {
            port,
            extent: place.and_then(|p| a.nodes[p].ext),
            value: None,
        })
        .collect();
    let cx = plan_cx(node.facts.at.1, &inputs, node.ext, req);
    let rect = later.stated()?.differs(earlier, &cx)?;
    Some(node.ext.map_or(rect, |e| rect.intersect(e)))
}

/// Where node `root.0` of `a`, `req`'s plan, can differ from node `root.1` of
/// `b`: each node's own difference, and what `carry(n, port, dirt)` says node
/// `n` shows of `dirt` in what it reads on `port`. `differs` keeps each pair
/// compared.
pub(super) fn carried(
    a: &Side,
    b: &Side,
    root: (usize, usize),
    req: &RenderRequest,
    differs: &mut HashMap<(usize, usize), Rect>,
    mut carry: impl FnMut(usize, usize, Rect) -> Rect,
) -> Rect {
    // A stack, not recursion: a graph is as deep as the caller likes.
    let mut stack = vec![root];
    while let Some(&(n, m)) = stack.last() {
        if differs.contains_key(&(n, m)) {
            stack.pop();
            continue;
        }
        let rect = match compare(a, b, n, m, req) {
            How::Within(rect) => rect,
            How::Through(mut rect, reads) => {
                let unknown = reads.iter().map(|&(_, x, y)| (x, y));
                let unknown: Vec<_> = unknown.filter(|at| !differs.contains_key(at)).collect();
                if !unknown.is_empty() {
                    stack.extend(unknown);
                    continue;
                }
                for (port, x, y) in reads {
                    let dirt = differs[&(x, y)];
                    if !dirt.is_empty() {
                        rect = rect.union(carry(n, port, dirt));
                    }
                }
                rect
            }
        };
        differs.insert((n, m), rect);
        stack.pop();
    }
    differs[&root]
}

/// The part of `ext`, node `i`'s extent, whose reach into `port` meets
/// `dirt`: each side of it is cut by bisection as far as the node's reach
/// says the strip cut off reads nothing of `dirt`. All of it where the node
/// measures what it sees.
pub(super) fn spread(
    i: &Inst,
    known: &[PlanIn],
    ext: Option<Rect>,
    req: &RenderRequest,
    port: usize,
    dirt: Rect,
) -> Rect {
    let out = ext.unwrap_or(NOTHING);
    if !i.op.exact() {
        return out;
    }
    let cx = plan_cx(i.at.1, known, ext, req);
    let mut reaches = Vec::new();
    let mut reads = |strip: Rect| {
        reaches.clear();
        i.op.reaches(strip, &[port], &cx, &mut reaches);
        match reaches.first() {
            Some(Reach::Rect(need)) => !need.intersect(dirt).is_empty(),
            Some(Reach::Whole) | None => true,
        }
    };
    if !reads(out) {
        return NOTHING;
    }
    // The most of `len` rows or columns, cut as `strip` says, known to read
    // nothing of it.
    let mut clean = |len: u32, strip: &dyn Fn(u32) -> Rect| {
        let (mut low, mut high) = (0, len);
        while low + 1 < high {
            let mid = low + (high - low) / 2;
            match reads(strip(mid)) {
                true => high = mid,
                false => low = mid,
            }
        }
        low
    };
    let left = clean(out.width, &|k| Rect::new(out.x, out.y, k, out.height));
    let right = clean(out.width, &|k| {
        Rect::new(out.right() - i64::from(k), out.y, k, out.height)
    });
    let (x0, x1) = (out.x + i64::from(left), out.right() - i64::from(right));
    let across = Rect::span(x0, out.y, x1, out.bottom());
    if across.is_empty() {
        return NOTHING;
    }
    let top = clean(out.height, &|k| Rect::new(x0, out.y, across.width, k));
    let bottom = clean(out.height, &|k| {
        Rect::new(x0, out.bottom() - i64::from(k), across.width, k)
    });
    Rect::span(
        x0,
        out.y + i64::from(top),
        x1,
        out.bottom() - i64::from(bottom),
    )
}

/// The rectangle, in canvas pixels at `after`'s scale, outside which every
/// output `after` asks for shows what it showed in the render of `before`: the
/// same alpha, and the same colour wherever the alpha is above 0. It is never
/// smaller than what differs, and empty when nothing does. Give it to
/// `after.roi` and write the result over the last frame
/// (`GpuTexture::write_at`); a part of it outside an output's extent is clear
/// there.
///
/// Where it cannot be known it is the whole of both pictures: another scale,
/// span or placement, an output `before` lacks, a node that reads what it
/// measures, a pinned node. A changed node marks no more than its ink says, an
/// edit to items of a list (`Boxes`, `Shapes`, `Sprites`) or to a layer's
/// opacity what those mark, and what a node reads is carried forward through
/// its reach.
///
/// A resource is the same where it is the same object: both requests hold
/// theirs. A file named by path is taken to be as it was: a host that rewrites
/// one between the two passes the whole frame.
///
/// Both graphs are checked and planned, and parameter drivers run, as a render
/// would; refused as that refuses them, and by `outputs[<i>]` for an output
/// `after` lacks or one that is no picture.
pub fn changed_rect(before: &RenderRequest, after: &RenderRequest) -> Result<Rect, PixlError> {
    // Both sides' resources get their names from one table.
    let seen = RenderCache::new(0);
    let a = Asked::plan(after, &after.outputs, &seen)?;
    let b = Asked::plan(before, &after.outputs, &seen)?;
    let another = before.scale != after.scale
        || before.span != after.span
        || before.placement != after.placement;
    let known = a.of.known();
    let mut differs: HashMap<(usize, usize), Rect> = HashMap::new();
    let mut all = NOTHING;
    for (k, n) in a.outputs.iter().enumerate() {
        let picture = n.and_then(|n| Some((n, a.of.ext[n]?)));
        let Some((n, extent)) = picture else {
            return Err(PixlError::invalid(
                &format!("outputs[{k}]"),
                "the graph has no picture of this name",
            ));
        };
        let earlier = b.outputs[k];
        let (Some(m), false) = (earlier, another) else {
            let was = earlier.and_then(|m| b.of.ext[m]).unwrap_or(NOTHING);
            all = all.union(extent).union(was);
            continue;
        };
        let carry = |n: usize, port, dirt| {
            spread(&a.of.order[n], &known[n], a.of.ext[n], after, port, dirt)
        };
        let rect = carried(&a.side, &b.side, (n, m), after, &mut differs, carry);
        all = all.union(rect);
    }
    Ok(all)
}

/// One of [`changed_rect`]'s requests planned.
struct Asked<'r> {
    of: Extents<'r>,
    side: Side,
    /// Of each output asked about, its place; `None` where the graph lacks it.
    outputs: Vec<Option<usize>>,
}

impl<'r> Asked<'r> {
    fn plan(
        req: &'r RenderRequest,
        names: &[String],
        seen: &RenderCache,
    ) -> Result<Asked<'r>, PixlError> {
        req.at.validate("at")?;
        req.scale.validate("scale")?;
        let mut run = Run::new(req, None)?;
        let found: Vec<Option<_>> = names
            .iter()
            .map(|name| {
                let out = req.graph.outputs.iter().find(|o| &o.name == name)?;
                Some((out.from, req.at))
            })
            .collect();
        let targets: Vec<_> = found.iter().flatten().copied().collect();
        let of = run.extents(&targets)?;
        let mut wanted = of.wanted.iter().copied();
        let outputs = found
            .iter()
            .map(|f| f.and_then(|_| wanted.next()))
            .collect();

        // By instance, what it names outside its payload and what its picture
        // is.
        let mut outside: Vec<Vec<u8>> = Vec::with_capacity(run.insts.len());
        let mut keys: Vec<Option<NodeKey>> = Vec::with_capacity(run.insts.len());
        for i in &run.insts {
            let named = seen.outside(&run.g.written[i.node].names, &req.resources);
            let pinned = req
                .cache
                .as_ref()
                .is_some_and(|c| c.pinned(i.at.0).is_some());
            let read: Option<Vec<(usize, NodeKey)>> = i
                .srcs
                .iter()
                .map(|s| Some((s.port, keys[s.from]?)))
                .collect();
            keys.push(read.filter(|_| !pinned).map(|read| {
                NodeKey::of(
                    i.kind,
                    &i.payload,
                    &named,
                    &read,
                    None,
                    Rational::raw(1, 1),
                    req.span,
                    i.op.time_varying().then_some(i.at.1),
                    0,
                    None,
                )
            }));
            outside.push(named);
        }

        let known = of.known();
        let (marked, _) = run.marks(&of, &known);
        let mut narrow = vec![true; of.order.len()];
        let mut round = vec![0; of.order.len()];
        unseen_through(&of.order, &of.places, &mut narrow, &mut round);
        drop(known);
        let side = Side::of(
            run.g.graph,
            &of.order,
            &of.places,
            &of.ext,
            &marked,
            &narrow,
            |n| (outside[of.ids[n]].clone(), keys[of.ids[n]]),
            |s| keys[s.from],
        );
        Ok(Asked { of, side, outputs })
    }
}

#[cfg(test)]
mod tests {
    use super::changed_rect;
    use crate::color::grade::{Blend, BlendMode, GradeSpace};
    use crate::graph::nodes::comp::luma_to_plane::LumaToPlane;
    use crate::graph::nodes::composite::Composite;
    use crate::graph::nodes::document::plane_blur::PlaneBlur;
    use crate::graph::nodes::solid::Solid;
    use crate::graph::render::{Placement, RenderRequest, RenderSpan, Resources, render};
    use crate::graph::{
        ColourState, Graph, Input, Node, NodeKind, Output, Rect, Referred, Uid, Value,
    };
    use crate::par::Threads;
    use crate::time::{Rational, Time};

    const CANVAS: Rect = Rect {
        x: 0,
        y: 0,
        width: 64,
        height: 48,
    };

    #[derive(Clone)]
    struct Layer {
        id: u128,
        rect: Rect,
        red: f32,
        alpha: f32,
        opacity: f32,
    }

    /// What the edits change: layers over a background, the first of them
    /// behind the blurred matte of a mark.
    #[derive(Clone)]
    struct Drawing {
        layers: Vec<Layer>,
        mark: Rect,
        sigma: f32,
    }

    fn node(uid: u128, kind: NodeKind, inputs: &[(&str, u128)]) -> Node {
        let inputs = inputs.iter().map(|(port, from)| Input {
            port: (*port).into(),
            from: Uid(*from),
        });
        Node {
            uid: Uid(uid),
            name: String::new(),
            kind: kind.into(),
            curves: Vec::new(),
            inputs: inputs.collect(),
        }
    }

    fn solid(rect: Rect, red: f32, alpha: f32) -> NodeKind {
        NodeKind::Solid(Solid {
            rect,
            rgb: [red, red * 0.5, 0.25],
            alpha,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        })
    }

    fn lay(opacity: f32) -> NodeKind {
        let (mode, space) = (BlendMode::Normal, GradeSpace::LinearWorking);
        NodeKind::Composite(Composite {
            blend: Blend { mode, space },
            opacity,
        })
    }

    fn graph(d: &Drawing) -> Graph {
        let mut nodes = vec![
            node(1, solid(CANVAS, 0.1, 1.0), &[]),
            node(2, solid(CANVAS, 0.0, 1.0), &[]),
            node(3, solid(d.mark, 0.9, 1.0), &[]),
            node(4, lay(1.0), &[("under", 2), ("over", 3)]),
            node(5, NodeKind::LumaToPlane(LumaToPlane {}), &[("image", 4)]),
            node(
                6,
                NodeKind::PlaneBlur(PlaneBlur { sigma: d.sigma }),
                &[("plane", 5)],
            ),
        ];
        let mut under = 1;
        for (k, l) in d.layers.iter().enumerate() {
            nodes.push(node(100 + l.id, solid(l.rect, l.red, l.alpha), &[]));
            let mut inputs = vec![("under", under), ("over", 100 + l.id)];
            if k == 0 {
                inputs.push(("mask", 6));
            }
            nodes.push(node(200 + l.id, lay(l.opacity), &inputs));
            under = 200 + l.id;
        }
        Graph {
            nodes,
            outputs: vec![Output {
                name: "out".into(),
                from: Uid(under),
            }],
        }
    }

    fn request(d: &Drawing, scale: Rational) -> RenderRequest {
        RenderRequest {
            graph: graph(d).into(),
            outputs: vec!["out".into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale,
            placement: Placement::Cpu,
            threads: Threads::Scoped(1),
            limits: None,
            cancel: None,
            cache: None,
            resources: Resources::empty(),
        }
    }

    /// Every canvas pixel as it shows: colour times alpha, and alpha.
    fn shown(d: &Drawing) -> Vec<[f32; 4]> {
        let report = render(request(d, Rational::raw(1, 1))).expect("renders");
        let Value::Image(img) = &report.outputs[0].1 else {
            panic!("a picture");
        };
        let rgb = img.rgb.cpu().expect("on the CPU");
        let alpha = img.alpha.as_ref().map(|a| a.cpu().expect("on the CPU"));
        let r = img.rect;
        (0..CANVAS.pixels())
            .map(|i| {
                let (x, y) = (i as i64 % 64, i as i64 / 64);
                if x < r.x || y < r.y || x >= r.right() || y >= r.bottom() {
                    return [0.0; 4];
                }
                let at = ((y - r.y) * i64::from(r.width) + x - r.x) as usize;
                let a = alpha.map_or(1.0, |a| a[at]);
                let c = |k| rgb[at * 3 + k] * a;
                [c(0), c(1), c(2), a]
            })
            .collect()
    }

    /// A number below `n` from a linear congruential generator.
    fn below(state: &mut u64, n: u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (*state >> 33) % n
    }

    fn small(state: &mut u64) -> Rect {
        Rect::new(
            below(state, 54) as i64,
            below(state, 40) as i64,
            3 + below(state, 7) as u32,
            3 + below(state, 5) as u32,
        )
    }

    /// Random edits, one after another: every pixel that shows differently
    /// after an edit lies in the rectangle, and the rectangle is mostly less
    /// than the canvas.
    #[test]
    fn the_changed_rectangle_holds_every_pixel_that_differs() {
        let mut state = 7;
        let mut drawing = Drawing {
            layers: (0..4)
                .map(|id| Layer {
                    id,
                    rect: small(&mut state),
                    red: 0.2 * (id + 1) as f32,
                    alpha: 0.75,
                    opacity: 0.9,
                })
                .collect(),
            mark: Rect::new(4, 4, 30, 24),
            sigma: 1.5,
        };
        let mut next_id = 4;
        let (mut parts, edits) = (0, 120);
        for edit in 0..edits {
            let mut after = drawing.clone();
            let k = below(&mut state, after.layers.len() as u64) as usize;
            match below(&mut state, 8) {
                0 => after.layers[k].rect = small(&mut state),
                1 => after.layers[k].red = below(&mut state, 10) as f32 / 10.0,
                2 => after.layers[k].alpha = below(&mut state, 3) as f32 / 2.0,
                3 => after.layers[k].opacity = below(&mut state, 5) as f32 / 4.0,
                4 => after.mark = small(&mut state),
                5 => after.sigma = below(&mut state, 4) as f32,
                6 if after.layers.len() > 2 => {
                    after.layers.remove(k);
                }
                _ => {
                    let layer = Layer {
                        id: next_id,
                        rect: small(&mut state),
                        red: 0.6,
                        alpha: 0.5,
                        opacity: 1.0,
                    };
                    next_id += 1;
                    after.layers.insert(k + 1, layer);
                }
            }
            let one = Rational::raw(1, 1);
            let rect =
                changed_rect(&request(&drawing, one), &request(&after, one)).expect("two drawings");
            let (old, new) = (shown(&drawing), shown(&after));
            for (i, (a, b)) in old.iter().zip(&new).enumerate() {
                let at = Rect::new(i as i64 % 64, i as i64 / 64, 1, 1);
                assert!(
                    a == b || rect.intersect(at) == at,
                    "edit {edit}: pixel {at:?} differs outside {rect:?}"
                );
            }
            parts += usize::from(rect.pixels() < CANVAS.pixels() / 2);
            drawing = after;
        }
        assert!(
            parts > edits / 2,
            "{parts} of {edits} under half the canvas"
        );
    }

    /// Nothing changed is nothing to draw; another scale is everything.
    #[test]
    fn the_same_drawing_changes_nowhere_and_another_scale_everywhere() {
        let drawing = Drawing {
            layers: vec![Layer {
                id: 0,
                rect: Rect::new(5, 5, 8, 8),
                red: 0.5,
                alpha: 1.0,
                opacity: 1.0,
            }],
            mark: Rect::new(0, 0, 20, 20),
            sigma: 1.0,
        };
        let (one, half) = (Rational::raw(1, 1), Rational::raw(1, 2));
        let same = changed_rect(&request(&drawing, one), &request(&drawing, one));
        assert!(same.expect("two drawings").is_empty());
        let other = changed_rect(&request(&drawing, one), &request(&drawing, half));
        assert_eq!(other.expect("two drawings").intersect(CANVAS), CANVAS);
    }
}
