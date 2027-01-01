//! A whole [`Mask`] as nodes: the lowering of the mask model onto the
//! `planes` family. Each component is `shape → smooth → feather → refine →
//! contrast → shift → invert → opacity`, combined into the running plane by
//! its mode; the mask's `edge` then runs `grow → smooth → feather → refine →
//! contrast → shift` over the result and `invert` last. A step at its
//! identity emits no node.

use crate::color::grade::GradeSpace;
use crate::color::mask::{Feather, Mask, MaskShape, Refine};
use crate::error::PixlError;
use crate::graph::nodes::planes::{
    mask_bidirectional_gradient::MaskBidirectionalGradient, mask_depth_range::MaskDepthRange,
    mask_edges::MaskEdges, mask_linear_gradient::MaskLinearGradient, mask_polygon::MaskPolygon,
    mask_radial_gradient::MaskRadialGradient, mask_range::MaskRange, mask_raster::MaskRaster,
    mask_strokes::MaskStrokes, mask_wand::MaskWand, plane_combine::PlaneCombine,
    plane_contrast::PlaneContrast, plane_feather::PlaneFeather, plane_grow::PlaneGrow,
    plane_invert::PlaneInvert, plane_opacity::PlaneOpacity, plane_refine::PlaneRefine,
    plane_shift::PlaneShift, plane_smooth::PlaneSmooth,
};
use crate::graph::{Input, Node, NodeKind, Uid};

/// Appends nodes with ids derived from `namespace` and a path.
pub(crate) struct Builder<'a> {
    pub(crate) namespace: Uid,
    pub(crate) out: &'a mut Vec<Node>,
}

impl Builder<'_> {
    pub(crate) fn push(&mut self, path: String, kind: NodeKind, inputs: &[(&str, Uid)]) -> Uid {
        let uid = Uid::derive(self.namespace, &path);
        self.out.push(Node {
            uid,
            name: path,
            kind: kind.into(),
            curves: Vec::new(),
            inputs: inputs
                .iter()
                .map(|(port, from)| Input {
                    port: (*port).to_string(),
                    from: *from,
                })
                .collect(),
        });
        uid
    }
}

/// The edge controls, in their stated order, over `cur`: each step is a node
/// only when it is not at its identity. `scope` names the component (or the
/// whole mask) in the node ids.
struct Edge<'a> {
    grow: f32,
    smooth: f32,
    feather: Feather,
    refine: Option<Refine>,
    contrast: f32,
    shift: f32,
    space: Option<&'a GradeSpace>,
}

impl Edge<'_> {
    /// `head`: grow → smooth → feather → refine; then, with `tail`,
    /// contrast → shift (a component's order is the same one list).
    fn run(
        &self,
        b: &mut Builder,
        scope: &str,
        source: Uid,
        mut cur: Uid,
    ) -> Result<Uid, PixlError> {
        let refine = match (self.refine, self.space) {
            (Some(refine), Some(space)) => Some(NodeKind::PlaneRefine(PlaneRefine {
                refine,
                space: space.clone(),
            })),
            (Some(_), None) => {
                return Err(PixlError::invalid(
                    "mask.space",
                    "a refine reads the picture, so the mask must state the space to read it in",
                ));
            }
            (None, _) => None,
        };
        let steps = [
            (
                "grow",
                (self.grow != 0.0).then_some(NodeKind::PlaneGrow(PlaneGrow { grow: self.grow })),
            ),
            (
                "smooth",
                (self.smooth != 0.0).then_some(NodeKind::PlaneSmooth(PlaneSmooth {
                    smooth: self.smooth,
                })),
            ),
            (
                "feather",
                (self.feather.radius != 0.0).then_some(NodeKind::PlaneFeather(PlaneFeather {
                    feather: self.feather,
                })),
            ),
            ("refine", refine),
            (
                "contrast",
                (self.contrast != 0.0).then_some(NodeKind::PlaneContrast(PlaneContrast {
                    contrast: self.contrast,
                })),
            ),
            (
                "shift",
                (self.shift != 0.0)
                    .then_some(NodeKind::PlaneShift(PlaneShift { shift: self.shift })),
            ),
        ];
        for (name, kind) in steps {
            if let Some(kind) = kind {
                let image = [("image", source)];
                let wires: &[(&str, Uid)] = if name == "refine" { &image } else { &[] };
                let mut inputs = vec![("plane", cur)];
                inputs.extend_from_slice(wires);
                cur = b.push(format!("{scope}/{name}"), kind, &inputs);
            }
        }
        Ok(cur)
    }
}

/// The nodes of `mask` read against the picture `source` (an Image node,
/// whose extent is the mask's frame), appended to `out`; returns the uid of
/// the node whose output is the final coverage plane. Ids are
/// `Uid::derive(namespace, "mask/…")`, so a re-lowering mints the same ones.
/// The mask is validated as the mask model does (`Mask::validate`).
pub fn mask_to_nodes(
    mask: &Mask,
    namespace: Uid,
    source: Uid,
    out: &mut Vec<Node>,
) -> Result<Uid, PixlError> {
    mask.validate("mask", false)?;
    let mut b = Builder { namespace, out };
    let space = mask.space.as_ref();
    let need_space = || {
        space.cloned().ok_or_else(|| {
            PixlError::invalid("mask.space", "a keyed component needs the mask's space")
        })
    };
    let mut acc: Option<Uid> = None;
    for (i, c) in mask.components.iter().enumerate() {
        let scope = format!("mask/c{i}");
        let frame = [("frame", source)];
        let shape = format!("{scope}/shape");
        let mut cur = match &c.shape {
            MaskShape::Polygon(p) => b.push(
                shape,
                NodeKind::MaskPolygon(MaskPolygon { polygon: p.clone() }),
                &frame,
            ),
            MaskShape::Range(key) => b.push(
                shape,
                NodeKind::MaskRange(MaskRange {
                    key: *key,
                    space: need_space()?,
                }),
                &frame,
            ),
            MaskShape::Wand(key) => b.push(
                shape,
                NodeKind::MaskWand(MaskWand {
                    key: *key,
                    space: need_space()?,
                }),
                &frame,
            ),
            MaskShape::Edges(key) => b.push(
                shape,
                NodeKind::MaskEdges(MaskEdges {
                    key: *key,
                    space: need_space()?,
                }),
                &frame,
            ),
            MaskShape::Raster(r) => b.push(
                shape,
                NodeKind::MaskRaster(MaskRaster { raster: r.clone() }),
                &frame,
            ),
            MaskShape::LinearGradient(g) => b.push(
                shape,
                NodeKind::MaskLinearGradient(MaskLinearGradient { gradient: *g }),
                &frame,
            ),
            MaskShape::RadialGradient(g) => b.push(
                shape,
                NodeKind::MaskRadialGradient(MaskRadialGradient { gradient: *g }),
                &frame,
            ),
            MaskShape::BidirectionalGradient(g) => b.push(
                shape,
                NodeKind::MaskBidirectionalGradient(MaskBidirectionalGradient { gradient: *g }),
                &frame,
            ),
            MaskShape::Strokes(s) => b.push(
                shape,
                NodeKind::MaskStrokes(MaskStrokes { strokes: s.clone() }),
                &frame,
            ),
            // Keyed on the map's own pixels, then brought to the frame:
            // the node carries the whole shape and reads the map itself.
            MaskShape::DepthRange(d) => b.push(
                shape,
                NodeKind::MaskDepthRange(MaskDepthRange { depth: d.clone() }),
                &frame,
            ),
        };
        cur = Edge {
            grow: 0.0,
            smooth: c.smooth,
            feather: c.feather,
            refine: c.refine,
            contrast: c.contrast,
            shift: c.shift,
            space,
        }
        .run(&mut b, &scope, source, cur)?;
        if c.invert {
            cur = b.push(
                format!("{scope}/invert"),
                NodeKind::PlaneInvert(PlaneInvert {}),
                &[("plane", cur)],
            );
        }
        if c.opacity < 1.0 {
            cur = b.push(
                format!("{scope}/opacity"),
                NodeKind::PlaneOpacity(PlaneOpacity { opacity: c.opacity }),
                &[("plane", cur)],
            );
        }
        acc = Some(match acc {
            None => cur,
            Some(base) => b.push(
                format!("{scope}/combine"),
                NodeKind::PlaneCombine(PlaneCombine { mode: c.mode }),
                &[("base", base), ("layer", cur)],
            ),
        });
    }
    let mut cur = acc.ok_or_else(|| PixlError::invalid("mask.components", "no components"))?;
    if let Some(e) = &mask.edge {
        cur = Edge {
            grow: e.grow,
            smooth: e.smooth,
            feather: e.feather,
            refine: e.refine,
            contrast: e.contrast,
            shift: e.shift,
            space,
        }
        .run(&mut b, "mask/edge", source, cur)?;
    }
    if mask.invert {
        cur = b.push(
            "mask/invert".to_string(),
            NodeKind::PlaneInvert(PlaneInvert {}),
            &[("plane", cur)],
        );
    }
    Ok(cur)
}
