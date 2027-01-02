//! Layer styles as a small node group: the content's alpha silhouette, shaped
//! by plane nodes, painted by `PaintFill` and composited in the
//! document's stated order (under styles, the content, over styles).

use super::LowerBuilder;
use super::document::field_of;
use crate::color::grade::Blend;
use crate::color::mask::MaskMode;
use crate::document::{LayerStyle, StrokeAlign, VectorPaint};
use crate::error::PixlError;
use crate::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use crate::graph::nodes::composite::Composite;
use crate::graph::nodes::document::DOCUMENT_COLOUR;
use crate::graph::nodes::document::paint_fill::PaintFill;
use crate::graph::nodes::document::plane_bevel::{BevelSide, PlaneBevel};
use crate::graph::nodes::document::plane_blur::{MAX_SIGMA, PlaneBlur};
use crate::graph::nodes::document::plane_offset::PlaneOffset;
use crate::graph::nodes::document::plane_stroke_band::PlaneStrokeBand;
use crate::graph::nodes::planes::plane_combine::PlaneCombine;
use crate::graph::nodes::planes::plane_invert::PlaneInvert;
use crate::graph::nodes::solid::Solid;
use crate::graph::{NodeKind, Rect, Uid};

/// The widest stroke band, pixels: it grows the silhouette by its width.
const MAX_STROKE_WIDTH: f32 = 1000.0;
/// The furthest a shadow is offset on each axis, pixels: the painted picture
/// spans the canvas and the offset silhouette, so an unbounded offset is an
/// unbounded allocation. Far past a drop shadow's distance on a real file.
const MAX_SHADOW_OFFSET: f32 = 4096.0;

/// `under` with `over` normal-composited at `opacity`, `mask` optional.
fn over(
    b: &mut LowerBuilder,
    path: &str,
    under: Option<Uid>,
    over: Uid,
    mask: Option<Uid>,
    opacity: f32,
) -> Uid {
    let inputs: Vec<(&str, Uid)> = under
        .map(|u| ("under", u))
        .into_iter()
        .chain([("over", over)])
        .chain(mask.map(|m| ("mask", m)))
        .collect();
    b.add(
        path,
        NodeKind::Composite(Composite {
            blend: Blend::NORMAL,
            opacity,
        }),
        &inputs,
        Vec::new(),
    )
}

/// A flat `colour` painted through `plane` at `opacity` over `under`.
fn tint(
    b: &mut LowerBuilder,
    path: &str,
    canvas: (u32, u32),
    under: Option<Uid>,
    colour: [f32; 3],
    plane: Uid,
    opacity: f32,
) -> Uid {
    let fill = painted(
        b,
        &format!("{path}/colour"),
        canvas,
        &VectorPaint::Solid(colour),
        plane,
    );
    over(b, path, under, fill, None, opacity)
}

/// `paint` through the `coverage` plane, on the canvas and wherever the plane
/// reaches past it.
fn painted(
    b: &mut LowerBuilder,
    path: &str,
    canvas: (u32, u32),
    paint: &VectorPaint,
    coverage: Uid,
) -> Uid {
    b.add(
        path,
        NodeKind::PaintFill(PaintFill {
            canvas: [canvas.0, canvas.1],
            paint: paint.clone(),
        }),
        &[("coverage", coverage)],
        Vec::new(),
    )
}

fn plane<K: Into<NodeKind>>(
    b: &mut LowerBuilder,
    path: &str,
    kind: K,
    inputs: &[(&str, Uid)],
) -> Uid {
    b.add(path, kind.into(), inputs, Vec::new())
}

/// A band of `paint` against `sil`'s edge, over `under` at `opacity`.
#[expect(clippy::too_many_arguments)]
fn band(
    b: &mut LowerBuilder,
    path: &str,
    canvas: (u32, u32),
    under: Option<Uid>,
    sil: Uid,
    width: f32,
    align: StrokeAlign,
    paint: &VectorPaint,
    opacity: f32,
) -> Uid {
    let cover = plane(
        b,
        &format!("{path}/band"),
        NodeKind::PlaneStrokeBand(PlaneStrokeBand { width, align }),
        &[("plane", sil)],
    );
    let fill = painted(b, &format!("{path}/paint"), canvas, paint, cover);
    over(b, path, under, fill, None, opacity)
}

/// How far past the content's rectangle `style` needs the silhouette to be
/// zeros (blur `⌈3σ⌉`, a band its width, a bevel's gradient one more), its
/// lengths refused by `field` outside their bounds.
pub(super) fn reach_of(style: &LayerStyle, field: &str) -> Result<usize, PixlError> {
    let length = |name: &str, v: f32, most: f32| {
        if (0.0..=most).contains(&v) {
            Ok(v)
        } else {
            Err(PixlError::invalid(
                &format!("{field}.{name}"),
                format!("must be in 0..={most}, got {v}"),
            ))
        }
    };
    let blur = |sigma: f32| (3.0 * f64::from(sigma)).ceil() as usize;
    Ok(match style {
        LayerStyle::DropShadow { radius, offset, .. } => {
            if !offset.iter().all(|v| v.abs() <= MAX_SHADOW_OFFSET) {
                return Err(PixlError::invalid(
                    &format!("{field}.offset"),
                    format!("must be within ±{MAX_SHADOW_OFFSET}"),
                ));
            }
            blur(length("radius", *radius, MAX_SIGMA)?)
        }
        LayerStyle::OuterGlow { radius, .. } => blur(length("radius", *radius, MAX_SIGMA)?),
        LayerStyle::InnerGlow { radius, .. } => {
            length("radius", *radius, MAX_SIGMA)?;
            0
        }
        LayerStyle::Stroke { width, .. } => {
            length("width", *width, MAX_STROKE_WIDTH)?.ceil() as usize + 1
        }
        LayerStyle::Bevel { size, .. } => blur(length("size", *size, MAX_SIGMA)?) + 1,
        LayerStyle::OverlayFill { .. } => 0,
    })
}

/// A style and how strongly its own paint is laid, where the style itself
/// states no opacity: a stroke's band and an overlay take the first, a bevel's
/// highlight and shadow both. A document's styles are laid whole.
pub(crate) struct Laid {
    pub style: LayerStyle,
    pub strength: [f32; 2],
}

impl Laid {
    pub(crate) fn whole(style: &LayerStyle) -> Laid {
        Laid {
            style: style.clone(),
            strength: [1.0; 2],
        }
    }
}

/// The styled picture of `content` (an Image node's output, covering
/// `covers`): under styles in listed order, the content, then over styles in
/// listed order (the document's stated order). `fill` is how strongly the
/// content itself is laid, its styles staying. `path` names the nodes. The
/// silhouette the styles are made from is the content's alpha with zeros as
/// far past `covers` as the widest style reaches, so a glow, band or shadow
/// paints outside a small picture. Returns the styled picture and the
/// rectangle its styles reach: `covers` grown by the widest's.
pub(crate) fn styles_to_nodes(
    styles: &[Laid],
    fill: f32,
    (content, covers): (Uid, Rect),
    canvas: (u32, u32),
    path: &str,
    b: &mut LowerBuilder,
) -> Result<(Uid, Rect), PixlError> {
    if styles.is_empty() {
        return Ok((content, covers));
    }
    let field = field_of(path);
    let mut reach = 0;
    for (j, laid) in styles.iter().enumerate() {
        reach = reach.max(reach_of(&laid.style, &format!("{field}[{j}]"))?);
    }
    let grown = if reach == 0 {
        content
    } else {
        let zeros = b.add(
            &format!("{path}/reach"),
            NodeKind::Solid(Solid {
                rect: covers.grow(reach),
                rgb: [0.0; 3],
                alpha: 0.0,
                colour: DOCUMENT_COLOUR,
            }),
            &[],
            Vec::new(),
        );
        over(b, &format!("{path}/grown"), Some(zeros), content, None, 1.0)
    };
    let sil = plane(
        b,
        &format!("{path}/silhouette"),
        NodeKind::AlphaToPlane(AlphaToPlane {}),
        &[("image", grown)],
    );
    let blurred = |b: &mut LowerBuilder, at: &str, sigma: f32| {
        plane(
            b,
            at,
            NodeKind::PlaneBlur(PlaneBlur { sigma }),
            &[("plane", sil)],
        )
    };
    let mut acc: Option<Uid> = None;
    for (j, Laid { style, strength }) in styles.iter().enumerate() {
        let at = format!("{path}/styles[{j}]");
        acc = match style {
            LayerStyle::DropShadow {
                colour,
                opacity,
                offset,
                radius,
            } => {
                let blur = blurred(b, &format!("{at}/blur"), *radius);
                let moved = plane(
                    b,
                    &format!("{at}/offset"),
                    NodeKind::PlaneOffset(PlaneOffset { offset: *offset }),
                    &[("plane", blur)],
                );
                Some(tint(b, &at, canvas, acc, *colour, moved, *opacity))
            }
            LayerStyle::OuterGlow {
                colour,
                opacity,
                radius,
            } => {
                let blur = blurred(b, &format!("{at}/blur"), *radius);
                Some(tint(b, &at, canvas, acc, *colour, blur, *opacity))
            }
            LayerStyle::Stroke {
                width,
                paint,
                align: StrokeAlign::Outside,
            } => Some(band(
                b,
                &at,
                canvas,
                acc,
                sil,
                *width,
                StrokeAlign::Outside,
                paint,
                strength[0],
            )),
            // Painted over the content after it, in the second pass.
            LayerStyle::InnerGlow { .. }
            | LayerStyle::Stroke {
                align: StrokeAlign::Inside | StrokeAlign::Centre,
                ..
            }
            | LayerStyle::Bevel { .. }
            | LayerStyle::OverlayFill { .. } => acc,
        };
    }
    let mut out = over(b, &format!("{path}/content"), acc, content, None, fill);
    for (j, Laid { style, strength }) in styles.iter().enumerate() {
        let at = format!("{path}/styles[{j}]");
        out = match style {
            LayerStyle::Stroke {
                width,
                paint,
                align,
            } if *align != StrokeAlign::Outside => {
                band(
                    b,
                    &at,
                    canvas,
                    Some(out),
                    sil,
                    *width,
                    *align,
                    paint,
                    strength[0],
                )
            }
            LayerStyle::InnerGlow {
                colour,
                opacity,
                radius,
            } => {
                if *radius <= 0.0 {
                    out
                } else {
                    let blur = blurred(b, &format!("{at}/blur"), *radius);
                    let inv = plane(
                        b,
                        &format!("{at}/invert"),
                        NodeKind::PlaneInvert(PlaneInvert {}),
                        &[("plane", blur)],
                    );
                    let glow = plane(
                        b,
                        &format!("{at}/glow"),
                        NodeKind::PlaneCombine(PlaneCombine {
                            mode: MaskMode::Intersect,
                        }),
                        &[("base", sil), ("layer", inv)],
                    );
                    tint(b, &at, canvas, Some(out), *colour, glow, *opacity)
                }
            }
            LayerStyle::Bevel {
                size,
                highlight,
                shadow,
                angle_degrees,
            } => {
                let blur = blurred(b, &format!("{at}/blur"), *size);
                let mut out = out;
                for (side, colour, name, opacity) in [
                    (BevelSide::Highlight, highlight, "highlight", strength[0]),
                    (BevelSide::Shadow, shadow, "shadow", strength[1]),
                ] {
                    let amount = plane(
                        b,
                        &format!("{at}/{name}/amount"),
                        NodeKind::PlaneBevel(PlaneBevel {
                            size: *size,
                            angle_degrees: *angle_degrees,
                            side,
                        }),
                        &[("plane", sil), ("blurred", blur)],
                    );
                    out = tint(
                        b,
                        &format!("{at}/{name}"),
                        canvas,
                        Some(out),
                        *colour,
                        amount,
                        opacity,
                    );
                }
                out
            }
            LayerStyle::OverlayFill { paint } => {
                let fill = painted(b, &format!("{at}/paint"), canvas, paint, sil);
                over(b, &at, Some(out), fill, None, strength[0])
            }
            LayerStyle::DropShadow { .. }
            | LayerStyle::OuterGlow { .. }
            | LayerStyle::Stroke { .. } => out,
        };
    }
    // A shadow is the silhouette moved.
    let near = covers.grow(reach);
    let styled = styles.iter().fold(near, |all, laid| match &laid.style {
        LayerStyle::DropShadow { offset, .. } => all.union(Rect::around(
            near.x as f64 + f64::from(offset[0]),
            near.y as f64 + f64::from(offset[1]),
            near.right() as f64 + f64::from(offset[0]),
            near.bottom() as f64 + f64::from(offset[1]),
        )),
        LayerStyle::OuterGlow { .. }
        | LayerStyle::InnerGlow { .. }
        | LayerStyle::Stroke { .. }
        | LayerStyle::Bevel { .. }
        | LayerStyle::OverlayFill { .. } => all,
    });
    Ok((out, styled))
}
