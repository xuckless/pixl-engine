//! A layered [`Document`] as a [`Graph`]: every layer kind's content as nodes,
//! its styles, liquify and warp grid, transform (`Transform3` + `Place`),
//! mask, opacity and blend, composited bottom first. Groups: `Isolated` is a
//! `Subgraph` composited like any content, `PassThrough` is lowered inline.
//!
//! The canvas is always under the stack: a layer with nothing below it sits
//! on a transparent canvas, and a mask or an adjustment reads the backdrop
//! cut to the canvas, so their fractions are of the canvas. A pass-through
//! group's opacity and mask mix (premultiplied) its result with the backdrop
//! (`Mix`); layer styles grow the content's silhouette by their reach. A
//! field a layer's kind does not read is refused, never dropped.

use super::styles::{Laid, styles_to_nodes};
use super::{LowerBuilder, masks};
use crate::color::grade::Blend;
use crate::document::{
    Document, DocumentLayer, DocumentLayerKind as K, GradientStopPaint, GroupIsolation, LineJoin,
    TextAlign, TextFont, VectorPaint, VectorPath, VectorStroke as Stroke,
};
use crate::error::PixlError;
use crate::graph::nodes::composite::Composite;
use crate::graph::nodes::crop::Crop;
use crate::graph::nodes::document::{DOCUMENT_COLOUR, canvas_rect};
use crate::graph::nodes::document::{
    adjustment::Adjustment,
    erase_strokes::EraseStrokes,
    linear_gradient_fill::LinearGradientFill,
    liquify::{Liquify, path_box},
    mixer::Mixer,
    paint_strokes::PaintStrokes,
    path_literal::PathLiteral,
    pattern_paint::PatternPaint,
    raster_image::RasterImage,
    smudge::Smudge,
    vector_fill::VectorFill,
    vector_stroke::VectorStroke,
    warp_grid::WarpGrid,
};
use crate::graph::nodes::grade_ops::GradeOps;
use crate::graph::nodes::mix::Mix;
use crate::graph::nodes::place::Place;
use crate::graph::nodes::solid::Solid;
use crate::graph::nodes::subgraph::Subgraph;
use crate::graph::nodes::text::{
    glyph_outlines::GlyphOutlines,
    text_layout::{Frame, TextLayout},
    text_shape::TextShape,
};
use crate::graph::nodes::transform3::Transform3;
use crate::graph::{Graph, NodeKind, Rect, Uid};
use crate::limits::{Cap, Limits};
use crate::request::Resampler;
use crate::text::layout::{
    Alignment, BlockAlign, BoxHeight, LineHeight, Overflow, TabStops, TextBox,
};
use crate::text::shape::{Direction, Language, ScriptChoice, Span};

/// The document field a node path stands for: `layers/children[1]` is
/// `layers[1]`, a child of it `layers[1].kind.children[0]`.
pub(crate) fn field_of(path: &str) -> String {
    path.replacen("layers/children[", "layers[", 1)
        .replace("/children[", ".kind.children[")
        .replace('/', ".")
}

/// A transparent canvas-sized picture: a layer's backdrop when it has none.
pub(crate) fn blank(canvas: (u32, u32), path: &str, b: &mut LowerBuilder) -> Uid {
    let nothing = Solid {
        rect: Rect::new(0, 0, canvas.0, canvas.1),
        rgb: [0.0; 3],
        alpha: 0.0,
        colour: DOCUMENT_COLOUR,
    };
    b.add(
        &format!("{path}/blank"),
        NodeKind::Solid(nothing),
        &[],
        Vec::new(),
    )
}

/// `items` composited in order, normal blend, opacity 1.
fn stack(items: Vec<Uid>, path: &str, field: &str, b: &mut LowerBuilder) -> Result<Uid, PixlError> {
    let mut it = items.into_iter();
    let first = it
        .next()
        .ok_or_else(|| PixlError::invalid(field, "paints nothing: state a fill or a stroke"))?;
    Ok(it.enumerate().fold(first, |under, (i, over)| {
        b.add(
            &format!("{path}/stack[{i}]"),
            NodeKind::Composite(Composite {
                blend: Blend::NORMAL,
                opacity: 1.0,
            }),
            &[("under", under), ("over", over)],
            Vec::new(),
        )
    }))
}

fn geometry(path: &VectorPath, at: &str, b: &mut LowerBuilder) -> Uid {
    b.add(
        at,
        NodeKind::PathLiteral(PathLiteral { path: path.clone() }),
        &[],
        Vec::new(),
    )
}

fn fill_node(
    g: Uid,
    paint: &VectorPaint,
    canvas: (u32, u32),
    at: &str,
    b: &mut LowerBuilder,
) -> Uid {
    b.add(
        at,
        NodeKind::VectorFill(VectorFill {
            canvas: [canvas.0, canvas.1],
            paint: paint.clone(),
        }),
        &[("geometry", g)],
        Vec::new(),
    )
}

fn stroke_node(g: Uid, stroke: &Stroke, canvas: (u32, u32), at: &str, b: &mut LowerBuilder) -> Uid {
    b.add(
        at,
        NodeKind::VectorStroke(VectorStroke {
            canvas: [canvas.0, canvas.1],
            stroke: stroke.clone(),
        }),
        &[("geometry", g)],
        Vec::new(),
    )
}

/// Text as `TextShape → TextLayout → GlyphOutlines → VectorFill`. The
/// document's `Text` fields map as: `font` is the `TextFont::Resource` key
/// and its fallbacks, `text` and `size_px` into one span (direction
/// `FromText`, no features, axes, spacing or language), `at` / `frames` into
/// a point or a chain of boxes (overflow `Clip`, as the old layer clipped),
/// the frames' alignment into `align`, lines `Multiple(1.25)` tall (the old
/// stacking), tabs every four ems, `colour` into a solid fill. Returns the
/// fill and the glyph outlines it fills.
pub(crate) fn text_nodes(
    (span, colour): (Span, [f32; 3]),
    (frame, align, path): (Frame, Alignment, Option<Uid>),
    canvas: (u32, u32),
    at: &str,
    b: &mut LowerBuilder,
) -> (Uid, Uid) {
    let outline = text_outline(
        vec![span],
        (frame, align, path),
        LineHeight::Multiple(1.25),
        at,
        b,
    );
    let fill = fill_node(outline, &VectorPaint::Solid(colour), canvas, at, b);
    (fill, outline)
}

/// `span` laid out in `frame` with lines `line_height` tall, as a path.
pub(crate) fn text_outline(
    spans: Vec<Span>,
    (frame, align, path): (Frame, Alignment, Option<Uid>),
    line_height: LineHeight,
    at: &str,
    b: &mut LowerBuilder,
) -> Uid {
    let size_px = spans.first().map_or(0.0, |s| s.size_px);
    let shape = add_image(
        b,
        &format!("{at}/shape"),
        NodeKind::TextShape(TextShape {
            direction: Direction::FromText,
            spans,
        }),
        &[],
    );
    let mut inputs = vec![("glyphs", shape)];
    inputs.extend(path.map(|p| ("path", p)));
    let laid = add_image(
        b,
        &format!("{at}/layout"),
        NodeKind::TextLayout(TextLayout {
            frame,
            align,
            block_align: BlockAlign::Start,
            line_height,
            paragraph_spacing: 0.0,
            first_line_indent: 0.0,
            tabs: TabStops {
                stops: Vec::new(),
                interval: 4.0 * size_px,
            },
            overflow: Overflow::Clip,
        }),
        &inputs,
    );
    add_image(
        b,
        &format!("{at}/outline"),
        NodeKind::GlyphOutlines(GlyphOutlines {}),
        &[("glyphs", laid)],
    )
}

/// `text` at `size_px` in `font`, with nothing else asked of it.
pub(crate) fn plain_span(text: &str, size_px: f32, font: (&str, &[String])) -> Span {
    Span {
        text: text.to_string(),
        font: font.0.to_string(),
        fallback_fonts: font.1.to_vec(),
        size_px,
        features: Vec::new(),
        variations: Vec::new(),
        language: Language::Unspecified,
        script: ScriptChoice::FromText,
        letter_spacing: 0.0,
        word_spacing: 0.0,
    }
}

/// The span a document layer's text is.
pub(crate) fn layer_span(text: &str, size_px: f32, font: &TextFont) -> Span {
    let TextFont::Resource {
        key,
        fallback_fonts,
    } = font;
    plain_span(text, size_px, (key, fallback_fonts))
}

fn add_image<T: Into<NodeKind>>(
    b: &mut LowerBuilder,
    at: &str,
    kind: T,
    inputs: &[(&str, Uid)],
) -> Uid {
    b.add(at, kind.into(), inputs, Vec::new())
}

/// The layer kind's own picture, the kernel its sampling uses and the
/// rectangle it covers (the picture's own for an image, else the canvas),
/// and for text the node of its glyph outlines. `backdrop` is read by the
/// kinds that read it (Smudge, Mixer).
fn kind_content(
    layer: &DocumentLayer,
    canvas: (u32, u32),
    backdrop: Option<Uid>,
    path: &str,
    limits: Option<&Limits>,
    b: &mut LowerBuilder,
) -> Result<(Uid, Resampler, Rect, Option<Uid>), PixlError> {
    let c = [canvas.0, canvas.1];
    let at = format!("{path}/content");
    let field = format!("{}.kind", field_of(path));
    let mut kernel = Resampler::Bilinear;
    let mut covers = canvas_rect(c);
    let mut letters = None;
    let uid = match &layer.kind {
        K::Image { source, resampler }
        | K::SmartImage {
            source, resampler, ..
        } => {
            kernel = *resampler;
            let (img, _) = crate::color::mask_run::read_raster_image(
                source,
                &format!("{field}.source"),
                Cap::new(limits, &format!("{field}.source")),
            )?;
            covers = Rect::new(0, 0, img.width, img.height);
            let raster = add_image(
                b,
                &at,
                NodeKind::RasterImage(RasterImage {
                    source: source.clone(),
                    size: [img.width, img.height],
                }),
                &[],
            );
            if let K::SmartImage { filters, .. } = &layer.kind {
                filters.iter().enumerate().fold(raster, |from, (i, s)| {
                    add_image(
                        b,
                        &format!("{at}/filters[{i}]"),
                        NodeKind::GradeOps(GradeOps {
                            space: s.space.clone(),
                            ops: s.ops.clone(),
                        }),
                        &[("image", from)],
                    )
                })
            } else {
                raster
            }
        }
        K::Solid { colour } => add_image(
            b,
            &at,
            NodeKind::Solid(Solid {
                rect: canvas_rect(c),
                rgb: *colour,
                alpha: 1.0,
                colour: DOCUMENT_COLOUR,
            }),
            &[],
        ),
        K::Gradient {
            from,
            to,
            start,
            end,
        } => add_image(
            b,
            &at,
            NodeKind::LinearGradientFill(LinearGradientFill {
                canvas: c,
                stops: vec![
                    GradientStopPaint {
                        position: 0.0,
                        colour: *from,
                    },
                    GradientStopPaint {
                        position: 1.0,
                        colour: *to,
                    },
                ],
                start: *start,
                end: *end,
            }),
            &[],
        ),
        K::Vector {
            path: p,
            fill,
            stroke,
        } => {
            let g = geometry(p, &format!("{at}/path"), b);
            let mut items = Vec::new();
            if let Some(f) = fill {
                items.push(fill_node(g, f, canvas, &format!("{at}/fill"), b));
            }
            if let Some(s) = stroke {
                items.push(stroke_node(g, s, canvas, &format!("{at}/stroke"), b));
            }
            stack(items, &at, &field, b)?
        }
        K::VectorStack {
            path: p,
            fills,
            strokes,
        } => {
            let g = geometry(p, &format!("{at}/path"), b);
            let mut items = Vec::new();
            for (i, f) in fills.iter().enumerate() {
                items.push(fill_node(g, f, canvas, &format!("{at}/fills[{i}]"), b));
            }
            for (i, s) in strokes.iter().enumerate() {
                items.push(stroke_node(g, s, canvas, &format!("{at}/strokes[{i}]"), b));
            }
            stack(items, &at, &field, b)?
        }
        K::Text {
            text,
            at: pos,
            size_px,
            colour,
            font,
            frames,
        } => {
            let align = match frames.first().map(|f| f.align) {
                None | Some(TextAlign::Left) => Alignment::Start,
                Some(TextAlign::Centre) => Alignment::Centre,
                Some(TextAlign::Right) => Alignment::End,
            };
            if let Some(i) = frames.iter().position(|f| f.align != frames[0].align) {
                return Err(PixlError::invalid(
                    &format!("{field}.frames[{i}].align"),
                    "TextLayout has one alignment for the whole chain; state the same on every frame",
                ));
            }
            if frames
                .first()
                .is_some_and(|f| *pos != [f.rect[0], f.rect[1]])
            {
                return Err(PixlError::invalid(
                    &format!("{field}.at"),
                    "a framed text starts at its first frame: state that frame's origin",
                ));
            }
            let frame = if frames.is_empty() {
                Frame::Point { origin: *pos }
            } else {
                Frame::Chain {
                    boxes: frames
                        .iter()
                        .map(|f| TextBox {
                            origin: [f.rect[0], f.rect[1]],
                            width: f.rect[2],
                            height: BoxHeight::Fixed(f.rect[3]),
                        })
                        .collect(),
                }
            };
            let (fill, outlines) = text_nodes(
                (layer_span(text, *size_px, font), *colour),
                (frame, align, None),
                canvas,
                &at,
                b,
            );
            letters = Some(outlines);
            fill
        }
        K::TextOnPath {
            text,
            path: p,
            size_px,
            colour,
            font,
            start_offset,
        } => {
            let line = geometry(p, &format!("{at}/path"), b);
            let (fill, outlines) = text_nodes(
                (layer_span(text, *size_px, font), *colour),
                (
                    Frame::Path {
                        start_offset: *start_offset,
                    },
                    Alignment::Start,
                    Some(line),
                ),
                canvas,
                &at,
                b,
            );
            letters = Some(outlines);
            fill
        }
        K::Paint {
            colour,
            strokes,
            pen,
            dynamics,
            tip,
        } => add_image(
            b,
            &at,
            NodeKind::PaintStrokes(PaintStrokes {
                canvas: c,
                colour: *colour,
                strokes: strokes.clone(),
                pen: pen.clone(),
                dynamics: *dynamics,
                tip: tip.clone(),
            }),
            &[],
        ),
        K::PatternPaint {
            source,
            strokes,
            scale,
        } => add_image(
            b,
            &at,
            NodeKind::PatternPaint(PatternPaint {
                canvas: c,
                source: source.clone(),
                strokes: strokes.clone(),
                scale: *scale,
            }),
            &[],
        ),
        K::Smudge { strokes, strength } => {
            let back = backdrop_or_blank(backdrop, canvas, path, b);
            add_image(
                b,
                &at,
                NodeKind::Smudge(Smudge {
                    canvas: c,
                    strokes: strokes.clone(),
                    strength: *strength,
                }),
                &[("backdrop", back)],
            )
        }
        K::Mixer {
            colour,
            strokes,
            mix_strength,
        } => {
            let back = backdrop_or_blank(backdrop, canvas, path, b);
            add_image(
                b,
                &at,
                NodeKind::Mixer(Mixer {
                    canvas: c,
                    colour: *colour,
                    strokes: strokes.clone(),
                    mix_strength: *mix_strength,
                }),
                &[("backdrop", back)],
            )
        }
        K::Group { children, .. } => {
            let mut inner = LowerBuilder::new(Uid::derive(b.namespace(), &format!("{path}/group")));
            let last = chain_inline(
                children,
                canvas,
                None,
                &format!("{path}.kind"),
                limits,
                &mut inner,
            )?;
            let graph = inner.finish(&[("picture", last)]);
            add_image(
                b,
                &at,
                NodeKind::Subgraph(Subgraph {
                    graph: Box::new(graph),
                    output: "picture".to_string(),
                }),
                &[],
            )
        }
        K::Erase { .. } | K::Adjustment { .. } => {
            return Err(PixlError::invariant(
                &field,
                "this kind reads the backdrop, it makes no content",
            ));
        }
    };
    Ok((uid, kernel, covers, letters))
}

fn backdrop_or_blank(
    backdrop: Option<Uid>,
    canvas: (u32, u32),
    path: &str,
    b: &mut LowerBuilder,
) -> Uid {
    backdrop.unwrap_or_else(|| blank(canvas, path, b))
}

/// The layer's own picture: content, styles, then liquify and the warp grid
/// (layer space, before the transform). A layer that only rewrites the
/// backdrop (Erase, Adjustment) has none and is an error. The mask, opacity,
/// blend and `Place` are not applied here.
pub(crate) fn layer_content_to_nodes(
    layer: &DocumentLayer,
    canvas: (u32, u32),
    backdrop: Option<Uid>,
    path: &str,
    limits: Option<&Limits>,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let (c, _) = content_and_kernel(layer, canvas, backdrop, path, limits, b)?;
    Ok(c)
}

/// The box a vector layer's picture lies in, on the canvas: its knots and
/// handles grown by its widest stroke (a mitre's tip included), a pixel at
/// least. An inverted path covers the canvas. `None` for a kind that states no
/// path.
fn shape_box(kind: &K, canvas: (u32, u32)) -> Option<Rect> {
    let (path, strokes) = match kind {
        K::Vector { path, stroke, .. } => (path, stroke.as_slice()),
        K::VectorStack { path, strokes, .. } => (path, strokes.as_slice()),
        K::Image { .. }
        | K::SmartImage { .. }
        | K::Solid { .. }
        | K::Gradient { .. }
        | K::Text { .. }
        | K::TextOnPath { .. }
        | K::Paint { .. }
        | K::PatternPaint { .. }
        | K::Smudge { .. }
        | K::Mixer { .. }
        | K::Erase { .. }
        | K::Adjustment { .. }
        | K::Group { .. } => return None,
    };
    let whole = canvas_rect([canvas.0, canvas.1]);
    if path.inverted {
        return Some(whole);
    }
    let grow = strokes
        .iter()
        .map(|s| {
            let points = s.width_profile.iter().flat_map(|p| &p.points);
            let widest = points
                .map(|(_, by)| f64::from(*by))
                .reduce(f64::max)
                .unwrap_or(1.0);
            let tip = match s.join {
                LineJoin::Miter => (f64::from(s.miter_limit) / 2.0).max(1.0),
                LineJoin::Round | LineJoin::Bevel => 1.0,
            };
            f64::from(s.width) * widest * tip + 1.0
        })
        .fold(1.0, f64::max);
    Some(path_box(path, grow).intersect(whole))
}

fn content_and_kernel(
    layer: &DocumentLayer,
    canvas: (u32, u32),
    backdrop: Option<Uid>,
    path: &str,
    limits: Option<&Limits>,
    b: &mut LowerBuilder,
) -> Result<(Uid, Resampler), PixlError> {
    let (mut content, kernel, mut covers, letters) =
        kind_content(layer, canvas, backdrop, path, limits, b)?;
    // A warp and a push span the shape, so the shape is cut to its own box.
    // Text is shaped only at evaluation: they are handed its outlines.
    if (layer.transform.warp.is_some() || !layer.liquify.is_empty())
        && let Some(shape) = shape_box(&layer.kind, canvas)
    {
        covers = shape;
        content = add_image(
            b,
            &format!("{path}/box"),
            NodeKind::Crop(Crop { rect: shape }),
            &[("image", content)],
        );
    }
    let styles: Vec<Laid> = layer.styles.iter().map(Laid::whole).collect();
    let (mut out, styled) = styles_to_nodes(
        &styles,
        1.0,
        (content, covers),
        canvas,
        &format!("{path}/styles"),
        b,
    )?;
    // The tints are painted on the canvas: a warp and a push span only what
    // the styles reach.
    if (layer.transform.warp.is_some() || !layer.liquify.is_empty()) && !layer.styles.is_empty() {
        out = add_image(
            b,
            &format!("{path}/styled"),
            NodeKind::Crop(Crop { rect: styled }),
            &[("image", out)],
        );
    }
    let outlines = letters.map(|u| ("box", u));
    let warped = |picture: Uid| -> Vec<(&'static str, Uid)> {
        [("image", picture)].into_iter().chain(outlines).collect()
    };
    if let Some(grid) = &layer.transform.warp {
        out = add_image(
            b,
            &format!("{path}/warp"),
            NodeKind::WarpGrid(WarpGrid {
                grid: grid.clone(),
                resampler: kernel,
            }),
            &warped(out),
        );
    }
    if !layer.liquify.is_empty() {
        out = add_image(
            b,
            &format!("{path}/liquify"),
            NodeKind::Liquify(Liquify {
                strokes: layer.liquify.clone(),
                resampler: kernel,
            }),
            &warped(out),
        );
    }
    Ok((out, kernel))
}

/// The layer's mask plane, evaluated on `source`, the canvas (the mask's
/// frame): the backdrop cut to it where the mask reads pixels.
fn mask_plane(
    layer: &DocumentLayer,
    source: Uid,
    path: &str,
    b: &mut LowerBuilder,
) -> Result<Option<Uid>, PixlError> {
    let Some(mask) = &layer.mask else {
        return Ok(None);
    };
    let ns = Uid::derive(b.namespace(), &format!("{path}/mask"));
    masks::mask_to_nodes(mask, ns, source, b.nodes_mut()).map(Some)
}

/// Refuse what the layer's kind does not read: a blend or styles where it
/// makes no picture of its own, a transform or a liquify where it works on
/// the backdrop itself.
fn refuse_unread(layer: &DocumentLayer, field: &str) -> Result<(), PixlError> {
    let (blend, styles) = match &layer.kind {
        K::Erase { .. } => (false, false),
        K::Adjustment { .. } => (true, false),
        K::Group {
            isolation: GroupIsolation::PassThrough,
            ..
        } => (false, false),
        K::Smudge { .. } | K::Mixer { .. } => (true, true),
        K::Image { .. }
        | K::SmartImage { .. }
        | K::Solid { .. }
        | K::Gradient { .. }
        | K::Vector { .. }
        | K::VectorStack { .. }
        | K::Text { .. }
        | K::TextOnPath { .. }
        | K::Paint { .. }
        | K::PatternPaint { .. }
        | K::Group {
            isolation: GroupIsolation::Isolated,
            ..
        } => return Ok(()),
    };
    let t = &layer.transform;
    let moved = t.scale != [1.0, 1.0]
        || t.rotation_degrees != 0.0
        || t.offset != [0.0, 0.0]
        || t.warp.is_some();
    for (name, unread) in [
        (
            "blend.mode",
            !blend && layer.blend.mode != Blend::NORMAL.mode,
        ),
        ("transform", moved),
        ("styles", !styles && !layer.styles.is_empty()),
        ("liquify", !layer.liquify.is_empty()),
    ] {
        if unread {
            return Err(PixlError::invalid(
                &format!("{field}.{name}"),
                "this kind works on the backdrop and does not read it: state it at identity",
            ));
        }
    }
    Ok(())
}

/// One layer composited over `backdrop` (none: nothing under it); returns the
/// node whose output is the picture after this layer. `path` is the field
/// path (`layers[3]`) ids and refusals are named by.
pub fn layer_to_nodes(
    layer: &DocumentLayer,
    canvas: (u32, u32),
    backdrop: Option<Uid>,
    path: &str,
    limits: Option<&Limits>,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let field = field_of(path);
    if !(0.0..=1.0).contains(&layer.opacity) {
        return Err(PixlError::invalid(
            &format!("{field}.opacity"),
            "must be in 0..=1",
        ));
    }
    let pass_through = matches!(
        &layer.kind,
        K::Group {
            isolation: GroupIsolation::PassThrough,
            ..
        }
    );
    if !layer.enabled || (layer.opacity <= 0.0 && !pass_through) {
        return Ok(backdrop_or_blank(backdrop, canvas, path, b));
    }
    refuse_unread(layer, &field)?;
    let back = backdrop_or_blank(backdrop, canvas, path, b);
    let backdrop = Some(back);
    let keyed = layer
        .mask
        .as_ref()
        .is_some_and(crate::color::mask::Mask::keys_pixels);
    let frame = if keyed || matches!(layer.kind, K::Adjustment { .. }) {
        add_image(
            b,
            &format!("{path}/frame"),
            NodeKind::Crop(Crop {
                rect: canvas_rect([canvas.0, canvas.1]),
            }),
            &[("image", back)],
        )
    } else {
        back
    };
    // A mask that is shapes alone stands on the canvas, not on the backdrop: it
    // is the same plane whatever changes below.
    let stands_on = match layer.mask.is_some() && !keyed {
        true => blank(canvas, &format!("{path}/mask"), b),
        false => frame,
    };
    let mask = mask_plane(layer, stands_on, path, b)?;
    let masked = |plane: Option<Uid>| -> Vec<(&'static str, Uid)> {
        plane.map(|m| ("mask", m)).into_iter().collect()
    };
    match &layer.kind {
        K::Adjustment { layer: gl } => {
            let mut inputs = vec![("backdrop", frame)];
            inputs.extend(masked(mask));
            return Ok(add_image(
                b,
                &format!("{path}/adjustment"),
                NodeKind::Adjustment(Adjustment {
                    layer: gl.clone(),
                    opacity: layer.opacity,
                    blend: layer.blend.clone(),
                }),
                &inputs,
            ));
        }
        K::Erase { strokes } => {
            let mut inputs = vec![("backdrop", back)];
            inputs.extend(masked(mask));
            return Ok(add_image(
                b,
                &format!("{path}/erase"),
                NodeKind::EraseStrokes(EraseStrokes {
                    canvas: [canvas.0, canvas.1],
                    strokes: strokes.clone(),
                    opacity: layer.opacity,
                }),
                &inputs,
            ));
        }
        K::Group {
            isolation: GroupIsolation::PassThrough,
            children,
        } => {
            let inner = chain_inline(children, canvas, backdrop, path, limits, b)?;
            if layer.opacity >= 1.0 && mask.is_none() {
                return Ok(inner);
            }
            let mut inputs = vec![("under", back), ("over", inner)];
            inputs.extend(masked(mask));
            return Ok(add_image(
                b,
                &format!("{path}/mix"),
                NodeKind::Mix(Mix {
                    opacity: layer.opacity,
                }),
                &inputs,
            ));
        }
        K::Image { .. }
        | K::SmartImage { .. }
        | K::Solid { .. }
        | K::Gradient { .. }
        | K::Vector { .. }
        | K::VectorStack { .. }
        | K::Text { .. }
        | K::TextOnPath { .. }
        | K::Paint { .. }
        | K::Smudge { .. }
        | K::Mixer { .. }
        | K::PatternPaint { .. }
        | K::Group {
            isolation: GroupIsolation::Isolated,
            ..
        } => {}
    }
    let (picture, kernel) = content_and_kernel(layer, canvas, backdrop, path, limits, b)?;
    place_and_composite(
        picture,
        kernel,
        (&layer.transform, &layer.blend, layer.opacity),
        mask,
        backdrop,
        path,
        canvas,
        b,
    )
}

/// `picture` (a layer's own content) moved by `transform` (`Transform3` +
/// `Place` with `kernel`, nothing when it is the identity) and composited
/// over `backdrop` with `blend`, `opacity` and the optional `mask` plane.
/// The shared tail of every layer; the SVG importer calls it for text.
#[expect(clippy::too_many_arguments)]
pub(crate) fn place_and_composite(
    mut picture: Uid,
    kernel: Resampler,
    (t, blend, opacity): (&crate::document::LayerTransform, &Blend, f32),
    mask: Option<Uid>,
    backdrop: Option<Uid>,
    path: &str,
    _canvas: (u32, u32),
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let masked = |plane: Option<Uid>| -> Vec<(&'static str, Uid)> {
        plane.map(|m| ("mask", m)).into_iter().collect()
    };
    if t.scale != [1.0, 1.0] || t.rotation_degrees != 0.0 || t.offset != [0.0, 0.0] {
        if t.scale.iter().any(|&s| s == 0.0 || !s.is_finite()) {
            return Err(PixlError::invalid(
                &format!("{path}.transform.scale"),
                "must be finite and not 0",
            ));
        }
        let [sx, sy] = t.scale.map(f64::from);
        let [ax, ay] = t.anchor.map(f64::from);
        // doc = R (S p − a) + a + offset  =  T(a + offset) R S T(−a / S).
        let m = add_image(
            b,
            &format!("{path}/transform"),
            NodeKind::Transform3(Transform3 {
                translate: [
                    ax + f64::from(t.offset[0]),
                    ay + f64::from(t.offset[1]),
                    0.0,
                ],
                rotate: [0.0, 0.0, f64::from(t.rotation_degrees)],
                scale: [sx, sy, 1.0],
                anchor: [ax / sx, ay / sy, 0.0],
            }),
            &[],
        );
        picture = add_image(
            b,
            &format!("{path}/place"),
            NodeKind::Place(Place { resampler: kernel }),
            &[("image", picture), ("transform", m)],
        );
    }
    let mut inputs = vec![("over", picture)];
    inputs.extend(backdrop.map(|u| ("under", u)));
    inputs.extend(masked(mask));
    Ok(b.add(
        &format!("{path}/composite"),
        NodeKind::Composite(Composite {
            blend: blend.clone(),
            opacity,
        }),
        &inputs,
        Vec::new(),
    ))
}

/// A pass-through group's children, composited over `backdrop` in the same
/// builder; returns the last picture.
fn chain_inline(
    children: &[DocumentLayer],
    canvas: (u32, u32),
    backdrop: Option<Uid>,
    path: &str,
    limits: Option<&Limits>,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    if children.is_empty() {
        return Err(PixlError::invalid(
            &format!("{path}.kind.children"),
            "a group with no children paints nothing",
        ));
    }
    let mut at = backdrop;
    for (i, l) in children.iter().enumerate() {
        at = Some(layer_to_nodes(
            l,
            canvas,
            at,
            &format!("{path}/children[{i}]"),
            limits,
            b,
        )?);
    }
    at.ok_or_else(|| PixlError::invariant(path, "no picture"))
}

/// The whole document: its layers composited bottom first, cropped to the
/// canvas, one output named `picture`. Ids are derived from `namespace`.
/// `limits` caps each image layer's source read, refused by that layer's
/// `layers[i].kind.source` field (`None`: the caller stated no cap).
pub fn graph_from_document(
    document: &Document,
    namespace: Uid,
    limits: Option<&Limits>,
) -> Result<Graph, PixlError> {
    let canvas = (document.width, document.height);
    if canvas.0 == 0 || canvas.1 == 0 {
        return Err(PixlError::invalid(
            "width",
            "the canvas must be at least 1 x 1",
        ));
    }
    let mut b = LowerBuilder::new(namespace);
    let last = chain_inline(&document.layers, canvas, None, "layers", limits, &mut b)?;
    let crop = b.add(
        "crop",
        NodeKind::Crop(Crop {
            rect: canvas_rect([canvas.0, canvas.1]),
        }),
        &[("image", last)],
        Vec::new(),
    );
    Ok(b.finish(&[("picture", crop)]))
}

/// Canvas expansion's margin mask (1 in the new margins, 0 inside the old
/// picture; `crate::expand::margin_mask`) as plane nodes over `source` (the
/// expanded picture): the returned node makes the Coverage plane an
/// inpainting or fill step reads. Pair with `Crop`/`Place` nodes for the
/// expansion itself.
pub fn margin_mask_nodes(
    old_size: (u32, u32),
    margins: crate::expand::Margins,
    namespace: Uid,
    source: Uid,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let mask = crate::expand::margin_mask(old_size.0, old_size.1, margins);
    masks::mask_to_nodes(&mask, namespace, source, b.nodes_mut())
}
