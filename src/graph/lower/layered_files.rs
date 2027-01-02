//! Layered files as graphs: a PSD/PSB (every layer with its blend, opacity,
//! mask and group), an animated GIF (a `Sequence` of its frames) and a
//! multipage TIFF (its pages as layers).
//!
//! Each lowering returns the [`Graph`], the decoded pictures its `Still`
//! nodes read (merge them into `Resources::stills`; keys are derived from
//! the lowering's namespace, so two files never collide), and `notes`: every
//! thing the file holds that the graph does not carry. Nothing is dropped
//! silently and nothing is flattened: the layers stay layers.
//!
//! **Colour.** A file's pixels enter through the caller's [`SourceColour`]
//! (`Embedded` refuses a file that states none; PIXL assumes no colour). A
//! picture is tagged with what was stated, then `Still` moves it into linear
//! PixlRGB.
//!
//! **PSD looks.** 8, 16 and 32-bit RGB and grey, and 8 and 16-bit CMYK and
//! Lab (converted to linear PixlRGB, CMYK through the file's CMYK profile or
//! the caller's); raster and vector masks with their density and feather, fill
//! opacity, Blend If, knockout, fill layers and the layer effects PIXL has
//! [styles](super::styles) for. Text and smart objects stay their pixels.
//!
//! **Blend space.** Photoshop defines its blend modes on encoded values. A
//! PSD layer's `Composite` carries `blend.space = Encoded { blend_space }`
//! (the caller states the space, normally the document's, sRGB when it
//! carries none), so the blend formula is evaluated on those numbers; the
//! alpha mixing around it is done in linear light, which differs a little
//! from Photoshop where alpha is partial.

use std::collections::HashMap;
use std::sync::Arc;

use super::LowerBuilder;
use super::psd_look::{Cover, PsdCx, alpha_of, fill_picture, intersect, mask_planes, range_planes};
use super::styles::styles_to_nodes;
use crate::color::grade::{Blend, GradeLayer, GradeSpace, GradeStage};
use crate::color::{ColourSpaceRef, RenderingIntent, cms};
use crate::decode::gif::decode_gif_frames;
use crate::decode::psd::{
    PsdAdjust, PsdAdjustment, PsdBlendIf, PsdEffect, PsdEntry, PsdGroupKind, PsdItem, PsdKnockout,
    PsdMasks, PsdPicture, decode_psd_layers,
};
use crate::decode::tiff::decode_tiff_pages;
use crate::error::PixlError;
use crate::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use crate::graph::nodes::comp::set_alpha::SetAlpha;
use crate::graph::nodes::composite::Composite;
use crate::graph::nodes::crop::Crop;
use crate::graph::nodes::document::adjustment::Adjustment;
use crate::graph::nodes::document::{DOCUMENT_COLOUR, canvas_rect};
use crate::graph::nodes::mix::Mix;
use crate::graph::nodes::pipeline::SourceColour;
use crate::graph::nodes::place::Place;
use crate::graph::nodes::solid::Solid;
use crate::graph::nodes::still::Still;
use crate::graph::nodes::subgraph::Subgraph;
use crate::graph::nodes::time::sequence::{EdgeTransition, Sequence, SequenceClip};
use crate::graph::nodes::transform3::Transform3;
use crate::graph::{Graph, NodeKind, Rect, Uid};
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::metadata::Meta;
use crate::request::Resampler;
use crate::time::Time;

/// A layered file as a graph. Render output `"image"` with `roi` = the
/// canvas (`(0, 0, width, height)`).
pub struct LayeredGraph {
    /// The graph, with one output `image`.
    pub graph: Graph,
    /// The pictures the graph's `Still` nodes read, by key.
    pub stills: HashMap<String, Arc<Image>>,
    /// What the file holds that the graph leaves out (hidden layers, empty
    /// layers, a group left open, a zero GIF delay read as the stated one).
    pub notes: Vec<String>,
}

/// An animated GIF as a graph: [`LayeredGraph`] plus how long it plays.
pub struct AnimatedGraph {
    /// The graph and its pictures.
    pub content: LayeredGraph,
    /// The sum of the frames' delays; render `"image"` at any time in
    /// `[0, duration)`.
    pub duration: Time,
}

/// Tag `image` with the colour the caller stated, so `Still` can read it.
/// `Embedded` keeps the file's own and refuses a file with none; HDR and
/// HLG are refused (a layered file is SDR).
pub(crate) fn tag(image: &mut Image, colour: &SourceColour, field: &str) -> Result<(), PixlError> {
    let resolved = colour.resolve(&image.meta, field)?;
    if resolved.is_hdr() {
        return Err(PixlError::unsupported(
            field,
            "a layered file is read as SDR; state an SDR space",
        ));
    }
    match colour {
        SourceColour::Embedded => Ok(()),
        SourceColour::Stated { .. } | SourceColour::Hlg { .. } => {
            // By its code where the space has one: a profile's move runs on the
            // CPU alone.
            image.meta.cicp = resolved.space.as_ref().and_then(|s| s.cicp());
            image.meta.icc = match (&resolved.icc, image.meta.cicp) {
                (Some(icc), _) => Some(icc.clone()),
                (None, Some(_)) => None,
                (None, None) => {
                    let grey = image.channels < 3;
                    Some(cms::icc_bytes(&cms::source_profile(&resolved, grey)?)?)
                }
            };
            Ok(())
        }
    }
}

/// A node's key in `Resources::stills`.
pub(super) fn still_key(namespace: Uid, path: &str) -> String {
    format!("{namespace}/{path}")
}

/// A `Still` of `image`, added to `stills`.
pub(crate) fn add_still(
    image: Image,
    path: &str,
    colour: &SourceColour,
    b: &mut LowerBuilder,
    stills: &mut HashMap<String, Arc<Image>>,
) -> Result<Uid, PixlError> {
    let mut image = image;
    tag(&mut image, colour, "colour")?;
    let key = still_key(b.namespace(), path);
    stills.insert(key.clone(), Arc::new(image));
    Ok(b.add(path, NodeKind::Still(Still { key }), &[], Vec::new()))
}

/// `picture` (at the canvas origin) moved to `(left, top)`.
fn placed(picture: Uid, left: i32, top: i32, path: &str, b: &mut LowerBuilder) -> Uid {
    let m = b.add(
        &format!("{path}/offset"),
        NodeKind::Transform3(Transform3 {
            translate: [f64::from(left), f64::from(top), 0.0],
            rotate: [0.0; 3],
            scale: [1.0; 3],
            anchor: [0.0; 3],
        }),
        &[],
        Vec::new(),
    );
    b.add(
        &format!("{path}/place"),
        NodeKind::Place(Place {
            resampler: Resampler::Nearest,
        }),
        &[("image", picture), ("transform", m)],
        Vec::new(),
    )
}

/// A transparent canvas-sized picture.
fn blank(canvas: [u32; 2], b: &mut LowerBuilder) -> Uid {
    b.add(
        "frame",
        NodeKind::Solid(Solid {
            rect: canvas_rect(canvas),
            rgb: [0.0; 3],
            alpha: 0.0,
            colour: DOCUMENT_COLOUR,
        }),
        &[],
        Vec::new(),
    )
}

/// `picture` over the transparent `frame`, so it covers the whole canvas.
fn padded(picture: Uid, frame: Uid, path: &str, b: &mut LowerBuilder) -> Uid {
    b.add(
        path,
        NodeKind::Composite(Composite {
            blend: Blend::NORMAL,
            opacity: 1.0,
        }),
        &[("under", frame), ("over", picture)],
        Vec::new(),
    )
}

// ── PSD / PSB ────────────────────────────────────────────────────────────────

/// The document's own encoded values.
fn encoded(cx: &PsdCx<'_>) -> GradeSpace {
    GradeSpace::Encoded {
        space: cx.blend_space.clone(),
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: false,
    }
}

fn blend_in(cx: &PsdCx<'_>, mode: crate::color::grade::BlendMode) -> Blend {
    Blend {
        mode,
        space: encoded(cx),
    }
}

pub(crate) fn no_meta() -> Meta {
    Meta {
        exif: None,
        icc: None,
        xmp: None,
        cicp: None,
        iptc: None,
        peak_nits: None,
        frame_average_nits: None,
        linear_hdr: false,
        chroma_siting: None,
        camera_planes: None,
    }
}

/// `over` composited on `under` with the item's blend, opacity and mask.
fn composite_item(
    over: Uid,
    under: Option<Uid>,
    blend: Blend,
    opacity: f32,
    mask: Option<Uid>,
    path: &str,
    b: &mut LowerBuilder,
) -> Uid {
    let mut inputs = vec![("over", over)];
    inputs.extend(under.map(|u| ("under", u)));
    inputs.extend(mask.map(|m| ("mask", m)));
    b.add(
        &format!("{path}/composite"),
        NodeKind::Composite(Composite { blend, opacity }),
        &inputs,
        Vec::new(),
    )
}

/// `from` mixed towards `to` by `amount` and the mask (premultiplied); a
/// grey `to` under a colour `from` becomes three equal channels.
fn mix(
    from: Uid,
    to: Uid,
    amount: f32,
    mask: Option<Uid>,
    path: &str,
    b: &mut LowerBuilder,
) -> Uid {
    let mut inputs = vec![("under", from), ("over", to)];
    inputs.extend(mask.map(|m| ("mask", m)));
    b.add(
        &format!("{path}/mix"),
        NodeKind::Mix(Mix { opacity: amount }),
        &inputs,
        Vec::new(),
    )
}

/// The one plane of all of a layer's masks.
fn masked(
    masks: PsdMasks,
    cx: &PsdCx<'_>,
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
) -> Result<Option<Uid>, PixlError> {
    let Cover {
        mut shaping,
        hiding,
    } = mask_planes(masks, cx, frame, path, b)?;
    shaping.extend(hiding);
    Ok(intersect(&shaping, path, b))
}

/// `picture` opaque, or with `plane` for its alpha.
fn with_alpha(picture: Uid, plane: Option<Uid>, path: &str, b: &mut LowerBuilder) -> Uid {
    let mut inputs = vec![("image", picture)];
    inputs.extend(plane.map(|p| ("plane", p)));
    b.add(path, NodeKind::SetAlpha(SetAlpha {}), &inputs, Vec::new())
}

/// `backdrop` as the adjustment layer leaves it.
fn psd_adjustment(
    a: PsdAdjustment,
    backdrop: Uid,
    cx: &PsdCx<'_>,
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let (space, ops) = match a.adjust {
        PsdAdjust::Encoded(ops) => (encoded(cx), ops),
        PsdAdjust::Light(ops) => (GradeSpace::LinearWorking, ops),
    };
    let mut inputs = vec![("backdrop", backdrop)];
    inputs.extend(masked(a.masks, cx, frame, path, b)?.map(|m| ("mask", m)));
    Ok(b.add(
        &format!("{path}/adjustment"),
        NodeKind::Adjustment(Adjustment {
            layer: GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage { space, ops }],
            },
            opacity: a.opacity,
            blend: blend_in(cx, a.blend),
        }),
        &inputs,
        Vec::new(),
    ))
}

/// `picture` with the `clipped` items on it: they are drawn on it made opaque,
/// as if it were all there is, and the whole takes its alpha back.
#[expect(clippy::too_many_arguments)]
fn psd_clipped(
    picture: Uid,
    clipped: Vec<PsdItem>,
    cx: &PsdCx<'_>,
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
    stills: &mut HashMap<String, Arc<Image>>,
    notes: &mut Vec<String>,
) -> Result<Uid, PixlError> {
    if clipped.is_empty() {
        return Ok(picture);
    }
    let shape = b.add(
        &format!("{path}/shape"),
        NodeKind::AlphaToPlane(AlphaToPlane {}),
        &[("image", picture)],
        Vec::new(),
    );
    let base = with_alpha(picture, None, &format!("{path}/opaque"), b);
    let on = clipped.into_iter().map(|item| PsdEntry {
        item,
        clipped: Vec::new(),
    });
    let inner = format!("{path}/clipped");
    let drawn = psd_items(
        on.collect(),
        Some(base),
        None,
        cx,
        frame,
        &inner,
        b,
        stills,
        notes,
    )?;
    Ok(with_alpha(
        drawn.unwrap_or(base),
        Some(shape),
        &format!("{path}/shaped"),
        b,
    ))
}

/// The group's children by themselves, as one picture; `None` when they paint
/// nothing.
#[allow(clippy::too_many_arguments)]
fn psd_alone(
    children: Vec<PsdEntry>,
    cx: &PsdCx<'_>,
    path: &str,
    b: &mut LowerBuilder,
    stills: &mut HashMap<String, Arc<Image>>,
    notes: &mut Vec<String>,
) -> Result<Option<Uid>, PixlError> {
    let mut inner = LowerBuilder::new(Uid::derive(b.namespace(), &format!("{path}/group")));
    let frame = blank(cx.canvas, &mut inner);
    let drawn = psd_items(
        children, None, None, cx, frame, "layers", &mut inner, stills, notes,
    )?;
    let Some(last) = drawn else {
        notes.push(format!("{path}: a group with no layers paints nothing"));
        return Ok(None);
    };
    let graph = inner.finish(&[("picture", last)]);
    Ok(Some(b.add(
        &format!("{path}/group"),
        NodeKind::Subgraph(Subgraph {
            graph: Box::new(graph),
            output: "picture".to_string(),
        }),
        &[],
        Vec::new(),
    )))
}

/// A layer or an isolated group as one picture, and how it meets what is
/// below it.
struct Drawn {
    picture: Uid,
    /// Where the picture lies.
    covers: Rect,
    blend: Blend,
    opacity: f32,
    fill: f32,
    effects: Vec<PsdEffect>,
    masks: PsdMasks,
    blend_if: PsdBlendIf,
    knockout: PsdKnockout,
}

/// `drawn` with what is `clipped` to it, over `at`. A knockout cuts to
/// `shallow` (what lies below the group) or to transparency.
#[expect(clippy::too_many_arguments)]
fn psd_lay(
    drawn: Drawn,
    clipped: Vec<PsdItem>,
    at: Option<Uid>,
    shallow: Option<Uid>,
    cx: &PsdCx<'_>,
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
    stills: &mut HashMap<String, Arc<Image>>,
    notes: &mut Vec<String>,
) -> Result<Uid, PixlError> {
    let grey_space = cx.blend_space.is_grey();
    if grey_space && !(drawn.blend_if.this.is_empty() && drawn.blend_if.under.is_empty()) {
        notes.push(format!(
            "{path}: not applied: Blend If in a grey blend space"
        ));
    }
    let mut this = Vec::new();
    if !grey_space {
        this = range_planes(
            &drawn.blend_if.this,
            drawn.picture,
            cx,
            &format!("{path}/this"),
            b,
        );
    }
    if drawn.fill < 1.0 && !clipped.is_empty() {
        notes.push(format!(
            "{path}: not applied: the layers clipped to it fade with its fill opacity"
        ));
    }
    let mut picture = psd_clipped(drawn.picture, clipped, cx, frame, path, b, stills, notes)?;
    let Cover {
        mut shaping,
        hiding,
    } = mask_planes(drawn.masks, cx, frame, path, b)?;
    shaping.extend(this);
    let styles = cx.styles(drawn.effects, drawn.covers, path, notes)?;
    let styled = !styles.is_empty();
    // The effects follow the shape the masks leave.
    if styled && !shaping.is_empty() {
        shaping.insert(0, alpha_of(picture, &format!("{path}/own"), b));
        let shape = intersect(&shaping, &format!("{path}/shape"), b);
        picture = with_alpha(picture, shape, &format!("{path}/cut"), b);
        shaping.clear();
    }
    if styled {
        (picture, _) = styles_to_nodes(
            &styles,
            drawn.fill,
            (picture, drawn.covers),
            (cx.canvas[0], cx.canvas[1]),
            &format!("{path}/styles"),
            b,
        )?;
    }
    let mut masks = shaping;
    masks.extend(hiding);
    if let Some(below) = at
        && !grey_space
        && !drawn.blend_if.under.is_empty()
    {
        // Over the whole canvas: where nothing lies below, the layer shows.
        let below = padded(below, frame, &format!("{path}/below"), b);
        let under = format!("{path}/under");
        masks.extend(range_planes(&drawn.blend_if.under, below, cx, &under, b));
    }
    let fill = if styled { 1.0 } else { drawn.fill };
    if drawn.knockout != PsdKnockout::None {
        if styled {
            notes.push(format!("{path}: not applied: knockout with layer effects"));
        } else if let Some(below) = at {
            let to = match drawn.knockout {
                PsdKnockout::Shallow => shallow,
                PsdKnockout::None | PsdKnockout::Deep => None,
            };
            // The layer's shape says where it replaces what is there; inside
            // it, its paint lies on what it cuts to.
            let opaque = with_alpha(picture, None, &format!("{path}/solid"), b);
            let knocked = composite_item(
                opaque,
                to,
                drawn.blend,
                fill,
                None,
                &format!("{path}/knock"),
                b,
            );
            masks.insert(0, alpha_of(picture, &format!("{path}/knock"), b));
            let shape = intersect(&masks, path, b);
            return Ok(mix(below, knocked, drawn.opacity, shape, path, b));
        }
    }
    let mask = intersect(&masks, path, b);
    Ok(composite_item(
        picture,
        at,
        drawn.blend,
        drawn.opacity * fill,
        mask,
        path,
        b,
    ))
}

/// `entries` composited bottom first over `backdrop`; the last picture, or
/// `None` when there was nothing to paint (and no backdrop). `shallow` is
/// what lies below the pass-through group these are in.
#[expect(clippy::too_many_arguments)]
fn psd_items(
    entries: Vec<PsdEntry>,
    backdrop: Option<Uid>,
    shallow: Option<Uid>,
    cx: &PsdCx<'_>,
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
    stills: &mut HashMap<String, Arc<Image>>,
    notes: &mut Vec<String>,
) -> Result<Option<Uid>, PixlError> {
    let mut at = backdrop;
    for (i, PsdEntry { item, clipped }) in entries.into_iter().enumerate() {
        let here = format!("{path}[{i}]");
        let whole = canvas_rect(cx.canvas);
        let drawn = match item {
            PsdItem::Adjustment(a) => {
                match at {
                    Some(below) => at = Some(psd_adjustment(a, below, cx, frame, &here, b)?),
                    None => notes.push(format!("{here}: an adjustment with nothing below it")),
                }
                continue;
            }
            PsdItem::Group(g) if g.kind == PsdGroupKind::PassThrough && clipped.is_empty() => {
                let inner = psd_items(g.children, at, at, cx, frame, &here, b, stills, notes)?;
                let mask = masked(g.masks, cx, frame, &here, b)?;
                let weighted = g.opacity < 1.0 || mask.is_some();
                at = match (inner, at) {
                    // The group's opacity and mask mix its result with the
                    // backdrop; with no backdrop that is the result's alpha.
                    (Some(inner), Some(below)) if weighted && inner != below => {
                        Some(mix(below, inner, g.opacity, mask, &here, b))
                    }
                    (Some(inner), None) if weighted => Some(composite_item(
                        inner,
                        None,
                        Blend::NORMAL,
                        g.opacity,
                        mask,
                        &here,
                        b,
                    )),
                    (inner, below) => inner.or(below),
                };
                continue;
            }
            PsdItem::Group(g) => {
                let blend = match g.kind {
                    PsdGroupKind::Isolated => blend_in(cx, g.blend),
                    PsdGroupKind::PassThrough => {
                        notes.push(format!(
                            "{here}: a pass-through group others are clipped to blends as one picture"
                        ));
                        Blend::NORMAL
                    }
                };
                let Some(alone) = psd_alone(g.children, cx, &here, b, stills, notes)? else {
                    continue;
                };
                Drawn {
                    picture: alone,
                    covers: whole,
                    blend,
                    opacity: g.opacity,
                    fill: 1.0,
                    effects: Vec::new(),
                    masks: g.masks,
                    blend_if: g.blend_if,
                    knockout: PsdKnockout::None,
                }
            }
            PsdItem::Layer(l) => {
                let (picture, covers) = match l.picture {
                    PsdPicture::Pixels { left, top, image } => {
                        let covers = Rect::new(left.into(), top.into(), image.width, image.height);
                        let path = format!("{here}/picture");
                        let grey = image.channels < 3;
                        let still = add_still(image, &path, cx.colour, b, stills)?;
                        let mut picture = placed(still, left, top, &here, b);
                        // The blend space is the caller's: a grey layer meets
                        // it as three equal channels.
                        if grey {
                            picture = mix(frame, picture, 1.0, None, &here, b);
                        }
                        (picture, covers)
                    }
                    PsdPicture::Fill(paint) => {
                        let Some(paint) = cx.paint(paint, whole)? else {
                            notes.push(format!(
                                "{here}: not applied: a fill PIXL cannot paint: left out"
                            ));
                            continue;
                        };
                        (fill_picture(paint, cx, &here, b), whole)
                    }
                };
                Drawn {
                    picture,
                    covers,
                    blend: blend_in(cx, l.blend),
                    opacity: l.opacity,
                    fill: l.fill,
                    effects: l.effects,
                    masks: l.masks,
                    blend_if: l.blend_if,
                    knockout: l.knockout,
                }
            }
        };
        at = Some(psd_lay(
            drawn, clipped, at, shallow, cx, frame, &here, b, stills, notes,
        )?);
    }
    Ok(at)
}

/// A PSD or PSB as a graph: every layer a `Still` placed at its offset and
/// composited with its own blend (evaluated in `blend_space`'s encoding),
/// opacity and masks; a fill layer is a `PaintFill`; an adjustment layer is an
/// `Adjustment` of what is below it; layer effects are layer styles;
/// layers clipped to one are drawn on it, inside its shape (`SetAlpha`), before
/// it blends; a group is a `Subgraph` (isolated) or its layers inline
/// (pass through, its opacity and mask a `Mix` of the backdrop and the result).
/// A greyscale file's layers are mixed onto a transparent canvas first, so
/// they blend as three equal channels. `"image"` is the document's canvas. A
/// file with no layer records is its merged picture, one `Still`. Every layer
/// and mask plane is held at once and counts against `limits.max_pixels`.
/// A CMYK file goes through its own CMYK profile, else the ICC profile
/// `colour` states, and is refused by `colour` with neither; a CMYK or Lab
/// file's pictures are linear PixlRGB. Refused by `colour` when `colour`
/// cannot tag the file's pictures.
pub fn graph_from_psd(
    data: &[u8],
    colour: &SourceColour,
    blend_space: &ColourSpaceRef,
    limits: Option<&Limits>,
    namespace: Uid,
) -> Result<LayeredGraph, PixlError> {
    let cap = Cap::new(limits, "limits");
    let stated = match colour {
        SourceColour::Stated {
            space: ColourSpaceRef::Icc(icc),
        } => Some(icc.as_slice()),
        SourceColour::Embedded | SourceColour::Stated { .. } | SourceColour::Hlg { .. } => None,
    };
    let tree = decode_psd_layers(data, cap, stated)?;
    // Converted pictures say what they are themselves.
    let embedded = SourceColour::Embedded;
    let colour = if tree.converted { &embedded } else { colour };
    let canvas = [tree.width, tree.height];
    let mut b = LowerBuilder::new(namespace);
    let mut stills = HashMap::new();
    let mut notes = tree.notes;
    let last = if let Some(merged) = tree.merged {
        add_still(merged, "merged", colour, &mut b, &mut stills)?
    } else {
        let frame = blank(canvas, &mut b);
        let cx = PsdCx {
            canvas,
            colour,
            blend_space,
        };
        // Every record left out is a transparent canvas.
        let empty = tree.items.is_empty();
        let drawn = psd_items(
            tree.items,
            None,
            None,
            &cx,
            frame,
            "layers",
            &mut b,
            &mut stills,
            &mut notes,
        )?;
        match drawn {
            Some(last) => padded(last, frame, "canvas", &mut b),
            None if empty => frame,
            None => {
                return Err(PixlError::invalid(
                    "data",
                    "the file's layers paint nothing",
                ));
            }
        }
    };
    let framed = b.add(
        "crop",
        NodeKind::Crop(Crop {
            rect: canvas_rect(canvas),
        }),
        &[("image", last)],
        Vec::new(),
    );
    Ok(LayeredGraph {
        graph: b.finish(&[("image", framed)]),
        stills,
        notes,
    })
}

// ── GIF ──────────────────────────────────────────────────────────────────────

/// An animated GIF as a graph: one `Still` per displayed frame (each frame's
/// disposal already applied, as a viewer draws it) in a `Sequence`, each
/// clip lasting exactly the frame's delay (hundredths of a second, exact as
/// a rational). A delay of 0 means what the caller says (`zero_delay`, above
/// 0); each such frame is listed in `notes`. Every frame is held at once, so
/// their pixels together count against `limits.max_pixels`.
pub fn graph_from_gif(
    data: &[u8],
    colour: &SourceColour,
    zero_delay: Time,
    limits: Option<&Limits>,
    namespace: Uid,
) -> Result<AnimatedGraph, PixlError> {
    if zero_delay.ticks <= 0 {
        return Err(PixlError::invalid("zero_delay", "must be above 0"));
    }
    let frames = decode_gif_frames(data, Cap::new(limits, "limits"))?;
    let (width, height) = frames
        .first()
        .map(|f| (f.image.width, f.image.height))
        .ok_or_else(|| PixlError::invalid("data", "the GIF has no frames"))?;
    let mut b = LowerBuilder::new(namespace);
    let mut stills = HashMap::new();
    let mut notes = Vec::new();
    let mut clips = Vec::new();
    let mut ports = Vec::new();
    let mut start = Time::ZERO;
    for (i, frame) in frames.into_iter().enumerate() {
        let duration = match frame.delay_cs {
            0 => {
                notes.push(format!(
                    "frame {i} states no delay: shown for the stated zero_delay"
                ));
                zero_delay
            }
            cs => Time::new(i64::from(cs), 100)
                .ok_or_else(|| PixlError::invariant("frames", "a timescale of 0"))?,
        };
        let still = add_still(
            frame.image,
            &format!("frames/{i}"),
            colour,
            &mut b,
            &mut stills,
        )?;
        clips.push(SequenceClip {
            start,
            duration,
            opacity: 1.0,
            transition_in: EdgeTransition::Cut,
            transition_out: EdgeTransition::Cut,
        });
        ports.push((format!("clip{i}"), still));
        start = start + duration;
    }
    let inputs: Vec<(&str, Uid)> = ports.iter().map(|(n, u)| (n.as_str(), *u)).collect();
    let sequence = b.add(
        "sequence",
        NodeKind::Sequence(Sequence {
            canvas: [width, height],
            colour: DOCUMENT_COLOUR,
            clips,
        }),
        &inputs,
        Vec::new(),
    );
    Ok(AnimatedGraph {
        content: LayeredGraph {
            graph: b.finish(&[("image", sequence)]),
            stills,
            notes,
        },
        duration: start,
    })
}

// ── Layered TIFF ─────────────────────────────────────────────────────────────

/// A multipage TIFF as layers: each page a `Still` at the top-left of a
/// canvas as large as the largest page, composited in file order (first page
/// at the bottom) with a Normal blend and its own alpha. Pages may differ in
/// depth and size; a grey page among colour pages is three equal channels.
/// Reduced-resolution directories are not layers and are noted. TIFF layer
/// metadata (blend modes, offsets) is not read: `notes` says so for a
/// multipage file.
pub fn graph_from_tiff(
    data: &[u8],
    colour: &SourceColour,
    limits: Option<&Limits>,
    namespace: Uid,
) -> Result<LayeredGraph, PixlError> {
    let (pages, reduced) = decode_tiff_pages(data, Cap::new(limits, "limits"))?;
    let canvas = [
        pages.iter().map(|p| p.width).max().unwrap_or(0),
        pages.iter().map(|p| p.height).max().unwrap_or(0),
    ];
    let mut b = LowerBuilder::new(namespace);
    let mut stills = HashMap::new();
    let mut notes: Vec<String> = reduced
        .iter()
        .map(|i| format!("directory {i} is a reduced-resolution copy: left out"))
        .collect();
    let colour_pages = pages.iter().any(|p| p.channels >= 3);
    let covered = pages.iter().any(|p| [p.width, p.height] == canvas);
    // The canvas-sized transparent picture, where the pages alone do not do:
    // grey pages meet colour ones, or no page covers the canvas.
    let mixed = colour_pages && pages.iter().any(|p| p.channels < 3);
    let frame = (mixed || !covered).then(|| blank(canvas, &mut b));
    if pages.len() > 1 {
        notes.push(
            "the pages are composited in file order, Normal blend, top-left: the file's layer metadata is not read"
                .to_string(),
        );
    }
    let mut at: Option<Uid> = None;
    for (i, page) in pages.into_iter().enumerate() {
        let grey = page.channels < 3;
        let mut still = add_still(page, &format!("pages/{i}"), colour, &mut b, &mut stills)?;
        if let Some(frame) = frame.filter(|_| grey && colour_pages) {
            still = mix(frame, still, 1.0, None, &format!("pages/{i}"), &mut b);
        }
        let mut inputs = vec![("over", still)];
        inputs.extend(at.map(|u| ("under", u)));
        at = Some(b.add(
            &format!("pages/{i}/composite"),
            NodeKind::Composite(Composite {
                blend: Blend::NORMAL,
                opacity: 1.0,
            }),
            &inputs,
            Vec::new(),
        ));
    }
    let mut last = at.ok_or_else(|| PixlError::invalid("data", "the TIFF has no pages"))?;
    if let Some(frame) = frame.filter(|_| !covered) {
        last = padded(last, frame, "canvas", &mut b);
    }
    let framed = b.add(
        "crop",
        NodeKind::Crop(Crop {
            rect: canvas_rect(canvas),
        }),
        &[("image", last)],
        Vec::new(),
    );
    Ok(LayeredGraph {
        graph: b.finish(&[("image", framed)]),
        stills,
        notes,
    })
}
