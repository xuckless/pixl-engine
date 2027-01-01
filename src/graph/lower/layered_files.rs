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
//! **Blend space.** Photoshop defines its blend modes on encoded values. A
//! PSD layer's `Composite` carries `blend.space = Encoded { blend_space }`
//! (the caller states the space, normally the document's, sRGB when it
//! carries none), so the blend formula is evaluated on those numbers; the
//! alpha mixing around it is done in linear light, which differs a little
//! from Photoshop where alpha is partial.

use std::collections::HashMap;
use std::sync::Arc;

use super::LowerBuilder;
use crate::color::grade::{Blend, GradeLayer, GradeSpace, GradeStage};
use crate::color::mask::{RasterMask, RasterRef};
use crate::color::{ColourSpaceRef, RenderingIntent, cms};
use crate::decode::gif::decode_gif_frames;
use crate::decode::psd::{
    PsdAdjust, PsdAdjustment, PsdEntry, PsdGroupKind, PsdItem, PsdMask, decode_psd_capped,
    decode_psd_layers,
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
use crate::graph::nodes::planes::mask_raster::MaskRaster;
use crate::graph::nodes::solid::Solid;
use crate::graph::nodes::still::Still;
use crate::graph::nodes::subgraph::Subgraph;
use crate::graph::nodes::time::sequence::{EdgeTransition, Sequence, SequenceClip};
use crate::graph::nodes::transform3::Transform3;
use crate::graph::{Graph, NodeKind, Uid};
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::metadata::Meta;
use crate::request::{Depth, PngCompression, PngFilter, Resampler};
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
            let grey = image.channels < 3;
            let icc = match &resolved.icc {
                Some(icc) => icc.clone(),
                None => cms::icc_bytes(&cms::source_profile(&resolved, grey)?)?,
            };
            image.meta.icc = Some(icc);
            image.meta.cicp = None;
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
fn padded(picture: Uid, frame: Uid, b: &mut LowerBuilder) -> Uid {
    b.add(
        "canvas",
        NodeKind::Composite(Composite {
            blend: Blend::NORMAL,
            opacity: 1.0,
        }),
        &[("under", frame), ("over", picture)],
        Vec::new(),
    )
}

// ── PSD / PSB ────────────────────────────────────────────────────────────────

struct PsdCx<'a> {
    canvas: [u32; 2],
    colour: &'a SourceColour,
    blend_space: &'a ColourSpaceRef,
}

impl PsdCx<'_> {
    /// The document's own encoded values.
    fn encoded(&self) -> GradeSpace {
        GradeSpace::Encoded {
            space: self.blend_space.clone(),
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        }
    }

    fn blend(&self, mode: crate::color::grade::BlendMode) -> Blend {
        Blend {
            mode,
            space: self.encoded(),
        }
    }
}

/// The layer's mask as a Coverage plane over the canvas (`frame` gives the
/// geometry): the document-sized grey PNG as a `MaskRaster`.
fn mask_plane(
    mask: &PsdMask,
    canvas: [u32; 2],
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let png = crate::encode::png::encode(
        &Image {
            width: canvas[0],
            height: canvas[1],
            channels: 1,
            depth: Depth::Eight,
            data: mask.plane.clone(),
            meta: no_meta(),
        },
        PngCompression::Fast,
        PngFilter::Adaptive,
        &no_meta(),
    )?;
    Ok(b.add(
        &format!("{path}/mask"),
        NodeKind::MaskRaster(MaskRaster {
            raster: RasterMask {
                source: RasterRef::PngBytes(png),
                resampler: Resampler::Nearest,
            },
        }),
        &[("frame", frame)],
        Vec::new(),
    ))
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
#[expect(clippy::too_many_arguments)]
fn composite_item(
    over: Uid,
    under: Option<Uid>,
    blend: Blend,
    opacity: f32,
    mask: Option<&PsdMask>,
    cx: &PsdCx<'_>,
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let mut inputs = vec![("over", over)];
    inputs.extend(under.map(|u| ("under", u)));
    if let Some(m) = mask {
        inputs.push(("mask", mask_plane(m, cx.canvas, frame, path, b)?));
    }
    Ok(b.add(
        &format!("{path}/composite"),
        NodeKind::Composite(Composite { blend, opacity }),
        &inputs,
        Vec::new(),
    ))
}

/// `from` mixed towards `to` by `amount` and the mask (premultiplied); a
/// grey `to` under a colour `from` becomes three equal channels.
#[expect(clippy::too_many_arguments)]
fn mix(
    from: Uid,
    to: Uid,
    amount: f32,
    mask: Option<&PsdMask>,
    canvas: [u32; 2],
    frame: Uid,
    path: &str,
    b: &mut LowerBuilder,
) -> Result<Uid, PixlError> {
    let mut inputs = vec![("under", from), ("over", to)];
    if let Some(m) = mask {
        inputs.push(("mask", mask_plane(m, canvas, frame, path, b)?));
    }
    Ok(b.add(
        &format!("{path}/mix"),
        NodeKind::Mix(Mix { opacity: amount }),
        &inputs,
        Vec::new(),
    ))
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
        PsdAdjust::Encoded(ops) => (cx.encoded(), ops),
        PsdAdjust::Light(ops) => (GradeSpace::LinearWorking, ops),
    };
    let mut inputs = vec![("backdrop", backdrop)];
    if let Some(m) = &a.mask {
        inputs.push(("mask", mask_plane(m, cx.canvas, frame, path, b)?));
    }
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
            blend: cx.blend(a.blend),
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
    let set = NodeKind::SetAlpha(SetAlpha {});
    let base = b.add(
        &format!("{path}/opaque"),
        set.clone(),
        &[("image", picture)],
        Vec::new(),
    );
    let on = clipped.into_iter().map(|item| PsdEntry {
        item,
        clipped: Vec::new(),
    });
    let inner = format!("{path}/clipped");
    let drawn = psd_items(
        on.collect(),
        Some(base),
        cx,
        frame,
        &inner,
        b,
        stills,
        notes,
    )?;
    Ok(b.add(
        &format!("{path}/shaped"),
        set,
        &[("image", drawn.unwrap_or(base)), ("plane", shape)],
        Vec::new(),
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
        children, None, cx, frame, "layers", &mut inner, stills, notes,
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

/// `entries` composited bottom first over `backdrop`; the last picture, or
/// `None` when there was nothing to paint (and no backdrop).
#[expect(clippy::too_many_arguments)]
fn psd_items(
    entries: Vec<PsdEntry>,
    backdrop: Option<Uid>,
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
        // A picture of its own, and how it meets what is below it.
        let (picture, blend, opacity, mask) = match item {
            PsdItem::Adjustment(a) => {
                match at {
                    Some(below) => at = Some(psd_adjustment(a, below, cx, frame, &here, b)?),
                    None => notes.push(format!("{here}: an adjustment with nothing below it")),
                }
                continue;
            }
            PsdItem::Group(g) if g.kind == PsdGroupKind::PassThrough && clipped.is_empty() => {
                let inner = psd_items(g.children, at, cx, frame, &here, b, stills, notes)?;
                let weighted = g.opacity < 1.0 || g.mask.is_some();
                at = match (inner, at) {
                    // The group's opacity and mask mix its result with the
                    // backdrop; with no backdrop that is the result's alpha.
                    (Some(inner), Some(below)) if weighted && inner != below => Some(mix(
                        below,
                        inner,
                        g.opacity,
                        g.mask.as_ref(),
                        cx.canvas,
                        frame,
                        &here,
                        b,
                    )?),
                    (Some(inner), None) if weighted => Some(composite_item(
                        inner,
                        None,
                        Blend::NORMAL,
                        g.opacity,
                        g.mask.as_ref(),
                        cx,
                        frame,
                        &here,
                        b,
                    )?),
                    (inner, below) => inner.or(below),
                };
                continue;
            }
            PsdItem::Group(g) => {
                let blend = match g.kind {
                    PsdGroupKind::Isolated => cx.blend(g.blend),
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
                (alone, blend, g.opacity, g.mask)
            }
            PsdItem::Layer(l) => {
                let path = format!("{here}/picture");
                let grey = l.image.channels < 3;
                let still = add_still(l.image, &path, cx.colour, b, stills)?;
                let mut picture = placed(still, l.left, l.top, &here, b);
                // The blend space is the caller's: a grey layer meets it as
                // three equal channels.
                if grey {
                    picture = mix(frame, picture, 1.0, None, cx.canvas, frame, &here, b)?;
                }
                (picture, cx.blend(l.blend), l.opacity, l.mask)
            }
        };
        let picture = psd_clipped(picture, clipped, cx, frame, &here, b, stills, notes)?;
        at = Some(composite_item(
            picture,
            at,
            blend,
            opacity,
            mask.as_ref(),
            cx,
            frame,
            &here,
            b,
        )?);
    }
    Ok(at)
}

/// A PSD or PSB as a graph: every layer a `Still` placed at its offset and
/// composited with its own blend (evaluated in `blend_space`'s encoding),
/// opacity and mask; an adjustment layer is an `Adjustment` of what is below it;
/// layers clipped to one are drawn on it, inside its shape (`SetAlpha`), before
/// it blends; a group is a `Subgraph` (isolated) or its layers inline
/// (pass through, its opacity and mask a `Mix` of the backdrop and the result).
/// A greyscale file's layers are mixed onto a transparent canvas first, so
/// they blend as three equal channels. `"image"` is the document's canvas. A
/// file with no layer records is its merged picture, one `Still`. Every layer
/// and mask plane is held at once and counts against `limits.max_pixels`.
/// Refused by `colour` when `colour` cannot tag the file's pictures.
pub fn graph_from_psd(
    data: &[u8],
    colour: &SourceColour,
    blend_space: &ColourSpaceRef,
    limits: Option<&Limits>,
    namespace: Uid,
) -> Result<LayeredGraph, PixlError> {
    let cap = Cap::new(limits, "limits");
    let tree = decode_psd_layers(data, cap)?;
    let canvas = [tree.width, tree.height];
    let mut b = LowerBuilder::new(namespace);
    let mut stills = HashMap::new();
    let mut notes = tree.notes;
    let last = if tree.merged {
        add_still(
            decode_psd_capped(data, cap)?,
            "merged",
            colour,
            &mut b,
            &mut stills,
        )?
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
            &cx,
            frame,
            "layers",
            &mut b,
            &mut stills,
            &mut notes,
        )?;
        match drawn {
            Some(last) => padded(last, frame, &mut b),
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
            still = mix(
                frame,
                still,
                1.0,
                None,
                canvas,
                frame,
                &format!("pages/{i}"),
                &mut b,
            )?;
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
        last = padded(last, frame, &mut b);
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
