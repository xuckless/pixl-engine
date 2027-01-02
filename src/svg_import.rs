//! SVG import: an SVG document read as a PIXL [`Graph`], nodes built directly.
//!
//! [`import_svg`] is the Illustrator-files row's honest subset: it reads the
//! SVG source the caller names and returns the graph the file describes, built
//! node by node while the tree is walked (no intermediate document): shapes
//! as `PathLiteral` + `VectorFill` / `VectorStroke` composites, isolated
//! groups as `Subgraph`s, embedded PNGs as `RasterImage`s placed by
//! `Transform3` + `Place`, `<text>` as `TextShape` → `TextLayout` →
//! `GlyphOutlines` → `VectorFill` (fonts by the caller's family table) — plus
//! a `skipped` list naming every element or feature this importer did not
//! take, with its reason. Nothing is silently dropped: what is not imported
//! is stated, in the report. The graph's one output is `picture`, cropped to
//! the canvas, which is transparent: no background colour is stated or
//! invented. Docs: `docs/engine/import.md`.
//!
//! ## The stated subset
//!
//! | SVG | Imported as |
//! |---|---|
//! | `<svg viewBox>` | canvas `round(w) × round(h)`; geometry translated by `−(minx, miny)`; 1 user unit = 1 px (the caller scales layers). Without a viewBox, plain/`px` `width`/`height` are the canvas. Without either, refused by `source.viewBox` — this importer requires one of them. |
//! | `<g>`, `<a>` | Group transforms are **baked** into the children's geometry; a group with `opacity < 1`, a non-normal `mix-blend-mode`, or a `clip-path`/`mask` is an isolated `Subgraph` composited with them; any other group's children are composited straight onto the stack. The document's own `<svg>` is one such group. |
//! | a nested `<svg>`, a `<symbol>` drawn by `<use>` | a viewport: `x`/`y`/`width`/`height` (those of the `<use>` first, 100 % where neither states them), `viewBox` and `preserveAspectRatio`, its content a `Subgraph` cut to it unless `overflow` is `visible` or `auto`. A symbol's `refX`/`refY` (a number, a percentage or `left`/`center`/`right`, `top`/`center`/`bottom` of its `viewBox`) put that point where the viewport's top-left corner would be; a side not stated is not moved. |
//! | `<marker>` with `marker-start`, `marker-mid`, `marker-end` and `marker` | on `path`, `line`, `polyline` and `polygon`: the marker's content drawn at each vertex as a viewport of `markerWidth` × `markerHeight`, with `viewBox`, `preserveAspectRatio` and `overflow`, its `refX`/`refY` on the vertex, scaled by the stroke width unless `markerUnits` is `userSpaceOnUse`, turned by `orient` (SVG 2 directions). Its style comes from the `<marker>` alone, not from what draws it or holds it. |
//! | `paint-order`, `vector-effect: non-scaling-stroke` | fill, stroke and markers in the order stated; the stroke's width and dashes in canvas pixels, under any transform. |
//! | `rect` (incl. `rx`/`ry`), `circle`, `ellipse`, `line`, `polyline`, `polygon`, `path` | `Vector` layers. `path` takes `M L H V C S Q T A Z`, absolute and relative, with arcs converted to cubics by the endpoint→centre parametrisation (SVG F.6.5, split at ≤ 90°; `rx`/`ry` of 0 is a line). Multiple subpaths fill together under `fill-rule` (`nonzero`/`evenodd`). |
//! | `fill`/`stroke` attributes and inline `style=""` | `VectorPaint`/`VectorStroke`. Colours: `#rgb`, `#rrggbb`, `#rrggbbaa` (and `#rgba`), `rgb()`/`rgba()` (comma and space/slash forms), the CSS basic 16 named colours plus a common extended table (greys spelled both ways), `transparent`, and `currentColor` (the inherited `color`, black where none is stated, per spec). |
//! | `<linearGradient>` / `<radialGradient>` fills and strokes | a `RampFill` seen through the shape's coverage: both kinds of units, `gradientTransform` (a skewed or squeezed radial one is an ellipse), the focal circle (`fx`/`fy`/`fr`), an alpha per stop, hard stops, `spreadMethod` and an `href` chain. Colours mix on sRGB codes, each stretch between stops as sixteen straight pieces in linear light. A focal circle that does not lie inside the outer one is moved in (noted). A box with no area paints nothing (noted). |
//! | `<pattern>` | its content drawn once as a `Subgraph` over the tile's box and repeated by `TileImage`, under `patternTransform`, both kinds of units, a `viewBox` and an `href` chain; the shape shows it through its coverage. A tile clips its content. |
//! | `<image href="data:image/png;base64,…">` | `Image` layer (`RasterRef::PngBytes`), `x`/`y`/`width`/`height` becoming the layer offset and scale `width/intrinsic_w × height/intrinsic_h` through the baked affine (rotation/scale/mirror decomposition; a shear component is noted and dropped). Any other data mediatype and any external reference is skipped (noted) — this importer fetches nothing. |
//! | `<use href="#id">` | the referenced subtree walked again at the `x`/`y` offset, under the `<use>` element's inherited style. Cycles are skipped (noted). |
//! | `transform` (`translate`/`scale`/`rotate`/`matrix`/`skewX`/`skewY`) | an affine accumulated down the tree and **baked** into every emitted point (f64 inside, f32 out). Stroke widths scale by `√|det|`; lengths take plain numbers or `px` (a `%` length is of the nearest viewport: its width or height for a length along one, else its normalised diagonal; any other unit makes the attribute read as unstated). |
//! | `mix-blend-mode` | `normal`, `multiply`, `screen`, `overlay`, `darken`, `lighten`, `difference`, `soft-light`, `hard-light`, `color-burn`, `color-dodge`, `exclusion` map to the same-named [`BlendMode`] in encoded sRGB (the space CSS blending is defined in). Any other mode is refused by `source.mix-blend-mode`: there is no silent fall back to Normal. |
//! | `display:none`, `visibility:hidden`/`collapse` | the element (and its subtree) is skipped, noted. |
//! | `<text>`, `<tspan>` | `TextShape` → `TextLayout` (along a level line whose baseline is `y`, `text-anchor` at `x`; a `<textPath>` along its path from `startOffset`) → `GlyphOutlines` → `VectorFill`; `font-family` maps through the request's `fonts` table (the first listed family with a row of its `font-weight` and `font-style`; the weight goes on the `wght` axis where the row says so), `font-size`, `letter-spacing` and `word-spacing` in px, `em` or `%`, `fill` a colour, or a gradient or pattern in user space. A `<tspan>` with its own `x` or `y` is its own block; one without is a span of the block it stands in, in document order, with its own font, size and spacing but the block's paint. White space collapses unless `xml:space="preserve"`. The outlines are moved by the transform, then filled on the canvas. A tspan's own paint or anchor, a paint measured by the text's box, a stroke and `text-decoration` are noted, not applied; a family with no row is refused or noted per `fonts.unknown`. |
//! | `<style>` element | rules of type, `.class`, `#id`, `*`, `[attribute]` (all six comparisons), `:root`, `:empty`, `:not()` and the `:first-`/`:last-`/`:only-`/`:nth-` child and of-type classes, compounds of them, and all four combinators, by specificity and order, with `!important`. A selector with anything else (`:hover`, `::before`, an escape) and every at-rule is noted. |
//! | `clip-path`, `mask` | `url(#id)` to a `<clipPath>` (its children's silhouettes under `clip-rule`) or a `<mask>` (its luminance, or its alpha under `mask-type: alpha`, inside its own box), both kinds of units, met as coverage planes over the isolated element. A basic shape, and units of a bounding box that is not known (a `<text>`), are noted. |
//! | `filter` | `<filter>` and the CSS filter functions, as `SvgFilter` nodes, before the clip, mask and opacity (see `docs/engine/import.md`). |
//! | everything else (`foreignObject`, `script`, unknown elements) | skipped with a note; an unknown element's subtree is not walked. |
//!
//! Element order is document order: in SVG the first child paints first
//! (bottom), the last on top, and a PIXL document's first layer is at the
//! bottom — so the import preserves the order as-is.
//!
//! ## Colour and alpha, stated
//!
//! SVG colours are sRGB-encoded. They are converted to linear PixlRGB with
//! the crate's analytic sRGB→working-space move (`cms::SpaceMove::out_of_named`
//! for `ColourSpaceRef::Srgb`) — the same move a model's sRGB output takes —
//! never a hand-rolled gamma.
//!
//! A [`VectorPaint`] solid carries no alpha, so a colour's alpha folds into the
//! layer that can hold it: the **layer opacity** is `opacity × fill-opacity ×
//! fill colour alpha` (the fill's alpha), and the stroke's alpha
//! (`stroke-opacity × stroke colour alpha`) sits in
//! [`VectorStroke::opacity`] beside its paint. With no fill, the layer
//! opacity is just the element's `opacity`. A gradient's stops keep their own
//! alphas. Where one layer cannot hold both (a fill that is not opaque under a
//! stroke, a gradient or a pattern), the fill and the stroke are two layers, in
//! a group of their own when the element has an opacity or a blend.
//!
//! ## Refusals and limits
//!
//! Malformed XML is refused by `source` with the byte offset (never a
//! panic). The element count is capped at 100 000; a [`Limits`] cap refuses
//! the canvas by `document` before any layer is built, exactly as
//! [`crate::composite_document`] refuses a document. The cancel token is
//! checked every 64 elements. `resampler` is required — it is the kernel the
//! imported image layers sample with — and `Ai` is refused by `resampler`:
//! an image layer is sampled through a kernel, not a model.

mod filter;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::cancel::{Cancel, CancelToken};
use crate::color::cms::SpaceMove;
use crate::color::grade::{Blend, BlendMode, GradeSpace};
use crate::color::mask::{MaskMode, RasterRef};
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::document::{
    DocumentLayer, DocumentLayerKind, FillRule as DocFillRule, Knot, LayerTransform, LineCap,
    LineJoin, PathOp, StrokeAlign, Subpath, VectorPaint, VectorPath, VectorStroke,
};
use crate::error::PixlError;
use crate::graph::lower::LowerBuilder;
use crate::graph::lower::document::{blank, layer_to_nodes, plain_span, text_outline};
use crate::graph::lower::runs;
use crate::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use crate::graph::nodes::comp::encoded_luma_to_plane::EncodedLumaToPlane;
use crate::graph::nodes::composite::Composite;
use crate::graph::nodes::crop::Crop;
use crate::graph::nodes::document::canvas_rect;
use crate::graph::nodes::document::path_group::{PathGroup, PathMeeting};
use crate::graph::nodes::document::path_literal::PathLiteral;
use crate::graph::nodes::document::ramp_fill::{RampFill, RampShape, RampSpread, RampStop};
use crate::graph::nodes::document::tile_image::TileImage;
use crate::graph::nodes::document::vector_fill::VectorFill;
use crate::graph::nodes::planes::plane_combine::PlaneCombine;
use crate::graph::nodes::subgraph::Subgraph;
use crate::graph::nodes::text::text_layout::Frame;
use crate::graph::nodes::transform3::Transform3;
use crate::graph::{Graph, NodeKind, Uid};
use crate::limits::{Cap, Limits};
use crate::request::{Resampler, Source};
use crate::text::layout::{Alignment, LineHeight};
use crate::text::shape::{AxisRow, Span};

/// The most elements one SVG import reads. Past this the file is a program,
/// not a picture, and the import is refused by `source`.
const MAX_ELEMENTS: usize = 100_000;
/// The deepest element nesting the XML reader admits. Past this the import
/// is refused by `source` before any recursive walk.
const MAX_DEPTH: usize = 512;

/// The most elements one import draws, those `<use>`, patterns and masks draw
/// again counted again.
const MAX_DRAWN: usize = 1_000_000;

/// The most `<use>`s, patterns, clips and masks followed one inside another.
/// Each is a few stack frames here and a nested graph at render; real files
/// nest a handful.
const MAX_REFERENCES: usize = 64;

/// The most isolated groups drawn one inside another. Each is a `Subgraph`
/// that plans and renders its inner graph with the executor, so the stack and
/// the planning both grow with the depth; editors nest a handful.
const MAX_ISOLATED: usize = 32;

/// The most links of a gradient's or pattern's `href` chain. Editors write one
/// or two.
const MAX_HREF_CHAIN: usize = 32;

/// The most bytes one import copies out of the file into the graph: what each
/// drawn element states (again for each redraw), its path's knots and its
/// gradient's stops. A count of elements alone does not bound them.
const MAX_COPIED: usize = 512 << 20;

/// The properties read nowhere, noted where they are stated. `transform` here
/// is CSS's; the attribute of that name is read.
const UNREAD: &[&str] = &["transform"];

/// `refX` and `refY` with the keywords for the near and far sides.
const REFERENCE: [(&str, [&str; 2]); 2] =
    [("refX", ["left", "right"]), ("refY", ["top", "bottom"])];

/// The properties naming the markers of the first, middle and last vertices.
const MARKERS: [&str; 3] = ["marker-start", "marker-mid", "marker-end"];

/// The words of `paint-order`, in the order it has where it states none.
const PAINT_ORDER: [(&str, Phase); 3] = [
    ("fill", Phase::Fill),
    ("stroke", Phase::Stroke),
    ("markers", Phase::Markers),
];

/// The most `:not()`s one inside another a selector may hold.
const MAX_NEGATED: usize = 8;

/// The most style rules one import reads.
const MAX_RULES: usize = 10_000;

/// The most elements the style rules and their combinators look at.
const MAX_STEPS: u64 = 200_000_000;

/// The most bytes of declarations the style rules hold and give the elements.
const MAX_STATED: usize = 256 << 20;

/// What one [`import_svg`] call needs.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SvgImportRequest {
    /// The SVG file or bytes. Read with the crate's one source reader.
    pub source: Source,
    /// `1..=1024`. Parsing is serial; the count is validated because every
    /// PIXL entry point states it, and the colour move runs on it.
    pub threads: u32,
    /// The largest canvas this import may make, checked before a layer is
    /// built (`TooLarge` by `document`, as a document composite is).
    pub limits: Option<Limits>,
    /// Looked at every 64 elements.
    #[serde(skip)]
    pub cancel: Option<Arc<CancelToken>>,
    /// The kernel imported `<image>` layers sample with. `Ai` is refused by
    /// `resampler` (see the module docs).
    pub resampler: Resampler,
    /// How `font-family` names become the caller's font keys.
    pub fonts: SvgFonts,
}

/// The caller's table from a CSS `font-family` to the keys of
/// `Resources::fonts`. The importer discovers no font and picks no fallback.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SvgFonts {
    /// One row per family the caller can set, matched case-insensitively
    /// against each name in an element's `font-family` list, and by weight
    /// and slant; the first listed name that has such a row wins.
    pub families: Vec<SvgFontFamily>,
    /// What a text whose listed families have no row does.
    pub unknown: UnknownFamily,
}

/// One row of [`SvgFonts`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SvgFontFamily {
    /// The CSS family name (`Inter`, `serif`).
    pub family: String,
    /// The least and the greatest `font-weight` this row sets, both ends
    /// taken, each `1..=1000`. A text of another weight does not use the row:
    /// no nearest weight is chosen for it.
    pub weights: [u16; 2],
    /// Whether the weight a text states is set on the font's `wght` axis.
    pub weight_axis: SvgWeightAxis,
    /// The `font-style` this row sets.
    pub slant: SvgSlant,
    /// The key in `Resources::fonts` the text is shaped with.
    pub font: String,
    /// Ordered fallback keys for characters `font` does not cover.
    pub fallback_fonts: Vec<String>,
}

/// What a [`SvgFontFamily`]'s font does with a stated weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SvgWeightAxis {
    /// The font has the one weight.
    Fixed,
    /// A variable font: its `wght` axis is set to the weight.
    Variable,
}

/// `font-style`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SvgSlant {
    /// `normal`.
    Upright,
    /// `italic` and `oblique`.
    Italic,
}

/// What a `<text>` naming no family of the table does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum UnknownFamily {
    /// The import is refused by `fonts.families`, naming the family.
    Refuse,
    /// The text is not set and is listed in `skipped`.
    ListInSkipped,
}

/// What one import made: the graph, and honestly, what it did not take.
#[derive(Debug, Clone)]
pub struct SvgImportReport {
    /// The graph; its output `picture` is the canvas, transparent where
    /// nothing paints. Render it with a roi of `(0, 0, width, height)`.
    pub graph: Graph,
    /// The canvas width in pixels.
    pub width: u32,
    /// The canvas height in pixels.
    pub height: u32,
    /// Every element or feature not imported, with its reason, in document
    /// order. Empty when the file was wholly inside the stated subset.
    pub skipped: Vec<String>,
    /// The size, the node count and the skip count, in words.
    pub line: String,
}

/// Read an SVG source as a PIXL graph whose ids derive from `namespace` (see
/// the module docs for the exact subset). Refusals name the field to change: `threads`, `resampler`,
/// `limits`, `source` (malformed XML, with its byte offset), or
/// `source.viewBox` (no canvas stated).
pub fn import_svg(request: SvgImportRequest, namespace: Uid) -> Result<SvgImportReport, PixlError> {
    if !(1..=1024).contains(&request.threads) {
        return Err(PixlError::invalid(
            "threads",
            format!("must be 1–1024, got {}", request.threads),
        ));
    }
    if request.resampler == Resampler::Ai {
        return Err(PixlError::invalid(
            "resampler",
            "an imported image layer is sampled through a kernel, not a model — name Nearest, Bilinear, CatmullRom or Lanczos3",
        ));
    }
    if let Some(l) = &request.limits {
        l.validate("limits")?;
    }
    let SvgImportRequest {
        source,
        threads,
        limits,
        cancel,
        resampler,
        fonts,
    } = request;
    let cancel = Cancel::of(cancel.as_ref());
    cancel.check("svg import")?;

    let (bytes, _) = crate::read_source(source)?;
    let text = match std::str::from_utf8(&bytes) {
        Ok(t) => t.to_string(),
        Err(e) => {
            return Err(PixlError::invalid(
                "source",
                format!(
                    "not valid UTF-8 text (first bad byte at {}): an SVG source is XML text",
                    e.valid_up_to()
                ),
            ));
        }
    };
    let (nodes, roots) = parse_xml(&text).map_err(|(off, msg)| {
        PixlError::invalid("source", format!("malformed XML at byte {off}: {msg}"))
    })?;
    let Some(&root) = roots.first() else {
        return Err(PixlError::invalid(
            "source",
            "malformed XML at byte 0: the document has no root element",
        ));
    };
    if nodes[root].name != "svg" {
        return Err(PixlError::invalid(
            "source",
            format!(
                "the root element is <{}>, not <svg>: this importer reads SVG",
                nodes[root].name
            ),
        ));
    }

    // The canvas: viewBox geometry at 1 unit = 1 px, shifted so the viewBox
    // origin lands on the document origin.
    let root_attrs = &nodes[root].attrs;
    let attr_in = |attrs: &[(String, String)], n: &str| -> Option<String> {
        attrs.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone())
    };
    let (doc_w_f, doc_h_f, shift): (f64, f64, Aff) = match attr_in(root_attrs, "viewBox") {
        Some(vb) => {
            let nums = parse_numbers(&vb);
            if nums.len() < 4 {
                return Err(PixlError::invalid(
                    "source.viewBox",
                    format!(
                        "viewBox states {} number(s), not four (min-x min-y width height): give the viewBox this importer's canvas comes from",
                        nums.len()
                    ),
                ));
            }
            let (min_x, min_y, w, h) = (nums[0], nums[1], nums[2], nums[3]);
            if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
                return Err(PixlError::invalid(
                    "source.viewBox",
                    format!(
                        "viewBox width and height must be finite and greater than 0, got {w} × {h}"
                    ),
                ));
            }
            (w, h, Aff::translate(-min_x, -min_y))
        }
        None => {
            let w = attr_in(root_attrs, "width").and_then(|v| parse_plain_length(&v));
            let h = attr_in(root_attrs, "height").and_then(|v| parse_plain_length(&v));
            match (w, h) {
                (Some(w), Some(h)) if w > 0.0 && h > 0.0 => (w, h, Aff::IDENTITY),
                _ => {
                    return Err(PixlError::invalid(
                        "source.viewBox",
                        "this SVG states neither a viewBox nor width and height, so its canvas size is not known — name a viewBox (or plain width/height in px) for this importer to take the document size from",
                    ));
                }
            }
        }
    };
    let round_dim = |v: f64| -> Result<u32, PixlError> {
        let r = v.round();
        if !r.is_finite() || r < 1.0 || r > f64::from(u32::MAX) {
            return Err(PixlError::invalid(
                "source.viewBox",
                format!(
                    "the canvas size {v} is not a whole number of pixels from 1 to {}",
                    u32::MAX
                ),
            ));
        }
        Ok(r as u32)
    };
    let (width, height) = (round_dim(doc_w_f)?, round_dim(doc_h_f)?);
    Cap::new(limits.as_ref(), "document").check(u64::from(width), u64::from(height))?;

    let move_ = SpaceMove::out_of_named(
        &ColourSpaceRef::Srgb,
        3,
        RenderingIntent::RelativeColorimetric,
        false,
    )?;
    let (sheet, notes) = styles(&nodes, cancel)?;
    let mut imp = Imp {
        nodes: &nodes,
        sheet,
        reading: Reading::Whole,
        drawing: Vec::new(),
        by_id: HashMap::new(),
        move_,
        colour_cache: HashMap::new(),
        skipped: notes,
        seen: 0,
        cancel,
        threads: threads as usize,
        resampler,
        view: [doc_w_f, doc_h_f],
        root,
        parent: vec![None; nodes.len()],
        refs: 0,
        walking: 0,
        spent: 0,
        isolated: 0,
        noted_once: HashSet::new(),
        b: LowerBuilder::new(namespace),
        canvas: (width, height),
        emitted: 0,
        fonts,
        limits,
    };
    imp.index_ids(root);

    let root_props = imp.props_of(root);
    let root_aff = shift.then(imp.element_affine(root, &root_props));
    let root_style = imp.apply_inherited(&Style::default(), &root_props);
    imp.note_unread(root, &root_props);
    let mut top: Option<Uid> = None;
    if hidden_by(&root_props) {
        imp.note("<svg> skipped: display:none on the root hides the whole document".to_string());
    } else {
        let opacity = opacity_of(&root_props).unwrap_or(1.0);
        let mask = imp.masks(root, &root_props, root_aff)?;
        let ctx = Ctx {
            aff: root_aff,
            style: root_style,
        };
        let filter = root_props.filter();
        let whole = mask.is_none() && filter.is_none() && opacity == 1.0;
        let draw = |imp: &mut Imp| -> Result<Option<Uid>, PixlError> {
            let mut top = None;
            for child in imp.children_of(root) {
                top = imp.walk_node(child, &ctx, &mut Vec::new(), top)?;
            }
            Ok(top)
        };
        top = if whole {
            draw(&mut imp)?
        } else {
            let mut content = imp.group(draw)?;
            if let Some(value) = filter {
                content = imp.filtered(root, value, &ctx.style, root_aff, content)?;
            }
            content.map(|c| imp.composite(c, None, mask, (Blend::NORMAL, opacity)))
        };
    }
    // A path past the budget is not drawn by `bounds`; refuse it here.
    imp.spend(0)?;
    let picture = match top {
        Some(t) => t,
        None => blank((width, height), "empty", &mut imp.b),
    };
    let crop = imp.b.add(
        "crop",
        NodeKind::Crop(Crop {
            rect: canvas_rect([width, height]),
        }),
        &[("image", picture)],
        Vec::new(),
    );
    let Imp {
        mut b, skipped, ..
    } = imp;
    runs::gather(b.nodes_mut());
    let graph = b.finish(&[("picture", crop)]);
    let line = format!(
        "svg import: {width}x{height} canvas, {} nodes, {}, {} skipped",
        graph.nodes.len(),
        runs::said(&[&graph]),
        skipped.len()
    );
    Ok(SvgImportReport {
        graph,
        width,
        height,
        skipped,
        line,
    })
}

// ── Affine ───────────────────────────────────────────────────────────────────

/// A 2D affine `(x, y) ↦ (a·x + c·y + e, b·x + d·y + f)`, f64 inside.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Aff {
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
}

impl Aff {
    const IDENTITY: Aff = Aff {
        a: 1.0,
        b: 0.0,
        c: 0.0,
        d: 1.0,
        e: 0.0,
        f: 0.0,
    };

    fn translate(x: f64, y: f64) -> Aff {
        Aff {
            e: x,
            f: y,
            ..Aff::IDENTITY
        }
    }

    fn scale(x: f64, y: f64) -> Aff {
        Aff {
            a: x,
            b: 0.0,
            c: 0.0,
            d: y,
            e: 0.0,
            f: 0.0,
        }
    }

    fn rotate(deg: f64, cx: f64, cy: f64) -> Aff {
        let t = deg.to_radians();
        let (s, c) = t.sin_cos();
        let r = Aff {
            a: c,
            b: s,
            c: -s,
            d: c,
            e: 0.0,
            f: 0.0,
        };
        Aff::translate(cx, cy)
            .then(r)
            .then(Aff::translate(-cx, -cy))
    }

    /// `self ∘ other`: `other` applies to the point first.
    fn then(self, o: Aff) -> Aff {
        Aff {
            a: self.a * o.a + self.c * o.b,
            b: self.b * o.a + self.d * o.b,
            c: self.a * o.c + self.c * o.d,
            d: self.b * o.c + self.d * o.d,
            e: self.a * o.e + self.c * o.f + self.e,
            f: self.b * o.e + self.d * o.f + self.f,
        }
    }

    fn apply(self, p: [f64; 2]) -> [f64; 2] {
        [
            self.a * p[0] + self.c * p[1] + self.e,
            self.b * p[0] + self.d * p[1] + self.f,
        ]
    }

    fn det(self) -> f64 {
        self.a * self.d - self.b * self.c
    }

    /// Undoes this one; `None` when it collapses.
    fn inverse(self) -> Option<Aff> {
        let d = self.det();
        (d.is_finite() && d != 0.0).then_some(Aff {
            a: self.d / d,
            b: -self.b / d,
            c: -self.c / d,
            d: self.a / d,
            e: (self.c * self.f - self.d * self.e) / d,
            f: (self.b * self.e - self.a * self.f) / d,
        })
    }

    /// The geometric-mean axis scale, `√|det|` — how a stroke width stated in
    /// user units comes out of this affine.
    fn scale_mag(self) -> f64 {
        self.det().abs().sqrt()
    }
}

/// Parse a `transform` attribute into its affine; unknown functions are
/// named in the returned notes and skipped.
fn parse_transform(value: &str) -> (Aff, Vec<String>) {
    let mut out = Aff::IDENTITY;
    let mut notes: Vec<String> = Vec::new();
    let b = value.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b',') {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let start = i;
        while i < b.len() && (b[i].is_ascii_alphabetic()) {
            i += 1;
        }
        let name = &value[start..i];
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if name.is_empty() {
            notes.push(
                "a transform list that is not `name(numbers)…` is read up to there".to_string(),
            );
            break;
        }
        if i >= b.len() || b[i] != b'(' {
            notes.push(format!(
                "transform function `{name}` has no argument list — skipped"
            ));
            continue;
        }
        let args_start = i + 1;
        let mut depth = 0i32;
        while i < b.len() {
            if b[i] == b'(' {
                depth += 1;
            } else if b[i] == b')' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            i += 1;
        }
        let args = parse_numbers(&value[args_start..i.min(value.len())]);
        if i < b.len() {
            i += 1; // the closing paren
        }
        let mut one = |aff: Aff| out = out.then(aff);
        match name {
            "translate" => {
                let (x, y) = (
                    num(&args, 0, 0.0, "translate"),
                    num(&args, 1, 0.0, "translate"),
                );
                one(Aff::translate(x, y));
            }
            "scale" => {
                let x = num(&args, 0, 1.0, "scale");
                let y = num(&args, 1, x, "scale");
                one(Aff::scale(x, y));
            }
            "rotate" => {
                let a = num(&args, 0, 0.0, "rotate");
                if args.len() >= 3 {
                    one(Aff::rotate(a, args[1], args[2]));
                } else {
                    one(Aff::rotate(a, 0.0, 0.0));
                }
            }
            "matrix" => {
                if args.len() >= 6 {
                    one(Aff {
                        a: args[0],
                        b: args[1],
                        c: args[2],
                        d: args[3],
                        e: args[4],
                        f: args[5],
                    });
                } else {
                    notes.push("matrix() with fewer than 6 numbers — skipped".to_string());
                }
            }
            "skewX" => {
                let t = num(&args, 0, 0.0, "skewX").to_radians().tan();
                one(Aff {
                    c: t,
                    ..Aff::IDENTITY
                });
            }
            "skewY" => {
                let t = num(&args, 0, 0.0, "skewY").to_radians().tan();
                one(Aff {
                    b: t,
                    ..Aff::IDENTITY
                });
            }
            other => notes.push(format!(
                "transform function `{other}` is not read — skipped"
            )),
        }
    }
    (out, notes)
}

fn num(args: &[f64], i: usize, default: f64, _what: &str) -> f64 {
    match args.get(i) {
        Some(v) if v.is_finite() => *v,
        _ => default,
    }
}

// ── XML ──────────────────────────────────────────────────────────────────────

struct Node {
    /// The tag as written (`svg:rect` keeps its prefix here).
    qname: String,
    /// The local name (`rect`): namespace prefixes are stripped.
    name: String,
    attrs: Vec<(String, String)>,
    children: Vec<usize>,
    text: String,
    /// How much of the parent's `text` precedes this element.
    at: usize,
}

fn local_name(q: &str) -> String {
    match q.rfind(':') {
        Some(i) => q[i + 1..].to_string(),
        None => q.to_string(),
    }
}

/// A hand-rolled XML reader for the SVG subset: elements, attributes in
/// single or double quotes, comments, CDATA (kept as text), processing
/// instructions and a DOCTYPE (skipped), self-closing tags, and entity
/// references (`&amp;`/`&lt;`/`&gt;`/`&quot;`/`&apos;` and numeric) decoded
/// in attribute values and text. Every failure names its byte offset.
fn parse_xml(text: &str) -> Result<(Vec<Node>, Vec<usize>), (usize, String)> {
    let b = text.as_bytes();
    let err = |off: usize, msg: &str| (off, msg.to_string());
    let mut nodes: Vec<Node> = Vec::new();
    let mut roots: Vec<usize> = Vec::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut i = 0usize;
    if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        i = 3;
    }
    let find = |from: usize, needle: &[u8]| -> Option<usize> {
        if needle.is_empty() || from > b.len() {
            return None;
        }
        (from..=b.len().saturating_sub(needle.len())).find(|&s| &b[s..s + needle.len()] == needle)
    };
    while i < b.len() {
        if b[i] != b'<' {
            // Character data to the next markup.
            let start = i;
            while i < b.len() && b[i] != b'<' {
                i += 1;
            }
            let raw = &text[start..i];
            let decoded = decode_entities(raw, start)?;
            match stack.last() {
                Some(&top) => nodes[top].text.push_str(&decoded),
                None => {
                    if !decoded.trim().is_empty() {
                        return Err(err(start, "character data outside the root element"));
                    }
                }
            }
            continue;
        }
        if text[i..].starts_with("<!--") {
            match find(i + 4, b"-->") {
                Some(end) => i = end + 3,
                None => return Err(err(i, "unterminated comment")),
            }
        } else if text[i..].starts_with("<![CDATA[") {
            match find(i + 9, b"]]>") {
                Some(end) => {
                    if let Some(&top) = stack.last() {
                        nodes[top].text.push_str(&text[i + 9..end]);
                    }
                    i = end + 3;
                }
                None => return Err(err(i, "unterminated CDATA section")),
            }
        } else if text[i..].starts_with("<?") {
            match find(i + 2, b"?>") {
                Some(end) => i = end + 2,
                None => return Err(err(i, "unterminated processing instruction")),
            }
        } else if text[i..].starts_with("<!") {
            // A DOCTYPE: bracketed internal subsets may hold `>`s.
            let mut depth = 0i32;
            let mut j = i + 2;
            let mut closed = false;
            while j < b.len() {
                match b[j] {
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    b'>' if depth <= 0 => {
                        closed = true;
                        break;
                    }
                    _ => {}
                }
                j += 1;
            }
            if !closed {
                return Err(err(i, "unterminated DOCTYPE"));
            }
            i = j + 1;
        } else if text[i..].starts_with("</") {
            let start = i;
            i += 2;
            let name_start = i;
            while i < b.len() && is_name_char(b[i]) {
                i += 1;
            }
            let qname = &text[name_start..i];
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= b.len() || b[i] != b'>' {
                return Err(err(start, "malformed closing tag"));
            }
            i += 1;
            match stack.pop() {
                Some(top) if nodes[top].qname == qname => {}
                Some(top) => {
                    return Err(err(
                        start,
                        &format!(
                            "closing tag </{qname}> does not match <{}>",
                            nodes[top].qname
                        ),
                    ));
                }
                None => {
                    return Err(err(
                        start,
                        &format!("closing tag </{qname}> with no open element"),
                    ));
                }
            }
        } else {
            // A start or empty-element tag.
            let start = i;
            i += 1;
            let name_start = i;
            if i >= b.len() || !is_name_start(b[i]) {
                return Err(err(start, "expected an element name after `<`"));
            }
            while i < b.len() && is_name_char(b[i]) {
                i += 1;
            }
            let qname = text[name_start..i].to_string();
            let mut attrs: Vec<(String, String)> = Vec::new();
            let mut self_closing = false;
            loop {
                while i < b.len() && b[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= b.len() {
                    return Err(err(start, &format!("unterminated tag <{qname}>")));
                }
                if b[i] == b'>' {
                    i += 1;
                    break;
                }
                if b[i] == b'/' {
                    if i + 1 < b.len() && b[i + 1] == b'>' {
                        self_closing = true;
                        i += 2;
                        break;
                    }
                    return Err(err(i, &format!("stray `/` in tag <{qname}>")));
                }
                let a_start = i;
                if !is_name_start(b[i]) {
                    return Err(err(i, &format!("expected an attribute name in <{qname}>")));
                }
                while i < b.len() && is_name_char(b[i]) {
                    i += 1;
                }
                let a_name = local_name(&text[a_start..i]);
                while i < b.len() && b[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= b.len() || b[i] != b'=' {
                    return Err(err(
                        a_start,
                        &format!("attribute `{a_name}` in <{qname}> has no `=`"),
                    ));
                }
                i += 1;
                while i < b.len() && b[i].is_ascii_whitespace() {
                    i += 1;
                }
                if i >= b.len() || (b[i] != b'"' && b[i] != b'\'') {
                    return Err(err(
                        i,
                        &format!("attribute `{a_name}` in <{qname}> is unquoted"),
                    ));
                }
                let quote = b[i];
                let v_start = i + 1;
                i += 1;
                while i < b.len() && b[i] != quote {
                    if b[i] == b'<' {
                        return Err(err(
                            i,
                            &format!("`<` inside attribute `{a_name}` of <{qname}>"),
                        ));
                    }
                    i += 1;
                }
                if i >= b.len() {
                    return Err(err(
                        v_start,
                        &format!("unterminated value of attribute `{a_name}` in <{qname}>"),
                    ));
                }
                let raw = &text[v_start..i];
                i += 1; // closing quote
                let value = decode_entities(raw, v_start)?;
                attrs.push((a_name, value));
            }
            if nodes.len() >= MAX_ELEMENTS {
                return Err(err(start, &format!("more than {MAX_ELEMENTS} elements")));
            }
            let idx = nodes.len();
            nodes.push(Node {
                at: stack.last().map_or(0, |&top| nodes[top].text.len()),
                name: local_name(&qname),
                qname,
                attrs,
                children: Vec::new(),
                text: String::new(),
            });
            match stack.last() {
                Some(&top) => nodes[top].children.push(idx),
                None => roots.push(idx),
            }
            if !self_closing {
                if stack.len() >= MAX_DEPTH {
                    return Err(err(
                        start,
                        &format!("element nesting deeper than {MAX_DEPTH}"),
                    ));
                }
                stack.push(idx);
            }
        }
    }
    if let Some(&top) = stack.last() {
        return Err(err(
            b.len(),
            &format!("the element <{}> is never closed", nodes[top].qname),
        ));
    }
    Ok((nodes, roots))
}

fn is_name_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_' || c == b':'
}

fn is_name_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, b'_' | b':' | b'-' | b'.')
}

fn decode_entities(s: &str, base: usize) -> Result<String, (usize, String)> {
    if !s.contains('&') {
        return Ok(s.to_string());
    }
    let mut out = String::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < s.len() {
        if b[i] != b'&' {
            // Copy one UTF-8 char.
            let ch_len = utf8_len(b[i]);
            out.push_str(&s[i..(i + ch_len).min(s.len())]);
            i += ch_len;
            continue;
        }
        let start = i;
        let semi = match s[i..].find(';') {
            Some(p) => i + p,
            None => return Err((base + start, "unterminated entity reference".to_string())),
        };
        let ent = &s[start + 1..semi];
        let decoded: String = match ent {
            "amp" => "&".to_string(),
            "lt" => "<".to_string(),
            "gt" => ">".to_string(),
            "quot" => "\"".to_string(),
            "apos" => "'".to_string(),
            _ => {
                let cp =
                    if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                        u32::from_str_radix(hex, 16).ok()
                    } else if let Some(dec) = ent.strip_prefix('#') {
                        dec.parse::<u32>().ok()
                    } else {
                        None
                    };
                match cp.and_then(char::from_u32) {
                    Some(c) => c.to_string(),
                    None => {
                        return Err((
                            base + start,
                            format!("unknown or malformed entity `&{ent};`"),
                        ));
                    }
                }
            }
        };
        out.push_str(&decoded);
        i = semi + 1;
    }
    Ok(out)
}

fn utf8_len(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead >> 5 == 0b110 {
        2
    } else if lead >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

// ── Numbers and lengths ──────────────────────────────────────────────────────

/// Scan the numbers in `s` (SVG's packed forms: `10-5`, `.5.5`, `1e2-3`).
fn parse_numbers(s: &str) -> Vec<f64> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b',') {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        match scan_number(b, &mut i) {
            Some(v) => out.push(v),
            None => break,
        }
    }
    out
}

/// One SVG number at `*i`; `None` when no number starts there (cursor is
/// restored).
fn scan_number(b: &[u8], i: &mut usize) -> Option<f64> {
    let start = *i;
    if matches!(b.get(*i), Some(b'+' | b'-')) {
        *i += 1;
    }
    let mut digits = 0usize;
    let mut dot = false;
    let mut exp = false;
    while let Some(&c) = b.get(*i) {
        match c {
            b'0'..=b'9' => {
                digits += 1;
                *i += 1;
            }
            b'.' if !dot && !exp => {
                dot = true;
                *i += 1;
            }
            b'e' | b'E' if !exp && digits > 0 => {
                exp = true;
                *i += 1;
                if matches!(b.get(*i), Some(b'+' | b'-')) {
                    *i += 1;
                }
            }
            _ => break,
        }
    }
    if digits == 0 {
        *i = start;
        return None;
    }
    std::str::from_utf8(&b[start..*i])
        .ok()?
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

/// A plain length: a number, optionally suffixed `px`. Anything else (a
/// percentage, another unit) is not a plain length.
fn parse_plain_length(s: &str) -> Option<f64> {
    let t = s.trim();
    let t = t
        .strip_suffix("px")
        .or_else(|| t.strip_suffix("PX"))
        .unwrap_or(t)
        .trim();
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// A length in user units that may be in `em`, or percent, of the font size
/// `em`.
fn em_length(s: &str, em: f64) -> Option<f64> {
    match s.trim().strip_suffix("em") {
        Some(v) => v
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| v * em),
        None => parse_user_length(s, em),
    }
}

/// `font-weight` where `inherited` is what it inherits, `bolder` and
/// `lighter` by the table of CSS Fonts 4, 2.2.1.
fn weight(s: &str, inherited: u16) -> Option<u16> {
    match s.trim() {
        "normal" => Some(400),
        "bold" => Some(700),
        "bolder" => Some(match inherited {
            0..350 => 400,
            350..550 => 700,
            w => w.max(900),
        }),
        "lighter" => Some(match inherited {
            w @ 0..100 => w,
            100..550 => 100,
            550..750 => 400,
            _ => 700,
        }),
        n => n.parse::<u16>().ok().filter(|w| (1..=1000).contains(w)),
    }
}

/// A length in user units, percentages of `whole`.
fn parse_user_length(s: &str, whole: f64) -> Option<f64> {
    let t = s.trim();
    if let Some(p) = t.strip_suffix('%') {
        return p
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| v / 100.0 * whole);
    }
    parse_plain_length(t)
}

fn parse_alpha(s: &str) -> Option<f32> {
    let t = s.trim();
    let v: f64 = if let Some(p) = t.strip_suffix('%') {
        p.trim().parse().ok()?
    } else {
        t.parse().ok()?
    };
    if !v.is_finite() {
        return None;
    }
    let v = if t.ends_with('%') { v / 100.0 } else { v };
    Some(v.clamp(0.0, 1.0) as f32)
}

// ── Colours ──────────────────────────────────────────────────────────────────

/// A paint as stated, before resolution: `currentColor` stays symbolic until
/// the element's own `color` is known.
#[derive(Debug, Clone, PartialEq)]
enum PaintVal {
    None,
    Solid {
        rgb: [f32; 3],
        alpha: f32,
    },
    Url {
        id: String,
        fallback: Option<Box<PaintVal>>,
    },
    CurrentColor,
    Unknown(String),
    Inherit,
}

fn parse_paint(value: &str) -> PaintVal {
    let v = value.trim();
    let lower = v.to_ascii_lowercase();
    match lower.as_str() {
        "none" | "" => return PaintVal::None,
        "inherit" => return PaintVal::Inherit,
        "currentcolor" => return PaintVal::CurrentColor,
        "transparent" => {
            return PaintVal::Solid {
                rgb: [0.0, 0.0, 0.0],
                alpha: 0.0,
            };
        }
        _ => {}
    }
    if lower.starts_with("url(") {
        if let Some(close) = lower.find(')') {
            // An id keeps its case.
            let inner = v[4..close].trim().trim_matches(|c| c == '"' || c == '\'');
            let rest = lower[close + 1..].trim();
            // A fallback is a colour or `none`, never another `url()`.
            let fallback = match rest {
                "" => None,
                r if r.starts_with("url(") => Some(Box::new(PaintVal::Unknown(r.to_string()))),
                r => Some(Box::new(parse_paint(r))),
            };
            if let Some(id) = inner.strip_prefix('#') {
                return PaintVal::Url {
                    id: id.to_string(),
                    fallback,
                };
            }
            return PaintVal::Unknown(v.to_string());
        }
        return PaintVal::Unknown(v.to_string());
    }
    if let Some((rgb, alpha)) = parse_colour_plain(&lower, None) {
        return PaintVal::Solid { rgb, alpha };
    }
    PaintVal::Unknown(v.to_string())
}

/// A plain (non-paint-server) colour: hex, `rgb()`/`rgba()`, a named colour,
/// or `currentColor` against `current` when given. Returns sRGB-encoded
/// channels in `0..=1` and the colour's own alpha.
fn parse_colour_plain(v: &str, current: Option<[f32; 3]>) -> Option<([f32; 3], f32)> {
    let t = v.trim().to_lowercase();
    if t == "currentcolor" {
        return current.map(|c| (c, 1.0));
    }
    if t == "transparent" {
        return Some(([0.0, 0.0, 0.0], 0.0));
    }
    if let Some(hex) = t.strip_prefix('#') {
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let bytes = |s: &str| u8::from_str_radix(s, 16).ok();
        let chan = |x: u8| x as f32 / 255.0;
        return match hex.len() {
            3 => {
                let g = |i: usize| bytes(&hex[i..i + 1]).map(|x| chan(x * 17));
                Some(([g(0)?, g(1)?, g(2)?], 1.0))
            }
            4 => {
                let g = |i: usize| bytes(&hex[i..i + 1]).map(|x| chan(x * 17));
                Some(([g(0)?, g(1)?, g(2)?], g(3)?))
            }
            6 => Some((
                [
                    chan(bytes(&hex[0..2])?),
                    chan(bytes(&hex[2..4])?),
                    chan(bytes(&hex[4..6])?),
                ],
                1.0,
            )),
            8 => Some((
                [
                    chan(bytes(&hex[0..2])?),
                    chan(bytes(&hex[2..4])?),
                    chan(bytes(&hex[4..6])?),
                ],
                chan(bytes(&hex[6..8])?),
            )),
            _ => None,
        };
    }
    if t.starts_with("rgb(") || t.starts_with("rgba(") {
        let inner = t[t.find('(')? + 1..t.rfind(')')?].replace('/', " / ");
        let mut rgb = [0.0f32; 3];
        let mut alpha = 1.0f32;
        let toks: Vec<&str> = inner
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        let mut nums: Vec<&str> = Vec::new();
        let mut idx = 0usize;
        while idx < toks.len() {
            if toks[idx] == "/" {
                if let Some(a) = toks.get(idx + 1) {
                    alpha = parse_alpha(a)?;
                }
                break;
            }
            nums.push(toks[idx]);
            idx += 1;
        }
        if nums.len() < 3 {
            return None;
        }
        for (i, tok) in nums.iter().take(3).enumerate() {
            rgb[i] = if let Some(p) = tok.strip_suffix('%') {
                (p.parse::<f64>().ok()? / 100.0).clamp(0.0, 1.0) as f32
            } else {
                (tok.parse::<f64>().ok()? / 255.0).clamp(0.0, 1.0) as f32
            };
        }
        if nums.len() >= 4 {
            alpha = parse_alpha(nums[3])?;
        }
        return Some((rgb, alpha));
    }
    named_colour(&t).map(|c| (c, 1.0))
}

/// The named-colour table, as data: the CSS basic 16 first, then common
/// extended names (greys under both spellings). Values are sRGB bytes.
const NAMED: &[(&str, [u8; 3])] = &[
    ("black", [0, 0, 0]),
    ("silver", [192, 192, 192]),
    ("gray", [128, 128, 128]),
    ("grey", [128, 128, 128]),
    ("white", [255, 255, 255]),
    ("maroon", [128, 0, 0]),
    ("red", [255, 0, 0]),
    ("purple", [128, 0, 128]),
    ("fuchsia", [255, 0, 255]),
    ("magenta", [255, 0, 255]),
    ("green", [0, 128, 0]),
    ("lime", [0, 255, 0]),
    ("olive", [128, 128, 0]),
    ("yellow", [255, 255, 0]),
    ("navy", [0, 0, 128]),
    ("blue", [0, 0, 255]),
    ("teal", [0, 128, 128]),
    ("aqua", [0, 255, 255]),
    ("cyan", [0, 255, 255]),
    ("orange", [255, 165, 0]),
    ("pink", [255, 192, 203]),
    ("brown", [165, 42, 42]),
    ("gold", [255, 215, 0]),
    ("violet", [238, 130, 238]),
    ("indigo", [75, 0, 130]),
    ("coral", [255, 127, 80]),
    ("salmon", [250, 128, 114]),
    ("khaki", [240, 230, 140]),
    ("beige", [245, 245, 220]),
    ("ivory", [255, 255, 240]),
    ("lavender", [230, 230, 250]),
    ("turquoise", [64, 224, 208]),
    ("crimson", [220, 20, 60]),
    ("darkgray", [169, 169, 169]),
    ("darkgrey", [169, 169, 169]),
    ("lightgray", [211, 211, 211]),
    ("lightgrey", [211, 211, 211]),
    ("dimgray", [105, 105, 105]),
    ("dimgrey", [105, 105, 105]),
    ("slategray", [112, 128, 144]),
    ("slategrey", [112, 128, 144]),
    ("steelblue", [70, 130, 180]),
    ("skyblue", [135, 206, 235]),
    ("seagreen", [46, 139, 87]),
    ("forestgreen", [34, 139, 34]),
    ("darkred", [139, 0, 0]),
    ("darkblue", [0, 0, 139]),
    ("darkgreen", [0, 100, 0]),
    ("lightblue", [173, 216, 230]),
    ("lightgreen", [144, 238, 144]),
    ("lightyellow", [255, 255, 224]),
    ("hotpink", [255, 105, 180]),
    ("deeppink", [255, 20, 147]),
    ("tomato", [255, 99, 71]),
    ("orchid", [218, 112, 214]),
    ("plum", [221, 160, 221]),
    ("tan", [210, 180, 140]),
    ("chocolate", [210, 105, 30]),
    ("peru", [205, 133, 63]),
    ("sienna", [160, 82, 45]),
    ("royalblue", [65, 105, 225]),
    ("midnightblue", [25, 25, 112]),
    ("rebeccapurple", [102, 51, 153]),
];

fn named_colour(name: &str) -> Option<[f32; 3]> {
    NAMED.iter().find(|(n, _)| *n == name).map(|(_, c)| {
        [
            c[0] as f32 / 255.0,
            c[1] as f32 / 255.0,
            c[2] as f32 / 255.0,
        ]
    })
}

// ── Style ────────────────────────────────────────────────────────────────────

/// The inherited presentation style an element carries down the tree.
#[derive(Debug, Clone)]
struct Style {
    fill: PaintVal,
    stroke: PaintVal,
    stroke_width: f64,
    cap: LineCap,
    join: LineJoin,
    miter_limit: f64,
    dashes: Vec<f64>,
    dash_offset: f64,
    fill_opacity: f32,
    stroke_opacity: f32,
    fill_rule: DocFillRule,
    /// The `color` property, sRGB-encoded (for `currentColor`).
    color: [f32; 3],
    /// The `font-family` list as written.
    font_family: Option<String>,
    /// The `font-size` in user units (CSS's initial 16 where none is stated).
    font_size: f64,
    /// `font-weight`, `1..=1000`.
    font_weight: u16,
    slant: SvgSlant,
    /// User units.
    letter_spacing: f64,
    /// User units.
    word_spacing: f64,
    anchor: Anchor,
    /// `xml:space="preserve"`.
    preserve: bool,
    /// The values of [`MARKERS`]; `None` for `none`.
    markers: [Option<String>; 3],
    order: [Phase; 3],
}

/// `text-anchor`.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Anchor {
    Start,
    Middle,
    End,
}

impl Style {
    /// Whether a fill and a stroke are both drawn and one layer cannot hold
    /// them.
    fn in_two(&self) -> bool {
        let opaque = match &self.fill {
            PaintVal::Solid { alpha, .. } => *alpha == 1.0,
            PaintVal::CurrentColor => true,
            PaintVal::Url { .. } => false,
            PaintVal::None | PaintVal::Inherit | PaintVal::Unknown(_) => return false,
        };
        let stroke = match &self.stroke {
            PaintVal::Solid { .. } | PaintVal::CurrentColor => true,
            PaintVal::Url { .. } => false,
            PaintVal::None | PaintVal::Inherit | PaintVal::Unknown(_) => return false,
        };
        let fill_under = self.order.iter().find(|p| **p != Phase::Markers) == Some(&Phase::Fill);
        !(opaque && stroke && fill_under && self.fill_opacity == 1.0)
    }
}

impl Default for Style {
    fn default() -> Style {
        Style {
            fill: PaintVal::Solid {
                rgb: [0.0, 0.0, 0.0],
                alpha: 1.0,
            },
            stroke: PaintVal::None,
            stroke_width: 1.0,
            cap: LineCap::Butt,
            join: LineJoin::Miter,
            miter_limit: 4.0,
            dashes: Vec::new(),
            dash_offset: 0.0,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
            fill_rule: DocFillRule::NonZero,
            color: [0.0, 0.0, 0.0],
            font_family: None,
            font_size: 16.0,
            font_weight: 400,
            slant: SvgSlant::Upright,
            letter_spacing: 0.0,
            word_spacing: 0.0,
            anchor: Anchor::Start,
            preserve: false,
            markers: [None, None, None],
            order: PAINT_ORDER.map(|p| p.1),
        }
    }
}

/// An element's stated properties: presentation attributes first, the inline
/// `style=""` declarations after (and therefore winning).
struct Props(Vec<(String, String)>);

/// A property (lower case), its value, and whether it is `!important`.
type Declaration = (String, String, bool);

/// Bytes a copy of `block` takes.
fn held(block: &[Declaration]) -> usize {
    let each = |(prop, value, _): &Declaration| {
        std::mem::size_of::<Declaration>() + prop.len() + value.len()
    };
    block.iter().map(each).sum()
}

/// The declarations of a style block or a `style` attribute.
fn declarations(block: &str) -> Vec<Declaration> {
    block
        .split(';')
        .filter_map(|decl| decl.split_once(':'))
        .filter_map(|(prop, value)| {
            let prop = prop.trim().to_lowercase();
            let (value, important) = match value.rsplit_once('!') {
                Some((v, word)) if word.trim().eq_ignore_ascii_case("important") => (v, true),
                _ => (value, false),
            };
            (!prop.is_empty()).then(|| (prop, value.trim().to_string(), important))
        })
        .collect()
}

/// One simple selector run (`rect.a#b[href]:first-child`).
#[derive(Default)]
struct Compound {
    /// `None` is any element.
    name: Option<String>,
    id: Option<String>,
    classes: Vec<String>,
    tests: Vec<Test>,
}

/// What a selector asks of an element beside its name, id and classes.
enum Test {
    Attribute {
        name: String,
        how: Compare,
    },
    /// Its place among its siblings (from 1) is `every`·n + `from` for an n
    /// of 0 or more.
    Nth {
        every: i64,
        from: i64,
        /// Counted from the last.
        back: bool,
        /// Among the siblings of its own name.
        named: bool,
    },
    Root,
    Empty,
    Not(Vec<Compound>),
}

/// How an attribute's value stands to a selector's.
enum Compare {
    Stated,
    Is(String),
    /// One of its words is.
    Word(String),
    /// It is, or begins so before a `-`.
    Language(String),
    Begins(String),
    Ends(String),
    Holds(String),
}

/// How a compound stands to the one after it.
#[derive(Clone, Copy)]
enum Within {
    Descendant,
    Child,
    /// The element just before it.
    Next,
    /// An element before it.
    Later,
}

/// A selector: the element's own compound, and those that lead to it, nearest
/// first.
struct Selector {
    own: Compound,
    above: Vec<(Within, Compound)>,
}

/// The CSS name `text` begins with (it may be empty), and the rest.
fn ident(text: &str) -> (&str, &str) {
    let end = text.find(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_' || !c.is_ascii()));
    text.split_at(end.unwrap_or(text.len()))
}

/// The byte places of `text` outside quotes, brackets and parentheses, with
/// their characters.
fn bare(text: &str) -> impl Iterator<Item = (usize, char)> + '_ {
    let (mut quote, mut depth) = (None, 0usize);
    text.char_indices().filter(move |(_, c)| {
        let free = quote.is_none() && depth == 0;
        match (quote, c) {
            (Some(q), c) if q == *c => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(*c),
            (None, '(' | '[') => depth += 1,
            (None, ')' | ']') => depth = depth.saturating_sub(1),
            (None, _) => {}
        }
        free || (quote.is_none() && depth == 0)
    })
}

/// What the bracket `text` begins with holds, and what follows it.
fn enclosed(text: &str) -> Option<(&str, &str)> {
    let end = bare(text).find(|(_, c)| matches!(c, ')' | ']'))?.0;
    Some((&text[1..end], &text[end + 1..]))
}

/// `list` at its commas.
fn listed(list: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut from = 0;
    for (i, _) in bare(list).filter(|(_, c)| *c == ',') {
        out.push(&list[from..i]);
        from = i + 1;
    }
    out.push(&list[from..]);
    out
}

/// The inside of `[…]`.
fn attribute_test(text: &str) -> Option<Test> {
    #[allow(clippy::type_complexity)]
    const HOW: [(&str, fn(String) -> Compare); 6] = [
        ("~=", Compare::Word),
        ("|=", Compare::Language),
        ("^=", Compare::Begins),
        ("$=", Compare::Ends),
        ("*=", Compare::Holds),
        ("=", Compare::Is),
    ];
    let (name, rest) = ident(text.trim());
    if name.is_empty() {
        return None;
    }
    let rest = rest.trim();
    let how = if rest.is_empty() {
        Compare::Stated
    } else {
        let (how, value) = HOW
            .iter()
            .find_map(|(op, how)| rest.strip_prefix(op).map(|v| (how, v.trim())))?;
        let quoted = |q: char| value.strip_prefix(q).and_then(|v| v.strip_suffix(q));
        let value = match quoted('"').or_else(|| quoted('\'')) {
            Some(v) => v,
            None if ident(value).1.is_empty() => value,
            None => return None,
        };
        how(value.to_string())
    };
    Some(Test::Attribute {
        name: name.to_string(),
        how,
    })
}

/// `even`, `odd`, or `an+b` as (a, b).
fn nth(text: &str) -> Option<(i64, i64)> {
    let text: String = text.to_lowercase().split_whitespace().collect();
    let whole = |s: &str| s.parse::<i32>().ok().map(i64::from);
    match text.as_str() {
        "even" => Some((2, 0)),
        "odd" => Some((2, 1)),
        t => match t.split_once('n') {
            None => Some((0, whole(t)?)),
            Some((every, from)) => Some((
                match every {
                    "" | "+" => 1,
                    "-" => -1,
                    e => whole(e)?,
                },
                if from.is_empty() { 0 } else { whole(from)? },
            )),
        },
    }
}

/// What the pseudo-class `:name(args)` asks. `None` for one that depends on
/// more than the document (`:hover`) or is not read.
fn pseudo_class(name: &str, args: Option<&str>, negated: usize) -> Option<Vec<Test>> {
    let place = |(every, from): (i64, i64), back: bool, named: bool| Test::Nth {
        every,
        from,
        back,
        named,
    };
    Some(match (name, args) {
        ("root", None) => vec![Test::Root],
        ("empty", None) => vec![Test::Empty],
        ("first-child", None) => vec![place((0, 1), false, false)],
        ("last-child", None) => vec![place((0, 1), true, false)],
        ("only-child", None) => [false, true].map(|b| place((0, 1), b, false)).into(),
        ("first-of-type", None) => vec![place((0, 1), false, true)],
        ("last-of-type", None) => vec![place((0, 1), true, true)],
        ("only-of-type", None) => [false, true].map(|b| place((0, 1), b, true)).into(),
        ("nth-child", Some(a)) => vec![place(nth(a)?, false, false)],
        ("nth-last-child", Some(a)) => vec![place(nth(a)?, true, false)],
        ("nth-of-type", Some(a)) => vec![place(nth(a)?, false, true)],
        ("nth-last-of-type", Some(a)) => vec![place(nth(a)?, true, true)],
        ("not", Some(a)) if negated < MAX_NEGATED => {
            let each = listed(a).into_iter().map(|s| {
                let (compound, rest) = parse_compound(s.trim(), negated + 1)?;
                rest.is_empty().then_some(compound)
            });
            vec![Test::Not(each.collect::<Option<_>>()?)]
        }
        _ => return None,
    })
}

/// The compound `text` begins with, `negated` deep in `:not()`s, and the rest;
/// `None` for what is not read.
fn parse_compound(text: &str, negated: usize) -> Option<(Compound, &str)> {
    let mut out = Compound::default();
    let mut rest = match text.strip_prefix('*') {
        Some(rest) => rest,
        None => {
            let (name, rest) = ident(text);
            out.name = (!name.is_empty()).then(|| name.to_string());
            rest
        }
    };
    while let Some(kind @ ('.' | '#' | '[' | ':')) = rest.chars().next() {
        if kind == '[' {
            let (inside, after) = enclosed(rest)?;
            out.tests.push(attribute_test(inside)?);
            rest = after;
            continue;
        }
        let (word, after) = ident(&rest[1..]);
        if word.is_empty() {
            return None;
        }
        rest = after;
        match kind {
            '.' => out.classes.push(word.to_string()),
            '#' => out.id = Some(word.to_string()),
            _ => {
                let args = if rest.starts_with('(') {
                    let (args, after) = enclosed(rest)?;
                    rest = after;
                    Some(args)
                } else {
                    None
                };
                out.tests.extend(pseudo_class(word, args, negated)?);
            }
        }
    }
    (rest.len() < text.len()).then_some((out, rest))
}

fn parse_selector(text: &str) -> Option<Selector> {
    let (mut own, mut rest) = parse_compound(text.trim(), 0)?;
    let mut above = Vec::new();
    while !rest.is_empty() {
        let next = rest.trim_start();
        let within = match next.chars().next()? {
            '>' => Within::Child,
            '+' => Within::Next,
            '~' => Within::Later,
            _ if next.len() < rest.len() => Within::Descendant,
            _ => return None,
        };
        let next = match within {
            Within::Descendant => next,
            Within::Child | Within::Next | Within::Later => next[1..].trim_start(),
        };
        let (compound, after) = parse_compound(next, 0)?;
        above.push((within, std::mem::replace(&mut own, compound)));
        rest = after;
    }
    above.reverse();
    Some(Selector { own, above })
}

/// Where an element stands among its siblings: its parent, then its place from
/// 1 and their number, among all of them and among those of its name.
#[derive(Clone, Copy)]
struct Place {
    parent: Option<usize>,
    all: (usize, usize),
    named: (usize, usize),
}

/// The document's elements, with where each stands.
struct Tree<'a> {
    nodes: &'a [Node],
    places: Vec<Place>,
}

impl<'a> Tree<'a> {
    fn of(nodes: &'a [Node]) -> Tree<'a> {
        let alone = Place {
            parent: None,
            all: (1, 1),
            named: (1, 1),
        };
        let mut places = vec![alone; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            let mut names: HashMap<&str, usize> = HashMap::new();
            for (k, c) in n.children.iter().enumerate() {
                let nth = names.entry(&nodes[*c].name).or_insert(0);
                *nth += 1;
                places[*c] = Place {
                    parent: Some(i),
                    all: (k + 1, n.children.len()),
                    named: (*nth, 0),
                };
            }
            for c in &n.children {
                places[*c].named.1 = names[nodes[*c].name.as_str()];
            }
        }
        Tree { nodes, places }
    }

    /// The elements `within` of `i`, nearest first.
    fn leading(&self, i: usize, within: Within) -> Box<dyn Iterator<Item = usize> + '_> {
        let place = self.places[i];
        let up = move |i: usize| self.places[i].parent;
        let before = place
            .parent
            .map_or(&[][..], |p| &self.nodes[p].children[..place.all.0 - 1]);
        match within {
            Within::Child => Box::new(place.parent.into_iter()),
            Within::Descendant => Box::new(std::iter::successors(place.parent, move |p| up(*p))),
            Within::Next => Box::new(before.last().copied().into_iter()),
            Within::Later => Box::new(before.iter().rev().copied()),
        }
    }
}

impl Selector {
    /// How many ids, classes and names it states: the greater wins.
    fn weight(&self) -> [usize; 3] {
        let mut w = self.own.weight();
        for (_, c) in &self.above {
            w = add(w, c.weight());
        }
        w
    }

    /// Whether `idx` is one of its elements. Each element looked at on the way
    /// takes one of `left`; at 0 the answer is no.
    fn matches(&self, tree: &Tree, idx: usize, left: &mut u64) -> bool {
        if *left == 0 {
            return false;
        }
        *left -= 1;
        if !self.own.matches(tree, idx) {
            return false;
        }
        let mut at = BTreeSet::from([idx]);
        for (within, compound) in &self.above {
            let mut leading = BTreeSet::new();
            for i in at {
                for l in tree.leading(i, *within) {
                    if *left == 0 {
                        return false;
                    }
                    *left -= 1;
                    leading.insert(l);
                }
            }
            leading.retain(|l| compound.matches(tree, *l));
            at = leading;
        }
        !at.is_empty()
    }
}

fn add(a: [usize; 3], b: [usize; 3]) -> [usize; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

impl Compound {
    fn weight(&self) -> [usize; 3] {
        let own = [
            usize::from(self.id.is_some()),
            self.classes.len(),
            usize::from(self.name.is_some()),
        ];
        self.tests.iter().fold(own, |w, t| match t {
            Test::Not(of) => add(w, of.iter().map(Compound::weight).max().unwrap_or([0; 3])),
            Test::Attribute { .. } | Test::Nth { .. } | Test::Root | Test::Empty => {
                add(w, [0, 1, 0])
            }
        })
    }

    fn matches(&self, tree: &Tree, idx: usize) -> bool {
        let node = &tree.nodes[idx];
        let stated = |name: &str| {
            let found = node.attrs.iter().find(|(k, _)| k == name);
            found.map(|(_, v)| v.as_str())
        };
        let attr = |name: &str| stated(name).unwrap_or("");
        self.name.as_ref().is_none_or(|n| *n == node.name)
            && self.id.as_ref().is_none_or(|i| i == attr("id"))
            && self
                .classes
                .iter()
                .all(|c| attr("class").split_whitespace().any(|have| have == c))
            && self.tests.iter().all(|t| match t {
                Test::Attribute { name, how } => stated(name).is_some_and(|v| how.holds(v)),
                Test::Nth {
                    every,
                    from,
                    back,
                    named,
                } => {
                    let place = tree.places[idx];
                    let (nth, of) = if *named { place.named } else { place.all };
                    let nth = if *back { of + 1 - nth } else { nth };
                    let past = nth as i64 - from;
                    match every {
                        0 => past == 0,
                        e => past % e == 0 && past / e >= 0,
                    }
                }
                Test::Root => tree.places[idx].parent.is_none(),
                Test::Empty => node.children.is_empty() && node.text.is_empty(),
                Test::Not(of) => !of.iter().any(|c| c.matches(tree, idx)),
            })
    }
}

impl Compare {
    fn holds(&self, value: &str) -> bool {
        match self {
            Compare::Stated => true,
            Compare::Is(v) => value == v,
            Compare::Word(v) => value.split_whitespace().any(|w| w == v),
            Compare::Language(v) => value
                .strip_prefix(v.as_str())
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('-')),
            // An empty value matches nothing (CSS Selectors 3, 6.3.2).
            Compare::Begins(v) => !v.is_empty() && value.starts_with(v.as_str()),
            Compare::Ends(v) => !v.is_empty() && value.ends_with(v.as_str()),
            Compare::Holds(v) => !v.is_empty() && value.contains(v.as_str()),
        }
    }
}

/// What the document's `<style>` elements declare for each node, the winning
/// declaration last, and notes on what was not read.
fn styles(
    nodes: &[Node],
    cancel: Cancel,
) -> Result<(Vec<Vec<Declaration>>, Vec<String>), PixlError> {
    let mut notes = Vec::new();
    let mut rules: Vec<(Selector, Vec<Declaration>)> = Vec::new();
    let mut held_together = 0usize;
    let mut hold = |block: &[Declaration]| {
        held_together = held_together.saturating_add(held(block));
        if held_together > MAX_STATED {
            return Err(PixlError::invalid(
                "source",
                format!("its style rules state over {MAX_STATED} bytes"),
            ));
        }
        Ok(())
    };
    for node in nodes.iter().filter(|n| n.name == "style") {
        let mut css = String::new();
        let mut rest = node.text.as_str();
        while let Some((before, after)) = rest.split_once("/*") {
            css.push_str(before);
            rest = after.split_once("*/").map_or("", |(_, a)| a);
        }
        css.push_str(rest);
        let mut rest = css.trim_start();
        while !rest.is_empty() {
            if rest.starts_with('@') {
                let end = rest.find([';', '{']).unwrap_or(rest.len());
                notes.push(format!(
                    "<style>: the at-rule `{}` is not imported",
                    rest[..end].trim()
                ));
                rest = after_at_rule(&rest[end..]).trim_start();
                continue;
            }
            let Some((selectors, after)) = rest.split_once('{') else {
                break;
            };
            let (block, after) = after.split_once('}').unwrap_or((after, ""));
            let block = declarations(block);
            for s in listed(selectors) {
                match parse_selector(s) {
                    Some(parsed) => {
                        hold(&block)?;
                        rules.push((parsed, block.clone()));
                    }
                    None => notes.push(format!(
                        "<style>: the selector `{}` is not imported",
                        s.trim()
                    )),
                }
            }
            if rules.len() > MAX_RULES {
                return Err(PixlError::invalid(
                    "source",
                    format!("states over {MAX_RULES} style rules"),
                ));
            }
            rest = after.trim_start();
        }
    }
    // A stable sort: of equal weight, the later rule wins.
    rules.sort_by_key(|(s, _)| s.weight());
    let tree = Tree::of(nodes);
    let mut left = MAX_STEPS;
    let mut out = Vec::with_capacity(nodes.len());
    for i in 0..nodes.len() {
        cancel.check("svg import")?;
        let mut stated = Vec::new();
        for (selector, block) in &rules {
            if selector.matches(&tree, i, &mut left) {
                hold(block)?;
                stated.extend(block.iter().cloned());
            }
        }
        if left == 0 {
            return Err(PixlError::invalid(
                "source",
                format!("its style rules take over {MAX_STEPS} steps to match"),
            ));
        }
        out.push(stated);
    }
    Ok((out, notes))
}

/// What follows an at-rule, from its `;` or its block on.
fn after_at_rule(rest: &str) -> &str {
    let mut depth = 0usize;
    for (i, c) in rest.char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth <= 1 => return &rest[i + 1..],
            '}' => depth -= 1,
            ';' if depth == 0 => return &rest[i + 1..],
            _ => {}
        }
    }
    ""
}

impl Props {
    /// These, but for how the element as a whole meets what is under it.
    fn bare(&self) -> Props {
        let own = |(k, _): &&(String, String)| {
            !matches!(k.as_str(), "opacity" | "mix-blend-mode" | "filter")
        };
        Props(self.0.iter().filter(own).cloned().collect())
    }

    /// The `filter` value, where there is one.
    fn filter(&self) -> Option<&str> {
        self.get("filter")
            .map(str::trim)
            .filter(|v| !matches!(*v, "" | "none"))
    }

    fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

fn hidden_by(props: &Props) -> bool {
    let disp = props.get("display").map(|v| v.trim().to_lowercase());
    let vis = props.get("visibility").map(|v| v.trim().to_lowercase());
    disp.as_deref() == Some("none") || matches!(vis.as_deref(), Some("hidden" | "collapse"))
}

fn opacity_of(props: &Props) -> Option<f32> {
    props.get("opacity").and_then(parse_alpha)
}

/// The `mix-blend-mode` map; an absent attribute is Normal, a stated mode
/// outside the map is refused rather than silently falling back to Normal.
fn blend_of(props: &Props, desc: &str) -> Result<Blend, PixlError> {
    let Some(v) = props.get("mix-blend-mode") else {
        return Ok(Blend::NORMAL);
    };
    let mode = match v.trim().to_lowercase().as_str() {
        "normal" => return Ok(Blend::NORMAL),
        "multiply" => BlendMode::Multiply,
        "screen" => BlendMode::Screen,
        "overlay" => BlendMode::Overlay,
        "darken" => BlendMode::Darken,
        "lighten" => BlendMode::Lighten,
        "difference" => BlendMode::Difference,
        "soft-light" => BlendMode::SoftLight,
        "hard-light" => BlendMode::HardLight,
        "color-burn" => BlendMode::ColourBurn,
        "color-dodge" => BlendMode::ColourDodge,
        "exclusion" => BlendMode::Exclusion,
        other => {
            return Err(PixlError::invalid(
                "source.mix-blend-mode",
                format!(
                    "{desc}: mix-blend-mode `{other}` is not in this importer's map — state normal, multiply, screen, overlay, darken, lighten, difference, soft-light, hard-light, color-burn, color-dodge or exclusion"
                ),
            ));
        }
    };
    Ok(Blend {
        mode,
        space: GradeSpace::Encoded {
            space: ColourSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
    })
}

// ── Path building ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
struct KF {
    anchor: [f64; 2],
    in_ctrl: [f64; 2],
    out_ctrl: [f64; 2],
}

fn corner(p: [f64; 2]) -> KF {
    KF {
        anchor: p,
        in_ctrl: p,
        out_ctrl: p,
    }
}

/// A subpath as stated, for markers: every command ends at a vertex, those
/// the knots leave out (a segment of no length) included.
#[derive(Debug, Clone)]
struct Run {
    from: [f64; 2],
    /// Whether `from` is a vertex of its own, which it is not where a command
    /// follows a closepath.
    starts: bool,
    segs: Vec<Seg>,
    closed: bool,
}

#[derive(Debug, Clone, Copy)]
struct Seg {
    to: [f64; 2],
    /// The directions it leaves and arrives in; `None` for no length.
    dirs: Option<[[f64; 2]; 2]>,
}

impl Seg {
    /// The segment with the control points `p`, its ends first and last.
    fn new(p: &[[f64; 2]]) -> Seg {
        let (from, to) = (p[0], p[p.len() - 1]);
        let towards = |a: [f64; 2], b: [f64; 2]| (a != b).then(|| [b[0] - a[0], b[1] - a[1]]);
        let leaves = p.iter().find_map(|c| towards(from, *c));
        let arrives = p.iter().rev().find_map(|c| towards(*c, to));
        Seg {
            to,
            dirs: leaves.zip(arrives).map(|(a, b)| [a, b]),
        }
    }
}

#[derive(Debug, Clone)]
struct BSub {
    knots: Vec<KF>,
    closed: bool,
}

/// A path under construction in user units (the craft-libs `svg-paths`
/// conventions: relative commands and smooth reflections resolved here,
/// quadratics raised to cubics, arcs as cubics).
#[derive(Debug, Clone, Default)]
struct PathB {
    subs: Vec<BSub>,
    cur: Option<BSub>,
    at: [f64; 2],
    sub_start: [f64; 2],
    runs: Vec<Run>,
}

impl PathB {
    /// `seg` from the current point, on the run it belongs to.
    fn mark(&mut self, seg: Seg) {
        if self.runs.last().is_none_or(|r| r.closed) {
            self.runs.push(Run {
                from: self.at,
                starts: false,
                segs: Vec::new(),
                closed: false,
            });
        }
        if let Some(run) = self.runs.last_mut() {
            run.segs.push(seg);
        }
    }

    /// Each vertex and the way the path heads through it, in degrees (SVG 2,
    /// `orient: auto`): the bisector of what arrives and what leaves.
    fn vertices(&self) -> Vec<([f64; 2], f64)> {
        let heading = |d: [f64; 2]| d[1].atan2(d[0]);
        let mut out = Vec::new();
        for run in &self.runs {
            // A segment of no length heads as the one before it ends, else as
            // the one after it starts, else along x.
            let mut before = None;
            let filled: Vec<_> = run
                .segs
                .iter()
                .map(|s| {
                    before = s.dirs.map(|d| d[1]).or(before);
                    s.dirs.or(before.map(|d| [d, d]))
                })
                .collect();
            let mut after = [1.0, 0.0];
            let mut dirs: Vec<[[f64; 2]; 2]> = filled
                .into_iter()
                .rev()
                .map(|d| {
                    let d = d.unwrap_or([after, after]);
                    after = d[0];
                    d
                })
                .collect();
            dirs.reverse();
            let ends = std::iter::once(run.from).chain(run.segs.iter().map(|s| s.to));
            for (i, at) in ends.enumerate().skip(usize::from(!run.starts)) {
                let into = match i.checked_sub(1) {
                    Some(before) => dirs.get(before),
                    None => dirs.last().filter(|_| run.closed),
                };
                let out_of = dirs.get(i).or(dirs.first().filter(|_| run.closed));
                let angle = match (into.map(|d| heading(d[1])), out_of.map(|d| heading(d[0]))) {
                    (Some(a), Some(b)) if (a - b).abs() > std::f64::consts::PI => {
                        (a + b) / 2.0 + std::f64::consts::PI
                    }
                    (Some(a), Some(b)) => (a + b) / 2.0,
                    (Some(a), None) | (None, Some(a)) => a,
                    (None, None) => 0.0,
                };
                out.push((at, angle.to_degrees()));
            }
        }
        out
    }

    fn finish(&mut self) {
        if let Some(s) = self.cur.take()
            && !s.knots.is_empty()
        {
            self.subs.push(s);
        }
    }

    fn ensure(&mut self) {
        if self.cur.is_none() {
            self.cur = Some(BSub {
                knots: vec![corner(self.at)],
                closed: false,
            });
            self.sub_start = self.at;
        }
    }

    fn move_to(&mut self, p: [f64; 2]) {
        let droppable = match &self.cur {
            Some(s) => s.knots.len() <= 1 && !s.closed,
            None => true,
        };
        if droppable {
            self.cur = None;
        } else {
            self.finish();
        }
        self.cur = Some(BSub {
            knots: vec![corner(p)],
            closed: false,
        });
        self.at = p;
        self.sub_start = p;
        self.runs.push(Run {
            from: p,
            starts: true,
            segs: Vec::new(),
            closed: false,
        });
    }

    fn line_to(&mut self, p: [f64; 2]) {
        self.ensure();
        self.mark(Seg::new(&[self.at, p]));
        if let Some(s) = &mut self.cur {
            if s.knots.last().map(|k| k.anchor) == Some(p) {
                self.at = p;
                return;
            }
            s.knots.push(corner(p));
        }
        self.at = p;
    }

    fn cubic_to(&mut self, c1: [f64; 2], c2: [f64; 2], p: [f64; 2]) {
        self.ensure();
        self.mark(Seg::new(&[self.at, c1, c2, p]));
        if let Some(s) = &mut self.cur {
            if let Some(last) = s.knots.last_mut() {
                last.out_ctrl = c1;
            }
            s.knots.push(KF {
                anchor: p,
                in_ctrl: c2,
                out_ctrl: p,
            });
        }
        self.at = p;
    }

    fn quad_to(&mut self, q: [f64; 2], p: [f64; 2]) {
        let from = self.at;
        let c1 = [
            from[0] + (q[0] - from[0]) * (2.0 / 3.0),
            from[1] + (q[1] - from[1]) * (2.0 / 3.0),
        ];
        let c2 = [
            p[0] + (q[0] - p[0]) * (2.0 / 3.0),
            p[1] + (q[1] - p[1]) * (2.0 / 3.0),
        ];
        self.cubic_to(c1, c2, p);
    }

    fn arc_to(&mut self, rx: f64, ry: f64, rot_deg: f64, large: bool, sweep: bool, end: [f64; 2]) {
        let from = self.at;
        if from == end {
            return;
        }
        if rx <= 0.0 || ry <= 0.0 {
            self.line_to(end);
            return;
        }
        let Some((centre, theta1, delta)) =
            elliptical_params(from, end, rx, ry, rot_deg.to_radians(), large, sweep)
        else {
            self.line_to(end);
            return;
        };
        let phi = rot_deg.to_radians();
        let (sf, cf) = phi.sin_cos();
        let point = |th: f64| -> [f64; 2] {
            let (lx, ly) = (rx * th.cos(), ry * th.sin());
            [centre[0] + cf * lx - sf * ly, centre[1] + sf * lx + cf * ly]
        };
        let deriv = |th: f64| -> [f64; 2] {
            let (lx, ly) = (-rx * th.sin(), ry * th.cos());
            [cf * lx - sf * ly, sf * lx + cf * ly]
        };
        let n = ((delta.abs() / (std::f64::consts::FRAC_PI_2)).ceil() as usize).clamp(1, 4096);
        for i in 0..n {
            let a0 = theta1 + delta * (i as f64) / (n as f64);
            let a1 = theta1 + delta * ((i + 1) as f64) / (n as f64);
            let k = 4.0 / 3.0 * ((a1 - a0) / 4.0).tan();
            let (p0, p1) = (point(a0), point(a1));
            let (d0, d1) = (deriv(a0), deriv(a1));
            let c1 = [p0[0] + k * d0[0], p0[1] + k * d0[1]];
            let c2 = [p1[0] - k * d1[0], p1[1] - k * d1[1]];
            let endp = if i + 1 == n { end } else { p1 };
            self.cubic_to(c1, c2, endp);
        }
        // An arc is one segment, however many cubics hold it.
        if let Some(run) = self.runs.last_mut() {
            let pieces = run.segs.split_off(run.segs.len() - n);
            let dirs = pieces[0].dirs.zip(pieces[n - 1].dirs);
            run.segs.push(Seg {
                to: end,
                dirs: dirs.map(|(a, b)| [a[0], b[1]]),
            });
        }
    }

    fn close(&mut self) {
        self.ensure();
        self.mark(Seg::new(&[self.at, self.sub_start]));
        if let Some(run) = self.runs.last_mut() {
            run.closed = true;
        }
        if let Some(s) = &mut self.cur {
            s.closed = true;
        }
        self.finish();
        self.at = self.sub_start;
    }

    fn bake(self, aff: Aff, fill_rule: DocFillRule) -> VectorPath {
        let mut pb = self;
        pb.finish();
        let subpaths: Vec<Subpath> = pb
            .subs
            .into_iter()
            .enumerate()
            .map(|(i, s)| Subpath {
                closed: s.closed,
                knots: s
                    .knots
                    .into_iter()
                    .map(|k| {
                        let f = |p: [f64; 2]| {
                            let q = aff.apply(p);
                            [q[0] as f32, q[1] as f32]
                        };
                        Knot {
                            anchor: f(k.anchor),
                            in_ctrl: f(k.in_ctrl),
                            out_ctrl: f(k.out_ctrl),
                        }
                    })
                    .collect(),
                op: if i == 0 {
                    PathOp::Combine
                } else {
                    PathOp::Join
                },
            })
            .collect();
        VectorPath {
            subpaths,
            fill_rule,
            inverted: false,
        }
    }

    /// The control hull in user units.
    fn bbox(&self) -> Option<([f64; 2], [f64; 2])> {
        let mut lo = [f64::INFINITY; 2];
        let mut hi = [f64::NEG_INFINITY; 2];
        let mut any = false;
        let mut go = |p: [f64; 2]| {
            any = true;
            for i in 0..2 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        };
        for s in &self.subs {
            for k in &s.knots {
                go(k.anchor);
                go(k.in_ctrl);
                go(k.out_ctrl);
            }
        }
        if let Some(s) = &self.cur {
            for k in &s.knots {
                go(k.anchor);
                go(k.in_ctrl);
                go(k.out_ctrl);
            }
        }
        if any { Some((lo, hi)) } else { None }
    }
}

/// Endpoint → centre parametrisation (SVG F.6.5): centre, start angle and
/// signed sweep, following the craft-libs `svg-paths` conventions.
fn elliptical_params(
    p0: [f64; 2],
    p1: [f64; 2],
    rx: f64,
    ry: f64,
    phi: f64,
    large: bool,
    sweep: bool,
) -> Option<([f64; 2], f64, f64)> {
    if rx <= 0.0 || ry <= 0.0 {
        return None;
    }
    let (sf, cf) = phi.sin_cos();
    let dx = (p0[0] - p1[0]) / 2.0;
    let dy = (p0[1] - p1[1]) / 2.0;
    let (x1, y1) = (cf * dx + sf * dy, -sf * dx + cf * dy);
    let lambda = x1 * x1 / (rx * rx) + y1 * y1 / (ry * ry);
    let (rx, ry) = if lambda > 1.0 {
        let s = lambda.sqrt();
        (rx * s, ry * s)
    } else {
        (rx, ry)
    };
    let num = rx * rx * ry * ry - rx * rx * y1 * y1 - ry * ry * x1 * x1;
    let den = rx * rx * y1 * y1 + ry * ry * x1 * x1;
    if den <= 0.0 {
        return None;
    }
    let coef = if sweep != large { 1.0 } else { -1.0 } * (num.max(0.0) / den).sqrt();
    let (cxp, cyp) = (coef * rx * y1 / ry, -coef * ry * x1 / rx);
    let centre = [
        cf * cxp - sf * cyp + (p0[0] + p1[0]) / 2.0,
        sf * cxp + cf * cyp + (p0[1] + p1[1]) / 2.0,
    ];
    // The signed angle from u to v; atan2(det, dot).
    let sang = |ux: f64, uy: f64, vx: f64, vy: f64| (ux * vy - uy * vx).atan2(ux * vx + uy * vy);
    let (ux, uy) = ((x1 - cxp) / rx, (y1 - cyp) / ry);
    let (vx, vy) = ((-x1 - cxp) / rx, (-y1 - cyp) / ry);
    let theta = sang(1.0, 0.0, ux, uy);
    let ccw = sang(ux, uy, vx, vy).rem_euclid(std::f64::consts::TAU);
    let tau = std::f64::consts::TAU;
    let delta = if sweep {
        if ccw <= f64::EPSILON {
            if large { tau } else { f64::EPSILON }
        } else {
            ccw
        }
    } else if ccw >= tau - f64::EPSILON {
        if large { -tau } else { -f64::EPSILON }
    } else {
        ccw - tau
    };
    Some((centre, theta, delta))
}

/// Parse an SVG `d` attribute. Errors are the element's, not the
/// document's: the caller skips the shape and notes why.
fn parse_path_data(d: &str) -> Result<PathB, String> {
    struct P<'a> {
        b: &'a [u8],
        i: usize,
    }
    impl<'a> P<'a> {
        fn skip(&mut self) {
            while matches!(
                self.b.get(self.i),
                Some(b' ' | b'\t' | b'\r' | b'\n' | b',')
            ) {
                self.i += 1;
            }
        }
        fn num(&mut self) -> Result<f64, String> {
            self.skip();
            let mut j = self.i;
            match scan_number(self.b, &mut j) {
                Some(v) => {
                    self.i = j;
                    Ok(v)
                }
                None => Err(format!("expected a number at byte {}", self.i)),
            }
        }
        fn flag(&mut self) -> Result<bool, String> {
            self.skip();
            match self.b.get(self.i) {
                Some(b'0') => {
                    self.i += 1;
                    Ok(false)
                }
                Some(b'1') => {
                    self.i += 1;
                    Ok(true)
                }
                _ => Err(format!("arc flag must be 0 or 1 at byte {}", self.i)),
            }
        }
        /// The byte at the cursor after separators: a letter, a digit-like
        /// start, or `None` at the end.
        fn peek(&mut self) -> Option<u8> {
            self.skip();
            self.b.get(self.i).copied()
        }
    }

    let mut p = P {
        b: d.as_bytes(),
        i: 0,
    };
    let mut pb = PathB::default();
    let mut cur = [0.0f64; 2];
    let mut start = [0.0f64; 2];
    let mut prev_cubic: Option<[f64; 2]> = None;
    let mut prev_quad: Option<[f64; 2]> = None;
    let mut first = true;
    'outer: while let Some(cmd) = p.peek() {
        if !cmd.is_ascii_alphabetic() {
            return Err(format!(
                "unexpected character `{}` at byte {}",
                cmd as char, p.i
            ));
        }
        p.i += 1;
        let rel = cmd.is_ascii_lowercase();
        let mut eff = cmd.to_ascii_uppercase();
        if eff == b'Z' {
            if !first {
                pb.close();
                cur = start;
            }
            prev_cubic = None;
            prev_quad = None;
            continue 'outer;
        }
        if first && eff != b'M' {
            return Err("path data does not start with a moveto".to_string());
        }
        if !matches!(
            eff,
            b'M' | b'L' | b'H' | b'V' | b'C' | b'S' | b'Q' | b'T' | b'A'
        ) {
            return Err(format!("unknown path command `{}`", cmd as char));
        }
        'seg: loop {
            let pt = |p: &mut P, cur: [f64; 2]| -> Result<[f64; 2], String> {
                let (x, y) = (p.num()?, p.num()?);
                Ok(if rel {
                    [cur[0] + x, cur[1] + y]
                } else {
                    [x, y]
                })
            };
            match eff {
                b'M' => {
                    cur = pt(&mut p, cur)?;
                    start = cur;
                    pb.move_to(cur);
                    prev_cubic = None;
                    prev_quad = None;
                    eff = b'L'; // further pairs are implicit linetos
                }
                b'L' => {
                    cur = pt(&mut p, cur)?;
                    pb.line_to(cur);
                    prev_cubic = None;
                    prev_quad = None;
                }
                b'H' => {
                    let x = p.num()?;
                    cur = [if rel { cur[0] + x } else { x }, cur[1]];
                    pb.line_to(cur);
                    prev_cubic = None;
                    prev_quad = None;
                }
                b'V' => {
                    let y = p.num()?;
                    cur = [cur[0], if rel { cur[1] + y } else { y }];
                    pb.line_to(cur);
                    prev_cubic = None;
                    prev_quad = None;
                }
                b'C' => {
                    let c1 = pt(&mut p, cur)?;
                    let c2 = pt(&mut p, cur)?;
                    let end = pt(&mut p, cur)?;
                    pb.cubic_to(c1, c2, end);
                    prev_cubic = Some(c2);
                    prev_quad = None;
                    cur = end;
                }
                b'S' => {
                    let c1 = prev_cubic.map_or(cur, |c| [2.0 * cur[0] - c[0], 2.0 * cur[1] - c[1]]);
                    let c2 = pt(&mut p, cur)?;
                    let end = pt(&mut p, cur)?;
                    pb.cubic_to(c1, c2, end);
                    prev_cubic = Some(c2);
                    prev_quad = None;
                    cur = end;
                }
                b'Q' => {
                    let q = pt(&mut p, cur)?;
                    let end = pt(&mut p, cur)?;
                    pb.quad_to(q, end);
                    prev_quad = Some(q);
                    prev_cubic = None;
                    cur = end;
                }
                b'T' => {
                    let q = prev_quad.map_or(cur, |c| [2.0 * cur[0] - c[0], 2.0 * cur[1] - c[1]]);
                    let end = pt(&mut p, cur)?;
                    pb.quad_to(q, end);
                    prev_quad = Some(q);
                    prev_cubic = None;
                    cur = end;
                }
                b'A' => {
                    let rx = p.num()?.abs();
                    let ry = p.num()?.abs();
                    let rot = p.num()?;
                    let large = p.flag()?;
                    let sweep = p.flag()?;
                    let end = pt(&mut p, cur)?;
                    pb.arc_to(rx, ry, rot, large, sweep, end);
                    prev_cubic = None;
                    prev_quad = None;
                    cur = end;
                }
                _ => return Err(format!("unknown path command `{}`", eff as char)),
            }
            first = false;
            match p.peek() {
                None => break 'outer,
                Some(c) if c.is_ascii_alphabetic() => break 'seg,
                Some(c) if c.is_ascii_digit() || matches!(c, b'+' | b'-' | b'.') => continue 'seg,
                Some(c) => {
                    return Err(format!(
                        "unexpected character `{}` at byte {}",
                        c as char, p.i
                    ));
                }
            }
        }
    }
    if first {
        return Err("path data is empty".to_string());
    }
    Ok(pb)
}

// ── Gradients and patterns ───────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct GradStop {
    pos: Option<f64>,
    rgb: [f32; 3],
    alpha: f32,
}

#[derive(Debug, Clone, Copy)]
struct BBox {
    lo: [f64; 2],
    hi: [f64; 2],
}

impl BBox {
    fn w(self) -> f64 {
        self.hi[0] - self.lo[0]
    }
    fn h(self) -> f64 {
        self.hi[1] - self.lo[1]
    }
    fn with(self, o: BBox) -> BBox {
        BBox {
            lo: [0, 1].map(|i| self.lo[i].min(o.lo[i])),
            hi: [0, 1].map(|i| self.hi[i].max(o.hi[i])),
        }
    }
    /// The unit square onto this box.
    fn unit(self) -> Aff {
        Aff::translate(self.lo[0], self.lo[1]).then(Aff::scale(self.w(), self.h()))
    }
}

// ── The importer ─────────────────────────────────────────────────────────────

#[derive(Clone)]
struct Ctx {
    aff: Aff,
    style: Style,
}

/// A `<use>` being drawn, and the element it draws.
#[derive(Clone, Copy)]
struct Used {
    by: usize,
    target: usize,
}

/// Where a viewport lies in its element's user space, and what it opens.
struct View {
    /// `[x, y, width, height]`.
    at: [f64; 4],
    /// From inside it to its element's user space.
    inner: Aff,
    /// Its width and height in its own user units.
    size: [f64; 2],
}

/// What a shape paints, one after another as `paint-order` states.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase {
    Fill,
    Stroke,
    Markers,
}

/// A marker's `orient`.
#[derive(Clone, Copy)]
enum Orient {
    /// Along the path.
    Auto,
    /// Along the path, turned about where it is `marker-start`.
    AutoStartReverse,
    /// Degrees.
    Fixed(f64),
}

impl Orient {
    /// `auto`, `auto-start-reverse`, or an angle (`deg` where no unit is
    /// stated); `None` for anything else.
    fn parse(v: &str) -> Option<Orient> {
        // `grad` ends in `rad`, so it comes first.
        const UNITS: [(&str, f64); 4] = [
            ("deg", 1.0),
            ("grad", 0.9),
            ("rad", 180.0 / std::f64::consts::PI),
            ("turn", 360.0),
        ];
        Some(match v.trim() {
            "auto" => Orient::Auto,
            "auto-start-reverse" => Orient::AutoStartReverse,
            angle => {
                let (number, degrees) = UNITS
                    .iter()
                    .find_map(|(unit, d)| angle.strip_suffix(unit).map(|n| (n, *d)))
                    .unwrap_or((angle, 1.0));
                let number = number.parse::<f64>().ok().filter(|n| n.is_finite())?;
                Orient::Fixed(number * degrees)
            }
        })
    }
}

/// A `refX` or `refY`: a number, or a percentage or keyword of the side that
/// starts at `from` and is `length` long.
fn reference(v: &str, [near, far]: [&str; 2], [from, length]: [f64; 2]) -> Option<f64> {
    let v = v.trim();
    let part = match v {
        "center" => Some(0.5),
        _ if v == near => Some(0.0),
        _ if v == far => Some(1.0),
        _ => v
            .strip_suffix('%')
            .and_then(|p| p.trim().parse::<f64>().ok())
            .map(|p| p / 100.0),
    };
    part.map(|p| from + p * length)
        .or_else(|| parse_plain_length(v))
        .filter(|x| x.is_finite())
}

/// What a painted shape is painted with.
enum Ink {
    /// Linear PixlRGB.
    Colour([f32; 3]),
    /// A picture as large as the canvas, seen through the shape.
    Picture(Uid),
}

impl Ink {
    /// The colour the shape is filled with, and the picture seen through it.
    fn split(self) -> ([f32; 3], Option<Uid>) {
        match self {
            Ink::Colour(c) => (c, None),
            Ink::Picture(p) => ([1.0; 3], Some(p)),
        }
    }
}

/// What of an element is read.
#[derive(Clone, Copy, PartialEq)]
enum Reading {
    Whole,
    /// Its shape alone, under `clip-rule`: inside a `<clipPath>`.
    Silhouette,
}

struct Imp<'a> {
    nodes: &'a [Node],
    /// What the style sheets declare for each node.
    sheet: Vec<Vec<Declaration>>,
    reading: Reading,
    /// The patterns, clips and masks being drawn, against a cycle.
    drawing: Vec<usize>,
    by_id: HashMap<String, usize>,
    move_: SpaceMove,
    colour_cache: HashMap<(u32, u32, u32), [f32; 3]>,
    skipped: Vec<String>,
    seen: usize,
    cancel: Cancel<'a>,
    threads: usize,
    resampler: Resampler,
    /// The nearest viewport's width and height in user units, for lengths in
    /// percent.
    view: [f64; 2],
    /// The document's own `<svg>`.
    root: usize,
    /// Each node's parent.
    parent: Vec<Option<usize>>,
    /// How many references are being followed ([`MAX_REFERENCES`]).
    refs: usize,
    /// How deep the tree walk is, references included ([`MAX_DEPTH`]).
    walking: usize,
    /// The bytes copied so far ([`MAX_COPIED`]).
    spent: usize,
    /// How many isolated groups are open ([`MAX_ISOLATED`]).
    isolated: usize,
    noted_once: HashSet<String>,
    /// The nodes made so far (swapped for a fresh builder inside an isolated
    /// group, whose nodes live in its `Subgraph`).
    b: LowerBuilder,
    canvas: (u32, u32),
    /// How many pictures were emitted: the node paths' counter.
    emitted: usize,
    fonts: SvgFonts,
    limits: Option<Limits>,
}

impl<'a> Imp<'a> {
    /// The next node path (`e0`, `e1`, …): ids are the same on every import
    /// of the same file.
    fn next_path(&mut self) -> String {
        self.emitted += 1;
        format!("e{}", self.emitted - 1)
    }

    /// One painted element over `under`, as nodes; returns the new top.
    fn emit(&mut self, layer: &DocumentLayer, under: Option<Uid>) -> Result<Uid, PixlError> {
        let path = self.next_path();
        layer_to_nodes(
            layer,
            self.canvas,
            under,
            &path,
            self.limits.as_ref(),
            &mut self.b,
        )
    }

    fn note(&mut self, msg: String) {
        self.spent = self.spent.saturating_add(msg.len());
        self.skipped.push(msg);
    }

    /// Charge `bytes` against [`MAX_COPIED`].
    fn spend(&mut self, bytes: usize) -> Result<(), PixlError> {
        self.spent = self.spent.saturating_add(bytes);
        if self.spent > MAX_COPIED {
            return Err(PixlError::invalid(
                "source",
                format!("draws over {MAX_COPIED} bytes of its own data"),
            ));
        }
        self.cancel.check("svg import")
    }

    /// The bytes element `idx` states, which each drawing of it may copy.
    fn weight_of(&self, idx: usize) -> usize {
        let node = &self.nodes[idx];
        let attrs = node.attrs.iter().map(|(k, v)| k.len() + v.len());
        attrs.sum::<usize>() + node.text.len() + held(&self.sheet[idx])
    }

    /// What `f` draws by following one reference.
    fn follow<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, PixlError>,
    ) -> Result<T, PixlError> {
        if self.refs >= MAX_REFERENCES {
            return Err(PixlError::invalid(
                "source",
                format!(
                    "follows <use>, pattern, clip-path or mask references over {MAX_REFERENCES} deep"
                ),
            ));
        }
        self.refs += 1;
        let out = f(self);
        self.refs -= 1;
        out
    }

    /// The `href` chain of `idx`: itself and those it names, of a kind `is`.
    fn href_chain(&self, idx: usize, is: fn(&str) -> bool) -> Result<Vec<usize>, PixlError> {
        let mut chain = vec![idx];
        while let Some(next) = chain.last().and_then(|c| self.local_href(*c)) {
            if chain.contains(&next) || !is(self.name_of(next)) {
                break;
            }
            if chain.len() > MAX_HREF_CHAIN {
                return Err(PixlError::invalid(
                    "source",
                    format!(
                        "{}: its href chain is over {MAX_HREF_CHAIN} links",
                        self.desc(idx)
                    ),
                ));
            }
            chain.push(next);
        }
        Ok(chain)
    }

    /// Each stated property of `props` that nothing here reads, once per element.
    fn note_unread(&mut self, idx: usize, props: &Props) {
        for name in UNREAD {
            let Some(value) = props.get(name) else {
                continue;
            };
            if !matches!(value.trim(), "" | "none" | "normal") {
                let msg = format!(
                    "{}: a CSS {name} is not imported (only the attribute is)",
                    self.desc(idx)
                );
                self.note_once(&format!("unread:{idx}:{name}"), msg);
            }
        }
    }

    /// The `color` of `idx`, inherited from its ancestors.
    fn color_of(&self, idx: usize) -> [f32; 3] {
        let mut line = vec![idx];
        while let Some(up) = line.last().and_then(|&i| self.parent[i]) {
            line.push(up);
        }
        line.iter().rev().fold([0.0; 3], |current, &i| {
            self.props_of(i)
                .get("color")
                .and_then(|v| parse_colour_plain(v, Some(current)))
                .map_or(current, |(c, _)| c)
        })
    }

    fn note_once(&mut self, key: &str, msg: String) {
        if self.noted_once.insert(key.to_string()) {
            self.skipped.push(msg);
        }
    }

    fn tick(&mut self) -> Result<(), PixlError> {
        self.seen += 1;
        if self.seen > MAX_DRAWN {
            return Err(PixlError::invalid(
                "source",
                format!("draws over {MAX_DRAWN} elements"),
            ));
        }
        if self.seen.is_multiple_of(64) {
            self.cancel.check("svg import")?;
        }
        Ok(())
    }

    fn index_ids(&mut self, idx: usize) {
        if let Some(id) = self.attr(idx, "id") {
            self.by_id.entry(id).or_insert(idx);
        }
        if matches!(self.name_of(idx), "marker" | "symbol") {
            for (name, ends) in REFERENCE {
                let stated = self.attr(idx, name);
                if let Some(v) = stated.filter(|v| reference(v, ends, [0.0; 2]).is_none()) {
                    let msg = format!("{}: {name} `{v}` is not read", self.desc(idx));
                    self.note(msg);
                }
            }
            let turned = self.attr(idx, "orient");
            if let Some(v) = turned.filter(|v| Orient::parse(v).is_none()) {
                let msg = format!("{}: orient `{v}` is not read", self.desc(idx));
                self.note(msg);
            }
        }
        for c in self.children_of(idx) {
            self.parent[c] = Some(idx);
            self.index_ids(c);
        }
    }

    fn name_of(&self, idx: usize) -> &str {
        &self.nodes[idx].name
    }

    fn children_of(&self, idx: usize) -> Vec<usize> {
        self.nodes[idx].children.clone()
    }

    fn attr(&self, idx: usize, name: &str) -> Option<String> {
        self.nodes[idx]
            .attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    }

    fn desc(&self, idx: usize) -> String {
        match self.attr(idx, "id") {
            Some(id) => format!("<{}> #{id}", self.name_of(idx)),
            None => format!("<{}>", self.name_of(idx)),
        }
    }

    fn props_of(&self, idx: usize) -> Props {
        const PRES: &[&str] = &[
            "fill",
            "stroke",
            "stroke-width",
            "stroke-linecap",
            "stroke-linejoin",
            "stroke-miterlimit",
            "stroke-dasharray",
            "stroke-dashoffset",
            "opacity",
            "fill-opacity",
            "stroke-opacity",
            "fill-rule",
            "color",
            "display",
            "visibility",
            "mix-blend-mode",
            "font-family",
            "font-size",
            "text-anchor",
            "font-weight",
            "font-style",
            "letter-spacing",
            "word-spacing",
            "text-decoration",
            "clip-path",
            "clip-rule",
            "mask",
            "mask-type",
            "stop-color",
            "stop-opacity",
            "offset",
            "overflow",
            "filter",
            "color-interpolation-filters",
            "flood-color",
            "flood-opacity",
            "lighting-color",
            "marker-start",
            "marker-mid",
            "marker-end",
            "vector-effect",
            "paint-order",
        ];
        let mut entries: Vec<(String, String)> = Vec::new();
        for (k, v) in &self.nodes[idx].attrs {
            if let Some(name) = PRES.iter().find(|p| p.eq_ignore_ascii_case(k)) {
                entries.push((name.to_string(), v.clone()));
            }
        }
        // `xml:space`, its prefix stripped by the reader; it inherits.
        if let Some(v) = self.attr(idx, "space") {
            entries.push(("xml:space".to_string(), v));
        }
        let own = self
            .attr(idx, "style")
            .map_or(Vec::new(), |s| declarations(&s));
        let stated = || self.sheet[idx].iter().chain(&own);
        for last in [false, true] {
            let of = stated().filter(|(_, _, important)| *important == last);
            entries.extend(of.map(|(k, v, _)| (k.clone(), v.clone())));
        }
        if self.reading == Reading::Silhouette {
            const KEPT: &[&str] = &[
                "display",
                "visibility",
                "clip-path",
                "font-family",
                "font-size",
                "font-weight",
                "font-style",
                "letter-spacing",
                "word-spacing",
                "text-anchor",
                "xml:space",
            ];
            entries = entries
                .into_iter()
                .filter_map(|(k, v)| match k.as_str() {
                    "clip-rule" => Some(("fill-rule".to_string(), v)),
                    kept => KEPT.contains(&kept).then_some((k, v)),
                })
                .collect();
        }
        Props(entries)
    }

    fn element_affine(&mut self, idx: usize, props: &Props) -> Aff {
        let _ = props;
        match self.attr(idx, "transform") {
            Some(t) => {
                let (aff, notes) = parse_transform(&t);
                let desc = self.desc(idx);
                for n in notes {
                    self.note(format!("{desc}: {n}"));
                }
                aff
            }
            None => Aff::IDENTITY,
        }
    }

    /// The element's effective style: the inherited one with its own stated
    /// inherited properties laid over it.
    fn apply_inherited(&self, base: &Style, props: &Props) -> Style {
        let mut s = base.clone();
        if let Some(v) = props.get("fill") {
            let p = parse_paint(v);
            if p != PaintVal::Inherit {
                s.fill = p;
            }
        }
        if let Some(v) = props.get("stroke") {
            let p = parse_paint(v);
            if p != PaintVal::Inherit {
                s.stroke = p;
            }
        }
        if let Some(v) = props.get("stroke-width")
            && let Some(w) = parse_user_length(v, self.across(None))
        {
            s.stroke_width = w;
        }
        if let Some(v) = props.get("stroke-linecap") {
            s.cap = match v.trim().to_lowercase().as_str() {
                "round" => LineCap::Round,
                "square" => LineCap::Square,
                _ => LineCap::Butt,
            };
        }
        if let Some(v) = props.get("stroke-linejoin") {
            s.join = match v.trim().to_lowercase().as_str() {
                "round" => LineJoin::Round,
                "bevel" => LineJoin::Bevel,
                _ => LineJoin::Miter,
            };
        }
        if let Some(v) = props.get("stroke-miterlimit")
            && let Some(m) = v.trim().parse::<f64>().ok().filter(|x| x.is_finite())
        {
            s.miter_limit = m;
        }
        if let Some(v) = props.get("stroke-dasharray") {
            s.dashes = parse_dasharray(v, self.across(None));
        }
        if let Some(v) = props.get("stroke-dashoffset")
            && let Some(o) = parse_user_length(v, self.across(None))
        {
            s.dash_offset = o;
        }
        if let Some(v) = props.get("fill-opacity")
            && let Some(o) = parse_alpha(v)
        {
            s.fill_opacity = o;
        }
        if let Some(v) = props.get("stroke-opacity")
            && let Some(o) = parse_alpha(v)
        {
            s.stroke_opacity = o;
        }
        if let Some(v) = props.get("fill-rule") {
            s.fill_rule = if v.trim().eq_ignore_ascii_case("evenodd") {
                DocFillRule::EvenOdd
            } else {
                DocFillRule::NonZero
            };
        }
        if let Some(v) = props.get("color")
            && let Some((c, _)) = parse_colour_plain(&v.to_lowercase(), Some(s.color))
        {
            s.color = c;
        }
        if let Some(v) = props.get("font-family") {
            s.font_family = Some(v.to_string());
        }
        if let Some(v) = props
            .get("font-size")
            .and_then(|v| em_length(v, s.font_size))
        {
            s.font_size = v;
        }
        if let Some(v) = props
            .get("font-weight")
            .and_then(|v| weight(v, s.font_weight))
        {
            s.font_weight = v;
        }
        if let Some(v) = props.get("font-style") {
            s.slant = match v.trim() {
                "normal" => SvgSlant::Upright,
                "inherit" => s.slant,
                _ => SvgSlant::Italic,
            };
        }
        for (name, spacing) in [
            ("letter-spacing", &mut s.letter_spacing),
            ("word-spacing", &mut s.word_spacing),
        ] {
            match props.get(name).map(str::trim) {
                Some("normal") => *spacing = 0.0,
                Some(v) => *spacing = em_length(v, s.font_size).unwrap_or(*spacing),
                None => {}
            }
        }
        if let Some(v) = props.get("xml:space") {
            s.preserve = v.trim() == "preserve";
        }
        // In the order stated, for `marker` sets all three.
        for (name, v) in &props.0 {
            let v = v.trim();
            for (slot, own) in s.markers.iter_mut().zip(MARKERS) {
                if (name == own || name == "marker") && v != "inherit" {
                    *slot = (v != "none").then(|| v.to_string());
                }
            }
        }
        if let Some(v) = props.get("paint-order") {
            let stated: Option<Vec<Phase>> = v
                .split_whitespace()
                .filter(|w| *w != "normal")
                .map(|w| PAINT_ORDER.iter().find(|(n, _)| *n == w).map(|p| p.1))
                .collect();
            if let Some(mut order) = stated {
                // Those not stated follow; one stated twice is no order.
                for (_, phase) in PAINT_ORDER {
                    if !order.contains(&phase) {
                        order.push(phase);
                    }
                }
                if let Ok(order) = <[Phase; 3]>::try_from(order) {
                    s.order = order;
                }
            }
        }
        if let Some(v) = props.get("text-anchor") {
            s.anchor = match v.trim() {
                "middle" => Anchor::Middle,
                "end" => Anchor::End,
                _ => Anchor::Start,
            };
        }
        s
    }

    /// sRGB-encoded → linear PixlRGB, through the crate's analytic move.
    fn lin(&mut self, rgb: [f32; 3]) -> [f32; 3] {
        let key = (rgb[0].to_bits(), rgb[1].to_bits(), rgb[2].to_bits());
        if let Some(c) = self.colour_cache.get(&key) {
            return *c;
        }
        let mut buf = vec![rgb[0], rgb[1], rgb[2]];
        let out = match self.move_.apply(&mut buf, self.threads) {
            Ok(()) => [buf[0], buf[1], buf[2]],
            Err(_) => rgb,
        };
        self.colour_cache.insert(key, out);
        out
    }

    /// What `draw` draws, as one node: a graph of its own. `None` when it draws
    /// nothing.
    fn group(
        &mut self,
        draw: impl FnOnce(&mut Self) -> Result<Option<Uid>, PixlError>,
    ) -> Result<Option<Uid>, PixlError> {
        let path = self.next_path();
        let inner_ns = Uid::derive(self.b.namespace(), &format!("{path}/group"));
        if self.isolated >= MAX_ISOLATED {
            return Err(PixlError::invalid(
                "source",
                format!("nests isolated groups over {MAX_ISOLATED} deep"),
            ));
        }
        let outer = std::mem::replace(&mut self.b, LowerBuilder::new(inner_ns));
        self.isolated += 1;
        let drawn = draw(self);
        self.isolated -= 1;
        let mut inner = std::mem::replace(&mut self.b, outer);
        runs::gather(inner.nodes_mut());
        Ok(drawn?.map(|top| {
            self.b.add(
                &format!("{path}/content"),
                NodeKind::Subgraph(Subgraph {
                    graph: Box::new(inner.finish(&[("picture", top)])),
                    output: "picture".to_string(),
                }),
                &[],
                Vec::new(),
            )
        }))
    }

    fn node(&mut self, kind: NodeKind, inputs: &[(&str, Uid)]) -> Uid {
        let path = self.next_path();
        self.b.add(&path, kind, inputs, Vec::new())
    }

    /// `over` on `under`, seen through `mask`.
    fn composite(
        &mut self,
        over: Uid,
        under: Option<Uid>,
        mask: Option<Uid>,
        (blend, opacity): (Blend, f32),
    ) -> Uid {
        let mut inputs = vec![("over", over)];
        inputs.extend(under.map(|u| ("under", u)));
        inputs.extend(mask.map(|m| ("mask", m)));
        self.node(NodeKind::Composite(Composite { blend, opacity }), &inputs)
    }

    /// The coverage of `path` (canvas pixels).
    fn coverage(&mut self, mut path: VectorPath) -> Result<Uid, PixlError> {
        if !finite(&path) {
            self.note_once(
                "coverage:overflow",
                "a viewport, mask or cut lies past the f32 range: nothing shows through it"
                    .to_string(),
            );
            path = boxed([0.0; 4], Aff::IDENTITY);
        }
        let white = self.emit(
            &vector_layer(path, Some(VectorPaint::Solid([1.0; 3])), None),
            None,
        )?;
        Ok(self.node(NodeKind::AlphaToPlane(AlphaToPlane {}), &[("image", white)]))
    }

    /// What both planes let through.
    fn both(&mut self, a: Option<Uid>, b: Option<Uid>) -> Option<Uid> {
        let (Some(base), Some(layer)) = (a, b) else {
            return a.or(b);
        };
        Some(self.node(
            NodeKind::PlaneCombine(PlaneCombine {
                mode: MaskMode::Intersect,
            }),
            &[("base", base), ("layer", layer)],
        ))
    }

    // ── Clips and masks ──────────────────────────────────────────────────────

    /// The bounding box of `idx` (its control hull) in the space `aff` maps its
    /// parent's to, drawn by the `<use>` `by` if one draws it. `None` when
    /// nothing in it has one that is known here.
    fn bounds(&mut self, idx: usize, by: Option<usize>, aff: Aff, depth: usize) -> Option<BBox> {
        self.seen += 1;
        self.spent = self.spent.saturating_add(self.weight_of(idx));
        if depth > 64 || self.seen > MAX_DRAWN || self.spent > MAX_COPIED {
            return None;
        }
        let props = self.props_of(idx);
        if hidden_by(&props) {
            return None;
        }
        let aff = aff.then(self.element_affine(idx, &props));
        let points = |points: &mut dyn Iterator<Item = [f64; 2]>| {
            points.map(|p| BBox { lo: p, hi: p }).reduce(BBox::with)
        };
        match self.name_of(idx).to_string().as_str() {
            "g" | "a" => self.bounds_in(idx, aff, depth),
            "svg" | "symbol" => {
                let view = self.view_of(idx, by)?;
                let outer = std::mem::replace(&mut self.view, view.size);
                let bounds = self.bounds_in(idx, aff.then(view.inner), depth);
                self.view = outer;
                bounds
            }
            "use" => {
                let target = self.local_href(idx)?;
                let (x, y) = (self.geom(idx, "x", 0.0), self.geom(idx, "y", 0.0));
                self.bounds(target, Some(idx), aff.then(Aff::translate(x, y)), depth + 1)
            }
            "image" => {
                let href = self.attr(idx, "href").unwrap_or_default();
                let stated = ["width", "height"].map(|k| self.length_of(idx, k));
                let [w, h] = match stated {
                    [Some(w), Some(h)] => [w, h],
                    _ => image_size(stated, data_png(&href).ok()?.1),
                };
                let at = [self.geom(idx, "x", 0.0), self.geom(idx, "y", 0.0), w, h];
                points(&mut corners(at).into_iter().map(|p| aff.apply(p)))
            }
            "rect" | "circle" | "ellipse" | "line" | "polyline" | "polygon" | "path" => {
                let path = self.shape_path(idx)?.bake(aff, DocFillRule::NonZero);
                let knots = path.subpaths.iter().flat_map(|s| &s.knots);
                points(
                    &mut knots
                        .flat_map(|k| [k.anchor, k.in_ctrl, k.out_ctrl])
                        .map(|p| p.map(f64::from)),
                )
            }
            _ => None,
        }
    }

    /// The box of all `idx` holds, as [`Imp::bounds`].
    fn bounds_in(&mut self, idx: usize, aff: Aff, depth: usize) -> Option<BBox> {
        self.children_of(idx)
            .into_iter()
            .filter_map(|c| self.bounds(c, None, aff, depth + 1))
            .reduce(BBox::with)
    }

    /// The viewport the `<svg>` or `<symbol>` `idx` opens, sized by the
    /// `<use>` `by` where that states a size. `None` for one with no area. The
    /// document's own is the space it is drawn in already.
    fn view_of(&self, idx: usize, by: Option<usize>) -> Option<View> {
        if idx == self.root && by.is_none() {
            return Some(View {
                at: [0.0, 0.0, self.view[0], self.view[1]],
                inner: Aff::IDENTITY,
                size: self.view,
            });
        }
        let side = |i: usize, name: &str| {
            by.and_then(|u| self.length_of(u, name))
                .or_else(|| self.length_of(idx, name))
                .unwrap_or(self.view[i])
        };
        let (x, y) = (self.geom(idx, "x", 0.0), self.geom(idx, "y", 0.0));
        let at = [x, y, side(0, "width"), side(1, "height")];
        if at[2] <= 0.0 || at[3] <= 0.0 {
            return None;
        }
        let (from, inner) = self.view_box(idx, at)?;
        let mut view = View {
            at,
            inner,
            size: [from[2], from[3]],
        };
        // SVG 2: a symbol's stated reference point stands where its
        // viewport's top-left corner would.
        if self.name_of(idx) == "symbol" {
            for (i, (name, ends)) in REFERENCE.into_iter().enumerate() {
                let stated = self.attr(idx, name);
                if let Some(r) = stated.and_then(|v| reference(&v, ends, [from[i], from[i + 2]])) {
                    let mut back = [0.0; 2];
                    back[i] = view.at[i] - view.inner.apply([r; 2])[i];
                    view.at[i] += back[i];
                    view.inner = Aff::translate(back[0], back[1]).then(view.inner);
                }
            }
        }
        Some(view)
    }

    /// The box of `idx`'s own units that fills the viewport `at`, and the way
    /// from them to it. `None` for a `viewBox` with no area.
    fn view_box(&self, idx: usize, at: [f64; 4]) -> Option<([f64; 4], Aff)> {
        let stated = self.attr(idx, "viewBox").map(|v| parse_numbers(&v));
        Some(match stated.as_deref() {
            Some(&[left, top, w, h]) => {
                if w <= 0.0 || h <= 0.0 {
                    return None;
                }
                let how = self.attr(idx, "preserveAspectRatio").unwrap_or_default();
                let from = [left, top, w, h];
                (from, fit(from, at, &how))
            }
            _ => ([0.0, 0.0, at[2], at[3]], Aff::translate(at[0], at[1])),
        })
    }

    /// The element's box in its own user space, for a paint server, clip or
    /// mask that measures by it. Its parts are not noted twice.
    fn own_box(&mut self, idx: usize) -> Option<BBox> {
        let noted = self.skipped.len();
        let own = self.element_affine(idx, &Props(Vec::new()));
        let bounds = own
            .inverse()
            .and_then(|back| self.bounds(idx, None, back, 0));
        self.skipped.truncate(noted);
        bounds.filter(|b| b.w() > 0.0 && b.h() > 0.0)
    }

    /// The node an `href="#id"` names.
    fn local_href(&self, idx: usize) -> Option<usize> {
        let href = self.attr(idx, "href")?;
        self.by_id.get(href.trim().strip_prefix('#')?).copied()
    }

    /// The planes of the element's `clip-path` and `mask`, met; `None` when it
    /// has neither (or none that can be read, which is noted).
    fn masks(&mut self, idx: usize, props: &Props, aff: Aff) -> Result<Option<Uid>, PixlError> {
        let mut met = None;
        for (prop, wants) in [("clip-path", "clipPath"), ("mask", "mask")] {
            let Some(value) = props.get(prop).map(str::trim).filter(|v| *v != "none") else {
                continue;
            };
            let desc = self.desc(idx);
            let named = match parse_paint(value) {
                PaintVal::Url { id, .. } => self.by_id.get(&id).copied(),
                _ => None,
            };
            let Some(def) = named.filter(|d| self.name_of(*d) == wants) else {
                self.note(format!(
                    "{desc}: {prop} `{value}` names no <{wants}> of this document — not applied"
                ));
                continue;
            };
            if self.drawing.contains(&def) {
                self.note(format!(
                    "{desc}: its {prop} `{value}` is cyclic — not applied"
                ));
                continue;
            }
            self.drawing.push(def);
            let plane = self.follow(|this| {
                if wants == "mask" {
                    this.mask(idx, def, aff)
                } else {
                    this.clip(idx, def, aff)
                }
            });
            self.drawing.pop();
            let plane = plane?;
            if plane.is_none() {
                self.note(format!(
                    "{desc}: its {prop} is measured by a bounding box that is not known — not applied"
                ));
            }
            met = self.both(met, plane);
        }
        Ok(met)
    }

    /// Where `def`'s content lies: the user space `aff`, or, by `units` (with
    /// its default), the box of `idx` as a unit square.
    fn content_space(&mut self, idx: usize, def: usize, units: &str, aff: Aff) -> Option<Aff> {
        if self.attr(def, units).as_deref().map(str::trim) != Some("objectBoundingBox") {
            return Some(aff);
        }
        self.own_box(idx).map(|b| aff.then(b.unit()))
    }

    /// The children of `def` drawn by themselves under `aff`.
    fn content(&mut self, def: usize, aff: Aff) -> Result<Uid, PixlError> {
        let props = self.props_of(def);
        let ctx = Ctx {
            aff,
            style: self.apply_inherited(&Style::default(), &props),
        };
        let drawn = self.group(|this| {
            let mut top = None;
            for c in this.children_of(def) {
                top = this.walk_node(c, &ctx, &mut Vec::new(), top)?;
            }
            Ok(top)
        })?;
        Ok(match drawn {
            Some(d) => d,
            None => {
                let path = self.next_path();
                blank(self.canvas, &path, &mut self.b)
            }
        })
    }

    fn clip(&mut self, idx: usize, def: usize, aff: Aff) -> Result<Option<Uid>, PixlError> {
        let Some(space) = self.content_space(idx, def, "clipPathUnits", aff) else {
            return Ok(None);
        };
        let props = self.props_of(def);
        let space = space.then(self.element_affine(def, &props));
        let before = std::mem::replace(&mut self.reading, Reading::Silhouette);
        let drawn = self.content(def, space);
        self.reading = before;
        let plane = self.node(
            NodeKind::AlphaToPlane(AlphaToPlane {}),
            &[("image", drawn?)],
        );
        // A clip may itself be clipped, in the same user space.
        let own = Props(
            self.props_of(def)
                .0
                .into_iter()
                .filter(|(k, _)| k == "clip-path")
                .collect(),
        );
        let own = self.masks(idx, &own, aff)?;
        Ok(self.both(Some(plane), own))
    }

    fn mask(&mut self, idx: usize, def: usize, aff: Aff) -> Result<Option<Uid>, PixlError> {
        let Some(space) = self.content_space(idx, def, "maskContentUnits", aff) else {
            return Ok(None);
        };
        let by_box =
            self.attr(def, "maskUnits").as_deref().map(str::trim) != Some("userSpaceOnUse");
        let bbox = if by_box {
            match self.own_box(idx) {
                Some(b) => b,
                None => return Ok(None),
            }
        } else {
            self.viewport()
        };
        let at = self.region(&[def], by_box, bbox, ["-10%", "-10%", "120%", "120%"]);
        let drawn = self.content(def, space)?;
        let by_alpha = self
            .props_of(def)
            .get("mask-type")
            .is_some_and(|v| v.trim() == "alpha");
        let plane = self.node(
            if by_alpha {
                NodeKind::AlphaToPlane(AlphaToPlane {})
            } else {
                NodeKind::EncodedLumaToPlane(EncodedLumaToPlane {
                    weights: [0.2125, 0.7154, 0.0721],
                })
            },
            &[("image", drawn)],
        );
        let within = self.coverage(boxed(at, aff))?;
        Ok(self.both(Some(plane), Some(within)))
    }

    /// The nearest viewport as a box, for lengths in percent of it.
    fn viewport(&self) -> BBox {
        BBox {
            lo: [0.0, 0.0],
            hi: self.view,
        }
    }

    /// What 100 % is of the nearest viewport along `axis` (0 its width, 1 its
    /// height), or, for a length with no direction, its normalised diagonal.
    fn across(&self, axis: Option<usize>) -> f64 {
        match axis {
            Some(i) => self.view[i],
            None => (self.view[0].hypot(self.view[1])) / std::f64::consts::SQRT_2,
        }
    }

    /// `x`, `y`, `width` and `height` from the first of `chain` that states
    /// each, else from `or`: fractions of `bbox` from its corner, or lengths
    /// (a percentage is of `bbox` still).
    fn region(&self, chain: &[usize], by_box: bool, bbox: BBox, or: [&str; 4]) -> [f64; 4] {
        let sides = [bbox.w(), bbox.h()];
        let mut out = [0.0; 4];
        for (i, name) in ["x", "y", "width", "height"].into_iter().enumerate() {
            let read = |v: &str| match v.trim().strip_suffix('%') {
                Some(p) => p
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .map(|p| p / 100.0 * sides[i % 2]),
                None => parse_plain_length(v).map(|v| if by_box { v * sides[i % 2] } else { v }),
            };
            let stated = chain.iter().find_map(|c| self.attr(*c, name));
            out[i] = stated
                .and_then(|v| read(&v))
                .or_else(|| read(or[i]))
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            if by_box && i < 2 {
                out[i] += bbox.lo[i];
            }
        }
        out
    }

    /// `idx` and its subtree composited over `under`; returns the picture
    /// after it (`under` itself when the element paints nothing).
    fn walk_node(
        &mut self,
        idx: usize,
        ctx: &Ctx,
        use_stack: &mut Vec<Used>,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        self.tick()?;
        self.spend(self.weight_of(idx))?;
        if self.walking >= MAX_DEPTH {
            return Err(PixlError::invalid(
                "source",
                format!("draws elements over {MAX_DEPTH} deep, references included"),
            ));
        }
        self.walking += 1;
        let out = self.walk_one(idx, ctx, use_stack, under);
        self.walking -= 1;
        out
    }

    fn walk_one(
        &mut self,
        idx: usize,
        ctx: &Ctx,
        use_stack: &mut Vec<Used>,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let nodes = self.nodes;
        let name = nodes[idx].name.as_str();
        let props = self.props_of(idx);
        if hidden_by(&props) {
            let why = if props
                .get("display")
                .map(|v| v.trim().eq_ignore_ascii_case("none"))
                .unwrap_or(false)
            {
                "display:none"
            } else {
                "visibility:hidden"
            };
            self.note(format!("{} skipped: {why}", self.desc(idx)));
            return Ok(under);
        }
        self.note_unread(idx, &props);
        let style = self.apply_inherited(&ctx.style, &props);
        let aff = ctx.aff.then(self.element_affine(idx, &props));
        let child_ctx = Ctx {
            aff,
            style: style.clone(),
        };

        // What meets the picture under it as one thing is drawn by itself first.
        let opacity = opacity_of(&props).unwrap_or(1.0);
        // Named only where a mode is stated: a name is a string an element.
        let blend = match props.get("mix-blend-mode") {
            Some(_) => blend_of(&props, &self.desc(idx))?,
            None => Blend::NORMAL,
        };
        let mask = self.masks(idx, &props, aff)?;
        let whole = opacity < 1.0 || blend.mode != BlendMode::Normal;
        let several = matches!(name, "g" | "a" | "svg" | "symbol" | "use")
            || style.in_two()
            || style.markers.iter().any(Option::is_some);
        let filter = props.filter();
        if mask.is_none() && filter.is_none() && !(whole && several) {
            return self.element(idx, &props, &child_ctx, use_stack, under);
        }
        let mut content =
            self.group(|this| this.element(idx, &props.bare(), &child_ctx, use_stack, None))?;
        // The filter comes before the clip, the mask and the opacity.
        if let Some(value) = filter {
            content = self.filtered(idx, value, &style, aff, content)?;
        }
        Ok(match content {
            Some(content) => Some(self.composite(content, under, mask, (blend, opacity))),
            None => under,
        })
    }

    /// The element `idx` itself, its style and space in `ctx`, over `under`.
    fn element(
        &mut self,
        idx: usize,
        props: &Props,
        ctx: &Ctx,
        use_stack: &mut Vec<Used>,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let nodes = self.nodes;
        let name = nodes[idx].name.as_str();
        let (style, aff) = (&ctx.style, ctx.aff);
        match name {
            "g" | "a" => {
                let mut top = under;
                for c in self.children_of(idx) {
                    top = self.walk_node(c, ctx, use_stack, top)?;
                }
                Ok(top)
            }
            "svg" | "symbol" => {
                let by = use_stack.last().filter(|u| u.target == idx).map(|u| u.by);
                if name == "symbol" && by.is_none() {
                    // Drawn only where a `<use>` names it.
                    return Ok(under);
                }
                self.view_element(idx, by, ctx, use_stack, under)
            }
            "defs" | "title" | "desc" | "metadata" | "linearGradient" | "radialGradient"
            | "pattern" | "clipPath" | "mask" | "style" | "marker" | "filter" => Ok(under),
            "script" => {
                self.note(format!(
                    "{} skipped: scripts are not imported",
                    self.desc(idx)
                ));
                Ok(under)
            }
            "foreignObject" => {
                self.note(format!(
                    "{} skipped: it holds another language's document, which PIXL does not lay out",
                    self.desc(idx)
                ));
                Ok(under)
            }
            "text" => self.text_element(idx, props, style, aff, under),
            "rect" | "circle" | "ellipse" | "line" | "polyline" | "polygon" | "path" => {
                self.shape(idx, props, style, aff, under)
            }
            // A picture has no silhouette to clip by.
            "image" if self.reading == Reading::Silhouette => Ok(under),
            "image" => match self.image_layer(idx, props, aff)? {
                Some((l, None)) => self.emit(&l, under).map(Some),
                Some((mut l, Some(cut))) => {
                    let blend = std::mem::replace(&mut l.blend, Blend::NORMAL);
                    let opacity = std::mem::replace(&mut l.opacity, 1.0);
                    let picture = self.emit(&l, None)?;
                    let within = self.coverage(cut)?;
                    Ok(Some(self.composite(
                        picture,
                        under,
                        Some(within),
                        (blend, opacity),
                    )))
                }
                None => Ok(under),
            },
            "use" => self.use_layers(idx, style, aff, use_stack, under),
            other => {
                self.note(format!(
                    "<{other}> skipped: an element this importer does not read (its subtree is not walked)"
                ));
                Ok(under)
            }
        }
    }

    /// What the viewport `idx` opens holds, cut to it unless its `overflow` is
    /// `visible` or `auto`.
    fn view_element(
        &mut self,
        idx: usize,
        by: Option<usize>,
        ctx: &Ctx,
        use_stack: &mut Vec<Used>,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let Some(view) = self.view_of(idx, by) else {
            self.note(format!(
                "{}: a viewport with no area draws nothing — skipped",
                self.desc(idx)
            ));
            return Ok(under);
        };
        self.framed(idx, view, ctx, use_stack, under)
    }

    /// The children of `idx` in the viewport `view` of the space `ctx`, over
    /// `under`, cut to it unless the `overflow` of `idx` is `visible` or
    /// `auto`.
    fn framed(
        &mut self,
        idx: usize,
        view: View,
        ctx: &Ctx,
        use_stack: &mut Vec<Used>,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let inner = Ctx {
            aff: ctx.aff.then(view.inner),
            style: ctx.style.clone(),
        };
        let open = matches!(
            self.props_of(idx).get("overflow").map(str::trim),
            Some("visible" | "auto")
        );
        let outer = std::mem::replace(&mut self.view, view.size);
        let mut draw = |this: &mut Self, mut top: Option<Uid>| -> Result<Option<Uid>, PixlError> {
            for c in this.children_of(idx) {
                top = this.walk_node(c, &inner, use_stack, top)?;
            }
            Ok(top)
        };
        let drawn = if open {
            draw(self, under)
        } else {
            self.group(|this| draw(this, None))
        };
        self.view = outer;
        let drawn = drawn?;
        if open {
            return Ok(drawn);
        }
        let Some(content) = drawn else {
            return Ok(under);
        };
        let within = self.coverage(boxed(view.at, ctx.aff))?;
        Ok(Some(self.composite(
            content,
            under,
            Some(within),
            (Blend::NORMAL, 1.0),
        )))
    }

    fn use_layers(
        &mut self,
        idx: usize,
        style: &Style,
        aff: Aff,
        use_stack: &mut Vec<Used>,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let desc = self.desc(idx);
        let href = match self.attr(idx, "href") {
            Some(h) => h,
            None => {
                self.note(format!("{desc}: <use> with no href — skipped"));
                return Ok(under);
            }
        };
        let Some(id) = href.trim().strip_prefix('#') else {
            self.note(format!(
                "{desc}: <use> href `{href}` is not a local reference — skipped"
            ));
            return Ok(under);
        };
        let Some(&target) = self.by_id.get(id) else {
            self.note(format!(
                "{desc}: <use> references #{id}, which the document does not define — skipped"
            ));
            return Ok(under);
        };
        if use_stack.iter().any(|u| u.target == target) {
            self.note(format!("{desc}: <use> of #{id} is cyclic — skipped"));
            return Ok(under);
        }
        let (x, y) = (self.geom(idx, "x", 0.0), self.geom(idx, "y", 0.0));
        let target_ctx = Ctx {
            aff: aff.then(Aff::translate(x, y)),
            style: style.clone(),
        };
        use_stack.push(Used { by: idx, target });
        let out = self.follow(|this| this.walk_node(target, &target_ctx, use_stack, under));
        use_stack.pop();
        out
    }

    // ── Text ─────────────────────────────────────────────────────────────────

    /// The row of the caller's table that sets `style`: the first listed
    /// family with one of its weight and slant. `None` is the unknown case,
    /// already refused or noted per `fonts.unknown`.
    fn font_for(
        &mut self,
        desc: &str,
        family: &str,
        style: &Style,
    ) -> Result<Option<SvgFontFamily>, PixlError> {
        let hit = family
            .split(',')
            .map(|f| f.trim().trim_matches(['"', '\'']).to_lowercase())
            .find_map(|f| {
                self.fonts.families.iter().find(|r| {
                    r.family.to_lowercase() == f
                        && (r.weights[0]..=r.weights[1]).contains(&style.font_weight)
                        && r.slant == style.slant
                })
            });
        if let Some(row) = hit {
            return Ok(Some(row.clone()));
        }
        let asked = format!(
            "`{family}` at weight {}, {:?}",
            style.font_weight, style.slant
        );
        match self.fonts.unknown {
            UnknownFamily::Refuse => Err(PixlError::invalid(
                "fonts.families",
                format!(
                    "{desc} names font-family {asked}, which the table has no row for: add one, or state UnknownFamily::ListInSkipped"
                ),
            )),
            UnknownFamily::ListInSkipped => {
                self.note(format!(
                    "{desc}: font-family {asked} has no row in the font table — the text is not set"
                ));
                Ok(None)
            }
        }
    }

    /// `<text>`: its characters in document order, each run in its element's
    /// style, cut into a block at every positioned `<tspan>` and `<textPath>`,
    /// composited in order over `under`.
    fn text_element(
        &mut self,
        idx: usize,
        props: &Props,
        style: &Style,
        aff: Aff,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        self.note_positions(idx, idx);
        let at = self.origin(idx, [0.0, 0.0]);
        let mut blocks = vec![Block {
            line: Line::At(at),
            pieces: Vec::new(),
        }];
        self.text_walk(idx, style, 1.0, at, &mut blocks)?;
        collapse_space(&mut blocks);
        let mut top = under;
        for block in blocks {
            top = self.text_block(props, aff, block, top)?;
        }
        Ok(top)
    }

    /// `x` and `y` of `idx`, the first of each list, else `or`'s.
    fn origin(&self, idx: usize, or: [f64; 2]) -> [f64; 2] {
        let first = |a: &str, or: f64| {
            self.attr(idx, a)
                .and_then(|v| parse_numbers(&v).first().copied())
                .unwrap_or(or)
        };
        [first("x", or[0]), first("y", or[1])]
    }

    /// Note the per-glyph positioning of `idx` (in the `<text>` `text`), which
    /// is not imported.
    fn note_positions(&mut self, idx: usize, text: usize) {
        let listed = ["x", "y"].iter().any(|a| {
            self.attr(idx, a)
                .is_some_and(|v| parse_numbers(&v).len() > 1)
        });
        let shifted = ["dx", "dy", "rotate", "textLength"]
            .iter()
            .any(|a| self.attr(idx, a).is_some());
        if listed || shifted {
            let inside = if idx == text { "" } else { " inside <text>" };
            self.note(format!(
                "{}{inside}: x and y lists past the first, dx, dy, rotate and textLength are not imported",
                self.desc(idx)
            ));
        }
    }

    /// The characters of `idx` and its descendants, in document order, onto
    /// the last of `blocks`.
    fn text_walk(
        &mut self,
        idx: usize,
        style: &Style,
        opacity: f32,
        at: [f64; 2],
        blocks: &mut Vec<Block>,
    ) -> Result<(), PixlError> {
        let nodes = self.nodes;
        let node = &nodes[idx];
        let mut from = 0;
        let piece = |blocks: &mut Vec<Block>, text: &str| {
            if let Some(block) = blocks.last_mut().filter(|_| !text.is_empty()) {
                block.pieces.push(Piece {
                    at: idx,
                    style: style.clone(),
                    opacity,
                    text: text.to_string(),
                });
            }
        };
        for &c in &node.children {
            let until = nodes[c].at.min(node.text.len());
            piece(blocks, node.text.get(from..until).unwrap_or_default());
            from = until;
            let name = nodes[c].name.as_str();
            match name {
                "tspan" | "textPath" | "a" => {}
                "title" | "desc" | "metadata" => continue,
                other => {
                    self.note(format!(
                        "{}: <{other}> inside <text> is not imported",
                        self.desc(c)
                    ));
                    continue;
                }
            }
            self.tick()?;
            self.spend(self.weight_of(c))?;
            let props = self.props_of(c);
            if hidden_by(&props) {
                self.note(format!(
                    "{} skipped: display:none or visibility:hidden (what follows it moves up)",
                    self.desc(c)
                ));
                continue;
            }
            self.note_unread(c, &props);
            if props.filter().is_some() {
                let msg = format!(
                    "{}: a filter on part of a text is not imported",
                    self.desc(c)
                );
                self.note(msg);
            }
            self.note_positions(c, idx);
            if props
                .get("text-decoration")
                .is_some_and(|v| v.trim() != "none")
            {
                self.note(format!("{}: text-decoration is not imported", self.desc(c)));
            }
            let style = self.apply_inherited(style, &props);
            let opacity = opacity * opacity_of(&props).unwrap_or(1.0);
            if name == "textPath" {
                let line = self.local_href(c).filter(|p| self.name_of(*p) == "path");
                let line = match line {
                    Some(p) => {
                        let own = self.element_affine(p, &Props(Vec::new()));
                        self.shape_path(p)
                            .map(|path| path.bake(own, DocFillRule::NonZero))
                    }
                    None => None,
                };
                self.spend(0)?;
                let Some(path) = line else {
                    self.note(format!(
                        "{}: names no <path> of this document — its text is not set",
                        self.desc(c)
                    ));
                    continue;
                };
                let start = self.attr(c, "startOffset").unwrap_or_default();
                let start = match start.trim().strip_suffix('%') {
                    Some(p) => p.trim().parse::<f64>().unwrap_or(0.0) / 100.0 * length(&path),
                    None => parse_plain_length(&start).unwrap_or(0.0),
                };
                blocks.push(Block {
                    line: Line::Along { path, start },
                    pieces: Vec::new(),
                });
            } else if name == "tspan"
                && (self.attr(c, "x").is_some() || self.attr(c, "y").is_some())
            {
                blocks.push(Block {
                    line: Line::At(self.origin(c, at)),
                    pieces: Vec::new(),
                });
            }
            self.text_walk(c, &style, opacity, at, blocks)?;
        }
        piece(blocks, node.text.get(from..).unwrap_or_default());
        Ok(())
    }

    /// One anchored run of text: a span per style, one paint (the first
    /// inked characters'), laid in user space and moved onto the canvas as
    /// outlines.
    fn text_block(
        &mut self,
        props: &Props,
        aff: Aff,
        block: Block,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let mut spans: Vec<Span> = Vec::new();
        let mut head: Option<Piece> = None;
        // `aff` = turn · scale · turn, then a move.
        let det = aff.a * aff.d - aff.b * aff.c;
        for piece in block.pieces {
            let desc = self.desc(piece.at);
            let style = &piece.style;
            let Some(family) = style.font_family.clone() else {
                self.note(format!(
                    "{desc}: no font-family is stated, so the text is not set"
                ));
                continue;
            };
            let Some(row) = self.font_for(&desc, &family, style)? else {
                continue;
            };
            let size = style.font_size as f32;
            let spacing = [style.letter_spacing as f32, style.word_spacing as f32];
            let placed = (style.font_size * aff.scale_mag()) as f32;
            if !(size > 0.0 && placed.is_finite() && spacing.iter().all(|v| v.is_finite())) {
                self.note(format!(
                    "{desc}: font-size {} or its spacing sets no text — skipped",
                    style.font_size
                ));
                continue;
            }
            let mut span = plain_span(&piece.text, size, (&row.font, &row.fallback_fonts));
            [span.letter_spacing, span.word_spacing] = spacing;
            if row.weight_axis == SvgWeightAxis::Variable {
                span.variations.push(AxisRow {
                    tag: "wght".to_string(),
                    value: f32::from(style.font_weight),
                });
            }
            let inked = piece.text.chars().any(|c| c != ' ');
            match spans.last_mut() {
                // One span keeps kerning and ligatures across elements.
                Some(last)
                    if (Span {
                        text: span.text.clone(),
                        ..last.clone()
                    }) == span =>
                {
                    last.text.push_str(&span.text)
                }
                _ => spans.push(span),
            }
            if !inked {
                continue;
            }
            match &head {
                None => head = Some(piece),
                Some(head) if !piece.painted_as(head) => self.note_once(
                    &format!("paint:{}", piece.at),
                    format!(
                        "{desc}: its own fill, stroke, opacity or text-anchor is not imported; it is set as the text before it"
                    ),
                ),
                Some(_) => {}
            }
        }
        let Some(head) = head else {
            return Ok(under);
        };
        let (desc, style) = (self.desc(head.at), head.style);
        // A paint measured by the text's box would need the text laid first.
        let nowhere = BBox {
            lo: [0.0; 2],
            hi: [0.0; 2],
        };
        let Some((ink, alpha)) =
            self.paint_for(&style.fill, &style, aff, nowhere, &desc, "fill")?
        else {
            self.note(format!(
                "{desc}: text with no fill paints nothing — skipped"
            ));
            return Ok(under);
        };
        let (colour, picture) = ink.split();
        if style.stroke != PaintVal::None {
            self.note(format!("{desc}: a text stroke is not imported"));
        }
        if aff.scale_mag() == 0.0 || !det.is_finite() || det == 0.0 {
            self.note(format!(
                "{desc}: its transform collapses the text — skipped"
            ));
            return Ok(under);
        }
        if props
            .get("text-decoration")
            .is_some_and(|v| v.trim() != "none")
        {
            self.note(format!("{desc}: text-decoration is not imported"));
        }
        let align = match style.anchor {
            Anchor::Start => Alignment::Start,
            Anchor::Middle => Alignment::Centre,
            Anchor::End => Alignment::End,
        };
        let (line, start) = block.line.path(&spans);
        // The line as it lands on the canvas, where the outlines go.
        let lands = line.subpaths.iter().flat_map(|s| &s.knots).all(|k| {
            aff.apply(k.anchor.map(f64::from))
                .iter()
                .all(|v| (*v as f32).is_finite())
        });
        if !(lands && finite(&line) && (start as f32).is_finite()) {
            self.note(format!(
                "{desc}: its position lies past the f32 range — skipped"
            ));
            return Ok(under);
        }
        let line = self.node(NodeKind::PathLiteral(PathLiteral { path: line }), &[]);
        let path = self.next_path();
        let outline = text_outline(
            spans,
            (
                Frame::Path {
                    start_offset: start as f32,
                },
                align,
                Some(line),
            ),
            LineHeight::Multiple(1.25),
            &format!("{path}/text"),
            &mut self.b,
        );
        let (turn, scale, spin) = turns(aff);
        let z = |translate: [f64; 2], degrees: f64, scale: [f64; 2]| {
            NodeKind::Transform3(Transform3 {
                translate: [translate[0], translate[1], 0.0],
                rotate: [0.0, 0.0, degrees],
                scale: [scale[0], scale[1], 1.0],
                anchor: [0.0; 3],
            })
        };
        let parent = self.node(z([aff.e, aff.f], turn, scale), &[]);
        let moved = self.node(z([0.0; 2], spin, [1.0; 2]), &[("parent", parent)]);
        let outline = self.node(
            NodeKind::PathGroup(PathGroup {
                meeting: PathMeeting::AsStated,
            }),
            &[("paths", outline), ("transform", moved)],
        );
        let shape = self.node(
            NodeKind::VectorFill(VectorFill {
                canvas: [self.canvas.0, self.canvas.1],
                paint: VectorPaint::Solid(colour),
            }),
            &[("geometry", outline)],
        );
        let opacity =
            (opacity_of(props).unwrap_or(1.0) * head.opacity * style.fill_opacity * alpha)
                .clamp(0.0, 1.0);
        let blend = blend_of(props, &desc)?;
        // Seen through its letters, a picture meets what is under it by itself.
        Ok(Some(match picture {
            None => self.composite(shape, under, None, (blend, opacity)),
            Some(p) => self.through(shape, p, (blend, opacity), under),
        }))
    }

    // ── Shapes ───────────────────────────────────────────────────────────────

    /// The length `attr` states, a percentage of the viewport's side it runs
    /// along.
    fn length_of(&self, idx: usize, attr: &str) -> Option<f64> {
        let axis = match attr {
            "x" | "x1" | "x2" | "cx" | "rx" | "width" => Some(0),
            "y" | "y1" | "y2" | "cy" | "ry" | "height" => Some(1),
            _ => None,
        };
        parse_user_length(&self.attr(idx, attr)?, self.across(axis))
    }

    fn geom(&self, idx: usize, attr: &str, default: f64) -> f64 {
        self.length_of(idx, attr).unwrap_or(default)
    }

    fn shape_path(&mut self, idx: usize) -> Option<PathB> {
        let nodes = self.nodes;
        let name = nodes[idx].name.as_str();
        let desc = self.desc(idx);
        let mut pb = PathB::default();
        match name {
            "rect" => {
                let (x, y) = (self.geom(idx, "x", 0.0), self.geom(idx, "y", 0.0));
                let (w, h) = (self.geom(idx, "width", 0.0), self.geom(idx, "height", 0.0));
                if w <= 0.0 || h <= 0.0 {
                    self.note(format!(
                        "{desc}: rect with width {w} × height {h} paints nothing — skipped"
                    ));
                    return None;
                }
                let (rx_raw, ry_raw) = (self.length_of(idx, "rx"), self.length_of(idx, "ry"));
                let rx = (rx_raw.or(ry_raw).unwrap_or(0.0)).clamp(0.0, w / 2.0);
                let ry = (ry_raw.or(rx_raw).unwrap_or(0.0)).clamp(0.0, h / 2.0);
                if rx <= 0.0 || ry <= 0.0 {
                    pb.move_to([x, y]);
                    pb.line_to([x + w, y]);
                    pb.line_to([x + w, y + h]);
                    pb.line_to([x, y + h]);
                } else {
                    pb.move_to([x + rx, y]);
                    pb.line_to([x + w - rx, y]);
                    pb.arc_to(rx, ry, 0.0, false, true, [x + w, y + ry]);
                    pb.line_to([x + w, y + h - ry]);
                    pb.arc_to(rx, ry, 0.0, false, true, [x + w - rx, y + h]);
                    pb.line_to([x + rx, y + h]);
                    pb.arc_to(rx, ry, 0.0, false, true, [x, y + h - ry]);
                    pb.line_to([x, y + ry]);
                    pb.arc_to(rx, ry, 0.0, false, true, [x + rx, y]);
                }
                pb.close();
            }
            "circle" => {
                let (cx, cy, r) = (
                    self.geom(idx, "cx", 0.0),
                    self.geom(idx, "cy", 0.0),
                    self.geom(idx, "r", 0.0),
                );
                if r <= 0.0 {
                    self.note(format!(
                        "{desc}: circle with radius {r} paints nothing — skipped"
                    ));
                    return None;
                }
                ellipse_into(&mut pb, cx, cy, r, r);
            }
            "ellipse" => {
                let (cx, cy, rx, ry) = (
                    self.geom(idx, "cx", 0.0),
                    self.geom(idx, "cy", 0.0),
                    self.geom(idx, "rx", 0.0),
                    self.geom(idx, "ry", 0.0),
                );
                if rx <= 0.0 || ry <= 0.0 {
                    self.note(format!(
                        "{desc}: ellipse with radii {rx} × {ry} paints nothing — skipped"
                    ));
                    return None;
                }
                ellipse_into(&mut pb, cx, cy, rx, ry);
            }
            "line" => {
                pb.move_to([self.geom(idx, "x1", 0.0), self.geom(idx, "y1", 0.0)]);
                pb.line_to([self.geom(idx, "x2", 0.0), self.geom(idx, "y2", 0.0)]);
            }
            "polyline" | "polygon" => {
                let raw = self.attr(idx, "points").unwrap_or_default();
                let nums = parse_numbers(&raw);
                if nums.len() < 2 {
                    self.note(format!(
                        "{desc}: {name} with fewer than two coordinates paints nothing — skipped"
                    ));
                    return None;
                }
                pb.move_to([nums[0], nums[1]]);
                for pair in nums.as_chunks::<2>().0.iter().skip(1) {
                    pb.line_to([pair[0], pair[1]]);
                }
                if name == "polygon" {
                    pb.close();
                }
            }
            "path" => {
                let d = self.attr(idx, "d").unwrap_or_default();
                match parse_path_data(&d) {
                    Ok(p) => pb = p,
                    Err(e) => {
                        self.note(format!(
                            "{desc}: path data refused ({e}) — the shape is skipped"
                        ));
                        return None;
                    }
                }
            }
            _ => return None,
        }
        let knots = pb.subs.iter().chain(&pb.cur).map(|s| s.knots.len());
        let bytes = knots.sum::<usize>() * std::mem::size_of::<Knot>();
        self.spent = self.spent.saturating_add(bytes);
        Some(pb)
    }

    /// The shape `idx` over `under`.
    fn shape(
        &mut self,
        idx: usize,
        props: &Props,
        style: &Style,
        aff: Aff,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let desc = self.desc(idx);
        let marks = self.marks(idx, style);
        let Some(local) = self.shape_path(idx) else {
            return Ok(under);
        };
        self.spend(0)?;
        let Some((lo, hi)) = local.bbox() else {
            self.note(format!("{desc}: its geometry has no bounds — skipped"));
            return Ok(under);
        };
        let bbox = BBox { lo, hi };
        let scale = aff.scale_mag();
        if !scale.is_finite() || scale == 0.0 {
            self.note(format!(
                "{desc}: its transform collapses geometry to nothing — skipped"
            ));
            return Ok(under);
        }

        let fill = self.paint_for(&style.fill.clone(), style, aff, bbox, &desc, "fill")?;
        let stroke_ink =
            self.paint_for(&style.stroke.clone(), style, aff, bbox, &desc, "stroke")?;

        // Canvas pixels to a unit of the stroke.
        let pen = match props.get("vector-effect").map(str::trim) {
            None | Some("none") => scale,
            Some("non-scaling-stroke") => 1.0,
            Some(other) => {
                self.note(format!("{desc}: vector-effect `{other}` is not imported"));
                scale
            }
        };
        let stroke = match stroke_ink {
            Some((ink, alpha)) => {
                let width0 = style.stroke_width * pen;
                if !width0.is_finite() || width0 <= 0.0 {
                    self.note(format!(
                        "{desc}: stroke-width {} paints nothing — stroke skipped",
                        style.stroke_width
                    ));
                    None
                } else {
                    let mut width = width0;
                    if width > 1_000_000.0 {
                        self.note(format!(
                            "{desc}: stroke width {width0} exceeds 1000000 px — clamped"
                        ));
                        width = 1_000_000.0;
                    }
                    let mut dashes: Vec<f32> = style
                        .dashes
                        .iter()
                        .map(|d| ((d * pen / width0) as f32).clamp(0.0, 10_000.0))
                        .collect();
                    if dashes.len() > 32 {
                        self.note(format!(
                            "{desc}: {} dash lengths — the first 32 are kept",
                            dashes.len()
                        ));
                        dashes.truncate(32);
                    }
                    if !dashes.is_empty() && dashes.iter().sum::<f32>() < 0.01 {
                        self.note(format!("{desc}: its dash pattern totals under 0.01 widths — the stroke is solid"));
                        dashes.clear();
                    }
                    let dash_offset = ((style.dash_offset * pen / width0) as f32)
                        .clamp(-1_000_000.0, 1_000_000.0);
                    let (colour, picture) = ink.split();
                    let stroke = VectorStroke {
                        width: width as f32,
                        paint: VectorPaint::Solid(colour),
                        opacity: (style.stroke_opacity * alpha).clamp(0.0, 1.0),
                        align: StrokeAlign::Centre,
                        cap: style.cap,
                        join: style.join,
                        miter_limit: style.miter_limit.clamp(1.0, 500.0) as f32,
                        dashes,
                        dash_offset,
                        width_profile: None,
                    };
                    Some((stroke, picture))
                }
            }
            None => None,
        };

        let marked = marks.iter().any(Option::is_some);
        if fill.is_none() && stroke.is_none() && !marked {
            self.note(format!(
                "{desc}: fill and stroke are both none — the shape paints nothing and is skipped"
            ));
            return Ok(under);
        }
        let vertices = if marked { local.vertices() } else { Vec::new() };
        let path = local.bake(aff, style.fill_rule);
        if !finite(&path) {
            self.note(format!(
                "{desc}: its points lie past the f32 range — skipped"
            ));
            return Ok(under);
        }
        if path.subpaths.iter().all(|s| s.knots.is_empty()) {
            self.note(format!("{desc}: its path has no knots — skipped"));
            return Ok(under);
        }
        let opacity = opacity_of(props).unwrap_or(1.0).clamp(0.0, 1.0);
        let blend = blend_of(props, &desc)?;
        let mut fill = fill.map(|(ink, alpha)| {
            let (colour, picture) = ink.split();
            (
                colour,
                picture,
                (style.fill_opacity * alpha).clamp(0.0, 1.0),
            )
        });
        let mut stroke = stroke;
        let painted: Vec<Phase> = style
            .order
            .into_iter()
            .filter(|phase| match phase {
                Phase::Fill => fill.is_some(),
                Phase::Stroke => stroke.is_some(),
                Phase::Markers => marked,
            })
            .collect();
        // One layer where one can hold both.
        let joined = painted
            .windows(2)
            .any(|w| w == [Phase::Fill, Phase::Stroke])
            && matches!(&fill, Some((_, None, alpha)) if *alpha == 1.0)
            && matches!(&stroke, Some((_, None)));
        let mut top = under;
        for phase in painted {
            match phase {
                Phase::Fill => {
                    if let Some((colour, picture, alpha)) = fill.take() {
                        let over = stroke.take_if(|_| joined).map(|(s, _)| s);
                        let paint = Some(VectorPaint::Solid(colour));
                        let layer = vector_layer(path.clone(), paint, over);
                        let how = (blend.clone(), opacity * alpha);
                        top = Some(self.part(layer, picture, how, top)?);
                    }
                }
                Phase::Stroke => {
                    if let Some((pencil, picture)) = stroke.take() {
                        let layer = vector_layer(path.clone(), None, Some(pencil));
                        let how = (blend.clone(), opacity);
                        top = Some(self.part(layer, picture, how, top)?);
                    }
                }
                Phase::Markers => {
                    let width = style.stroke_width * pen / scale;
                    top = self.markers(marks, &vertices, width, aff, top)?;
                }
            }
        }
        Ok(top)
    }

    /// The `<marker>`s the shape `idx` draws at its first, middle and last
    /// vertices.
    fn marks(&mut self, idx: usize, style: &Style) -> [Option<usize>; 3] {
        let mut marks = [None; 3];
        for ((slot, value), prop) in marks.iter_mut().zip(&style.markers).zip(MARKERS) {
            let Some(value) = value else {
                continue;
            };
            let named = match parse_paint(value) {
                PaintVal::Url { id, .. } => self.by_id.get(&id).copied(),
                _ => None,
            };
            let why = if !matches!(self.name_of(idx), "path" | "line" | "polyline" | "polygon") {
                "markers are drawn on path, line, polyline and polygon only"
            } else {
                match named.filter(|d| self.name_of(*d) == "marker") {
                    Some(def) if self.drawing.contains(&def) => "it is cyclic",
                    Some(def) => {
                        *slot = Some(def);
                        continue;
                    }
                    None => "it names no <marker> of this document",
                }
            };
            let msg = format!("{}: {prop} `{value}` is not drawn: {why}", self.desc(idx));
            self.note_once(&format!("{idx}:{prop}"), msg);
        }
        marks
    }

    /// The markers `defs` at `vertices` (in the user space `aff`), over
    /// `under`. `width` is the stroke width in that space.
    fn markers(
        &mut self,
        defs: [Option<usize>; 3],
        vertices: &[([f64; 2], f64)],
        width: f64,
        aff: Aff,
        under: Option<Uid>,
    ) -> Result<Option<Uid>, PixlError> {
        let mut top = under;
        for (k, &(at, heading)) in vertices.iter().enumerate() {
            let (first, last) = (k == 0, k + 1 == vertices.len());
            let here = [first, !first && !last, last];
            for (slot, (def, here)) in defs.into_iter().zip(here).enumerate() {
                let Some(def) = def.filter(|_| here) else {
                    continue;
                };
                self.tick()?;
                self.spend(self.weight_of(def))?;
                let [w, h] = [("markerWidth", 0), ("markerHeight", 1)].map(|(name, axis)| {
                    self.attr(def, name)
                        .and_then(|v| parse_user_length(&v, self.across(Some(axis))))
                        .unwrap_or(3.0)
                });
                let unit = match self.attr(def, "markerUnits").as_deref().map(str::trim) {
                    Some("userSpaceOnUse") => 1.0,
                    _ => width,
                };
                let opened = (w > 0.0 && h > 0.0 && unit > 0.0)
                    .then(|| self.view_box(def, [0.0, 0.0, w, h]))
                    .flatten();
                let Some((from, inner)) = opened else {
                    let msg = format!("{}: a marker with no size draws nothing", self.desc(def));
                    self.note_once(&format!("size:{def}"), msg);
                    continue;
                };
                let turn = match self.attr(def, "orient").and_then(|v| Orient::parse(&v)) {
                    Some(Orient::Auto) => heading,
                    Some(Orient::AutoStartReverse) if slot == 0 => heading + 180.0,
                    Some(Orient::AutoStartReverse) => heading,
                    Some(Orient::Fixed(degrees)) => degrees,
                    None => 0.0,
                };
                let point = [0, 1].map(|i| {
                    let (name, ends) = REFERENCE[i];
                    self.attr(def, name)
                        .and_then(|v| reference(&v, ends, [from[i], from[i + 2]]))
                        .unwrap_or(0.0)
                });
                let point = inner.apply(point);
                let placed = aff
                    .then(Aff::translate(at[0], at[1]))
                    .then(Aff::rotate(turn, 0.0, 0.0))
                    .then(Aff::scale(unit, unit))
                    .then(Aff::translate(-point[0], -point[1]));
                let ctx = Ctx {
                    aff: placed,
                    style: self.apply_inherited(&Style::default(), &self.props_of(def)),
                };
                let view = View {
                    at: [0.0, 0.0, w, h],
                    inner,
                    size: [from[2], from[3]],
                };
                self.drawing.push(def);
                let drawn = self.follow(|this| this.framed(def, view, &ctx, &mut Vec::new(), top));
                self.drawing.pop();
                top = drawn?;
            }
        }
        Ok(top)
    }

    /// The fill or the stroke `layer` over `under`, or `picture` through it.
    fn part(
        &mut self,
        mut layer: DocumentLayer,
        picture: Option<Uid>,
        (blend, opacity): (Blend, f32),
        under: Option<Uid>,
    ) -> Result<Uid, PixlError> {
        match picture {
            None => {
                layer.blend = blend;
                layer.opacity = opacity;
                self.emit(&layer, under)
            }
            Some(p) => {
                let white = self.emit(&layer, None)?;
                Ok(self.through(white, p, (blend, opacity), under))
            }
        }
    }

    /// `picture` over `under`, seen where `shape` is.
    fn through(&mut self, shape: Uid, picture: Uid, how: (Blend, f32), under: Option<Uid>) -> Uid {
        let shape = self.node(NodeKind::AlphaToPlane(AlphaToPlane {}), &[("image", shape)]);
        self.composite(picture, under, Some(shape), how)
    }

    // ── Paint servers ─────────────────────────────────────────────────────────

    /// Resolve a stated paint to a colour or a picture, and the alpha to fold
    /// (into the layer for a fill, into the stroke for a stroke).
    fn paint_for(
        &mut self,
        pv: &PaintVal,
        style: &Style,
        aff: Aff,
        bbox: BBox,
        desc: &str,
        which: &str,
    ) -> Result<Option<(Ink, f32)>, PixlError> {
        Ok(match pv {
            PaintVal::None | PaintVal::Inherit => None,
            PaintVal::CurrentColor => Some((Ink::Colour(self.lin(style.color)), 1.0)),
            PaintVal::Solid { rgb, alpha } => Some((Ink::Colour(self.lin(*rgb)), *alpha)),
            PaintVal::Unknown(u) => {
                self.note(format!(
                    "{desc}: {which} `{u}` is not a colour this importer reads (hex, rgb(), a named colour, currentColor, none or url(#id)) — that paint is skipped"
                ));
                None
            }
            PaintVal::Url { id, fallback } => {
                let resolved = match self.by_id.get(id).copied() {
                    Some(def) => {
                        let dname = self.name_of(def).to_string();
                        match dname.as_str() {
                            "linearGradient" | "radialGradient" => self
                                .gradient(def, aff, bbox)?
                                .map(|p| (Ink::Picture(p), 1.0)),
                            "pattern" => self
                                .pattern(def, aff, bbox)?
                                .map(|p| (Ink::Picture(p), 1.0)),
                            _ => {
                                self.note(format!(
                                    "{desc}: {which} url(#{id}) names a <{dname}>, not a gradient or pattern — that paint is skipped"
                                ));
                                None
                            }
                        }
                    }
                    None => {
                        self.note(format!(
                            "{desc}: {which} url(#{id}) references an id the document does not define — that paint is skipped"
                        ));
                        None
                    }
                };
                match resolved {
                    Some(p) => Some(p),
                    None => match fallback {
                        Some(fb) => self.paint_for(fb, style, aff, bbox, desc, which)?,
                        None => None,
                    },
                }
            }
        })
    }

    /// The gradient `idx` over the canvas, for a shape whose box in the user
    /// space `aff` is `bbox`.
    fn gradient(&mut self, idx: usize, aff: Aff, bbox: BBox) -> Result<Option<Uid>, PixlError> {
        let desc = self.desc(idx);
        // What this one does not state, the one it names does.
        let chain = self.href_chain(idx, |n| n.ends_with("Gradient"))?;
        let first = |this: &Self, name: &str| chain.iter().find_map(|c| this.attr(*c, name));
        let by_box = first(self, "gradientUnits").is_none_or(|v| v.trim() != "userSpaceOnUse");
        if by_box && (bbox.w() <= 0.0 || bbox.h() <= 0.0) {
            self.note(format!(
                "{desc}: measured by a box that has no area or is not known (a <text>'s), so it paints nothing — skipped"
            ));
            return Ok(None);
        }
        let own = match first(self, "gradientTransform") {
            Some(t) => {
                let (own, notes) = parse_transform(&t);
                for n in notes {
                    self.note_once(
                        &format!("gradient:{idx}:{n}"),
                        format!("{desc}: gradientTransform: {n}"),
                    );
                }
                own
            }
            None => Aff::IDENTITY,
        };
        let space = if by_box { aff.then(bbox.unit()) } else { aff };
        let Some(to_ramp) = space.then(own).inverse() else {
            self.note_once(
                &format!("gradient:{idx}:flat"),
                format!("{desc}: its transform collapses it — skipped"),
            );
            return Ok(None);
        };
        // A length in the ramp's space; a percentage is of the box or of the
        // viewport.
        let length = |this: &Self, name: &str, or: &str| {
            let axis = ["x", "y"].iter().position(|a| name.contains(a));
            let whole = if by_box { 1.0 } else { this.across(axis) };
            let stated = first(this, name).and_then(|v| parse_user_length(&v, whole));
            stated
                .or_else(|| parse_user_length(or, whole))
                .unwrap_or(0.0)
        };
        let shape = if self.name_of(idx) == "linearGradient" {
            let at = |x: &str, y: &str, or: &str| {
                [length(self, x, or) as f32, length(self, y, "0%") as f32]
            };
            RampShape::Linear {
                from: at("x1", "y1", "0%"),
                to: at("x2", "y2", "100%"),
            }
        } else {
            let centre = [length(self, "cx", "50%"), length(self, "cy", "50%")];
            let radius = length(self, "r", "50%");
            let focus_radius = length(self, "fr", "0%").max(0.0);
            let off = [("fx", 0), ("fy", 1)].map(|(name, i)| match first(self, name) {
                Some(_) => length(self, name, "0%") - centre[i],
                None => 0.0,
            });
            // The focus circle inside the outer one, as SVG 1.1 keeps it.
            let (far, free) = (off[0].hypot(off[1]), 0.999 * (radius - focus_radius));
            if radius > 0.0 && (free <= 0.0 || far > free) {
                self.note_once(
                    &format!("gradient:{idx}:focus"),
                    format!(
                        "{desc}: its focus circle does not lie inside its circle; it is moved in"
                    ),
                );
            }
            let pull = if far > free.max(0.0) {
                free.max(0.0) / far
            } else {
                1.0
            };
            let narrow = |v: [f64; 2]| v.map(|v| v as f32);
            if radius > 0.0 {
                RampShape::Radial {
                    centre: narrow(centre),
                    radius: radius as f32,
                    focus: narrow([0, 1].map(|i| centre[i] + pull * off[i])),
                    focus_radius: focus_radius.min(0.999 * radius) as f32,
                }
            } else {
                // No radius paints the last stop (SVG 2, 14.2.3).
                RampShape::Linear {
                    from: narrow(centre),
                    to: narrow(centre),
                }
            }
        };
        let spread = match first(self, "spreadMethod").as_deref().map(str::trim) {
            Some("reflect") => RampSpread::Reflect,
            Some("repeat") => RampSpread::Repeat,
            _ => RampSpread::Pad,
        };
        let stops = self.stops(&chain)?;
        if stops.is_empty() {
            self.note_once(
                &format!("gradient:{idx}:stops"),
                format!("{desc}: the gradient states no stops — its paint is skipped"),
            );
            return Ok(None);
        }
        let to_ramp = [
            [to_ramp.a, to_ramp.c, to_ramp.e].map(|v| v as f32),
            [to_ramp.b, to_ramp.d, to_ramp.f].map(|v| v as f32),
        ];
        let numbers = match &shape {
            RampShape::Linear { from, to } => [from[0], from[1], to[0], to[1], 0.0, 0.0],
            RampShape::Radial {
                centre,
                radius,
                focus,
                focus_radius,
            } => [
                centre[0],
                centre[1],
                focus[0],
                focus[1],
                *radius,
                *focus_radius,
            ],
        };
        if !to_ramp
            .as_flattened()
            .iter()
            .chain(&numbers)
            .all(|v| v.is_finite())
        {
            self.note_once(
                &format!("gradient:{idx}:overflow"),
                format!("{desc}: it lies past the f32 range — skipped"),
            );
            return Ok(None);
        }
        Ok(Some(self.node(
            NodeKind::RampFill(RampFill {
                canvas: [self.canvas.0, self.canvas.1],
                to_ramp,
                shape,
                spread,
                stops,
            }),
            &[],
        )))
    }

    /// The stops of the first of `chain` that has any. SVG mixes them on sRGB
    /// codes and a ramp in linear light, so each stretch is cut into sixteen.
    fn stops(&mut self, chain: &[usize]) -> Result<Vec<RampStop>, PixlError> {
        const CUTS: u32 = 16;
        let mut stated = Vec::new();
        for level in chain {
            let color = self.color_of(*level);
            for c in self.children_of(*level) {
                if self.name_of(c) != "stop" {
                    continue;
                }
                // What it states and the pieces it is cut into.
                self.spend(self.weight_of(c) + CUTS as usize * std::mem::size_of::<RampStop>())?;
                let props = self.props_of(c);
                let alpha = props
                    .get("stop-opacity")
                    .and_then(parse_alpha)
                    .unwrap_or(1.0);
                let current = props
                    .get("color")
                    .and_then(|v| parse_colour_plain(v, Some(color)))
                    .map_or(color, |(c, _)| c);
                let (rgb, own) = match props.get("stop-color") {
                    None => ([0.0; 3], 1.0),
                    Some(v) => parse_colour_plain(v, Some(current)).unwrap_or_else(|| {
                        let msg = format!(
                            "{}: stop-color `{v}` is not a colour this importer reads — black",
                            self.desc(c)
                        );
                        self.note_once(&format!("stop:{c}"), msg);
                        ([0.0; 3], 1.0)
                    }),
                };
                stated.push(GradStop {
                    pos: props.get("offset").and_then(parse_offset),
                    rgb,
                    alpha: own * alpha,
                });
            }
            if !stated.is_empty() {
                break;
            }
        }
        let mut out: Vec<RampStop> = Vec::new();
        let mut last: Option<(f64, GradStop)> = None;
        for stop in fix_offsets(stated) {
            // An offset before the last one's is that one's.
            let before = last.as_ref().map_or(0.0, |(p, _)| *p);
            let position = stop.pos.unwrap_or(0.0).max(before);
            let cuts = match &last {
                Some((p, l)) if *p < position && l.rgb != stop.rgb => CUTS,
                _ => 1,
            };
            for k in 1..=cuts {
                let t = k as f32 / cuts as f32;
                let (rgb, alpha) = match &last {
                    Some((_, l)) => (
                        [0, 1, 2].map(|c| l.rgb[c] + t * (stop.rgb[c] - l.rgb[c])),
                        l.alpha + t * (stop.alpha - l.alpha),
                    ),
                    None => (stop.rgb, stop.alpha),
                };
                out.push(RampStop {
                    position: (before + f64::from(t) * (position - before)) as f32,
                    colour: self.lin(rgb),
                    alpha: alpha.clamp(0.0, 1.0),
                });
            }
            last = Some((position, stop));
        }
        Ok(out)
    }

    /// The `<pattern>` `idx` over the canvas: its tile drawn once and
    /// repeated.
    fn pattern(&mut self, idx: usize, aff: Aff, bbox: BBox) -> Result<Option<Uid>, PixlError> {
        let desc = self.desc(idx);
        if self.drawing.contains(&idx) {
            self.note(format!("{desc}: a pattern drawn with itself — skipped"));
            return Ok(None);
        }
        // What this one does not state, the one it names does.
        let chain = self.href_chain(idx, |n| n == "pattern")?;
        let first = |this: &Self, name: &str| chain.iter().find_map(|c| this.attr(*c, name));
        let states = |this: &Self, name: &str, value: &str| {
            first(this, name).is_some_and(|v| v.trim() == value)
        };
        let by_box = !states(self, "patternUnits", "userSpaceOnUse");
        let content_by_box = states(self, "patternContentUnits", "objectBoundingBox");
        if (by_box || content_by_box) && (bbox.w() <= 0.0 || bbox.h() <= 0.0) {
            self.note(format!(
                "{desc}: measured by a box with no size, so it paints nothing — skipped"
            ));
            return Ok(None);
        }
        let of = if by_box { bbox } else { self.viewport() };
        let [x, y, tw, th] = self.region(&chain, by_box, of, ["0"; 4]);
        if tw <= 0.0 || th <= 0.0 {
            self.note(format!(
                "{desc}: pattern tile {tw} × {th} paints nothing — skipped"
            ));
            return Ok(None);
        }
        let own = match first(self, "patternTransform") {
            Some(t) => {
                let (own, notes) = parse_transform(&t);
                for n in notes {
                    self.note(format!("{desc}: patternTransform: {n}"));
                }
                own
            }
            None => Aff::IDENTITY,
        };
        // The tile's corner is its content's origin.
        let tile = aff.then(own).then(Aff::translate(x, y));
        let around = corners([0.0, 0.0, tw, th])
            .map(|p| tile.apply(p))
            .map(|p| BBox { lo: p, hi: p })
            .into_iter()
            .reduce(BBox::with);
        let Some(around) = around else {
            return Ok(None);
        };
        let low = around.lo.map(f64::floor);
        let size = [0, 1].map(|i| around.hi[i].ceil() - low[i]);
        let across = (tile.a * tw, tile.b * tw);
        let down = (tile.c * th, tile.d * th);
        if !size.iter().all(|v| (1.0..=1e9).contains(v)) || tile.det() == 0.0 {
            self.note(format!(
                "{desc}: its transform collapses the tile — skipped"
            ));
            return Ok(None);
        }
        let size = (size[0] as u32, size[1] as u32);
        Cap::new(self.limits.as_ref(), "document").check(size.0.into(), size.1.into())?;
        let drawn = chain
            .iter()
            .copied()
            .find(|c| !self.children_of(*c).is_empty());
        let Some(drawn) = drawn else {
            self.note(format!("{desc}: the pattern has no content — skipped"));
            return Ok(None);
        };
        let tile = Aff::translate(-low[0], -low[1]).then(tile);
        let inner = match first(self, "viewBox").map(|v| parse_numbers(&v)) {
            Some(v) if v.len() == 4 && v[2] > 0.0 && v[3] > 0.0 => {
                let how = first(self, "preserveAspectRatio").unwrap_or_default();
                tile.then(fit([v[0], v[1], v[2], v[3]], [0.0, 0.0, tw, th], &how))
            }
            _ if content_by_box => tile.then(Aff::scale(bbox.w(), bbox.h())),
            _ => tile,
        };
        let canvas = std::mem::replace(&mut self.canvas, size);
        self.drawing.push(idx);
        let cell = self.follow(|this| {
            this.group(|this| {
                let content = this.content(drawn, inner)?;
                let within = this.coverage(boxed([0.0, 0.0, tw, th], tile))?;
                Ok(Some(this.composite(
                    content,
                    None,
                    Some(within),
                    (Blend::NORMAL, 1.0),
                )))
            })
        });
        self.drawing.pop();
        self.canvas = canvas;
        let Some(cell) = cell? else {
            return Ok(None);
        };
        Ok(Some(self.node(
            NodeKind::TileImage(TileImage {
                canvas: [canvas.0, canvas.1],
                origin: low,
                steps: [[across.0, across.1], [down.0, down.1]],
                resampler: self.resampler,
            }),
            &[("image", cell)],
        )))
    }

    // ── Images ────────────────────────────────────────────────────────────────

    /// The layer the `<image>` `idx` is, and what it is cut to.
    fn image_layer(
        &mut self,
        idx: usize,
        props: &Props,
        aff: Aff,
    ) -> Result<Option<(DocumentLayer, Option<VectorPath>)>, PixlError> {
        let desc = self.desc(idx);
        let href = self.attr(idx, "href").unwrap_or_default();
        let (bytes, (iw, ih)) = match data_png(&href) {
            Ok(v) => v,
            Err(e) => {
                self.note(format!("{desc}: image skipped ({e})"));
                return Ok(None);
            }
        };
        if iw == 0 || ih == 0 {
            self.note(format!("{desc}: image is {iw}x{ih} — skipped"));
            return Ok(None);
        }
        let x = self.geom(idx, "x", 0.0);
        let y = self.geom(idx, "y", 0.0);
        let stated = ["width", "height"].map(|k| self.length_of(idx, k));
        let [w, h] = image_size(stated, (iw, ih));
        if w <= 0.0 || h <= 0.0 {
            self.note(format!(
                "{desc}: image sized {w} × {h} paints nothing — skipped"
            ));
            return Ok(None);
        }
        // The picture's own pixels in the box the element states.
        let how = self.attr(idx, "preserveAspectRatio").unwrap_or_default();
        // One that covers its box is cut to it.
        let cut = how.contains("slice").then(|| boxed([x, y, w, h], aff));
        let own = fit([0.0, 0.0, f64::from(iw), f64::from(ih)], [x, y, w, h], &how);
        let whole = aff.then(own);
        // The baked affine restricted to what a LayerTransform states:
        // M = its linear part, decomposed as R(θ)·diag(sx, sy).
        let (m00, m10, m01, m11) = (whole.a, whole.b, whole.c, whole.d);
        let sx = m00.hypot(m10);
        if sx <= 0.0 || !sx.is_finite() {
            self.note(format!(
                "{desc}: its transform collapses the image — skipped"
            ));
            return Ok(None);
        }
        let theta = m10.atan2(m00);
        let sy = (m00 * m11 - m10 * m01) / sx;
        let (st, ct) = theta.sin_cos();
        // Reconstructed columns: R·diag = (sx·cos, sx·sin), (−sy·sin, sy·cos).
        let rec = [(sx * ct, sx * st), (-sy * st, sy * ct)];
        let shear = (rec[1].0 - m01).abs() + (rec[1].1 - m11).abs();
        let mag = (m00 * m00 + m10 * m10 + m01 * m01 + m11 * m11).sqrt();
        if shear > 1e-4 * mag.max(1.0) {
            self.note(format!("{desc}: its transform shears the image; a layer transform carries no shear — the shear is dropped"));
        }
        let offset = whole.apply([0.0, 0.0]);
        if ![offset[0], offset[1], sx, sy]
            .iter()
            .all(|v| (*v as f32).is_finite())
        {
            self.note(format!("{desc}: it lies past the f32 range — skipped"));
            return Ok(None);
        }
        let layer = DocumentLayer {
            name: self.attr(idx, "id").unwrap_or_else(|| "image".to_string()),
            enabled: true,
            opacity: opacity_of(props).unwrap_or(1.0).clamp(0.0, 1.0),
            blend: blend_of(props, &desc)?,
            mask: None,
            transform: LayerTransform {
                offset: [offset[0] as f32, offset[1] as f32],
                scale: [sx as f32, sy as f32],
                rotation_degrees: theta.to_degrees() as f32,
                anchor: [0.0, 0.0],
                warp: None,
            },
            styles: Vec::new(),
            liquify: Vec::new(),
            kind: DocumentLayerKind::Image {
                source: RasterRef::PngBytes(bytes),
                resampler: self.resampler,
            },
        };
        Ok(Some((layer, cut)))
    }
}

/// A vector layer on the canvas as it stands: opaque, Normal.
fn vector_layer(
    path: VectorPath,
    fill: Option<VectorPaint>,
    stroke: Option<VectorStroke>,
) -> DocumentLayer {
    DocumentLayer {
        name: String::new(),
        enabled: true,
        opacity: 1.0,
        blend: Blend::NORMAL,
        mask: None,
        transform: identity_transform(),
        styles: Vec::new(),
        liquify: Vec::new(),
        kind: DocumentLayerKind::Vector { path, fill, stroke },
    }
}

/// The corners of `[x, y, width, height]`, round it.
fn corners([x, y, w, h]: [f64; 4]) -> [[f64; 2]; 4] {
    [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
}

/// The box `at` under `aff`, as a path.
fn boxed(at: [f64; 4], aff: Aff) -> VectorPath {
    let mut pb = PathB::default();
    let [first, rest @ ..] = corners(at);
    pb.move_to(first);
    for p in rest {
        pb.line_to(p);
    }
    pb.close();
    pb.bake(aff, DocFillRule::NonZero)
}

/// The viewBox `from` laid in the box `to`, both `[x, y, width, height]`,
/// as `preserveAspectRatio` states (`xMidYMid meet` where it does not).
fn fit(from: [f64; 4], to: [f64; 4], how: &str) -> Aff {
    let each = [to[2] / from[2], to[3] / from[3]];
    let scale = if how.contains("none") {
        each
    } else if how.contains("slice") {
        [each[0].max(each[1]); 2]
    } else {
        [each[0].min(each[1]); 2]
    };
    let place = |min: &str, max: &str| {
        if how.contains(min) {
            0.0
        } else if how.contains(max) {
            1.0
        } else {
            0.5
        }
    };
    let free = [to[2] - from[2] * scale[0], to[3] - from[3] * scale[1]];
    Aff::translate(
        to[0] + free[0] * place("xMin", "xMax"),
        to[1] + free[1] * place("YMin", "YMax"),
    )
    .then(Aff::scale(scale[0], scale[1]))
    .then(Aff::translate(-from[0], -from[1]))
}

/// What a line of text stands on.
enum Line {
    /// Level, its anchor at this point.
    At([f64; 2]),
    /// A path, its anchor `start` along it.
    Along { path: VectorPath, start: f64 },
}

impl Line {
    /// The path, and how far along it the anchor is. A level line is long
    /// enough either way for `spans`.
    fn path(self, spans: &[Span]) -> (VectorPath, f64) {
        match self {
            Line::Along { path, start } => (path, start),
            Line::At([x, y]) => {
                let reach = |s: &Span| {
                    let each = 2.0 * s.size_px + s.letter_spacing.abs() + s.word_spacing.abs();
                    f64::from(each) * (s.text.chars().count() + 1) as f64
                };
                let half: f64 = spans.iter().map(reach).sum();
                let mut pb = PathB::default();
                pb.move_to([x - half, y]);
                pb.line_to([x + half, y]);
                (pb.bake(Aff::IDENTITY, DocFillRule::NonZero), half)
            }
        }
    }
}

/// The length of `path`'s segments, each cubic as 32 chords. A gap between
/// subpaths counts, as it does for the text laid along them.
fn length(path: &VectorPath) -> f64 {
    const CHORDS: u32 = 32;
    let mut total = 0.0;
    let mut last: Option<[f32; 2]> = None;
    let mut to = |p: [f32; 2]| {
        if let Some(l) = last {
            total += f64::from((p[0] - l[0]).hypot(p[1] - l[1]));
        }
        last = Some(p);
    };
    for s in &path.subpaths {
        let around = s
            .knots
            .iter()
            .skip(1)
            .chain(s.knots.first().filter(|_| s.closed));
        if let Some(k) = s.knots.first() {
            to(k.anchor);
        }
        for (a, b) in s.knots.iter().zip(around) {
            for i in 1..=CHORDS {
                let t = i as f32 / CHORDS as f32;
                let u = 1.0 - t;
                to([0, 1].map(|c| {
                    u * u * u * a.anchor[c]
                        + 3.0 * u * u * t * a.out_ctrl[c]
                        + 3.0 * u * t * t * b.in_ctrl[c]
                        + t * t * t * b.anchor[c]
                }));
            }
        }
    }
    total
}

/// Characters of one element, in its style.
struct Piece {
    at: usize,
    style: Style,
    /// The product of the `<tspan>`s' opacities down to it.
    opacity: f32,
    text: String,
}

impl Piece {
    /// Whether `head`'s paint and anchor set this one as it states.
    fn painted_as(&self, head: &Piece) -> bool {
        let (a, b) = (&self.style, &head.style);
        a.fill == b.fill
            && a.stroke == b.stroke
            && a.fill_opacity == b.fill_opacity
            && a.anchor == b.anchor
            && (a.fill != PaintVal::CurrentColor || a.color == b.color)
            && self.opacity == head.opacity
    }
}

/// Text set from one anchor.
struct Block {
    line: Line,
    pieces: Vec<Piece>,
}

/// SVG's white space: line breaks and tabs are spaces, runs collapse and the
/// `<text>`'s ends are stripped, except under `xml:space="preserve"`.
fn collapse_space(blocks: &mut [Block]) {
    let white = |c: char| {
        matches!(
            c,
            ' ' | '\t' | '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    };
    let mut spaced = true;
    for piece in blocks.iter_mut().flat_map(|b| &mut b.pieces) {
        let preserve = piece.style.preserve;
        let mut out = String::with_capacity(piece.text.len());
        for c in piece.text.chars() {
            if !white(c) {
                out.push(c);
                spaced = false;
            } else if preserve || !spaced {
                out.push(' ');
                spaced = !preserve;
            }
        }
        piece.text = out;
    }
    for piece in blocks
        .iter_mut()
        .rev()
        .flat_map(|b| b.pieces.iter_mut().rev())
    {
        if !piece.style.preserve {
            piece.text.truncate(piece.text.trim_end_matches(' ').len());
        }
        if !piece.text.is_empty() {
            break;
        }
    }
    for block in blocks {
        block.pieces.retain(|p| !p.text.is_empty());
    }
}

/// `aff`'s linear part as a turn (degrees) after a scale after a turn.
fn turns(aff: Aff) -> (f64, [f64; 2], f64) {
    let (e, f) = ((aff.a + aff.d) / 2.0, (aff.a - aff.d) / 2.0);
    let (g, h) = ((aff.b + aff.c) / 2.0, (aff.b - aff.c) / 2.0);
    let (q, r) = (e.hypot(h), f.hypot(g));
    let (a1, a2) = (g.atan2(f), h.atan2(e));
    (
        ((a2 + a1) / 2.0).to_degrees(),
        [q + r, q - r],
        ((a2 - a1) / 2.0).to_degrees(),
    )
}

/// An `<image>`'s size: a side not stated keeps the picture's shape.
fn image_size([w, h]: [Option<f64>; 2], (iw, ih): (u32, u32)) -> [f64; 2] {
    let (iw, ih) = (f64::from(iw), f64::from(ih));
    match (w, h) {
        (Some(w), Some(h)) => [w, h],
        (Some(w), None) => [w, w * ih / iw.max(1.0)],
        (None, Some(h)) => [h * iw / ih.max(1.0), h],
        (None, None) => [iw, ih],
    }
}

/// Whether every point of `path` is a number.
fn finite(path: &VectorPath) -> bool {
    path.subpaths
        .iter()
        .flat_map(|s| &s.knots)
        .flat_map(|k| [k.anchor, k.in_ctrl, k.out_ctrl])
        .all(|p| p.iter().all(|v| v.is_finite()))
}

fn identity_transform() -> LayerTransform {
    LayerTransform {
        offset: [0.0, 0.0],
        scale: [1.0, 1.0],
        rotation_degrees: 0.0,
        anchor: [0.0, 0.0],
        warp: None,
    }
}

fn ellipse_into(pb: &mut PathB, cx: f64, cy: f64, rx: f64, ry: f64) {
    const KAPPA: f64 = 0.552_284_749_830_793_6;
    let (kx, ky) = (rx * KAPPA, ry * KAPPA);
    pb.move_to([cx, cy - ry]);
    pb.cubic_to([cx + kx, cy - ry], [cx + rx, cy - ky], [cx + rx, cy]);
    pb.cubic_to([cx + rx, cy + ky], [cx + kx, cy + ry], [cx, cy + ry]);
    pb.cubic_to([cx - kx, cy + ry], [cx - rx, cy + ky], [cx - rx, cy]);
    pb.cubic_to([cx - rx, cy - ky], [cx - kx, cy - ry], [cx, cy - ry]);
    pb.close();
}

fn parse_dasharray(v: &str, whole: f64) -> Vec<f64> {
    let t = v.trim();
    if t.eq_ignore_ascii_case("none") || t.is_empty() {
        return Vec::new();
    }
    t.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .filter_map(|tok| parse_user_length(tok, whole))
        .filter(|x| *x >= 0.0)
        .collect()
}

fn parse_offset(s: &str) -> Option<f64> {
    let t = s.trim();
    if let Some(p) = t.strip_suffix('%') {
        return p
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(|v| v / 100.0);
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn fix_offsets(stops: Vec<GradStop>) -> Vec<GradStop> {
    let n = stops.len();
    let mut offs: Vec<Option<f64>> = stops.iter().map(|s| s.pos).collect();
    if n == 0 {
        return stops;
    }
    if offs[0].is_none() {
        offs[0] = Some(0.0);
    }
    if offs[n - 1].is_none() {
        offs[n - 1] = Some(1.0);
    }
    let mut i = 0usize;
    while i < n {
        if offs[i].is_some() {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && offs[i].is_none() {
            i += 1;
        }
        let (a, b) = (offs[start - 1].unwrap_or(0.0), offs[i].unwrap_or(1.0));
        let span = (i - start + 1) as f64;
        for (k, slot) in offs[start..i].iter_mut().enumerate() {
            *slot = Some(a + (b - a) * ((k + 1) as f64 / span));
        }
    }
    stops
        .into_iter()
        .enumerate()
        .map(|(i, mut s)| {
            s.pos = Some(offs[i].unwrap_or(0.0).clamp(0.0, 1.0));
            s
        })
        .collect()
}

/// `data:image/png;base64,…` only. Returns the bytes and the PNG's size
/// (from its IHDR, so no decode is needed to place it).
fn data_png(href: &str) -> Result<(Vec<u8>, (u32, u32)), String> {
    let Some(rest) = href.trim().strip_prefix("data:") else {
        return Err("only an embedded data:image/png;base64,… image is imported; external references are not fetched".to_string());
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err("malformed data URI".to_string());
    };
    let meta = meta.to_lowercase();
    if !meta.contains("image/png") {
        let media = meta.split(';').next().unwrap_or("").to_string();
        return Err(format!(
            "a `{media}` data URI is not imported (PNG only in v1)"
        ));
    }
    if !meta.contains("base64") {
        return Err("a non-base64 data URI is not imported".to_string());
    }
    let bytes = base64_decode(payload)?;
    match png_size(&bytes) {
        Some(size) => Ok((bytes, size)),
        None => Err("the data URI's bytes are not a PNG".to_string()),
    }
}

fn png_size(bytes: &[u8]) -> Option<(u32, u32)> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 24 || bytes[..8] != SIG {
        return None;
    }
    let u32be =
        |at: usize| u32::from_be_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    Some((u32be(16), u32be(20)))
}

pub(crate) fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(s.len() * 3 / 4);
    let mut acc: u32 = 0;
    let mut nbits = 0u32;
    let mut padding = false;
    let mut symbols = 0usize;
    for &c in s.as_bytes() {
        if c.is_ascii_whitespace() {
            continue;
        }
        if padding {
            if c == b'=' {
                continue;
            }
            return Err("base64 data after padding".to_string());
        }
        if c == b'=' {
            padding = true;
            continue;
        }
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("invalid base64 character `{}`", c as char)),
        };
        symbols += 1;
        acc = (acc << 6) | u32::from(v);
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((acc >> nbits) as u8);
        }
    }
    if symbols % 4 == 1 {
        return Err("base64 length is not possible".to_string());
    }
    Ok(out)
}
