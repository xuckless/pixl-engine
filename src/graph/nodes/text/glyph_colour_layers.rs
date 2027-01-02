//! `GlyphColourLayers`: colour glyphs (COLR v0 and v1, SVG, bitmaps) painted
//! as a picture.

use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::cancel::Cancel;
use crate::document::{FillRule, Flat, Subpath, VectorPath, flatten};
use crate::error::PixlError;
use crate::graph::nodes::document::{Proxy, check_canvas, image_of_rgba};
use crate::graph::nodes::place::warp_image;
use crate::graph::{
    Arity, EvalCx, ImageValue, Inputs, Op, Pixels, Placement, PlanCx, PortSpec, Reach, Rect,
    RenderRequest, RenderSpan, Uid, Value, ValueType, render,
};
use crate::limits::Cap;
use crate::par;
use crate::request::{Resampler, Source};
use crate::svg_import::{SvgFonts, SvgImportRequest, UnknownFamily, import_svg};
use crate::text::colour::{
    Affine, Brush, ColourGlyph, ColourStep, GlyphPicture, Meeting, PictureKind, after, inverse,
    placed_colour, with_palette,
};
use crate::text::{FontData, GlyphsValue};
use crate::time::Rational;
use crate::vector_tiles::{Fill, Scratch};

/// The most bytes a gzipped SVG glyph document may unpack to.
const MAX_SVG: u64 = 64 << 20;

/// The placed glyphs of a laid text in the colours their font states, as a
/// canvas picture: COLR v0 and v1 over a CPAL palette, then an SVG glyph, then
/// a colour bitmap; a glyph the font draws without colour is drawn in
/// `foreground`. What a glyph is made of is stated by the font, which the
/// graph only knows when it renders, so this node makes the composited picture
/// itself rather than (Geometry, colour) pairs a lowering would have to know
/// in advance.
///
/// Outlines are filled non-zero by the same area coverage as
/// `VectorFill`. The palette, `foreground`, SVG and bitmap colours are
/// sRGB-encoded and become linear PixlRGB the way every document colour does;
/// layers meet in linear light, as everywhere in the engine, and a gradient
/// runs between its stops as sRGB does. A bitmap is the strike nearest the
/// size and is resampled; an SVG glyph is drawn at the size it is shown at
/// and moved into place, its `var(--colorN)` being the palette's entries. Text
/// inside an SVG glyph (which OpenType's SVG table does not allow) and paint
/// further than half an em outside the glyph's box are left out.
///
/// Refused by `glyphs` (not laid out, a font missing from the resources, a
/// malformed glyph), by `palette` (the font has no such CPAL palette) and by
/// `resampler` (`Ai`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GlyphColourLayers {
    /// The document's `[width, height]`; the picture's extent.
    pub canvas: [u32; 2],
    /// The CPAL palette used (0 is the font's default).
    pub palette: u16,
    /// sRGB-encoded 0..=1: the colour of palette entry 0xFFFF, of an SVG
    /// glyph's `currentColor` and of a glyph the font draws without colour.
    pub foreground: [f32; 3],
    /// How bitmap and SVG glyphs reach their place.
    pub resampler: Resampler,
}

/// An outline flattened, and its box.
pub(crate) struct Outline {
    pub(crate) flats: Vec<Flat>,
    pub(crate) bounds: [f64; 4],
    /// The processor's segments by tile, over the pixels of the render the
    /// outline reaches; `None` where it reaches none (the device reads
    /// `flats`).
    filed: Option<Fill>,
}

const NOWHERE: [f64; 4] = [
    f64::INFINITY,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::NEG_INFINITY,
];

fn joined(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

impl Outline {
    fn new(subpaths: Vec<Subpath>) -> Outline {
        let flats = flatten(&VectorPath {
            subpaths,
            fill_rule: FillRule::NonZero,
            inverted: false,
        });
        let points = flats.iter().flat_map(|f| &f.pts);
        let bounds = points.fold(NOWHERE, |b, p| joined(b, [p[0], p[1], p[0], p[1]]));
        Outline {
            flats,
            bounds,
            filed: None,
        }
    }

    /// The area of the pixel of half sides `half` round `p` the outline fills.
    fn cover(&self, p: [f64; 2], half: [f64; 2]) -> f32 {
        match &self.filed {
            Some(fill) if near(self.bounds, p, half) => fill.coverage(p),
            Some(_) | None => 0.0,
        }
    }
}

/// Whether the pixel of half sides `half` round `p` can meet `bounds`.
fn near(bounds: [f64; 4], p: [f64; 2], half: [f64; 2]) -> bool {
    p[0] >= bounds[0] - half[0]
        && p[0] <= bounds[2] + half[0]
        && p[1] >= bounds[1] - half[1]
        && p[1] <= bounds[3] + half[1]
}

/// One filled outline: straight linear PixlRGB and its alpha.
pub(crate) struct Layer {
    pub(crate) outline: Outline,
    pub(crate) rgb: [f32; 3],
    pub(crate) alpha: f32,
}

/// What drawing a glyph held as a picture reads of its render.
pub(crate) struct Drawing<'a> {
    pub(crate) plan: &'a PlanCx<'a>,
    pub(crate) threads: par::Threads,
    pub(crate) cancel: Cancel<'a>,
    pub(crate) field: &'a str,
}

/// [`ColourStep`] ready to paint: outlines flattened, colours linear.
pub(crate) enum Step {
    Fill(Layer),
    Clip(Outline),
    Unclip,
    Layer(Meeting),
    Unlayer,
    Paint(Brush),
}

/// One glyph ready to paint.
pub(crate) enum Art {
    /// The steps, and the box they paint in.
    Steps([f64; 4], Vec<Step>),
    Picture(GlyphPicture),
}

impl GlyphColourLayers {
    /// Every glyph in painting order, on the canvas.
    pub(crate) fn art(
        &self,
        g: &GlyphsValue,
        fonts: &HashMap<String, Arc<FontData>>,
        threads: usize,
        cancel: Cancel<'_>,
    ) -> Result<Vec<Art>, PixlError> {
        let mut glyphs = placed_colour(g, fonts, self.palette, self.foreground, cancel)?;
        let mut colours: Vec<&mut [f32; 4]> = glyphs
            .iter_mut()
            .filter_map(|g| match g {
                ColourGlyph::Steps(steps) => Some(steps),
                ColourGlyph::Picture(_) => None,
            })
            .flatten()
            .flat_map(ColourStep::colours)
            .collect();
        let srgb: Vec<f32> = colours.iter().flat_map(|c| [c[0], c[1], c[2]]).collect();
        let linear = crate::color::cms::srgb_f32_to_linear(&srgb, 3, threads)?;
        for (colour, rgb) in colours.iter_mut().zip(linear.as_chunks::<3>().0) {
            colour[..3].copy_from_slice(rgb);
        }
        Ok(glyphs
            .into_iter()
            .map(|g| match g {
                ColourGlyph::Steps(steps) => art_of(steps),
                ColourGlyph::Picture(p) => Art::Picture(p),
            })
            .collect())
    }

    /// `picture` on the part of `rect` it reaches; `None` when that is none.
    pub(crate) fn drawn(
        &self,
        picture: GlyphPicture,
        rect: Rect,
        cx: &Drawing,
    ) -> Result<Option<Arc<ImageValue>>, PixlError> {
        let [px, py] = Proxy::of(self.canvas, cx.plan.scale).per_canvas;
        let place = after(picture.place, [px, 0.0, 0.0, py, 0.0, 0.0]);
        let em = picture.units_per_em;
        let limits = cx.plan.limits.copied();
        let cap = Cap::new(limits.as_ref(), "glyphs");
        // The picture, and from its pixels (down) to font units (up).
        let (image, units) = match picture.kind {
            PictureKind::Png { data, at, per_em } => {
                let image = crate::decode::png::decode_png_capped(&data, cap)?;
                let samples = crate::color::apply::samples_to_f32(
                    &image.data,
                    image.depth,
                    cx.threads.workers(),
                );
                let rgba = samples
                    .chunks_exact(usize::from(image.channels))
                    .flat_map(|p| match *p {
                        [grey] => [grey, grey, grey, 1.0],
                        [grey, a] => [grey, grey, grey, a],
                        [r, g, b] => [r, g, b, 1.0],
                        [r, g, b, a, ..] => [r, g, b, a],
                        [] => [0.0; 4],
                    })
                    .collect();
                let size = [image.width, image.height];
                (linear(size, rgba, cx)?, strike(size, at, em / per_em))
            }
            PictureKind::Pixels {
                size,
                rgba,
                at,
                per_em,
            } => {
                cap.check(u64::from(size[0]), u64::from(size[1]))?;
                (linear(size, rgba, cx)?, strike(size, at, em / per_em))
            }
            PictureKind::Svg {
                document,
                id,
                palette,
                shown: [left, top, right, bottom],
            } => {
                // As many pixels as it is shown at.
                let per_unit = (place[0] * place[3] - place[1] * place[2]).abs().sqrt();
                let size = [right - left, bottom - top]
                    .map(|v| (v * per_unit).ceil().clamp(1.0, 1e9) as u32);
                cap.check(u64::from(size[0]), u64::from(size[1]))?;
                let by = f64::from(size[0]) / (right - left);
                let text =
                    self.wrapped((&document, &palette), id, size, [by, -left * by, -top * by])?;
                let image = svg_picture(text, size, cx)?;
                (image, [1.0 / by, 0.0, 0.0, -1.0 / by, left, -top])
            }
        };
        let whole = after(units, place);
        let Some(back) = inverse(whole) else {
            return Ok(None);
        };
        let [w, h] = [image.rect.width, image.rect.height].map(f64::from);
        let corners = [[0.0, 0.0], [w, 0.0], [0.0, h], [w, h]];
        let b = corners.into_iter().fold(NOWHERE, |b, p| {
            let [x, y] = crate::text::colour::mapped(whole, p);
            joined(b, [x, y, x, y])
        });
        // One pixel around it for the kernel's edge.
        let bounds = b.map(|v| v.clamp(-1e9, 1e9));
        let (x, y) = (bounds[0].floor() as i64 - 1, bounds[1].floor() as i64 - 1);
        let out = Rect::new(
            x,
            y,
            (bounds[2].ceil() as i64 + 1 - x) as u32,
            (bounds[3].ceil() as i64 + 1 - y) as u32,
        )
        .intersect(rect);
        if out.is_empty() {
            return Ok(None);
        }
        let less = (back[0].hypot(back[2]), back[1].hypot(back[3]));
        warp_image(&image, out, self.resampler, &cx.threads, |x, y| {
            let [u, v] = crate::text::colour::mapped(back, [x, y]);
            ((u, v), less)
        })
        .map(Some)
    }

    /// A document showing only the element of glyph `id`, `size` pixels of
    /// `by` a font unit moved by `(dx, dy)`.
    fn wrapped(
        &self,
        (document, palette): (&[u8], &[[u8; 4]]),
        id: u16,
        [w, h]: [u32; 2],
        [by, dx, dy]: [f64; 3],
    ) -> Result<String, PixlError> {
        let refuse = |why: String| {
            let what = format!("the SVG document of glyph {id} {why}");
            PixlError::invalid("glyphs", what)
        };
        let mut bytes = Vec::new();
        if document.starts_with(&[0x1f, 0x8b]) {
            flate2::read::GzDecoder::new(document)
                .take(MAX_SVG + 1)
                .read_to_end(&mut bytes)
                .map_err(|e| refuse(format!("does not unpack: {e}")))?;
            if bytes.len() as u64 > MAX_SVG {
                return Err(refuse(format!("unpacks to more than {MAX_SVG} bytes")));
            }
        } else {
            bytes.extend_from_slice(document);
        }
        let text = String::from_utf8(bytes).map_err(|_| refuse("is not UTF-8".into()))?;
        // The document as a group inside another: past its prolog, its root an
        // element like the rest (it is often the glyph itself).
        let (Some(open), Some(close)) = (text.find("<svg"), text.rfind("</svg>")) else {
            return Err(refuse("has no svg element".into()));
        };
        let inside = with_palette(text.get(open + 4..close).unwrap_or_default(), palette);
        let [r, g, b] = self.foreground.map(|v| (v * 255.0).round() as u8);
        Ok(format!(
            r##"<svg viewBox="0 0 {w} {h}"><defs><g{inside}</g></defs><g transform="translate({dx} {dy}) scale({by})" color="#{r:02x}{g:02x}{b:02x}"><use href="#glyph{id}"/></g></svg>"##
        ))
    }
}

/// From a strike's pixels, down from its top left, to font units.
fn strike(size: [u32; 2], at: [f64; 2], unit: f64) -> Affine {
    let top = at[1] + f64::from(size[1]);
    [unit, 0.0, 0.0, -unit, at[0] * unit, top * unit]
}

/// Straight sRGB RGBA as a picture of the engine's.
fn linear(size: [u32; 2], rgba: Vec<f32>, cx: &Drawing) -> Result<Arc<ImageValue>, PixlError> {
    let rect = Rect::new(0, 0, size[0], size[1]);
    let colour: Vec<f32> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let rgb = crate::color::cms::srgb_f32_to_linear(&colour, 3, cx.threads.workers())?;
    let alpha = rgba.as_chunks::<4>().0.iter().map(|p| p[3]).collect();
    Ok(Arc::new(ImageValue::new(
        rect,
        3,
        Pixels::Cpu(rgb),
        Some(Pixels::Cpu(alpha)),
        crate::graph::nodes::document::DOCUMENT_COLOUR,
    )))
}

/// The SVG `text`, `size` pixels, drawn by the importer's graph.
fn svg_picture(text: String, size: [u32; 2], cx: &Drawing) -> Result<Arc<ImageValue>, PixlError> {
    let report = import_svg(
        SvgImportRequest {
            source: Source::Bytes(text.into_bytes()),
            threads: cx.threads.workers() as u32,
            limits: cx.plan.limits.copied(),
            cancel: cx.cancel.token(),
            resampler: Resampler::Bilinear,
            fonts: SvgFonts {
                families: Vec::new(),
                unknown: UnknownFamily::ListInSkipped,
            },
        },
        // Its graph stands alone: any uid serves.
        Uid(0),
    )?;
    let drawn = render(RenderRequest {
        graph: report.graph.into(),
        outputs: vec!["picture".into()],
        at: cx.plan.at,
        span: RenderSpan::Instant,
        roi: Some(Rect::new(0, 0, size[0], size[1])),
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: cx.threads.clone(),
        limits: cx.plan.limits.copied(),
        cancel: cx.cancel.token(),
        cache: None,
        resources: cx.plan.resources.clone(),
    })?;
    match drawn.outputs.into_iter().next() {
        Some((_, Value::Image(image))) => Ok(image),
        _ => Err(PixlError::invariant(cx.field, "an SVG glyph made no image")),
    }
}

fn art_of(steps: Vec<ColourStep>) -> Art {
    let everywhere = [
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::INFINITY,
    ];
    // What is outside every clip states where the glyph can paint.
    let (mut depth, mut bounds) = (0usize, NOWHERE);
    let steps = steps
        .into_iter()
        .map(|s| match s {
            ColourStep::Fill {
                subpaths,
                rgba: [r, g, b, alpha],
            } => {
                let outline = Outline::new(subpaths);
                if depth == 0 {
                    bounds = joined(bounds, outline.bounds);
                }
                Step::Fill(Layer {
                    outline,
                    rgb: [r, g, b],
                    alpha,
                })
            }
            ColourStep::Clip(subpaths) => {
                let outline = Outline::new(subpaths);
                if depth == 0 {
                    bounds = joined(bounds, outline.bounds);
                }
                depth += 1;
                Step::Clip(outline)
            }
            ColourStep::Unclip => {
                depth = depth.saturating_sub(1);
                Step::Unclip
            }
            ColourStep::Layer(meeting) => Step::Layer(meeting),
            ColourStep::Unlayer => Step::Unlayer,
            ColourStep::Paint(brush) => {
                if depth == 0 {
                    bounds = everywhere;
                }
                Step::Paint(brush)
            }
        })
        .collect();
    Art::Steps(bounds, steps)
}

/// A glyph as the pixels read it.
enum Ready<'a> {
    /// The pixels its box reaches, the box, and what paints there.
    Steps(Rect, [f64; 4], &'a [Step]),
    Drawn(Arc<ImageValue>),
}

impl Op for GlyphColourLayers {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("glyphs", ValueType::Glyphs, Arity::Required)]
    }
    fn output(&self) -> ValueType {
        ValueType::Image
    }
    fn validate(&self) -> Result<(), PixlError> {
        check_canvas(self.canvas)?;
        if self.foreground.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Err(PixlError::invalid(
                "foreground",
                "each channel must lie in 0..=1",
            ));
        }
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                "resampler",
                "a glyph is sampled through a kernel, not a model",
            ));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(Some(Proxy::of(self.canvas, cx.scale).rect()))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(rect), Some(Value::Glyphs(g))) = (cx.rect, inputs.one(0)) else {
            return Err(PixlError::invariant(&cx.field, "no glyphs to paint"));
        };
        let mut art = self.art(g, &cx.plan.resources.fonts, cx.threads.workers(), cx.cancel)?;
        let proxy = Proxy::of(self.canvas, cx.plan.scale);
        // Each outline's segments by tile, so that a pixel walks its tile's.
        let mut scratch = Scratch::default();
        for a in &mut art {
            let Art::Steps(_, steps) = a else {
                continue;
            };
            for step in steps {
                let outline = match step {
                    Step::Fill(l) => &mut l.outline,
                    Step::Clip(outline) => outline,
                    Step::Unclip | Step::Layer(_) | Step::Unlayer | Step::Paint(_) => continue,
                };
                let area = proxy.pixels(outline.bounds).intersect(rect);
                if !area.is_empty() {
                    outline.filed = Some(Fill::new(
                        &outline.flats,
                        FillRule::NonZero,
                        false,
                        (area, proxy.per_canvas),
                        &cx.threads,
                        cx.cancel,
                        &cx.field,
                        &mut scratch,
                    )?);
                }
            }
        }
        let drawing = Drawing {
            plan: &cx.plan,
            threads: cx.threads.clone(),
            cancel: cx.cancel,
            field: &cx.field,
        };
        let mut ready = Vec::with_capacity(art.len());
        for a in &art {
            cx.cancel.check(&cx.field)?;
            match a {
                Art::Steps(bounds, steps) => {
                    let area = proxy.pixels(*bounds).intersect(rect);
                    ready.push(Ready::Steps(area, *bounds, steps));
                }
                Art::Picture(p) => {
                    ready.extend(self.drawn(p.clone(), rect, &drawing)?.map(Ready::Drawn))
                }
            }
        }
        let half = proxy.half();
        let w = rect.width as usize;
        let mut rgba = vec![0.0f32; rect.pixels() * 4];
        if w > 0 {
            par::for_each_run_min(
                &mut rgba,
                w * 4,
                par::min_rows(w),
                &cx.threads,
                |first, rows| {
                    let mut open = Open::default();
                    let height = (rows.len() / (w * 4)) as u32;
                    let run = Rect::new(rect.x, rect.y + first as i64, rect.width, height);
                    let pixels = rows.as_chunks_mut::<4>().0;
                    // Glyph by glyph, each over the pixels it reaches: every
                    // pixel still meets them in painting order.
                    for glyph in &ready {
                        let area = match glyph {
                            Ready::Steps(area, ..) => *area,
                            Ready::Drawn(image) => image.rect,
                        }
                        .intersect(run);
                        for y in area.y..area.bottom() {
                            let line = (y - run.y) as usize * w;
                            for x in area.x..area.right() {
                                let acc = &mut pixels[line + (x - run.x) as usize];
                                match glyph {
                                    Ready::Steps(_, bounds, steps) => {
                                        let p = proxy.point([x as f64 + 0.5, y as f64 + 0.5]);
                                        if near(*bounds, p, half) {
                                            *acc = paint(steps, (p, half), *acc, &mut open);
                                        }
                                    }
                                    Ready::Drawn(image) => *acc = over(*acc, sample(image, x, y)),
                                }
                            }
                        }
                    }
                    for px in pixels {
                        let by = if px[3] > 0.0 { 1.0 / px[3] } else { 0.0 };
                        *px = [px[0] * by, px[1] * by, px[2] * by, px[3]];
                    }
                },
            );
        }
        Ok(Value::Image(Arc::new(image_of_rgba(
            &rgba,
            rect,
            &cx.threads,
        ))))
    }
}

/// `image`'s premultiplied pixel at `(x, y)`, nothing outside it.
fn sample(image: &ImageValue, x: i64, y: i64) -> [f32; 4] {
    let r = image.rect;
    let (dx, dy) = (x - r.x, y - r.y);
    if dx < 0 || dy < 0 || dx >= i64::from(r.width) || dy >= i64::from(r.height) {
        return [0.0; 4];
    }
    let at = dy as usize * r.width as usize + dx as usize;
    // `drawn` makes host memory.
    let (Ok(rgb), Some(Ok(alpha))) = (image.rgb.cpu(), image.alpha.as_ref().map(Pixels::cpu))
    else {
        return [0.0; 4];
    };
    let a = alpha[at];
    let p = &rgb[at * 3..][..3];
    [p[0] * a, p[1] * a, p[2] * a, a]
}

fn over(under: [f32; 4], top: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|c| top[c] + under[c] * (1.0 - top[3]))
}

/// The clips and layers open at one point of painting a glyph.
#[derive(Default)]
struct Open {
    /// The cover before each open clip.
    clips: Vec<f32>,
    /// Under each open layer: what it covers, the cover there, how they meet.
    layers: Vec<([f32; 4], f32, Meeting)>,
}

/// `steps` painted over the premultiplied `acc` at the pixel of half sides
/// `half` round `p`.
fn paint(
    steps: &[Step],
    (p, half): ([f64; 2], [f64; 2]),
    mut acc: [f32; 4],
    open: &mut Open,
) -> [f32; 4] {
    open.clips.clear();
    open.layers.clear();
    let mut cover = 1.0f32;
    for step in steps {
        match step {
            Step::Fill(l) => {
                let a = l.outline.cover(p, half) * l.alpha * cover;
                if a > 0.0 {
                    acc = over(acc, [l.rgb[0] * a, l.rgb[1] * a, l.rgb[2] * a, a]);
                }
            }
            Step::Clip(outline) => {
                open.clips.push(cover);
                if cover > 0.0 {
                    cover *= outline.cover(p, half);
                }
            }
            Step::Unclip => cover = open.clips.pop().unwrap_or(1.0),
            Step::Layer(meeting) => {
                open.layers.push((acc, cover, *meeting));
                (acc, cover) = ([0.0; 4], 1.0);
            }
            Step::Unlayer => {
                if let Some((under, outside, meeting)) = open.layers.pop() {
                    acc = meeting.meet(under, acc, outside);
                    cover = outside;
                }
            }
            Step::Paint(brush) => {
                if let Some(c) = brush.at(p).filter(|_| cover > 0.0) {
                    acc = over(acc, c.map(|v| v * cover));
                }
            }
        }
    }
    acc
}
