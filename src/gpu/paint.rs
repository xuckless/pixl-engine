//! The packers of what brush strokes paint and of the colour glyphs.

use super::kernels::{
    Basis, Buf, GpuCx, GpuKernel, GpuWork, Layout, Shape, Step, Upload, cut_layout, over, step,
    table,
};
use super::spec::{GLYPH_LAYERS, PAINT, STROKES};
use crate::color::grade::BLEND_MODES;
use crate::color::mask::{BrushStrokes, MaskBounds, RasterRef};
use crate::color::mask_stroke::{self, Brush as StrokeBrush, StrokePlan};
use crate::document::{RunCtx, paint_plan, strokes_window, texel, tile_content};
use crate::error::PixlError;
use crate::graph::nodes::document::{
    DOCUMENT_COLOUR, Proxy, erase_strokes::EraseStrokes, mixer::Mixer, paint_strokes::PaintStrokes,
    pattern_paint::PatternPaint, smudge::Smudge,
};
use crate::graph::nodes::planes::window_of;
use crate::graph::nodes::text::glyph_colour_layers::{
    Art, Drawing, GlyphColourLayers, Outline, Step as Paints,
};
use crate::graph::{ImageValue, PlaneRole, Rect, Value};
use crate::text::colour::{Brush, Extend, GradientShape, Kept, Meeting};

/// A document picture with its alpha.
pub(super) const PICTURE: Layout = Layout::Image {
    channels: 3,
    alpha: true,
    colour: DOCUMENT_COLOUR,
    basis: Basis::WORKING,
};

/// The side of `GLYPH_LAYERS`'s tiles, in the picture's pixels.
const TILE: usize = 64;

/// `plan`'s table for the part of `frame` that is made, or why there is
/// none.
fn plan_table(
    plan: &StrokePlan,
    frame: Rect,
    out: Rect,
) -> Result<Result<Vec<u32>, String>, PixlError> {
    let shown = match out.intersect(frame) {
        r if r.is_empty() => Rect::new(frame.x, frame.y, 1, 1),
        r => r,
    };
    let origin = [
        super::kernels::i32_of(frame.x)?,
        super::kernels::i32_of(frame.y)?,
    ];
    Ok(plan
        .table(&window_of(frame, shown), origin)
        .ok_or_else(|| "the strokes hold more than a GPU word counts".to_string()))
}

/// The table of strokes laid down with a round tip.
fn strokes_table(
    s: &BrushStrokes,
    field: &str,
    frame: Rect,
    out: Rect,
) -> Result<Result<Vec<u32>, String>, PixlError> {
    let plan = mask_stroke::plan(s, field, frame.width, frame.height, StrokeBrush::ROUND)?;
    plan_table(&plan, frame, out)
}

fn run_ctx<'a>(cx: &'a GpuCx, canvas: [u32; 2]) -> RunCtx<'a> {
    RunCtx {
        threads: cx.threads,
        cap: crate::limits::Cap::new(cx.plan.limits, cx.field),
        width: canvas[0],
        height: canvas[1],
        rect: Some(cx.out),
        cache: cx.cache.map(|c| &**c),
    }
}

pub(super) fn mask(s: &BrushStrokes, frame: Rect, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let list = match strokes_table(s, "mask.shape.Strokes", frame, cx.out)? {
        Ok(list) => list,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        steps: vec![Step::Kernel(step(
            &STROKES,
            Buf::Output,
            [Some(Buf::Upload(0)), None, None],
            STROKES.pack(),
        )?)],
        ..GpuWork::of(Layout::Plane {
            role: PlaneRole::Coverage,
        })
    }))
}

/// `PAINT`'s fields: `what`, the colour, the window painted in and the
/// amount.
fn fields(
    what: u32,
    colour: Option<[f32; 3]>,
    window: Option<MaskBounds>,
    amount: f32,
) -> super::spec::Pack {
    let [x0, y0, x1, y1] = window.map_or([0; 4], |w| {
        [w.x, w.y, w.x + w.width, w.y + w.height].map(|v| v as i32)
    });
    PAINT
        .pack()
        .u("what", what)
        .v3("colour", colour.unwrap_or([0.0; 3]))
        .i("lo_x", x0)
        .i("lo_y", y0)
        .i("hi_x", x1)
        .i("hi_y", y1)
        .f("amount", amount)
        .u("loaded", u32::from(colour.is_some()))
}

pub(super) fn canvas_of([w, h]: [u32; 2]) -> Rect {
    Rect::new(0, 0, w, h)
}

pub(crate) fn paint_strokes(p: &PaintStrokes, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let [w, h] = p.canvas;
    let ctx = run_ctx(cx, p.canvas);
    let plan = paint_plan(&p.strokes, &p.pen, &p.dynamics, &p.tip, &ctx)?;
    let list = match plan_table(&plan, canvas_of(p.canvas), cx.out)? {
        Ok(list) => list,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    // The colour is everywhere, as the CPU's is; only the coverage ends.
    let window = Some(MaskBounds {
        x: 0,
        y: 0,
        width: w,
        height: h,
    });
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        steps: vec![Step::Kernel(step(
            &PAINT,
            Buf::Output,
            [Some(Buf::Upload(0)), None, None],
            fields(0, Some(p.colour), window, 1.0),
        )?)],
        ..GpuWork::of(PICTURE)
    }))
}

/// The tile `source` as a kernel's table: the texel's column for each column
/// of the output and its row's first texel for each row, then the texels
/// (straight RGBA, linear). A tile with no texel reads as one clear one.
pub(super) fn tile_table(
    (source, field): (&RasterRef, &str),
    cx: &GpuCx,
    canvas: [u32; 2],
    per_canvas: [f64; 2],
    scale: [f64; 2],
) -> Result<Vec<Upload>, PixlError> {
    let tile = tile_content(source, field, &run_ctx(cx, canvas))?;
    let at = |axis: usize, from: i64, n: u32, side: u32, stride: u32| {
        (0..i64::from(n)).map(move |k| match side {
            0 => 0,
            side => {
                texel(
                    ((from + k) as f64 + 0.5) / per_canvas[axis],
                    side,
                    scale[axis],
                ) * stride
            }
        })
    };
    let columns = at(0, cx.out.x, cx.out.width, tile.width, 1);
    let rows = at(1, cx.out.y, cx.out.height, tile.height, tile.width);
    let texels = match tile.data.is_empty() {
        true => &[0.0; 4][..],
        false => &tile.data,
    };
    Ok(table(
        columns
            .chain(rows)
            .chain(texels.iter().map(|v| v.to_bits()))
            .collect(),
    ))
}

pub(crate) fn pattern_paint(p: &PatternPaint, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let [w, h] = p.canvas;
    let list = match strokes_table(&p.strokes, "pattern.kind", canvas_of(p.canvas), cx.out)? {
        Ok(list) => list,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    let window = strokes_window(&p.strokes, w, h, [1.0, 0.0]);
    let mut uploads = table(list);
    uploads.extend(tile_table(
        (&p.source, "pattern"),
        cx,
        p.canvas,
        [1.0; 2],
        [f64::from(p.scale); 2],
    )?);
    Ok(GpuKernel::Work(GpuWork {
        uploads,
        steps: vec![Step::Kernel(step(
            &PAINT,
            Buf::Output,
            [Some(Buf::Upload(0)), Some(Buf::Upload(1)), None],
            fields(1, None, window, 1.0),
        )?)],
        ..GpuWork::of(PICTURE)
    }))
}

/// What the eraser makes of a backdrop of shape `s` on `out`.
pub(super) fn erased_layout(s: Shape, out: Rect) -> Layout {
    match cut_layout(s, out) {
        Layout::Image {
            channels, colour, ..
        } => Layout::Image {
            channels,
            alpha: true,
            colour,
            basis: Basis::WORKING,
        },
        other @ (Layout::Plane { .. } | Layout::Bytes { .. }) => other,
    }
}

pub(crate) fn erase_strokes(e: &EraseStrokes, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s, _, _, _) = cx.image(0)?;
    let list = match strokes_table(&e.strokes, "strokes", canvas_of(e.canvas), cx.out)? {
        Ok(list) => list,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    let mask = cx.input(1).map(|(k, _)| Buf::Input(k));
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        steps: vec![Step::Kernel(step(
            &PAINT,
            Buf::Output,
            [Some(Buf::Upload(0)), Some(Buf::Input(k)), mask],
            fields(2, None, None, e.opacity),
        )?)],
        ..GpuWork::of(erased_layout(s, cx.out))
    }))
}

/// The pickup model: what each segment lays down, on one thread (each
/// depends on the one before), then the segments laid, on all.
fn dragged(
    canvas: [u32; 2],
    strokes: &BrushStrokes,
    loaded: Option<[f32; 3]>,
    rate: f32,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, _, _, _, _) = cx.image(0)?;
    let list = match strokes_table(strokes, "strokes", canvas_of(canvas), cx.out)? {
        Ok(list) => list,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    let segments: usize = strokes
        .strokes
        .iter()
        .map(|s| (s.dabs.len() - 1).max(1))
        .sum();
    let window = strokes_window(strokes, canvas[0], canvas[1], [1.0, 0.0]);
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        buffers: vec![super::kernels::words(3 * segments, 1)],
        steps: vec![
            over(
                1,
                &PAINT,
                Buf::Work(0),
                [Some(Buf::Upload(0)), Some(Buf::Input(k)), None],
                fields(3, loaded, None, rate),
            )?,
            Step::Kernel(step(
                &PAINT,
                Buf::Output,
                [Some(Buf::Upload(0)), Some(Buf::Work(0)), None],
                fields(4, None, window, 1.0),
            )?),
        ],
        ..GpuWork::of(PICTURE)
    }))
}

pub(crate) fn smudge(s: &Smudge, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    dragged(s.canvas, &s.strokes, None, s.strength, cx)
}

pub(crate) fn mixer(m: &Mixer, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    dragged(m.canvas, &m.strokes, Some(m.colour), m.mix_strength, cx)
}

/// The words of a step in `GLYPH_LAYERS`'s table, and how deep its stacks are.
const STEP: usize = 8;
const GLYPH_DEPTH: usize = 16;

/// Where a step can paint.
enum StepReach {
    /// A box of the canvas.
    Canvas([f64; 4]),
    /// These pixels of the picture made.
    Output(Rect),
}

/// One step as `ops/glyph_layers.wgsl` reads it; `at` counts from the table's
/// data.
enum TableStep {
    Fill { at: u32, flats: u32, rgba: [f32; 4] },
    Clip { at: u32, flats: u32 },
    Unclip,
    Layer { how: u32 },
    Unlayer,
    Solid([f32; 4]),
    Gradient { at: u32 },
    Picture { at: u32, rect: [i32; 4] },
}

impl TableStep {
    fn words(&self, data: u32) -> [u32; STEP] {
        let (kind, a, b, rest) = match self {
            TableStep::Fill { at, flats, rgba } => (0, data + at, *flats, rgba.map(f32::to_bits)),
            TableStep::Clip { at, flats } => (1, data + at, *flats, [0; 4]),
            TableStep::Unclip => (2, 0, 0, [0; 4]),
            TableStep::Layer { how } => (3, *how, 0, [0; 4]),
            TableStep::Unlayer => (4, 0, 0, [0; 4]),
            TableStep::Solid(rgba) => (5, 0, 0, rgba.map(f32::to_bits)),
            TableStep::Gradient { at } => (6, data + at, 0, [0; 4]),
            TableStep::Picture { at, rect } => (7, data + at, 0, rect.map(|v| v as u32)),
        };
        [kind, a, b, rest[0], rest[1], rest[2], rest[3], 0]
    }
}

/// Every glyph's steps in painting order, and what they point at.
#[derive(Default)]
struct GlyphSteps {
    steps: Vec<(StepReach, TableStep)>,
    data: Vec<u32>,
    /// The most clips or layers open at once.
    depth: usize,
}

impl GlyphSteps {
    fn flats(&mut self, outline: &Outline) -> (u32, u32) {
        let at = self.data.len() as u32;
        let words = super::kernels::flat_words(&outline.flats);
        self.data.extend(words.iter().map(|v| v.to_bits()));
        (at, outline.flats.len() as u32)
    }

    fn glyph(&mut self, bounds: [f64; 4], steps: &[Paints]) {
        // Fills alone reach only their own boxes; a clip or a layer changes
        // what follows it, so then every step goes wherever the glyph does.
        let apart = steps.iter().all(|s| matches!(s, Paints::Fill(_)));
        let (mut clips, mut layers) = (0usize, 0usize);
        for s in steps {
            let mut reach = bounds;
            let step = match s {
                Paints::Fill(l) => {
                    if apart {
                        reach = l.outline.bounds;
                    }
                    let (at, flats) = self.flats(&l.outline);
                    let rgba = [l.rgb[0], l.rgb[1], l.rgb[2], l.alpha];
                    TableStep::Fill { at, flats, rgba }
                }
                Paints::Clip(outline) => {
                    clips += 1;
                    let (at, flats) = self.flats(outline);
                    TableStep::Clip { at, flats }
                }
                Paints::Unclip => {
                    clips = clips.saturating_sub(1);
                    TableStep::Unclip
                }
                Paints::Layer(meeting) => {
                    layers += 1;
                    TableStep::Layer {
                        how: meeting_word(*meeting),
                    }
                }
                Paints::Unlayer => {
                    layers = layers.saturating_sub(1);
                    TableStep::Unlayer
                }
                Paints::Paint(Brush::Solid(rgba)) => TableStep::Solid(*rgba),
                Paints::Paint(Brush::Gradient {
                    shape,
                    back,
                    extend,
                    stops,
                }) => {
                    let at = self.data.len() as u32;
                    self.gradient(shape, back, *extend, stops);
                    TableStep::Gradient { at }
                }
            };
            self.depth = self.depth.max(clips).max(layers);
            self.steps.push((StepReach::Canvas(reach), step));
        }
    }

    fn gradient(
        &mut self,
        shape: &GradientShape,
        back: &[f64; 6],
        extend: Extend,
        stops: &[(f64, [f32; 4])],
    ) {
        let (kind, numbers) = match *shape {
            GradientShape::Linear { from, along } => {
                (0, [from[0], from[1], along[0], along[1], 0.0, 0.0])
            }
            GradientShape::Radial {
                from: (c0, r0),
                to: (c1, r1),
            } => (1, [c0[0], c0[1], c1[0], c1[1], r0, r1]),
            GradientShape::Sweep { centre, from, to } => {
                (2, [centre[0], centre[1], from, to, 0.0, 0.0])
            }
        };
        let extend = match extend {
            Extend::Pad => 0,
            Extend::Repeat => 1,
            Extend::Reflect => 2,
        };
        self.data.extend([kind, extend, stops.len() as u32]);
        let numbers = back.iter().chain(&numbers);
        self.data.extend(numbers.map(|v| (*v as f32).to_bits()));
        for (at, [r, g, b, a]) in stops {
            let words = [*at as f32, r * a, g * a, b * a, *a];
            self.data.extend(words.map(f32::to_bits));
        }
    }

    /// A glyph already drawn, on its part of `out`.
    fn picture(&mut self, image: &ImageValue, out: Rect) -> Result<(), PixlError> {
        let rect = image.rect.intersect(out);
        let at = self.data.len() as u32;
        let alpha = match &image.alpha {
            Some(a) => a.cpu()?,
            None => &[],
        };
        for (k, px) in image.rgb.cpu()?.as_chunks::<3>().0.iter().enumerate() {
            self.data.extend(px.iter().map(|v| v.to_bits()));
            self.data
                .push(alpha.get(k).copied().unwrap_or(1.0).to_bits());
        }
        let r = image.rect;
        let step = TableStep::Picture {
            at,
            rect: [
                super::kernels::i32_of(r.x)?,
                super::kernels::i32_of(r.y)?,
                r.width as i32,
                r.height as i32,
            ],
        };
        self.steps.push((StepReach::Output(rect), step));
        Ok(())
    }
}

/// A [`Meeting`] as the kernel reads it.
fn meeting_word(m: Meeting) -> u32 {
    let kept = |k: Kept| match k {
        Kept::Nothing => 0,
        Kept::All => 1,
        Kept::Under => 2,
        Kept::Outside => 3,
    };
    match m {
        Meeting::Cover { source, backdrop } => kept(source) + 4 * kept(backdrop),
        Meeting::Blend(mode) => {
            let place = BLEND_MODES.iter().position(|m| *m == mode);
            16 + place.unwrap_or(0) as u32
        }
    }
}

pub(crate) fn glyph_colour_layers(
    g: &GlyphColourLayers,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let Some(Value::Glyphs(glyphs)) = cx.plan.value(0) else {
        return Err(PixlError::invariant(cx.field, "no glyphs to paint"));
    };
    let art = g.art(glyphs, &cx.plan.resources.fonts, cx.threads, cx.cancel)?;
    let mut steps = GlyphSteps::default();
    let drawing = Drawing {
        plan: &cx.plan,
        threads: crate::par::Threads::Scoped(cx.threads as u32),
        cancel: cx.cancel,
        field: cx.field,
    };
    for a in art {
        cx.cancel.check(cx.field)?;
        match a {
            Art::Steps(bounds, painted) => steps.glyph(bounds, &painted),
            Art::Picture(p) => {
                if let Some(image) = g.drawn(p, cx.out, &drawing)? {
                    steps.picture(&image, cx.out)?;
                }
            }
        }
    }
    if steps.depth > GLYPH_DEPTH {
        return Ok(GpuKernel::none(format!(
            "a glyph's clips or layers nest {} deep; the kernel holds {GLYPH_DEPTH}",
            steps.depth
        )));
    }
    let per_canvas = Proxy::of(g.canvas, cx.plan.scale).per_canvas;
    let across = (cx.out.width as usize).div_ceil(TILE);
    let down = (cx.out.height as usize).div_ceil(TILE);
    // The steps that can reach each tile: their box and a pixel, of the canvas
    // or of the output, the wider.
    let mut tiles: Vec<Vec<usize>> = vec![Vec::new(); across * down];
    for (n, (reach, _)) in steps.steps.iter().enumerate() {
        let [x0, y0, x1, y1] = match reach {
            StepReach::Canvas(bounds) => *bounds,
            // The picture's own pixels.
            StepReach::Output(r) => [
                r.x as f64 / per_canvas[0],
                r.y as f64 / per_canvas[1],
                r.right() as f64 / per_canvas[0],
                r.bottom() as f64 / per_canvas[1],
            ],
        };
        let range = |lo: f64, hi: f64, per: f64, from: i64, count: usize| {
            let tile = |v: f64| ((v * per - from as f64) / TILE as f64).floor();
            let pad = per.min(1.0).recip();
            let first = tile(lo - pad).max(0.0) as usize;
            let last = tile(hi + pad);
            first..if last < 0.0 {
                0
            } else {
                // A glyph may paint everywhere.
                (last.min(count as f64) as usize + 1).min(count)
            }
        };
        for y in range(y0, y1, per_canvas[1], cx.out.y, down) {
            for x in range(x0, x1, per_canvas[0], cx.out.x, across) {
                tiles[y * across + x].push(n);
            }
        }
    }
    let held: usize = tiles.iter().map(Vec::len).sum();
    let first_step = tiles.len() + 1 + held;
    let data = first_step + steps.steps.len() * STEP;
    if u32::try_from(data + steps.data.len()).is_err() {
        return Ok(GpuKernel::none(
            "the glyphs hold more outline than a GPU word counts",
        ));
    }
    let mut list: Vec<u32> = Vec::with_capacity(data + steps.data.len());
    let mut at = tiles.len() + 1;
    for tile in &tiles {
        list.push(at as u32);
        at += tile.len();
    }
    list.push(at as u32);
    list.extend(
        tiles
            .iter()
            .flatten()
            .map(|n| (first_step + n * STEP) as u32),
    );
    for (_, step) in &steps.steps {
        list.extend(step.words(data as u32));
    }
    list.append(&mut steps.data);
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        steps: vec![Step::Kernel(step(
            &GLYPH_LAYERS,
            Buf::Output,
            [Some(Buf::Upload(0)), None, None],
            GLYPH_LAYERS
                .pack()
                .v2("per_canvas", per_canvas.map(|v| v as f32)),
        )?)],
        ..GpuWork::of(PICTURE)
    }))
}
