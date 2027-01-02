//! The content-stream interpreter: graphics state, path painting, text,
//! images, shadings and forms, emitting nodes into one page's builder.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use super::annot;
use super::colour::{self, Converter, Cs, Fail};
use super::font::{self, Code, PdfFont, Type3};
use super::image::{self, Picture};
use super::layers::Layers;
use super::shading::Shading;
use super::{Mat, PdfAnnotations, PdfImportRequest, PdfOverprint, object_number};
use crate::cancel::Cancel;
use crate::color::grade::{Blend, BlendMode, GradeSpace};
use crate::color::mask::MaskMode;
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::document::{
    FillRule, GradientStopPaint, Knot, LineCap, LineJoin, PathOp, StrokeAlign, Subpath,
    VectorPaint, VectorPath, VectorStroke, flatten, stroke_runs,
};
use crate::error::PixlError;
use crate::graph::lower::{LowerBuilder, runs};
use crate::graph::nodes::comp::{
    alpha_to_plane::AlphaToPlane, encoded_luma_to_plane::EncodedLumaToPlane,
    luma_to_plane::LumaToPlane, matrix4::Matrix4,
};
use crate::graph::nodes::composite::Composite;
use crate::graph::nodes::document::paint_fill::PaintFill;
use crate::graph::nodes::document::path_literal::PathLiteral;
use crate::graph::nodes::document::tile_image::TileImage;
use crate::graph::nodes::document::vector_fill::VectorFill;
use crate::graph::nodes::document::vector_stroke::VectorStroke as StrokeNode;
use crate::graph::nodes::place::Place;
use crate::graph::nodes::planes::{plane_combine::PlaneCombine, plane_curve::PlaneCurve};
use crate::graph::nodes::solid::Solid;
use crate::graph::nodes::still::Still;
use crate::graph::nodes::subgraph::Subgraph;
use crate::graph::nodes::text::{
    glyph_outlines::GlyphOutlines,
    glyph_run::{GlyphRun, RunGlyph},
};
use crate::graph::{NodeKind, Rect, Uid};
use crate::image::Image;
use crate::limits::Cap;
use crate::par::{self, Threads};
use crate::pdf::function::{Budget, Function};
use crate::pdf::type1::Segment;
use crate::pdf::{Dict, Lexer, Object, Page, PdfFile, Stream, Token};
use crate::request::Depth;
use crate::text::FontData;

/// The most nested `q` levels and form XObjects read.
const MAX_Q: usize = 256;
const MAX_FORM_DEPTH: usize = 12;
/// The most operands one operator keeps (the rest are dropped, oldest first).
const MAX_ARGS: usize = 4096;
/// The most dashes one stroke is cut into so that each takes its caps.
const MAX_DASHES: f64 = 65_536.0;
/// The most annotations read from one page.
const MAX_ANNOTATIONS: usize = 65_536;

/// A cached image XObject.
enum ImageRef {
    Colour {
        key: String,
        width: u32,
        height: u32,
    },
    Stencil {
        key: String,
        width: u32,
        height: u32,
    },
    Skipped(String),
}

/// What outlives one page: pictures, font programs, parsed fonts and images.
#[derive(Default)]
pub(super) struct Shared {
    pub stills: Vec<(String, Arc<Image>)>,
    pub programs: Vec<(String, Arc<FontData>)>,
    fonts: HashMap<u32, Rc<PdfFont>>,
    /// Fonts written in place, by what they say.
    direct: Vec<(Dict, Rc<PdfFont>)>,
    images: HashMap<u32, Rc<ImageRef>>,
    /// JPEGs decoded before their `Do` ([`Interp::decode_ahead`]), by object.
    jpegs: HashMap<u32, Result<Image, PixlError>>,
    /// Which optional content is drawn.
    pub layers: Layers,
    pub asked: font::Asked,
}

/// What lies under a painted shape.
#[derive(Clone)]
enum Ink {
    Paint(VectorPaint),
    /// A node of the graph being built: a picture as large as the canvas.
    Picture(Uid),
}

/// What one built pattern is: its object, its matrix's bits, and the ink an
/// uncoloured one is in (its space by address, and components).
type PatternKey = (u32, [u64; 6], Option<(usize, Vec<u64>)>);
/// A built pattern, and the ink's space kept alive so its address stays its own.
type Built = (Option<Rc<Cs>>, Result<Ink, String>);
/// A solid colour and its space, kept alive for the same reason.
type SolidColour = (Rc<Cs>, [f32; 3]);

/// A colour in the graphics state: its space, components and, for a pattern
/// colour, the ink the pattern made (or why it made none).
#[derive(Clone)]
struct Colour {
    cs: Rc<Cs>,
    comps: Vec<f64>,
    pattern: Option<Rc<Result<Ink, String>>>,
}

#[derive(Clone)]
struct TextState {
    font: Option<Rc<PdfFont>>,
    size: f64,
    char_space: f64,
    word_space: f64,
    scale: f64,
    leading: f64,
    rise: f64,
    mode: i64,
    tm: Mat,
    tlm: Mat,
}

#[derive(Clone)]
struct Gs {
    ctm: Mat,
    fill: Colour,
    stroke: Colour,
    line_width: f64,
    cap: LineCap,
    join: LineJoin,
    miter: f64,
    dash: Vec<f64>,
    dash_phase: f64,
    fill_alpha: f32,
    stroke_alpha: f32,
    blend: Blend,
    clip: Option<Uid>,
    /// The soft mask in force, a plane.
    soft: Option<Uid>,
    /// Whether strokes, and all else, overprint (`OP`, `op`).
    overprint: [bool; 2],
    /// A DeviceCMYK ink of zero leaves what is below (`OPM` 1).
    zero_leaves: bool,
    /// Inside an uncoloured tile or glyph, which keeps the ink it was given.
    inked: bool,
    text: TextState,
}

impl Gs {
    /// This state for a group drawn by itself: nothing of the page behind it
    /// or round it.
    fn alone(&self) -> Gs {
        let far = |c: &Colour| Colour {
            // A pattern's picture belongs to the graph it was made in.
            pattern: match c.pattern.as_deref() {
                Some(Ok(Ink::Picture(_))) => Some(Rc::new(Err(
                    "a pattern set outside a group and used in it is not drawn".into(),
                ))),
                _ => c.pattern.clone(),
            },
            ..c.clone()
        };
        Gs {
            fill: far(&self.fill),
            stroke: far(&self.stroke),
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            blend: blend_normal(),
            clip: None,
            soft: None,
            ..self.clone()
        }
    }
}

/// The path being built, in canvas pixels.
#[derive(Default)]
struct PathBuilder {
    subpaths: Vec<Subpath>,
    current: Vec<Knot>,
    start: [f32; 2],
    at: Option<[f32; 2]>,
}

impl PathBuilder {
    fn flush(&mut self, closed: bool) {
        let knots = std::mem::take(&mut self.current);
        // A lone moveto draws nothing.
        if knots.len() >= 2 {
            self.subpaths.push(Subpath {
                closed,
                knots,
                // One path is filled as one, so its holes stay open.
                op: if self.subpaths.is_empty() {
                    PathOp::Combine
                } else {
                    PathOp::Join
                },
            });
        }
    }
    fn move_to(&mut self, p: [f32; 2]) {
        self.flush(false);
        self.current.push(Knot {
            anchor: p,
            in_ctrl: p,
            out_ctrl: p,
        });
        self.start = p;
        self.at = Some(p);
    }
    fn cubic(&mut self, c1: [f32; 2], c2: [f32; 2], p: [f32; 2]) {
        let Some(last) = self.current.last_mut() else {
            // A segment with no current point starts one (PDF viewers ignore it; so do we, by starting here).
            self.move_to(p);
            return;
        };
        last.out_ctrl = c1;
        self.current.push(Knot {
            anchor: p,
            in_ctrl: c2,
            out_ctrl: p,
        });
        self.at = Some(p);
    }
    fn close(&mut self) {
        self.flush(true);
        // The next segment starts at the subpath's start.
        if self.at.is_some() {
            let s = self.start;
            self.current.push(Knot {
                anchor: s,
                in_ctrl: s,
                out_ctrl: s,
            });
            self.at = Some(s);
        }
    }
    fn path(&mut self, rule: FillRule) -> VectorPath {
        self.flush(false);
        VectorPath {
            subpaths: std::mem::take(&mut self.subpaths),
            fill_rule: rule,
            inverted: false,
        }
    }
    fn clear(&mut self) {
        *self = PathBuilder::default();
    }
}

/// Per content-stream bookkeeping.
struct Frame {
    stack: Vec<Gs>,
    path: PathBuilder,
    clip: Option<FillRule>,
    /// Outlines the text object clips by when it ends.
    text: Vec<Uid>,
    /// The open marked content sequences, and whether each is optional content
    /// that is off.
    marks: Vec<bool>,
}

pub(super) struct Interp<'a> {
    file: &'a mut PdfFile,
    req: &'a PdfImportRequest,
    shared: &'a mut Shared,
    b: LowerBuilder,
    root_ns: Uid,
    canvas: (u32, u32),
    base: Mat,
    cancel: Cancel<'a>,
    skipped: Vec<String>,
    noted: HashSet<String>,
    top: Option<Uid>,
    paints: u32,
    counter: usize,
    /// The form, soft mask and tile streams being run, outermost first.
    forms: Vec<Arc<Stream>>,
    /// How many of them have been run.
    runs: u32,
    /// How many open sequences are switched off: nothing is painted while it
    /// is above 0, and all else goes on (§8.11.3.2).
    off: usize,
    /// Tokens read, across every stream.
    ticks: usize,
    /// The patterns built into the graph being built.
    patterns: HashMap<PatternKey, Built>,
    /// Solid colours, and each one's space kept alive so its address is its own.
    colours: HashMap<(usize, Vec<u64>), SolidColour>,
    /// DeviceGray, DeviceRGB and DeviceCMYK, one each, so that a colour stated
    /// again is found in `colours` and not converted again.
    device: [Rc<Cs>; 3],
    /// ICCBased spaces by their profile's object: read once.
    profiles: HashMap<u32, Rc<Cs>>,
    /// A clip and a soft mask together, once made.
    masks: HashMap<(Uid, Uid), Uid>,
}

fn nums(args: &[Object]) -> Vec<f64> {
    args.iter().filter_map(Object::num).collect()
}

fn blend_normal() -> Blend {
    Blend::NORMAL
}

fn blend_of(name: &str) -> Option<Blend> {
    let mode = match name {
        "Normal" | "Compatible" => return Some(blend_normal()),
        "Multiply" => BlendMode::Multiply,
        "Screen" => BlendMode::Screen,
        "Overlay" => BlendMode::Overlay,
        "Darken" => BlendMode::Darken,
        "Lighten" => BlendMode::Lighten,
        "ColorDodge" => BlendMode::ColourDodge,
        "ColorBurn" => BlendMode::ColourBurn,
        "HardLight" => BlendMode::HardLight,
        "SoftLight" => BlendMode::SoftLight,
        "Difference" => BlendMode::Difference,
        "Exclusion" => BlendMode::Exclusion,
        "Hue" => BlendMode::Hue,
        "Saturation" => BlendMode::Saturation,
        "Color" => BlendMode::Colour,
        "Luminosity" => BlendMode::Luminosity,
        _ => return None,
    };
    Some(Blend {
        mode,
        space: GradeSpace::Encoded {
            space: ColourSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
    })
}

impl<'a> Interp<'a> {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn new(
        file: &'a mut PdfFile,
        req: &'a PdfImportRequest,
        shared: &'a mut Shared,
        page_ns: Uid,
        root_ns: Uid,
        canvas: (u32, u32),
        base: Mat,
        cancel: Cancel<'a>,
    ) -> Interp<'a> {
        Interp {
            file,
            req,
            shared,
            b: LowerBuilder::new(page_ns),
            root_ns,
            canvas,
            base,
            cancel,
            skipped: Vec::new(),
            noted: HashSet::new(),
            top: None,
            paints: 0,
            counter: 0,
            forms: Vec::new(),
            runs: 0,
            off: 0,
            ticks: 0,
            patterns: HashMap::new(),
            colours: HashMap::new(),
            device: [Cs::Gray, Cs::Rgb, Cs::Cmyk].map(Rc::new),
            profiles: HashMap::new(),
            masks: HashMap::new(),
        }
    }

    pub(super) fn finish(self) -> (LowerBuilder, Vec<String>) {
        (self.b, self.skipped)
    }

    fn note(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        if self.noted.insert(msg.clone()) {
            self.skipped.push(msg);
        }
    }

    fn node(&mut self, kind: NodeKind, inputs: &[(&str, Uid)]) -> Uid {
        self.counter += 1;
        let path = format!("n{}", self.counter - 1);
        self.b.add(&path, kind, inputs, Vec::new())
    }

    /// The key of object `num`, or of one written in place, among the
    /// resources handed back.
    fn key(&self, kind: &str, num: Option<u32>) -> String {
        match num {
            Some(n) => format!("{}/{kind}/{n}", self.root_ns),
            None => format!("{}/{kind}/{}", self.b.namespace(), self.counter),
        }
    }

    fn count_paint(&mut self) -> Result<(), PixlError> {
        self.paints += 1;
        if self.paints > self.req.max_paint_operations {
            return Err(PixlError::invalid(
                "max_paint_operations",
                format!(
                    "the page makes more than {} painting operators; raise the cap or import a simpler page",
                    self.req.max_paint_operations
                ),
            ));
        }
        Ok(())
    }

    // ── Pages and streams ────────────────────────────────────────────────────

    pub(super) fn run_page(&mut self, page: &Page) -> Result<Option<Uid>, PixlError> {
        let content = self.file.page_content(page)?;
        let mut gs = self.initial();
        self.interpret(&content, &page.resources, &mut gs, 0)?;
        match self.req.annotations {
            PdfAnnotations::Leave => {}
            PdfAnnotations::Draw => self.annotations(page)?,
        }
        Ok(self.top)
    }

    /// The page's annotations over its content, in the order it lists them,
    /// each a form placed on its rectangle.
    fn annotations(&mut self, page: &Page) -> Result<(), PixlError> {
        let Some(Object::Array(list)) = self.file.get_key(&page.dict, "Annots")? else {
            return Ok(());
        };
        if list.len() > MAX_ANNOTATIONS {
            self.note("the page's annotations past the first 65536 are not drawn");
        }
        for item in list.iter().take(MAX_ANNOTATIONS) {
            self.cancel.check("pdf import")?;
            let Object::Dict(d) = self.file.resolve(item)? else {
                self.note("an entry of /Annots that is no dictionary is not drawn");
                continue;
            };
            if let Some(oc) = d.get("OC")
                && !self.shared.layers.shows(self.file, oc)?
            {
                continue;
            }
            match annot::appearance(self.file, &d)? {
                Ok(Some(a)) => {
                    if a.upright && page.rotate != 0 {
                        self.note(
                            "an annotation that does not turn with its page (NoRotate) is turned",
                        );
                    }
                    let mut gs = self.initial();
                    gs.ctm = a.place.then(self.base);
                    self.draw_form(&mut gs, &a.stream, &Dict::default(), 0)?;
                }
                Ok(None) => {}
                Err(why) => self.note(why),
            }
        }
        Ok(())
    }

    /// The graphics state a page, or an annotation on it, starts in.
    fn initial(&self) -> Gs {
        let gray = self.device[0].clone();
        let colour = Colour {
            cs: gray.clone(),
            comps: gray.initial(),
            pattern: None,
        };
        Gs {
            ctm: self.base,
            fill: colour.clone(),
            stroke: colour,
            line_width: 1.0,
            cap: LineCap::Butt,
            join: LineJoin::Miter,
            miter: 10.0,
            dash: Vec::new(),
            dash_phase: 0.0,
            fill_alpha: 1.0,
            stroke_alpha: 1.0,
            blend: blend_normal(),
            clip: None,
            soft: None,
            overprint: [false; 2],
            zero_leaves: false,
            inked: false,
            text: TextState {
                font: None,
                size: 0.0,
                char_space: 0.0,
                word_space: 0.0,
                scale: 1.0,
                leading: 0.0,
                rise: 0.0,
                mode: 0,
                tm: Mat::IDENTITY,
                tlm: Mat::IDENTITY,
            },
        }
    }

    fn interpret(
        &mut self,
        content: &[u8],
        res: &Dict,
        gs: &mut Gs,
        depth: usize,
    ) -> Result<(), PixlError> {
        self.decode_ahead(content, res)?;
        let mut fr = Frame {
            stack: Vec::new(),
            path: PathBuilder::default(),
            clip: None,
            text: Vec::new(),
            marks: Vec::new(),
        };
        let mut lx = Lexer::new(content, 0);
        let mut args: Vec<Object> = Vec::new();
        loop {
            let tok = match lx.token(false, 0) {
                Ok(Some(t)) => t,
                Ok(None) => break,
                Err(e) => {
                    self.note(format!("a content stream stops at byte {}: {e}", lx.pos));
                    break;
                }
            };
            self.ticks += 1;
            if self.ticks.is_multiple_of(64) {
                self.cancel.check("pdf import")?;
            }
            match tok {
                Token::Operand(o) => {
                    // Cut in halves, so each operand is moved once.
                    if args.len() >= 2 * MAX_ARGS {
                        args.drain(..MAX_ARGS);
                    }
                    args.push(o);
                }
                Token::Keyword(op) => {
                    let kept = &args[args.len().saturating_sub(MAX_ARGS)..];
                    self.operator(&op, kept, gs, &mut fr, res, &mut lx, depth)?;
                    args.clear();
                }
            }
        }
        // A sequence the stream leaves open ends with it.
        self.off -= fr.marks.iter().filter(|off| **off).count();
        Ok(())
    }

    /// The JPEGs `content` draws that are not yet read, decoded side by side
    /// on the caller's threads for their `Do`s to take. Fewer than two are
    /// left to their `Do`. What is amiss with one is left to it too.
    fn decode_ahead(&mut self, content: &[u8], res: &Dict) -> Result<(), PixlError> {
        let xs = self.sub(res, "XObject")?;
        if xs.0.len() < 2 {
            return Ok(());
        }
        // The names `Do` is given, up to an inline image, whose data is no
        // token.
        let mut drawn: Vec<String> = Vec::new();
        let mut name = None;
        let mut lx = Lexer::new(content, 0);
        while let Ok(Some(token)) = lx.token(false, 0) {
            match token {
                Token::Operand(Object::Name(n)) => name = Some(n),
                Token::Operand(_) => name = None,
                Token::Keyword(k) if k == "BI" => break,
                Token::Keyword(k) => {
                    if let Some(n) = name.take().filter(|_| k == "Do") {
                        drawn.push(n);
                    }
                }
            }
        }
        drawn.sort_unstable();
        drawn.dedup();
        let mut found: Vec<(u32, Vec<u8>)> = Vec::new();
        for raw in drawn.iter().filter_map(|n| xs.get(n)) {
            let Some(num) = object_number(raw) else {
                continue;
            };
            if self.shared.images.contains_key(&num)
                || self.shared.jpegs.contains_key(&num)
                || found.iter().any(|f| f.0 == num)
            {
                continue;
            }
            let Ok(Object::Stream(s)) = self.file.resolve(raw) else {
                continue;
            };
            let Ok(decoded) = self.file.decode_stream(&s) else {
                continue;
            };
            if decoded
                .stopped_at
                .is_some_and(|f| f.filter == "DCTDecode")
            {
                found.push((num, decoded.data));
            }
        }
        if found.len() < 2 {
            return Ok(());
        }
        self.cancel.check("pdf import")?;
        let limits = self.req.limits.as_ref();
        let jpegs = par::map_shared(
            &found,
            found.len(),
            1,
            &Threads::Scoped(self.req.threads),
            |(_, data), _: &mut (), _| image::jpeg_of(data, limits),
        );
        let nums = found.iter().map(|f| f.0);
        self.shared.jpegs.extend(nums.zip(jpegs));
        Ok(())
    }

    // ── Operators ────────────────────────────────────────────────────────────

    #[expect(clippy::too_many_arguments)]
    fn operator(
        &mut self,
        op: &str,
        args: &[Object],
        gs: &mut Gs,
        fr: &mut Frame,
        res: &Dict,
        lx: &mut Lexer,
        depth: usize,
    ) -> Result<(), PixlError> {
        let n = nums(args);
        let at = |i: usize| n.get(i).copied().unwrap_or(0.0);
        let pt = |gs: &Gs, x: f64, y: f64| {
            let p = gs.ctm.apply([x, y]);
            [p[0] as f32, p[1] as f32]
        };
        match op {
            // An uncoloured tile or glyph states no colour.
            "g" | "G" | "rg" | "RG" | "k" | "K" | "cs" | "CS" | "sc" | "scn" | "SC" | "SCN"
                if gs.inked => {}
            // A layer that is off paints nothing.
            "Do" | "sh" if self.off > 0 => {}
            "BMC" => fr.marks.push(false),
            "BDC" => {
                let off = match args {
                    [Object::Name(tag), of] if tag == "OC" => !self.in_layer(res, of)?,
                    _ => false,
                };
                self.off += usize::from(off);
                fr.marks.push(off);
            }
            "EMC" => self.off -= usize::from(fr.marks.pop() == Some(true)),
            "q" => {
                if fr.stack.len() >= MAX_Q {
                    self.note("`q` nested deeper than 256: the rest of the stream is read in the innermost state");
                } else {
                    fr.stack.push(gs.clone());
                }
            }
            "Q" => match fr.stack.pop() {
                Some(g) => *gs = g,
                None => self.note("a `Q` with no matching `q` is ignored"),
            },
            "cm" if n.len() >= 6 => {
                gs.ctm = Mat([at(0), at(1), at(2), at(3), at(4), at(5)]).then(gs.ctm)
            }
            "w" => gs.line_width = at(0).max(0.0),
            "J" => {
                gs.cap = [LineCap::Butt, LineCap::Round, LineCap::Square]
                    .get(at(0) as usize)
                    .copied()
                    .unwrap_or(LineCap::Butt)
            }
            "j" => {
                gs.join = [LineJoin::Miter, LineJoin::Round, LineJoin::Bevel]
                    .get(at(0) as usize)
                    .copied()
                    .unwrap_or(LineJoin::Miter)
            }
            "M" => gs.miter = at(0).max(1.0),
            "d" => {
                if let Some(Object::Array(a)) = args.first() {
                    gs.dash = nums(a);
                    gs.dash_phase = args.get(1).and_then(Object::num).unwrap_or(0.0);
                }
            }
            "ri" | "i" | "MP" | "DP" | "BX" | "EX" => {} // no pixels: rendering intent, flatness, marked points, compatibility
            "gs" => {
                if let Some(Object::Name(name)) = args.first() {
                    self.ext_gstate(name, gs, res, depth)?;
                }
            }
            "m" => {
                let p = pt(gs, at(0), at(1));
                fr.path.move_to(p);
            }
            "l" => {
                let p = pt(gs, at(0), at(1));
                let from = fr.path.at.unwrap_or(p);
                fr.path.cubic(from, p, p);
            }
            "c" => {
                let (c1, c2, p) = (
                    pt(gs, at(0), at(1)),
                    pt(gs, at(2), at(3)),
                    pt(gs, at(4), at(5)),
                );
                fr.path.cubic(c1, c2, p);
            }
            "v" => {
                let from = fr.path.at.unwrap_or([0.0, 0.0]);
                let (c2, p) = (pt(gs, at(0), at(1)), pt(gs, at(2), at(3)));
                fr.path.cubic(from, c2, p);
            }
            "y" => {
                let (c1, p) = (pt(gs, at(0), at(1)), pt(gs, at(2), at(3)));
                fr.path.cubic(c1, p, p);
            }
            "h" => fr.path.close(),
            "re" => {
                let (x, y, w, h) = (at(0), at(1), at(2), at(3));
                let corners = [
                    pt(gs, x, y),
                    pt(gs, x + w, y),
                    pt(gs, x + w, y + h),
                    pt(gs, x, y + h),
                ];
                fr.path.move_to(corners[0]);
                for c in &corners[1..] {
                    let from = fr.path.at.unwrap_or(*c);
                    fr.path.cubic(from, *c, *c);
                }
                fr.path.close();
            }
            "S" => self.paint_path(gs, fr, None, true)?,
            "s" => {
                fr.path.close();
                self.paint_path(gs, fr, None, true)?
            }
            "f" | "F" => self.paint_path(gs, fr, Some(FillRule::NonZero), false)?,
            "f*" => self.paint_path(gs, fr, Some(FillRule::EvenOdd), false)?,
            "B" => self.paint_path(gs, fr, Some(FillRule::NonZero), true)?,
            "B*" => self.paint_path(gs, fr, Some(FillRule::EvenOdd), true)?,
            "b" => {
                fr.path.close();
                self.paint_path(gs, fr, Some(FillRule::NonZero), true)?
            }
            "b*" => {
                fr.path.close();
                self.paint_path(gs, fr, Some(FillRule::EvenOdd), true)?
            }
            "n" => self.paint_path(gs, fr, None, false)?,
            "W" => fr.clip = Some(FillRule::NonZero),
            "W*" => fr.clip = Some(FillRule::EvenOdd),
            "BT" => {
                gs.text.tm = Mat::IDENTITY;
                gs.text.tlm = Mat::IDENTITY;
            }
            "ET" => {
                let shown = std::mem::take(&mut fr.text);
                if !shown.is_empty() {
                    gs.clip = Some(self.clip_to(gs.clip, &shown));
                }
            }
            "Tc" => gs.text.char_space = at(0),
            "Tw" => gs.text.word_space = at(0),
            "Tz" => gs.text.scale = at(0) / 100.0,
            "TL" => gs.text.leading = at(0),
            "Tr" => gs.text.mode = at(0) as i64,
            "Ts" => gs.text.rise = at(0),
            "Tf" => {
                if let Some(Object::Name(name)) = args.first() {
                    gs.text.font = Some(self.font(res, name)?);
                    gs.text.size = at(0);
                }
            }
            "Td" => self.next_line(gs, at(0), at(1)),
            "TD" => {
                gs.text.leading = -at(1);
                self.next_line(gs, at(0), at(1));
            }
            "Tm" if n.len() >= 6 => {
                gs.text.tm = Mat([at(0), at(1), at(2), at(3), at(4), at(5)]);
                gs.text.tlm = gs.text.tm;
            }
            "T*" => {
                let l = gs.text.leading;
                self.next_line(gs, 0.0, -l)
            }
            "Tj" => {
                if let Some(Object::Str(s)) = args.first() {
                    self.show(gs, fr, &[Show::Text(s.clone())], res, depth)?;
                }
            }
            "'" => {
                let l = gs.text.leading;
                self.next_line(gs, 0.0, -l);
                if let Some(Object::Str(s)) = args.first() {
                    self.show(gs, fr, &[Show::Text(s.clone())], res, depth)?;
                }
            }
            "\"" => {
                gs.text.word_space = at(0);
                gs.text.char_space = at(1);
                let l = gs.text.leading;
                self.next_line(gs, 0.0, -l);
                if let Some(Object::Str(s)) = args.get(2) {
                    self.show(gs, fr, &[Show::Text(s.clone())], res, depth)?;
                }
            }
            "TJ" => {
                if let Some(Object::Array(a)) = args.first() {
                    let items: Vec<Show> = a
                        .iter()
                        .filter_map(|o| match o {
                            Object::Str(s) => Some(Show::Text(s.clone())),
                            other => other.num().map(Show::Adjust),
                        })
                        .collect();
                    self.show(gs, fr, &items, res, depth)?;
                }
            }
            "g" => self.set_colour(gs, false, "DeviceGray", &n),
            "G" => self.set_colour(gs, true, "DeviceGray", &n),
            "rg" => self.set_colour(gs, false, "DeviceRGB", &n),
            "RG" => self.set_colour(gs, true, "DeviceRGB", &n),
            "k" => self.set_colour(gs, false, "DeviceCMYK", &n),
            "K" => self.set_colour(gs, true, "DeviceCMYK", &n),
            "cs" | "CS" => {
                if let Some(o) = args.first() {
                    let cs = self.space(o, res)?;
                    let c = Colour {
                        comps: cs.initial(),
                        cs,
                        pattern: None,
                    };
                    if op == "cs" {
                        gs.fill = c;
                    } else {
                        gs.stroke = c;
                    }
                }
            }
            "sc" | "scn" | "SC" | "SCN" => {
                let stroke = op.starts_with('S');
                let target = if stroke { &gs.stroke } else { &gs.fill };
                let mut next = Colour {
                    cs: target.cs.clone(),
                    comps: target.comps.clone(),
                    pattern: None,
                };
                if let Cs::Pattern(under) = &*next.cs {
                    if let Some(Object::Name(p)) = args.last() {
                        let ink = under.clone().map(|cs| Colour {
                            cs,
                            comps: n.clone(),
                            pattern: None,
                        });
                        next.pattern = Some(Rc::new(self.pattern(gs, res, p, ink, depth)?));
                    }
                } else if !n.is_empty() {
                    next.comps = n.clone();
                }
                if stroke {
                    gs.stroke = next;
                } else {
                    gs.fill = next;
                }
            }
            "sh" => {
                if let Some(Object::Name(name)) = args.first() {
                    self.paint_shading(gs, res, name)?;
                }
            }
            "Do" => {
                if let Some(Object::Name(name)) = args.first() {
                    self.do_xobject(gs, res, name, depth)?;
                }
            }
            "BI" => {
                // Read past even where its layer is off.
                if let Some(s) = self.inline_image(lx)?
                    && self.off == 0
                {
                    self.draw_image(gs, &Arc::new(s), None, res)?;
                }
            }
            "d0" => {}
            // The glyph states only its shape.
            "d1" => gs.inked = true,
            other => self.note(format!("the operator `{other}` is not read")),
        }
        Ok(())
    }

    /// The colour space `cs` and `CS` name: a device's, or a profile read
    /// before, else parsed.
    fn space(&mut self, o: &Object, res: &Dict) -> Result<Rc<Cs>, PixlError> {
        let [gray, rgb, cmyk] = &self.device;
        let entry = match o {
            Object::Name(n) => match n.as_str() {
                "DeviceGray" => return Ok(gray.clone()),
                "DeviceRGB" => return Ok(rgb.clone()),
                "DeviceCMYK" => return Ok(cmyk.clone()),
                _ => self.file.entry(res, "ColorSpace", n)?,
            },
            other => Some(other.clone()),
        };
        let profile = match entry.map(|e| self.file.resolve(&e)).transpose()? {
            Some(Object::Array(a)) => match a.as_slice() {
                [Object::Name(family), Object::Ref(r)] if family == "ICCBased" => Some(r.num),
                _ => None,
            },
            _ => None,
        };
        if let Some(cs) = profile.and_then(|n| self.profiles.get(&n)) {
            return Ok(cs.clone());
        }
        let spaces = self.sub(res, "ColorSpace")?;
        let cs = colour::parse(self.file, o, &spaces, 0)?;
        if let Some(n) = profile {
            self.profiles.insert(n, cs.clone());
        }
        Ok(cs)
    }

    /// `res[key][name]`, resolved, without copying the dictionary between;
    /// `None` when absent or null.
    fn named(&mut self, res: &Dict, key: &str, name: &str) -> Result<Option<Object>, PixlError> {
        Ok(match self.file.entry(res, key, name)? {
            Some(raw) => Some(self.file.resolve(&raw)?).filter(|o| *o != Object::Null),
            None => None,
        })
    }

    fn sub(&mut self, res: &Dict, key: &str) -> Result<Dict, PixlError> {
        Ok(match self.file.get_key(res, key)? {
            Some(Object::Dict(d)) => d,
            _ => Dict::default(),
        })
    }

    /// Whether the optional content a `BDC` names is on: `of` is a name in
    /// the resources' `/Properties`.
    fn in_layer(&mut self, res: &Dict, of: &Object) -> Result<bool, PixlError> {
        let oc = match of {
            Object::Name(name) => {
                let Some(oc) = self.file.entry(res, "Properties", name)? else {
                    self.note(format!(
                        "`BDC` names {name}, which the resources do not define: it is drawn"
                    ));
                    return Ok(true);
                };
                oc
            }
            other => other.clone(),
        };
        self.shared.layers.shows(self.file, &oc)
    }

    /// The inline image after a `BI`, its short keys kept.
    fn inline_image(&mut self, lx: &mut Lexer) -> Result<Option<Stream>, PixlError> {
        let mut dict = Dict::default();
        // Up to `ID`, or what is no key.
        while let Ok(Some(Token::Operand(Object::Name(key)))) = lx.token(false, 0) {
            match lx.token(false, 0) {
                Ok(Some(Token::Operand(v))) => {
                    dict.0.insert(key, v);
                }
                _ => break,
            }
        }
        // One white space, and then the data to an `EI` that stands alone.
        let d = lx.data;
        let from = (lx.pos + 1).min(d.len());
        let least = if self.file.filters(&dict)?.is_empty() {
            self.inline_length(&dict)?
        } else {
            0
        };
        let ends = |p: &usize| {
            let space = |k: usize| d.get(k).is_none_or(|b| crate::pdf::object::is_space(*b));
            d[*p..].starts_with(b"EI") && space(p + 2) && (*p == from || space(p - 1))
        };
        let Some(end) = (from.saturating_add(least)..d.len()).find(ends) else {
            lx.pos = d.len();
            self.note("an inline image with no end is not drawn");
            return Ok(None);
        };
        lx.pos = end + 2;
        Ok(Some(Stream {
            dict,
            raw: d[from..end].into(),
        }))
    }

    /// The bytes an inline image with no filter holds, when its space is a
    /// device's; its data may well hold an `EI`.
    fn inline_length(&mut self, dict: &Dict) -> Result<usize, PixlError> {
        let mut int = |long: &str, short: &str| {
            let v = self
                .file
                .get_key(dict, long)?
                .or(self.file.get_key(dict, short)?);
            Ok::<_, PixlError>(v.and_then(|o| o.int()).unwrap_or(0).max(0) as usize)
        };
        let (w, h, bits) = (
            int("Width", "W")?,
            int("Height", "H")?,
            int("BitsPerComponent", "BPC")?,
        );
        let space = dict
            .get("ColorSpace")
            .or(dict.get("CS"))
            .and_then(Object::name);
        let n = match space {
            Some("RGB" | "DeviceRGB") => 3,
            Some("CMYK" | "DeviceCMYK") => 4,
            _ => 1,
        };
        let row = w.saturating_mul(n).saturating_mul(bits.max(1)).div_ceil(8);
        Ok(row.saturating_mul(h))
    }

    fn next_line(&mut self, gs: &mut Gs, tx: f64, ty: f64) {
        gs.text.tlm = Mat::translate(tx, ty).then(gs.text.tlm);
        gs.text.tm = gs.text.tlm;
    }

    fn set_colour(&mut self, gs: &mut Gs, stroke: bool, space: &str, comps: &[f64]) {
        let [gray, rgb, cmyk] = &self.device;
        let cs = match space {
            "DeviceGray" => gray,
            "DeviceRGB" => rgb,
            _ => cmyk,
        }
        .clone();
        let c = Colour {
            cs,
            comps: comps.to_vec(),
            pattern: None,
        };
        if stroke {
            gs.stroke = c;
        } else {
            gs.fill = c;
        }
    }

    fn ext_gstate(
        &mut self,
        name: &str,
        gs: &mut Gs,
        res: &Dict,
        depth: usize,
    ) -> Result<(), PixlError> {
        let Some(Object::Dict(d)) = self.named(res, "ExtGState", name)? else {
            self.note(format!(
                "`gs` names {name}, which the resources do not define"
            ));
            return Ok(());
        };
        // In one order, with the soft mask last: it is drawn in the state the
        // other entries leave.
        let mut entries: Vec<_> = d.0.iter().collect();
        entries.sort_by_key(|&(k, _)| (k.as_str() == "SMask", k.as_str()));
        for (k, v) in entries {
            let v = self.file.resolve(v)?;
            match (k.as_str(), &v) {
                ("LW", v) => gs.line_width = v.num().unwrap_or(gs.line_width).max(0.0),
                ("LC", v) => {
                    gs.cap = [LineCap::Butt, LineCap::Round, LineCap::Square]
                        .get(v.int().unwrap_or(0) as usize)
                        .copied()
                        .unwrap_or(LineCap::Butt)
                }
                ("LJ", v) => {
                    gs.join = [LineJoin::Miter, LineJoin::Round, LineJoin::Bevel]
                        .get(v.int().unwrap_or(0) as usize)
                        .copied()
                        .unwrap_or(LineJoin::Miter)
                }
                ("ML", v) => gs.miter = v.num().unwrap_or(gs.miter).max(1.0),
                ("D", Object::Array(a)) if a.len() == 2 => {
                    if let Object::Array(d) = self.file.resolve(&a[0])? {
                        gs.dash = nums(&d);
                        gs.dash_phase = a[1].num().unwrap_or(0.0);
                    }
                }
                ("CA", v) => gs.stroke_alpha = v.num().unwrap_or(1.0).clamp(0.0, 1.0) as f32,
                ("ca", v) => gs.fill_alpha = v.num().unwrap_or(1.0).clamp(0.0, 1.0) as f32,
                ("BM", v) => {
                    let first = match v {
                        Object::Array(a) => a.first().and_then(|o| o.name()).map(str::to_string),
                        other => other.name().map(str::to_string),
                    };
                    let name = first.unwrap_or_else(|| "Normal".into());
                    match blend_of(&name) {
                        Some(b) => gs.blend = b,
                        None => {
                            self.note(format!("the blend mode `{name}` is not in this importer's map: it composites as Normal"));
                            gs.blend = blend_normal();
                        }
                    }
                }
                ("SMask", Object::Dict(d)) => gs.soft = self.soft_mask(gs, d, res, depth)?,
                ("SMask", _) => gs.soft = None,
                ("OP", Object::Bool(on)) => {
                    gs.overprint[0] = *on;
                    // `OP` alone states both.
                    if d.get("op").is_none() {
                        gs.overprint[1] = *on;
                    }
                }
                ("op", Object::Bool(on)) => gs.overprint[1] = *on,
                ("OPM", v) => gs.zero_leaves = v.int() == Some(1),
                ("Font", Object::Array(a)) if a.len() == 2 => {
                    if let (Some(f), Some(sz)) = (a.first(), a.get(1).and_then(Object::num))
                        && let Some(font) = self.load_font(f)?
                    {
                        gs.text.font = Some(font);
                        gs.text.size = sz;
                    }
                }
                _ => {} // Type, AIS, TR, HT, FL, SM, SA: no pixels this importer draws
            }
        }
        Ok(())
    }

    // ── Colour ───────────────────────────────────────────────────────────────

    /// The ink of `c`, or `None` (with the reason listed) when it cannot be made.
    fn ink(&mut self, c: &Colour) -> Result<Option<Ink>, PixlError> {
        if let Some(p) = &c.pattern {
            return Ok(match &**p {
                Ok(ink) => Some(ink.clone()),
                Err(why) => {
                    self.note(why.clone());
                    None
                }
            });
        }
        let key = (
            Rc::as_ptr(&c.cs) as usize,
            c.comps.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        if let Some((_, rgb)) = self.colours.get(&key) {
            return Ok(Some(Ink::Paint(VectorPaint::Solid(*rgb))));
        }
        let conv = Converter {
            cmyk: &self.req.cmyk,
            threads: self.req.threads as usize,
        };
        match conv.linear(&c.cs, &c.comps) {
            Ok(rgb) => {
                self.colours.insert(key, (c.cs.clone(), rgb));
                Ok(Some(Ink::Paint(VectorPaint::Solid(rgb))))
            }
            Err(Fail::Skip(why)) => {
                self.note(format!("{why}: that paint is not drawn"));
                Ok(None)
            }
            Err(Fail::Refuse(e)) => Err(e),
        }
    }

    // ── Painting ─────────────────────────────────────────────────────────────

    /// The planes `a` and `b` as one: what both let through.
    fn both(&mut self, a: Option<Uid>, b: Option<Uid>) -> Option<Uid> {
        let (Some(base), Some(layer)) = (a, b) else {
            return a.or(b);
        };
        if let Some(m) = self.masks.get(&(base, layer)) {
            return Some(*m);
        }
        let m = self.node(
            NodeKind::PlaneCombine(PlaneCombine {
                mode: MaskMode::Intersect,
            }),
            &[("base", base), ("layer", layer)],
        );
        self.masks.insert((base, layer), m);
        Some(m)
    }

    /// `content` over the page so far, by the state's blend, clip and soft
    /// mask, and through `shape` when it has one.
    fn composite(&mut self, content: Uid, opacity: f32, gs: &Gs, shape: Option<Uid>) {
        let mask = self.both(gs.clip, gs.soft);
        let mask = self.both(mask, shape);
        let mut inputs = vec![("over", content)];
        inputs.extend(self.top.map(|u| ("under", u)));
        inputs.extend(mask.map(|m| ("mask", m)));
        let c = self.node(
            NodeKind::Composite(Composite {
                blend: gs.blend.clone(),
                opacity,
            }),
            &inputs,
        );
        self.top = Some(c);
    }

    fn geometry(&mut self, path: VectorPath) -> Uid {
        self.node(NodeKind::PathLiteral(PathLiteral { path }), &[])
    }

    fn fill_geometry(&mut self, g: Uid, paint: VectorPaint) -> Uid {
        let canvas = [self.canvas.0, self.canvas.1];
        self.node(
            NodeKind::VectorFill(VectorFill { canvas, paint }),
            &[("geometry", g)],
        )
    }

    /// The coverage of the picture `drawn`.
    fn plane(&mut self, drawn: Uid) -> Uid {
        self.node(NodeKind::AlphaToPlane(AlphaToPlane {}), &[("image", drawn)])
    }

    /// Intersect the geometries `shapes`, together, into the clip `prev`.
    fn clip_to(&mut self, prev: Option<Uid>, shapes: &[Uid]) -> Uid {
        let mut all: Option<Uid> = None;
        for g in shapes {
            let white = self.fill_geometry(*g, VectorPaint::Solid([1.0; 3]));
            let plane = self.plane(white);
            all = Some(match all {
                None => plane,
                Some(base) => self.node(
                    NodeKind::PlaneCombine(PlaneCombine {
                        mode: MaskMode::Add,
                    }),
                    &[("base", base), ("layer", plane)],
                ),
            });
        }
        match (self.both(prev, all), all) {
            (Some(m), _) => m,
            // Nothing to clip by lets nothing through.
            (None, _) => {
                let none = self.geometry(VectorPath {
                    subpaths: Vec::new(),
                    fill_rule: FillRule::NonZero,
                    inverted: false,
                });
                let white = self.fill_geometry(none, VectorPaint::Solid([1.0; 3]));
                self.plane(white)
            }
        }
    }

    /// Intersect `path` (canvas pixels) into the clip `prev`.
    fn clip_with(&mut self, prev: Option<Uid>, path: VectorPath) -> Uid {
        let g = self.geometry(path);
        self.clip_to(prev, &[g])
    }

    /// `gs` as an object in the colour `c` meets the page: multiplied onto it
    /// when it overprints (`on`) and the caller asked to see that.
    fn printed(&mut self, gs: &Gs, c: &Colour, on: bool) -> Gs {
        let some_inks = match &*c.cs {
            Cs::Tint { .. } => true,
            Cs::Cmyk => gs.zero_leaves,
            Cs::Icc { n, .. } => *n == 4 && gs.zero_leaves,
            Cs::Gray
            | Cs::Rgb
            | Cs::Lab { .. }
            | Cs::Indexed { .. }
            | Cs::Pattern(_)
            | Cs::Unsupported(_) => false,
        };
        let mut out = gs.clone();
        if on && some_inks {
            match self.req.overprint {
                PdfOverprint::Knockout => {
                    self.note("an object that overprints knocks out what is below it (PdfOverprint::Knockout)");
                }
                PdfOverprint::Multiply if gs.blend.mode == BlendMode::Normal => {
                    out.blend = Blend {
                        mode: BlendMode::Multiply,
                        space: GradeSpace::LinearWorking,
                    };
                }
                PdfOverprint::Multiply => {
                    self.note(
                        "an object that overprints under a blend mode of its own keeps that mode",
                    );
                }
            }
        }
        out
    }

    /// Fill `g` with the state's fill colour.
    fn fill(&mut self, gs: &Gs, g: Uid) -> Result<(), PixlError> {
        let gs = &self.printed(gs, &gs.fill, gs.overprint[1]);
        match self.ink(&gs.fill)? {
            Some(Ink::Paint(paint)) => {
                let f = self.fill_geometry(g, paint);
                self.composite(f, gs.fill_alpha, gs, None);
            }
            Some(Ink::Picture(p)) => {
                let white = self.fill_geometry(g, VectorPaint::Solid([1.0; 3]));
                let shape = self.plane(white);
                self.composite(p, gs.fill_alpha, gs, Some(shape));
            }
            None => {}
        }
        Ok(())
    }

    fn paint_path(
        &mut self,
        gs: &mut Gs,
        fr: &mut Frame,
        fill: Option<FillRule>,
        stroke: bool,
    ) -> Result<(), PixlError> {
        let clip_rule = fr.clip.take();
        let rule = fill.or(clip_rule).unwrap_or(FillRule::NonZero);
        let path = fr.path.path(rule);
        fr.path.clear();
        if path.subpaths.is_empty() {
            return Ok(());
        }
        // The clip goes by its own operator's rule, not the fill's.
        let clip = clip_rule.map(|fill_rule| VectorPath {
            fill_rule,
            ..path.clone()
        });
        if (fill.is_some() || stroke) && self.off == 0 {
            self.count_paint()?;
            let g = self.geometry(path.clone());
            if fill.is_some() {
                self.fill(gs, g)?;
            }
            if stroke {
                self.stroke_geometry(gs, g, Some(&path))?;
            }
        }
        if let Some(clip) = clip {
            gs.clip = Some(self.clip_with(gs.clip, clip));
        }
        Ok(())
    }

    /// Stroke the geometry `g`; `path` is what it holds, when it is a path.
    fn stroke_geometry(
        &mut self,
        gs: &Gs,
        g: Uid,
        path: Option<&VectorPath>,
    ) -> Result<(), PixlError> {
        let gs = &self.printed(gs, &gs.stroke, gs.overprint[0]);
        let (paint, picture) = match self.ink(&gs.stroke)? {
            Some(Ink::Paint(paint)) => (paint, None),
            Some(Ink::Picture(p)) => (VectorPaint::Solid([1.0; 3]), Some(p)),
            None => return Ok(()),
        };
        let scale = gs.ctm.scale_mag();
        // Width 0 is the thinnest line the device draws: one pixel.
        let width = if gs.line_width == 0.0 {
            1.0
        } else {
            (gs.line_width * scale).clamp(0.01, 1_000_000.0)
        };
        let mut dashes: Vec<f32> = gs
            .dash
            .iter()
            .map(|d| ((d * scale / width) as f32).clamp(0.0, 10_000.0))
            .collect();
        // An odd number of lengths repeats with on and off trading places.
        if dashes.len() % 2 == 1 {
            dashes.extend_from_within(..);
        }
        if dashes.len() > 32 {
            self.note("a dash pattern of more than 32 lengths: the first 32 are kept");
            dashes.truncate(32);
        }
        if !dashes.is_empty() && dashes.iter().sum::<f32>() < 0.01 {
            dashes.clear();
        }
        let mut stroke = VectorStroke {
            width: width as f32,
            paint,
            opacity: 1.0,
            align: StrokeAlign::Centre,
            cap: gs.cap,
            join: gs.join,
            miter_limit: gs.miter.clamp(1.0, 500.0) as f32,
            dashes,
            dash_offset: ((gs.dash_phase * scale / width) as f32).clamp(-1_000_000.0, 1_000_000.0),
            width_profile: None,
        };
        let mut g = g;
        if !stroke.dashes.is_empty() && stroke.cap != LineCap::Butt {
            match path.and_then(|p| dashed(p, &stroke)) {
                // Every place along it lies in a gap: nothing to stroke.
                Some(cut) if cut.subpaths.is_empty() => return Ok(()),
                Some(cut) => {
                    g = self.geometry(cut);
                    stroke.dashes.clear();
                    stroke.dash_offset = 0.0;
                }
                None => self.note(
                    "the dashes of stroked text, or of a stroke of more than 65536 dashes, are cut without their round or square caps",
                ),
            }
        }
        let canvas = [self.canvas.0, self.canvas.1];
        let s = self.node(
            NodeKind::VectorStroke(StrokeNode { canvas, stroke }),
            &[("geometry", g)],
        );
        match picture {
            None => self.composite(s, gs.stroke_alpha, gs, None),
            Some(p) => {
                let shape = self.plane(s);
                self.composite(p, gs.stroke_alpha, gs, Some(shape));
            }
        }
        Ok(())
    }

    // ── Shadings and patterns ────────────────────────────────────────────────

    /// The shading `sh` under `m` (its space to the canvas) as an ink, or why
    /// not: a gradient where one draws it exactly, else a picture.
    fn shading(
        &mut self,
        sh: &Object,
        m: Mat,
        res: &Dict,
        pattern: bool,
    ) -> Result<Result<Ink, String>, PixlError> {
        let spaces = self.sub(res, "ColorSpace")?;
        let shading = match Shading::read(self.file, sh, m, &spaces, pattern)? {
            Ok(s) => s,
            Err(why) => return Ok(Err(why)),
        };
        let conv = Converter {
            cmyk: &self.req.cmyk,
            threads: self.req.threads as usize,
        };
        const STOPS: usize = 32;
        let gradient = shading.gradient(m);
        let made = match gradient {
            Some(_) => shading.ramp(&conv, STOPS),
            None => {
                Cap::new(self.req.limits.as_ref(), "limits")
                    .check(self.canvas.0.into(), self.canvas.1.into())?;
                shading.draw(self.canvas, &conv, self.cancel)
            }
        };
        let made = match made {
            Ok(v) => v,
            Err(Fail::Skip(why)) => return Ok(Err(format!("a shading in {why}"))),
            Err(Fail::Refuse(e)) => return Err(e),
        };
        let Some((from, to, radius)) = gradient else {
            return Ok(Ok(Ink::Picture(self.shaded(&made)?)));
        };
        let stops: Vec<GradientStopPaint> = made
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
            .map(|(i, c)| GradientStopPaint {
                position: i as f32 / STOPS as f32,
                colour: [c[0], c[1], c[2]],
            })
            .collect();
        let p = |p: [f64; 2]| p.map(|v| v as f32);
        Ok(Ok(Ink::Paint(if radius > 0.0 {
            VectorPaint::RadialGradient {
                stops,
                centre: p(to),
                radius: radius as f32,
            }
        } else {
            VectorPaint::LinearGradient {
                stops,
                start: p(from),
                end: p(to),
            }
        })))
    }

    /// Straight linear RGBA over the canvas as a `Still`'s node.
    fn shaded(&mut self, rgba: &[f32]) -> Result<Uid, PixlError> {
        let key = format!("{}/shading/{}", self.b.namespace(), self.counter);
        let mut meta = crate::graph::lower::layered_files::no_meta();
        meta.icc = Some(crate::color::cms::pixlrgb_icc(true)?);
        self.shared.stills.push((
            key.clone(),
            Arc::new(Image {
                width: self.canvas.0,
                height: self.canvas.1,
                channels: 4,
                depth: Depth::F32,
                data: bytemuck::cast_slice(rgba).to_vec(),
                meta,
            }),
        ));
        Ok(self.node(NodeKind::Still(Still { key }), &[]))
    }

    /// The pattern `name` as an ink, or why not. `ink` colours an uncoloured
    /// tile.
    fn pattern(
        &mut self,
        gs: &Gs,
        res: &Dict,
        name: &str,
        ink: Option<Colour>,
        depth: usize,
    ) -> Result<Result<Ink, String>, PixlError> {
        let raw = self.file.entry(res, "Pattern", name)?;
        let Some(p) = self.named(res, "Pattern", name)? else {
            return Ok(Err(format!(
                "a pattern `{name}` that the resources do not define"
            )));
        };
        let Some(d) = p.dict().cloned() else {
            return Ok(Err("a pattern that is not a dictionary".into()));
        };
        let own = match d.get("Matrix") {
            Some(o) => self.file.numbers(o)?,
            None => Vec::new(),
        };
        let m = <[f64; 6]>::try_from(own)
            .map_or(Mat::IDENTITY, Mat)
            .then(self.base);
        // Built once for each place and ink; every building counts as a paint.
        let kept = ink.as_ref().map(|c| c.cs.clone());
        let key = raw.as_ref().and_then(object_number).map(|num| {
            let ink = ink.as_ref().map(|c| {
                let comps: Vec<u64> = c.comps.iter().map(|v| v.to_bits()).collect();
                (Rc::as_ptr(&c.cs) as usize, comps)
            });
            (num, m.0.map(f64::to_bits), ink)
        });
        if let Some((_, built)) = key.as_ref().and_then(|k| self.patterns.get(k)) {
            return Ok(built.clone());
        }
        self.count_paint()?;
        let built = match (
            self.file.get_key(&d, "PatternType")?.and_then(|o| o.int()),
            &p,
        ) {
            (Some(2), _) => match d.get("Shading").cloned() {
                Some(sh) => self.shading(&sh, m, res, true),
                None => Ok(Err("a shading pattern with no /Shading".into())),
            },
            (Some(1), Object::Stream(s)) => self.tiles(gs, s, m, res, ink, depth),
            (other, _) => Ok(Err(format!("a pattern of type {other:?}"))),
        }?;
        if let Some(key) = key {
            self.patterns.insert(key, (kept, built.clone()));
        }
        Ok(built)
    }

    /// A tiling pattern: one cell drawn by itself, repeated over the canvas.
    fn tiles(
        &mut self,
        gs: &Gs,
        s: &Arc<Stream>,
        m: Mat,
        res: &Dict,
        ink: Option<Colour>,
        depth: usize,
    ) -> Result<Result<Ink, String>, PixlError> {
        if depth >= MAX_FORM_DEPTH {
            return Ok(Err("tiling patterns nested deeper than 12".into()));
        }
        let numbers = |file: &mut PdfFile, key: &str| match s.dict.get(key) {
            Some(o) => file.numbers(o),
            None => Ok(Vec::new()),
        };
        let Ok(cell) = <[f64; 4]>::try_from(numbers(self.file, "BBox")?) else {
            return Ok(Err("a tiling pattern with no /BBox".into()));
        };
        let step = |v: Option<Object>, or: f64| {
            v.and_then(|o| o.num()).filter(|v| *v != 0.0).unwrap_or(or)
        };
        let x = step(self.file.get_key(&s.dict, "XStep")?, cell[2] - cell[0]);
        let y = step(self.file.get_key(&s.dict, "YStep")?, cell[3] - cell[1]);
        // The cell's box on the canvas, and the whole pixels round it.
        let corners = [[0, 1], [2, 1], [2, 3], [0, 3]].map(|[i, j]| m.apply([cell[i], cell[j]]));
        let low = [0, 1].map(|c| {
            corners
                .iter()
                .map(|p| p[c])
                .fold(f64::MAX, f64::min)
                .floor()
        });
        let high = [0, 1].map(|c| corners.iter().map(|p| p[c]).fold(f64::MIN, f64::max).ceil());
        let size = [high[0] - low[0], high[1] - low[1]];
        if size.iter().any(|v| !(1.0..=1e9).contains(v)) {
            return Ok(Err("a tiling pattern whose cell has no size".into()));
        }
        let size = (size[0] as u32, size[1] as u32);
        Cap::new(self.req.limits.as_ref(), "limits").check(size.0.into(), size.1.into())?;
        let steps = [[m.0[0] * x, m.0[1] * x], [m.0[2] * y, m.0[3] * y]];
        if steps[0][0] * steps[1][1] == steps[0][1] * steps[1][0] {
            return Ok(Err("a tiling pattern whose steps lie along one line".into()));
        }
        let uncoloured = self
            .file
            .get_key(&s.dict, "PaintType")?
            .and_then(|o| o.int())
            == Some(2);
        let mut inner = gs.alone();
        // The cell is drawn on a canvas of its own, at whole pixels from its place.
        let moved = Mat::translate(-low[0], -low[1]);
        inner.ctm = m.then(moved);
        inner.inked = uncoloured;
        let black = Rc::new(Cs::Gray);
        let ink = ink.filter(|_| uncoloured).unwrap_or(Colour {
            comps: black.initial(),
            cs: black,
            pattern: None,
        });
        inner.fill = ink.clone();
        inner.stroke = ink;
        let canvas = self.canvas;
        self.canvas = size;
        let drawn = self.group(|this| this.form(&mut inner, s, res, depth + 1));
        self.canvas = canvas;
        let Some(drawn) = drawn? else {
            return Ok(Err("a tiling pattern that draws nothing".into()));
        };
        let tiled = self.node(
            NodeKind::TileImage(TileImage {
                canvas: [canvas.0, canvas.1],
                origin: low,
                steps,
                resampler: self.req.resampler,
            }),
            &[("image", drawn)],
        );
        Ok(Ok(Ink::Picture(tiled)))
    }

    fn paint_shading(&mut self, gs: &mut Gs, res: &Dict, name: &str) -> Result<(), PixlError> {
        let Some(sh) = self.file.entry(res, "Shading", name)? else {
            self.note(format!(
                "`sh` names {name}, which the resources do not define"
            ));
            return Ok(());
        };
        self.count_paint()?;
        match self.shading(&sh, gs.ctm, res, false)? {
            Ok(Ink::Paint(paint)) => {
                let (w, h) = (self.canvas.0 as f32, self.canvas.1 as f32);
                let whole = self.geometry(polygon(&[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]));
                let f = self.fill_geometry(whole, paint);
                self.composite(f, gs.fill_alpha, gs, None);
            }
            Ok(Ink::Picture(p)) => self.composite(p, gs.fill_alpha, gs, None),
            Err(why) => self.note(why),
        }
        Ok(())
    }

    // ── Groups and soft masks ────────────────────────────────────────────────

    /// What `draw` draws, as one node: a graph of its own, seen through
    /// nothing. `None` when it draws nothing.
    fn group(
        &mut self,
        draw: impl FnOnce(&mut Self) -> Result<(), PixlError>,
    ) -> Result<Option<Uid>, PixlError> {
        self.counter += 1;
        let ns = Uid::derive(self.b.namespace(), &format!("group{}", self.counter));
        let outer = std::mem::replace(&mut self.b, LowerBuilder::new(ns));
        let (top, masks) = (self.top.take(), std::mem::take(&mut self.masks));
        let patterns = std::mem::take(&mut self.patterns);
        // A mask or a pattern set inside a layer that is off is still whole.
        let off = std::mem::take(&mut self.off);
        let drawn = draw(self);
        self.off = off;
        let mut inner = std::mem::replace(&mut self.b, outer);
        runs::gather(inner.nodes_mut());
        let own = std::mem::replace(&mut self.top, top);
        self.masks = masks;
        self.patterns = patterns;
        drawn?;
        Ok(own.map(|own| {
            self.node(
                NodeKind::Subgraph(Subgraph {
                    graph: Box::new(inner.finish(&[("picture", own)])),
                    output: "picture".into(),
                }),
                &[],
            )
        }))
    }

    /// The soft mask `d` (§11.6.5.2) as a plane; `None`, with the reason
    /// listed, when it cannot be made.
    fn soft_mask(
        &mut self,
        gs: &Gs,
        d: &Dict,
        res: &Dict,
        depth: usize,
    ) -> Result<Option<Uid>, PixlError> {
        let Some(Object::Stream(form)) = self.file.get_key(d, "G")? else {
            self.note("a soft mask with no group is not applied");
            return Ok(None);
        };
        if self.running(&form) {
            self.note("a soft mask whose group uses itself is not applied");
            return Ok(None);
        }
        if depth >= MAX_FORM_DEPTH {
            self.note("soft masks nested deeper than 12 are not applied");
            return Ok(None);
        }
        let by_alpha = self
            .file
            .get_key(d, "S")?
            .is_some_and(|o| o.name() == Some("Alpha"));
        let transfer = match self.file.get_key(d, "TR")? {
            Some(o) if o.name() != Some("Identity") => self.transfer(&o)?,
            _ => None,
        };
        let mut inner = gs.alone();
        let black = Rc::new(Cs::Gray);
        inner.fill = Colour {
            comps: black.initial(),
            cs: black,
            pattern: None,
        };
        inner.stroke = inner.fill.clone();
        let drawn = self.group(|this| this.form(&mut inner, &form, res, depth + 1))?;
        let drawn = match drawn {
            Some(d) => d,
            None => {
                self.counter += 1;
                let path = format!("n{}", self.counter - 1);
                crate::graph::lower::document::blank(self.canvas, &path, &mut self.b)
            }
        };
        if by_alpha {
            // A curve may cover what the group leaves open: all of the page.
            let Some(curve) = transfer else {
                return Ok(Some(self.plane(drawn)));
            };
            self.counter += 1;
            let path = format!("n{}", self.counter - 1);
            let open = crate::graph::lower::document::blank(self.canvas, &path, &mut self.b);
            let over = self.node(
                NodeKind::Composite(Composite {
                    blend: blend_normal(),
                    opacity: 1.0,
                }),
                &[("under", open), ("over", drawn)],
            );
            let plane = self.plane(over);
            return Ok(Some(
                self.node(NodeKind::PlaneCurve(curve), &[("plane", plane)]),
            ));
        }
        // What the group leaves open is its backdrop colour, black if unstated.
        let backdrop = match (d.get("BC"), self.file.get_key(&form.dict, "Group")?) {
            (Some(bc), Some(Object::Dict(group))) => {
                let comps = self.file.numbers(bc)?;
                let cs = match self.file.get_key(&group, "CS")? {
                    Some(cs) => {
                        let spaces = self.sub(res, "ColorSpace")?;
                        colour::parse(self.file, &cs, &spaces, 0)?
                    }
                    None => Rc::new(Cs::Gray),
                };
                self.ink(&Colour {
                    cs,
                    comps,
                    pattern: None,
                })?
            }
            _ => None,
        };
        let rgb = match backdrop {
            Some(Ink::Paint(VectorPaint::Solid(rgb))) => rgb,
            _ => [0.0; 3],
        };
        let under = self.node(
            NodeKind::Solid(Solid {
                rect: Rect::new(0, 0, self.canvas.0, self.canvas.1),
                rgb,
                alpha: 1.0,
                colour: crate::graph::nodes::document::DOCUMENT_COLOUR,
            }),
            &[],
        );
        let over = self.node(
            NodeKind::Composite(Composite {
                blend: blend_normal(),
                opacity: 1.0,
            }),
            &[("under", under), ("over", drawn)],
        );
        let plane = self.node(
            NodeKind::EncodedLumaToPlane(EncodedLumaToPlane {
                weights: [0.3, 0.59, 0.11],
            }),
            &[("image", over)],
        );
        Ok(Some(match transfer {
            Some(curve) => self.node(NodeKind::PlaneCurve(curve), &[("plane", plane)]),
            None => plane,
        }))
    }

    /// A soft mask's `/TR` as a curve: the function at 256 places, so the codes
    /// of an 8-bit mask are exact. `None`, with the reason listed, when it is no
    /// function of one number.
    fn transfer(&mut self, o: &Object) -> Result<Option<PlaneCurve>, PixlError> {
        let f = Function::parse(self.file, o, &mut Budget::default())?;
        let at = |k: u32| match f.eval(&[f64::from(k) / 255.0]).as_slice() {
            [v] => Some(v.clamp(0.0, 1.0) as f32),
            _ => None,
        };
        let values: Option<Vec<f32>> = (0..256).map(at).collect();
        if values.is_none() {
            self.note(
                "a soft mask's transfer function (/TR) this reader cannot evaluate is not applied",
            );
        }
        Ok(values.map(|values| PlaneCurve { values }))
    }

    // ── XObjects ─────────────────────────────────────────────────────────────

    fn do_xobject(
        &mut self,
        gs: &mut Gs,
        res: &Dict,
        name: &str,
        depth: usize,
    ) -> Result<(), PixlError> {
        let Some(raw) = self.file.entry(res, "XObject", name)? else {
            self.note(format!(
                "`Do` names {name}, which the resources do not define"
            ));
            return Ok(());
        };
        let num = object_number(&raw);
        let Object::Stream(s) = self.file.resolve(&raw)? else {
            self.note(format!("the XObject {name} is not a stream"));
            return Ok(());
        };
        if let Some(oc) = s.dict.get("OC")
            && !self.shared.layers.shows(self.file, oc)?
        {
            return Ok(());
        }
        match self
            .file
            .get_key(&s.dict, "Subtype")?
            .and_then(|o| o.name().map(str::to_string))
            .as_deref()
        {
            Some("Image") => self.draw_image(gs, &s, num, res),
            Some("Form") => self.draw_form(gs, &s, res, depth),
            other => {
                self.note(format!(
                    "the XObject {name} of subtype {other:?} is not imported"
                ));
                Ok(())
            }
        }
    }

    fn draw_image(
        &mut self,
        gs: &mut Gs,
        s: &Arc<Stream>,
        num: Option<u32>,
        res: &Dict,
    ) -> Result<(), PixlError> {
        self.count_paint()?;
        // A viewer draws nothing there; `Place` could not invert it.
        let area = gs.ctm.det().abs();
        if !(area.is_finite() && area > 1e-200) {
            self.note("an image under a transform with no area is not drawn");
            return Ok(());
        }
        let cached = num.and_then(|n| self.shared.images.get(&n).cloned());
        let img = match cached {
            Some(i) => i,
            None => {
                let conv = Converter {
                    cmyk: &self.req.cmyk,
                    threads: self.req.threads as usize,
                };
                let ahead = num.and_then(|n| self.shared.jpegs.remove(&n));
                let limits = self.req.limits.as_ref();
                let loaded = image::load(self.file, s, res, &conv, limits, ahead)?;
                let key = self.key("image", num);
                let r = match loaded {
                    Ok(Picture::Colour(i)) => {
                        let (width, height) = (i.width, i.height);
                        self.shared.stills.push((key.clone(), Arc::new(i)));
                        ImageRef::Colour { key, width, height }
                    }
                    Ok(Picture::Stencil(i)) => {
                        let (width, height) = (i.width, i.height);
                        self.shared.stills.push((key.clone(), Arc::new(i)));
                        ImageRef::Stencil { key, width, height }
                    }
                    Err(why) => ImageRef::Skipped(why),
                };
                let r = Rc::new(r);
                if let Some(n) = num {
                    self.shared.images.insert(n, r.clone());
                }
                r
            }
        };
        let (key, w, h, stencil) = match &*img {
            ImageRef::Colour { key, width, height } => (key.clone(), *width, *height, false),
            ImageRef::Stencil { key, width, height } => (key.clone(), *width, *height, true),
            ImageRef::Skipped(why) => {
                self.note(format!("an image is not drawn: {why}"));
                return Ok(());
            }
        };
        let (c, wf, hf) = (gs.ctm.0, f64::from(w), f64::from(h));
        // Pixel (u, v), v down, to the unit square (u/w, 1 - v/h), then the CTM.
        let (a, b, cc, d) = (c[0] / wf, c[1] / wf, -c[2] / hf, -c[3] / hf);
        let (e, f) = (c[2] + c[4], c[3] + c[5]);
        let matrix = self.node(
            NodeKind::Matrix4(Matrix4 {
                matrix: [
                    a, b, 0.0, 0.0, cc, d, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, e, f, 0.0, 1.0,
                ],
            }),
            &[],
        );
        let still = self.node(NodeKind::Still(Still { key }), &[]);
        let placed = self.node(
            NodeKind::Place(Place {
                resampler: self.req.resampler,
            }),
            &[("image", still), ("transform", matrix)],
        );
        if stencil {
            let gs = &self.printed(gs, &gs.fill, gs.overprint[1]);
            let Some(ink) = self.ink(&gs.fill)? else {
                return Ok(());
            };
            let plane = self.node(NodeKind::LumaToPlane(LumaToPlane {}), &[("image", placed)]);
            match ink {
                Ink::Paint(paint) => {
                    let canvas = [self.canvas.0, self.canvas.1];
                    let painted = self.node(
                        NodeKind::PaintFill(PaintFill { canvas, paint }),
                        &[("coverage", plane)],
                    );
                    self.composite(painted, gs.fill_alpha, gs, None);
                }
                Ink::Picture(p) => self.composite(p, gs.fill_alpha, gs, Some(plane)),
            }
        } else {
            self.composite(placed, gs.fill_alpha, gs, None);
        }
        Ok(())
    }

    /// Whether the content stream `s` is being run already.
    fn running(&self, s: &Arc<Stream>) -> bool {
        self.forms.iter().any(|f| Arc::ptr_eq(f, s))
    }

    fn draw_form(
        &mut self,
        gs: &mut Gs,
        s: &Arc<Stream>,
        res: &Dict,
        depth: usize,
    ) -> Result<(), PixlError> {
        if depth >= MAX_FORM_DEPTH {
            self.note("form XObjects nested deeper than 12 are not drawn");
            return Ok(());
        }
        let isolated = match self.file.get_key(&s.dict, "Group")? {
            Some(Object::Dict(g)) => self.file.get_key(&g, "I")? == Some(Object::Bool(true)),
            _ => false,
        };
        // A group is drawn by itself when it is isolated, or when what it meets
        // the page with is not plain.
        let apart = s.dict.get("Group").is_some()
            && (isolated
                || gs.fill_alpha < 1.0
                || gs.blend.mode != BlendMode::Normal
                || gs.soft.is_some());
        let mut inner = if apart { gs.alone() } else { gs.clone() };
        if apart {
            if let Some(g) = self.group(|this| this.form(&mut inner, s, res, depth + 1))? {
                self.composite(g, gs.fill_alpha, gs, None);
            }
            Ok(())
        } else {
            self.form(&mut inner, s, res, depth + 1)
        }
    }

    /// Run the content of the form or tile `s` in `inner`, under its matrix
    /// (a form's) and inside its box.
    fn form(
        &mut self,
        inner: &mut Gs,
        s: &Arc<Stream>,
        res: &Dict,
        depth: usize,
    ) -> Result<(), PixlError> {
        if self.running(s) {
            self.note("a form XObject or pattern cell that draws itself is drawn once");
            return Ok(());
        }
        // Forms that run forms grow without painting: each run is counted.
        self.runs += 1;
        if self.runs > self.req.max_paint_operations {
            return Err(PixlError::invalid(
                "max_paint_operations",
                format!(
                    "the page runs more than {} form, soft mask and tile streams; raise the cap or import a simpler page",
                    self.req.max_paint_operations
                ),
            ));
        }
        self.cancel.check("pdf import")?;
        let content = self.file.stream_bytes(s)?;
        // A pattern's matrix is part of where it lies already.
        let own = match s
            .dict
            .get("Matrix")
            .filter(|_| s.dict.get("PatternType").is_none())
        {
            Some(o) => self.file.numbers(o)?,
            None => Vec::new(),
        };
        if let Ok(m) = <[f64; 6]>::try_from(own) {
            inner.ctm = Mat(m).then(inner.ctm);
        }
        let own_res = match self.file.get_key(&s.dict, "Resources")? {
            Some(Object::Dict(d)) => d,
            _ => res.clone(),
        };
        if let Some(bb) = s.dict.get("BBox") {
            let bb = self.file.numbers(bb)?;
            if let [x0, y0, x1, y1] = bb[..] {
                let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                    .map(|p| inner.ctm.apply(p).map(|v| v as f32));
                inner.clip = Some(self.clip_with(inner.clip, polygon(&corners)));
            }
        }
        self.forms.push(s.clone());
        // A pattern used in here lies in this stream's space (§8.7.3.1).
        let base = std::mem::replace(&mut self.base, inner.ctm);
        let run = self.interpret(&content, &own_res, inner, depth);
        self.base = base;
        self.forms.pop();
        run
    }

    // ── Text ─────────────────────────────────────────────────────────────────

    fn font(&mut self, res: &Dict, name: &str) -> Result<Rc<PdfFont>, PixlError> {
        let Some(raw) = self.file.entry(res, "Font", name)? else {
            return Ok(Rc::new(PdfFont::unusable(format!(
                "font {name} is not in the resources"
            ))));
        };
        Ok(match self.load_font(&raw)? {
            Some(f) => f,
            None => Rc::new(PdfFont::unusable(format!(
                "font {name} is not a dictionary"
            ))),
        })
    }

    /// The font `raw` states, read once (by its object, or by what it says
    /// when written in place), its program under a key of its own. `None`
    /// when it is no dictionary.
    fn load_font(&mut self, raw: &Object) -> Result<Option<Rc<PdfFont>>, PixlError> {
        let num = object_number(raw);
        if let Some(f) = num.and_then(|n| self.shared.fonts.get(&n)) {
            return Ok(Some(f.clone()));
        }
        let Object::Dict(d) = self.file.resolve(raw)? else {
            return Ok(None);
        };
        let key = match num {
            Some(_) => self.key("font", num),
            None => {
                if let Some((_, f)) = self.shared.direct.iter().find(|(o, _)| *o == d) {
                    return Ok(Some(f.clone()));
                }
                format!("{}/font/d{}", self.root_ns, self.shared.direct.len())
            }
        };
        let f = Rc::new(font::load(
            self.file,
            &d,
            key,
            self.req,
            &mut self.shared.programs,
            &mut self.shared.asked,
        )?);
        match num {
            Some(n) => {
                self.shared.fonts.insert(n, f.clone());
            }
            None => self.shared.direct.push((d, f.clone())),
        }
        Ok(Some(f))
    }

    fn show(
        &mut self,
        gs: &mut Gs,
        fr: &mut Frame,
        items: &[Show],
        res: &Dict,
        depth: usize,
    ) -> Result<(), PixlError> {
        let Some(font) = gs.text.font.clone() else {
            self.note("text is shown before any font is selected");
            return Ok(());
        };
        if let Some(why) = font.why_not() {
            // Its advances still move the pen.
            self.note(format!("text is not drawn: {why}"));
        }
        // Every code, and the way from the glyph's own space to the canvas.
        let t = gs.text.clone();
        let mut codes: Vec<Code> = Vec::new();
        let mut places: Vec<Mat> = Vec::new();
        let mut tm = t.tm;
        // Along the line: across, or down for a vertical font.
        let along = |by: f64| {
            if font.vertical() {
                Mat::translate(0.0, by)
            } else {
                Mat::translate(by * t.scale, 0.0)
            }
        };
        for item in items {
            match item {
                Show::Adjust(a) => {
                    tm = along(-a / 1000.0 * t.size).then(tm);
                }
                Show::Text(s) => {
                    for code in font.codes(s) {
                        let own = Mat([t.size * t.scale, 0.0, 0.0, t.size, 0.0, t.rise]);
                        let [x, y] = code.origin.map(|v| -v / 1000.0);
                        codes.push(code);
                        places.push(Mat::translate(x, y).then(own).then(tm).then(gs.ctm));
                        let by = code.advance / 1000.0 * t.size
                            + t.char_space
                            + if code.is_space { t.word_space } else { 0.0 };
                        tm = along(by).then(tm);
                    }
                }
            }
        }
        gs.text.tm = tm;
        // In a layer that is off the pen still moves and text still clips.
        let paints = self.off == 0;
        if let Some(own) = font.type3() {
            return if paints {
                self.show_streams(gs, own, &codes, &places, res, depth)
            } else {
                Ok(())
            };
        }
        if t.mode == 3 || codes.is_empty() || font.why_not().is_some() || (!paints && t.mode < 4) {
            return Ok(());
        }
        self.count_paint()?;
        let Some(outline) = self.outline(&font, &codes, &places)? else {
            return Ok(());
        };
        if paints && matches!(t.mode, 0 | 2 | 4 | 6) {
            self.fill(gs, outline)?;
        }
        if paints && matches!(t.mode, 1 | 2 | 5 | 6) {
            self.stroke_geometry(gs, outline, None)?;
        }
        if t.mode >= 4 {
            fr.text.push(outline);
        }
        Ok(())
    }

    /// The glyphs' outlines as one geometry: a run of the font's own glyphs
    /// where each only grows and turns, else paths.
    fn outline(
        &mut self,
        font: &PdfFont,
        codes: &[Code],
        places: &[Mat],
    ) -> Result<Option<Uid>, PixlError> {
        // Upright on a canvas whose y runs down.
        let even = |m: &Mat| {
            let [a, b, c, d, ..] = m.0;
            let size = a.hypot(b);
            size > 0.0 && (c - b).abs() < 1e-3 * size && (d + a).abs() < 1e-3 * size
        };
        let run: Option<Vec<RunGlyph>> = codes
            .iter()
            .zip(places)
            .map(|(code, m)| {
                let (key, glyph_id) = font.face_glyph(code.code)?;
                let n = m.0;
                even(m).then(|| RunGlyph {
                    font: key.to_string(),
                    glyph_id,
                    origin: [n[4] as f32, n[5] as f32],
                    size_px: n[0].hypot(n[1]) as f32,
                    rotation_radians: n[1].atan2(n[0]) as f32,
                })
            })
            .collect();
        if let Some(glyphs) = run {
            let run = self.node(NodeKind::GlyphRun(GlyphRun { glyphs }), &[]);
            return Ok(Some(self.node(
                NodeKind::GlyphOutlines(GlyphOutlines {}),
                &[("glyphs", run)],
            )));
        }
        let mut path = PathBuilder::default();
        for (outline, m) in font.outlines(codes)?.iter().zip(places) {
            let p = |p: [f64; 2]| m.apply(p).map(|v| v as f32);
            for s in outline {
                match *s {
                    Segment::Move(to) => path.move_to(p(to)),
                    Segment::Line(to) => {
                        let from = path.at.unwrap_or(p(to));
                        path.cubic(from, p(to), p(to));
                    }
                    Segment::Cubic(a, b, to) => path.cubic(p(a), p(b), p(to)),
                    Segment::Close => path.close(),
                }
            }
        }
        let path = path.path(FillRule::NonZero);
        Ok((!path.subpaths.is_empty()).then(|| self.geometry(path)))
    }

    /// A Type 3 font's glyphs: each a content stream of its own.
    fn show_streams(
        &mut self,
        gs: &Gs,
        font: &Type3,
        codes: &[Code],
        places: &[Mat],
        res: &Dict,
        depth: usize,
    ) -> Result<(), PixlError> {
        if depth >= MAX_FORM_DEPTH {
            self.note("Type 3 glyphs nested deeper than 12 are not drawn");
            return Ok(());
        }
        if gs.text.mode == 3 {
            return Ok(());
        }
        let own = font.resources.as_ref().unwrap_or(res);
        for (code, m) in codes.iter().zip(places) {
            let Some(s) = font.glyphs.get(&code.code) else {
                continue;
            };
            self.count_paint()?;
            let content = self.file.stream_bytes(s)?;
            let mut inner = gs.clone();
            inner.ctm = font.matrix.then(*m);
            let base = std::mem::replace(&mut self.base, inner.ctm);
            let run = self.interpret(&content, own, &mut inner, depth + 1);
            self.base = base;
            run?;
        }
        Ok(())
    }
}

/// `path` cut into the dashes of `stroke`, an open subpath each, so that every
/// dash end takes the cap (§8.4.3.6): `VectorStroke` caps only a path's own
/// ends. `None` past [`MAX_DASHES`].
fn dashed(path: &VectorPath, stroke: &VectorStroke) -> Option<VectorPath> {
    let flats = flatten(path);
    let length = |f: &crate::document::Flat| {
        let close = f.closed.then(|| [f.pts.last(), f.pts.first()]);
        let close = close.and_then(|[a, b]| Some([*a?, *b?]));
        let sides = f.pts.array_windows().copied().chain(close);
        sides
            .map(|[a, b]| (b[0] - a[0]).hypot(b[1] - a[1]))
            .sum::<f64>()
    };
    let period = f64::from(stroke.dashes.iter().sum::<f32>() * stroke.width);
    let each = (stroke.dashes.len() / 2) as f64;
    let count: f64 = flats
        .iter()
        .map(|f| (length(f) / period + 1.0) * each)
        .sum();
    if count.is_nan() || count > MAX_DASHES {
        return None;
    }
    let mut stroke = stroke.clone();
    // A dash of no length is a dot under its caps: give it a hundredth of a
    // pixel, so that it has a place and a direction.
    let dot = (0.01 / stroke.width).max(0.001);
    for on in stroke.dashes.iter_mut().step_by(2) {
        *on = on.max(dot);
    }
    let knot = |p: &[f64; 2]| {
        let p = [p[0] as f32, p[1] as f32];
        Knot {
            anchor: p,
            in_ctrl: p,
            out_ctrl: p,
        }
    };
    let subpaths = stroke_runs(&flats, &stroke, |_| true)
        .ok()?
        .iter()
        .map(|run| Subpath {
            closed: false,
            knots: run.pts.iter().map(knot).collect(),
            op: PathOp::Combine,
        })
        .collect();
    Some(VectorPath {
        subpaths,
        fill_rule: FillRule::NonZero,
        inverted: false,
    })
}

/// A closed path through `corners`.
fn polygon(corners: &[[f32; 2]]) -> VectorPath {
    let knots = corners.iter().map(|p| Knot {
        anchor: *p,
        in_ctrl: *p,
        out_ctrl: *p,
    });
    VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots: knots.collect(),
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::NonZero,
        inverted: false,
    }
}

enum Show {
    Text(Vec<u8>),
    Adjust(f64),
}
