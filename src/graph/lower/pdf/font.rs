//! PDF fonts: the map from a string's codes to glyphs and advances (the
//! file's own widths), and the glyphs. A TrueType or OpenType program is
//! `FontData` handed back for `Resources::fonts`; a bare CFF or Type 1 program
//! gives outlines, and a Type 3 font content streams. A font the file does not
//! carry is the one the caller states under its name, and every such name is
//! kept for the report. A font that cannot be drawn (not embedded and not
//! stated, a CMap neither the file nor the caller holds) says why, which
//! becomes a `skipped` line.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use rustybuzz::ttf_parser::{self, GlyphId, OutlineBuilder, cff};

use super::encoding::{Base, character};
use super::{Mat, PdfFontFile, PdfGlyphsBy, PdfImportRequest};
use crate::error::PixlError;
use crate::pdf::cmap::{self, CMap, Utf};
use crate::pdf::type1::{Segment, Type1};
use crate::pdf::{Dict, Object, PdfFile, Stream};
use crate::text::{FontData, FontFormat};

/// The most CID widths read from one `/W` (or `/W2`) array, repeats
/// included: sixteen times the CIDs there are, past which it is only work.
const MAX_WIDTHS: usize = 1 << 20;

/// Every font name the file asked for and does not carry, with the program
/// made of the caller's file for it.
pub(super) type Asked = BTreeMap<String, Option<(String, Arc<FontData>)>>;

/// One code of a shown string.
#[derive(Debug, Clone, Copy)]
pub(super) struct Code {
    pub code: u32,
    /// How far the pen moves, in thousandths of the text space unit: along x,
    /// or down the page for a vertical font.
    pub advance: f64,
    /// Where the glyph's own origin lies from the pen, less this, in the same
    /// unit: 0 unless the font is vertical.
    pub origin: [f64; 2],
    /// A single-byte code 32 (word spacing applies).
    pub is_space: bool,
}

#[derive(Debug)]
enum Metrics {
    Simple {
        first: i64,
        widths: Vec<f64>,
        missing: f64,
    },
    Cid {
        cmap: CMap,
        dw: f64,
        widths: HashMap<u32, f64>,
        down: Down,
        keys: Keys,
    },
}

/// What a composite font's `Code::code` is.
#[derive(Debug)]
enum Keys {
    /// The CID.
    Cid,
    /// The glyph a supplied font holds for the code's character.
    Unicode { face: Arc<FontData>, text: Text },
}

/// Where a code's character is read.
#[derive(Debug)]
enum Text {
    /// The font's `/ToUnicode` map.
    Map(HashMap<(usize, u32), char>),
    /// The codes themselves, under a `Uni*` CMap.
    Codes(Utf),
}

/// A composite font's vertical metrics (§9.7.4.3).
#[derive(Debug)]
struct Down {
    /// The origin's height and the advance, for every CID not in `own`.
    rest: [f64; 2],
    /// By CID, the advance and the origin's place.
    own: HashMap<u32, [f64; 3]>,
}

/// A code's glyph in a program that numbers its glyphs.
#[derive(Debug)]
enum Glyphs {
    /// By code; 0 past the end.
    Listed(Vec<u16>),
    /// By code.
    Named(HashMap<u32, u16>),
    /// The code itself.
    Same,
}

impl Glyphs {
    fn of(&self, code: u32) -> u16 {
        match self {
            Glyphs::Listed(m) => m.get(code as usize).copied(),
            Glyphs::Named(m) => m.get(&code).copied(),
            Glyphs::Same => u16::try_from(code).ok(),
        }
        .unwrap_or(0)
    }
}

/// A Type 3 font's glyphs: content streams by code.
#[derive(Debug)]
pub(super) struct Type3 {
    pub glyphs: HashMap<u32, Arc<Stream>>,
    /// Glyph space to text space.
    pub matrix: Mat,
    /// Its own resources; `None` uses the page's.
    pub resources: Option<Dict>,
}

#[derive(Debug)]
enum Program {
    None(String),
    Face {
        key: String,
        data: Arc<FontData>,
        glyphs: Glyphs,
    },
    Cff {
        data: Vec<u8>,
        glyphs: Glyphs,
    },
    Type1 {
        font: Type1,
        names: HashMap<u32, String>,
    },
    Type3(Type3),
}

#[derive(Debug)]
pub(super) struct PdfFont {
    metrics: Metrics,
    program: Program,
}

/// An outline gathered from a font's own units.
struct Gather {
    out: Vec<Segment>,
    at: [f64; 2],
    matrix: Mat,
}

impl Gather {
    fn p(&self, x: f32, y: f32) -> [f64; 2] {
        self.matrix.apply([f64::from(x), f64::from(y)])
    }
}

impl OutlineBuilder for Gather {
    fn move_to(&mut self, x: f32, y: f32) {
        self.at = self.p(x, y);
        self.out.push(Segment::Move(self.at));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.at = self.p(x, y);
        self.out.push(Segment::Line(self.at));
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (from, q, to) = (self.at, self.p(x1, y1), self.p(x, y));
        let near = |a: [f64; 2]| [0, 1].map(|c| a[c] + 2.0 / 3.0 * (q[c] - a[c]));
        self.out.push(Segment::Cubic(near(from), near(to), to));
        self.at = to;
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (a, b) = (self.p(x1, y1), self.p(x2, y2));
        self.at = self.p(x, y);
        self.out.push(Segment::Cubic(a, b, self.at));
    }
    fn close(&mut self) {
        self.out.push(Segment::Close);
    }
}

impl PdfFont {
    pub(super) fn unusable(why: impl Into<String>) -> PdfFont {
        PdfFont {
            metrics: Metrics::Simple {
                first: 0,
                widths: Vec::new(),
                missing: 0.0,
            },
            program: Program::None(why.into()),
        }
    }

    /// Why the font draws nothing, if it does not.
    pub(super) fn why_not(&self) -> Option<&str> {
        match &self.program {
            Program::None(why) => Some(why),
            Program::Face { .. }
            | Program::Cff { .. }
            | Program::Type1 { .. }
            | Program::Type3(_) => None,
        }
    }

    /// The key of the program in `Resources::fonts` and the glyph of `code` in
    /// it, for a font that has one.
    pub(super) fn face_glyph(&self, code: u32) -> Option<(&str, u16)> {
        match &self.program {
            Program::Face { key, glyphs, .. } => Some((key, glyphs.of(code))),
            Program::None(_) | Program::Cff { .. } | Program::Type1 { .. } | Program::Type3(_) => {
                None
            }
        }
    }

    pub(super) fn type3(&self) -> Option<&Type3> {
        match &self.program {
            Program::Type3(t) => Some(t),
            Program::None(_)
            | Program::Cff { .. }
            | Program::Type1 { .. }
            | Program::Face { .. } => None,
        }
    }

    /// The outlines of `codes`, each in text space for a size of 1.
    pub(super) fn outlines(&self, codes: &[Code]) -> Result<Vec<Vec<Segment>>, PixlError> {
        let gather = |matrix: Mat| Gather {
            out: Vec::new(),
            at: [0.0; 2],
            matrix,
        };
        Ok(match &self.program {
            Program::Face { data, glyphs, .. } => {
                let face = data.face()?;
                let s = 1.0 / f64::from(face.units_per_em());
                let of = |c: &Code| {
                    let mut g = gather(Mat([s, 0.0, 0.0, s, 0.0, 0.0]));
                    face.outline_glyph(GlyphId(glyphs.of(c.code)), &mut g);
                    g.out
                };
                codes.iter().map(of).collect()
            }
            Program::Cff { data, glyphs } => {
                let Some(table) = cff::Table::parse(data) else {
                    return Ok(Vec::new());
                };
                let m = table.matrix();
                let m = [m.sx, m.ky, m.kx, m.sy, m.tx, m.ty].map(f64::from);
                let of = |c: &Code| {
                    let mut g = gather(Mat(m));
                    // An empty or damaged glyph draws what was read of it.
                    let _ = table.outline(GlyphId(glyphs.of(c.code)), &mut g);
                    g.out
                };
                codes.iter().map(of).collect()
            }
            Program::Type1 { font, names } => {
                let m = Mat(font.matrix);
                let standard = |code: u8| Base::Standard.name(code);
                let of = |c: &Code| {
                    let name = names.get(&c.code).map_or(".notdef", String::as_str);
                    font.outline(name, &standard)
                        .into_iter()
                        .map(|s| match s {
                            Segment::Move(p) => Segment::Move(m.apply(p)),
                            Segment::Line(p) => Segment::Line(m.apply(p)),
                            Segment::Cubic(a, b, c) => {
                                Segment::Cubic(m.apply(a), m.apply(b), m.apply(c))
                            }
                            Segment::Close => Segment::Close,
                        })
                        .collect()
                };
                codes.iter().map(of).collect()
            }
            Program::None(_) | Program::Type3(_) => Vec::new(),
        })
    }

    /// The codes of `s`.
    pub(super) fn codes(&self, s: &[u8]) -> Vec<Code> {
        match &self.metrics {
            Metrics::Simple {
                first,
                widths,
                missing,
            } => s
                .iter()
                .map(|&c| Code {
                    code: c.into(),
                    advance: usize::try_from(i64::from(c) - first)
                        .ok()
                        .and_then(|i| widths.get(i).copied())
                        .unwrap_or(*missing),
                    origin: [0.0; 2],
                    is_space: c == 32,
                })
                .collect(),
            Metrics::Cid {
                cmap,
                dw,
                widths,
                down,
                keys,
            } => {
                // A parsed font parses again.
                let face = match keys {
                    Keys::Cid => None,
                    Keys::Unicode { face, .. } => face.face().ok(),
                };
                let (mut rest, mut out) = (s, Vec::new());
                while !rest.is_empty() {
                    let (bytes, cid) = cmap.first(rest);
                    let width = widths.get(&cid).copied().unwrap_or(*dw);
                    let (advance, origin) = if cmap.vertical {
                        let of = down.own.get(&cid).copied();
                        let [by, x, y] = of.unwrap_or([down.rest[1], width / 2.0, down.rest[0]]);
                        (by, [x, y])
                    } else {
                        (width, [0.0; 2])
                    };
                    let code = match keys {
                        Keys::Cid => cid,
                        Keys::Unicode { text, .. } => {
                            let c = match text {
                                Text::Map(m) => {
                                    m.get(&(bytes, cmap::value(&rest[..bytes]))).copied()
                                }
                                Text::Codes(utf) => utf.character(&rest[..bytes]),
                            };
                            // A character the font lacks is its `.notdef`.
                            let glyph = c.and_then(|c| face.as_ref()?.glyph_index(c));
                            glyph.map_or(0, |g| g.0.into())
                        }
                    };
                    out.push(Code {
                        code,
                        advance,
                        origin,
                        is_space: rest[..bytes] == [32],
                    });
                    rest = &rest[bytes..];
                }
                out
            }
        }
    }

    /// Whether its text runs down the page.
    pub(super) fn vertical(&self) -> bool {
        match &self.metrics {
            Metrics::Simple { .. } => false,
            Metrics::Cid { cmap, .. } => cmap.vertical,
        }
    }
}

fn name_at(file: &mut PdfFile, d: &Dict, key: &str) -> Result<Option<String>, PixlError> {
    Ok(file
        .get_key(d, key)?
        .and_then(|o| o.name().map(str::to_string)))
}

fn int_at(file: &mut PdfFile, d: &Dict, key: &str) -> Result<i64, PixlError> {
    Ok(file.get_key(d, key)?.and_then(|o| o.int()).unwrap_or(0))
}

/// A simple font's `/Encoding`: the predefined one it starts from, and the
/// names it changes.
struct Encoding {
    base: Option<Base>,
    differences: HashMap<u8, String>,
}

impl Encoding {
    fn read(file: &mut PdfFile, dict: &Dict) -> Result<Encoding, PixlError> {
        let mut out = Encoding {
            base: None,
            differences: HashMap::new(),
        };
        match file.get_key(dict, "Encoding")? {
            Some(Object::Name(n)) => out.base = Base::named(&n),
            Some(Object::Dict(d)) => {
                out.base = name_at(file, &d, "BaseEncoding")?.and_then(|n| Base::named(&n));
                if let Some(Object::Array(a)) = file.get_key(&d, "Differences")? {
                    let mut code = 0i64;
                    for item in a.iter().take(4096) {
                        match file.resolve(item)? {
                            Object::Int(i) => code = i,
                            Object::Name(n) => {
                                if let Ok(c) = u8::try_from(code) {
                                    out.differences.insert(c, n);
                                }
                                code = code.saturating_add(1);
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(out)
    }

    fn name(&self, code: u8) -> Option<&str> {
        match self.differences.get(&code) {
            Some(n) => Some(n),
            None => self.base.and_then(|b| b.name(code)),
        }
    }
}

/// The advances of a simple font.
fn simple_metrics(
    file: &mut PdfFile,
    dict: &Dict,
    descriptor: &Dict,
) -> Result<Metrics, PixlError> {
    Ok(Metrics::Simple {
        first: int_at(file, dict, "FirstChar")?,
        widths: match dict.get("Widths") {
            Some(w) => file.numbers(w)?,
            None => Vec::new(),
        },
        missing: file
            .get_key(descriptor, "MissingWidth")?
            .and_then(|o| o.num())
            .unwrap_or(0.0),
    })
}

/// Read the font dictionary `dict` (from `/Font`). A program that is
/// `FontData` joins `programs` under `key`; a font the file does not carry
/// joins `asked` under its name.
pub(super) fn load(
    file: &mut PdfFile,
    dict: &Dict,
    key: String,
    request: &PdfImportRequest,
    programs: &mut Vec<(String, Arc<FontData>)>,
    asked: &mut Asked,
) -> Result<PdfFont, PixlError> {
    let subtype = name_at(file, dict, "Subtype")?.unwrap_or_default();
    let base = name_at(file, dict, "BaseFont")?.unwrap_or_else(|| "?".into());
    let unusable = |why: String| Ok(PdfFont::unusable(format!("font {base}: {why}")));
    match subtype.as_str() {
        "Type3" => return type3(file, dict),
        "Type0" => {}
        "TrueType" | "Type1" | "MMType1" => {
            // The standard 14 may state no descriptor.
            let descriptor = match file.get_key(dict, "FontDescriptor")? {
                Some(Object::Dict(d)) => d,
                _ => Dict::default(),
            };
            let mut metrics = simple_metrics(file, dict, &descriptor)?;
            let mut encoding = Encoding::read(file, dict)?;
            let held = held(file, &descriptor, &base, key, request, programs, asked)?;
            let program = match held {
                Err(why) => Program::None(format!("font {base}: {why}")),
                Ok(Held::Face { key, data, given }) => {
                    let symbolic = int_at(file, &descriptor, "Flags")? & 4 != 0;
                    let own = symbolic || matches!(base.as_str(), "Symbol" | "ZapfDingbats");
                    // §9.6.6.1: one the file does not carry, and that has no
                    // encoding of its own, starts from StandardEncoding.
                    if given.is_some() && !own {
                        encoding.base = encoding.base.or(Some(Base::Standard));
                    }
                    let glyphs = face_glyphs(&data, &encoding, symbolic)?;
                    // A file that states no widths leaves them to the font.
                    if given.is_some() && dict.get("Widths").is_none() {
                        let face = data.face()?;
                        let s = 1000.0 / f64::from(face.units_per_em());
                        let of = |g: &u16| face.glyph_hor_advance(GlyphId(*g)).unwrap_or(0);
                        metrics = Metrics::Simple {
                            first: 0,
                            widths: glyphs.iter().map(|g| f64::from(of(g)) * s).collect(),
                            missing: 0.0,
                        };
                    }
                    Program::Face {
                        key,
                        data,
                        glyphs: Glyphs::Listed(glyphs),
                    }
                }
                Ok(Held::Cff(data)) => match cff_glyphs(&data, &encoding) {
                    Some(m) => Program::Cff {
                        data,
                        glyphs: Glyphs::Named(m),
                    },
                    None => {
                        Program::None(format!("font {base}: a CFF program that is not readable"))
                    }
                },
                Ok(Held::Type1(font)) => {
                    let own = font.encoding.clone();
                    let name = |code: u8| {
                        let stated = encoding.name(code).map(str::to_string);
                        let own = || match own.is_empty() {
                            true => Base::Standard.name(code).map(str::to_string),
                            false => own.get(&code).cloned(),
                        };
                        stated.or_else(own).filter(|n| font.has(n))
                    };
                    let names = (0..=255u8)
                        .filter_map(|c| Some((c.into(), name(c)?)))
                        .collect();
                    Program::Type1 { font, names }
                }
            };
            return Ok(PdfFont { metrics, program });
        }
        other => return unusable(format!("the {other} font type")),
    }
    // A composite font: its one descendant holds the program.
    let descendant = match file.get_key(dict, "DescendantFonts")? {
        Some(Object::Array(a)) if !a.is_empty() => file.resolve(&a[0])?,
        _ => Object::Null,
    };
    let Object::Dict(own) = descendant else {
        return unusable("a Type0 font with no descendant".into());
    };
    let descriptor = match file.get_key(&own, "FontDescriptor")? {
        Some(Object::Dict(d)) => d,
        _ => Dict::default(),
    };
    let encoding = file.get_key(dict, "Encoding")?;
    let utf = encoding.as_ref().and_then(|o| Utf::of_cmap(o.name()?));
    let cmap = match encoding {
        Some(o) => cmap(file, &o, &request.cmaps, 0)?,
        None => Err("no CMap".into()),
    };
    let cmap = match cmap {
        Ok(m) => m,
        Err(why) => return unusable(why),
    };
    let (Some(down), Some(widths)) = (down(file, &own)?, cid_widths(file, &own)?) else {
        return unusable(format!("more than {MAX_WIDTHS} CID widths"));
    };
    let mut keys = Keys::Cid;
    let held = held(file, &descriptor, &base, key, request, programs, asked)?;
    let program = match held {
        Err(why) => Program::None(format!("font {base}: {why}")),
        Ok(Held::Type1(_)) => {
            Program::None(format!("font {base}: a Type 1 program in a CID font"))
        }
        Ok(Held::Cff(data)) => match cff::Table::parse(&data).map(|t| cid_glyphs(&t)) {
            Some(glyphs) => Program::Cff { data, glyphs },
            None => Program::None(format!("font {base}: a CFF program that is not readable")),
        },
        Ok(Held::Face { key, data, given })
            if given.is_some_and(|g| g.glyphs_by == PdfGlyphsBy::Unicode) =>
        {
            let text = match file.get_key(dict, "ToUnicode")? {
                Some(Object::Stream(s)) => {
                    cmap::to_unicode(&file.stream_bytes(&s)?).map(Text::Map)
                }
                _ => utf.map(Text::Codes).ok_or_else(|| {
                    "no /ToUnicode map and no Uni* CMap says what its codes are: state its \
                     glyphs by CID"
                        .into()
                }),
            };
            match text {
                Ok(text) => {
                    keys = Keys::Unicode {
                        face: data.clone(),
                        text,
                    };
                    Program::Face {
                        key,
                        data,
                        glyphs: Glyphs::Same,
                    }
                }
                Err(why) => Program::None(format!("font {base}: {why}")),
            }
        }
        Ok(Held::Face { key, data, .. }) => {
            let map = match file.get_key(&own, "CIDToGIDMap")? {
                Some(Object::Stream(s)) => Some(file.stream_bytes(&s)?),
                _ => None,
            };
            let glyphs = match (map, data.face()?.tables().cff) {
                (Some(b), _) => Glyphs::Listed(
                    b.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| u16::from_be_bytes([p[0], p[1]]))
                        .collect(),
                ),
                (None, Some(t)) => cid_glyphs(&t),
                (None, None) => Glyphs::Same,
            };
            Program::Face { key, data, glyphs }
        }
    };
    let metrics = Metrics::Cid {
        cmap,
        down,
        dw: file
            .get_key(&own, "DW")?
            .and_then(|o| o.num())
            .unwrap_or(1000.0),
        widths,
        keys,
    };
    Ok(PdfFont { metrics, program })
}

/// A font's program: the file's, or the caller's for one it does not carry.
enum Held<'a> {
    Face {
        key: String,
        data: Arc<FontData>,
        /// What the caller stated, for a program that is theirs.
        given: Option<&'a PdfFontFile>,
    },
    Cff(Vec<u8>),
    Type1(Type1),
}

/// The program `descriptor` embeds, else the one stated for `base`, or why
/// neither draws. A `FontData` joins `programs`, once a supplied one.
fn held<'a>(
    file: &mut PdfFile,
    descriptor: &Dict,
    base: &str,
    key: String,
    request: &'a PdfImportRequest,
    programs: &mut Vec<(String, Arc<FontData>)>,
    asked: &mut Asked,
) -> Result<Result<Held<'a>, String>, PixlError> {
    match embedded(file, descriptor)? {
        Err(why) => return Ok(Err(why)),
        Ok(Some(Embedded::Cff(data))) => return Ok(Ok(Held::Cff(data))),
        Ok(Some(Embedded::Type1(font))) => return Ok(Ok(Held::Type1(font))),
        Ok(Some(Embedded::Face(data))) => {
            let data = Arc::new(data);
            programs.push((key.clone(), data.clone()));
            let given = None;
            return Ok(Ok(Held::Face { key, data, given }));
        }
        Ok(None) => {}
    }
    let kept = asked.entry(base.to_string()).or_default();
    let Some(given) = request.fonts.get(base) else {
        return Ok(Err(format!(
            "not embedded (state a font for `{base}` in `fonts`)"
        )));
    };
    let (key, data) = match kept {
        Some(made) => made.clone(),
        None => {
            let data = FontData::parse(given.bytes.clone(), given.format, given.index).map_err(
                |e| PixlError::invalid("fonts", format!("the font stated for `{base}`: {e}")),
            )?;
            let made = (key, Arc::new(data));
            programs.push(made.clone());
            kept.insert(made).clone()
        }
    };
    let given = Some(given);
    Ok(Ok(Held::Face { key, data, given }))
}

/// A font program as its stream holds it.
enum Embedded {
    Face(FontData),
    Cff(Vec<u8>),
    Type1(Type1),
}

/// The program `descriptor` holds; `None` when it holds none.
fn embedded(
    file: &mut PdfFile,
    descriptor: &Dict,
) -> Result<Result<Option<Embedded>, String>, PixlError> {
    let face = |bytes: Vec<u8>| {
        FontData::parse(bytes, FontFormat::OpenType, 0)
            .map(|f| Some(Embedded::Face(f)))
            .map_err(|e| format!("the embedded program is not readable ({e})"))
    };
    if let Some(Object::Stream(s)) = file.get_key(descriptor, "FontFile2")? {
        return Ok(face(file.stream_bytes(&s)?));
    }
    if let Some(Object::Stream(s)) = file.get_key(descriptor, "FontFile3")? {
        let kind = name_at(file, &s.dict, "Subtype")?.unwrap_or_default();
        let bytes = file.stream_bytes(&s)?;
        return Ok(if kind == "OpenType" {
            face(bytes)
        } else {
            match crate::text::budget::cff(&bytes) {
                Ok(()) => Ok(Some(Embedded::Cff(bytes))),
                Err(e) => Err(format!("the embedded program is not usable ({e})")),
            }
        });
    }
    if let Some(Object::Stream(s)) = file.get_key(descriptor, "FontFile")? {
        return Ok(match Type1::parse(&file.stream_bytes(&s)?) {
            Some(f) => Ok(Some(Embedded::Type1(f))),
            None => Err("a Type 1 program that is not readable".into()),
        });
    }
    Ok(Ok(None))
}

/// CIDs to glyphs: a CID-keyed program's own charset, else one to one.
fn cid_glyphs(table: &cff::Table) -> Glyphs {
    let map: HashMap<u32, u16> = (0..table.number_of_glyphs())
        .filter_map(|g| Some((table.glyph_cid(GlyphId(g))?.into(), g)))
        .collect();
    if map.is_empty() {
        Glyphs::Same
    } else {
        Glyphs::Named(map)
    }
}

/// A simple font's codes in a bare CFF program: by the encoding's names, else
/// by the program's own encoding.
fn cff_glyphs(data: &[u8], encoding: &Encoding) -> Option<HashMap<u32, u16>> {
    let table = cff::Table::parse(data)?;
    let glyph = |code: u8| {
        encoding
            .name(code)
            .and_then(|n| table.glyph_index_by_name(n))
            .or_else(|| table.glyph_index(code))
    };
    Some(
        (0..=255u8)
            .filter_map(|c| Some((c.into(), glyph(c)?.0)))
            .collect(),
    )
}

/// A simple font's codes in a TrueType or OpenType program (§9.6.6.4).
fn face_glyphs(
    data: &FontData,
    encoding: &Encoding,
    symbolic: bool,
) -> Result<Vec<u16>, PixlError> {
    use ttf_parser::PlatformId::{Macintosh, Windows};
    let face = data.face()?;
    let cmap = face.tables().cmap;
    let lookup = |platform: ttf_parser::PlatformId, enc: u16, ch: u32| -> Option<u16> {
        cmap?
            .subtables
            .into_iter()
            .find(|s| s.platform_id == platform && s.encoding_id == enc)?
            .glyph_index(ch)
            .map(|g| g.0)
    };
    let of = |code: u8| {
        let c = u32::from(code);
        let name = encoding.name(code).filter(|_| !symbolic);
        let named = name.and_then(|n| {
            character(n)
                .and_then(|u| lookup(Windows, 1, u.into()))
                .or_else(|| face.glyph_index_by_name(n).map(|g| g.0))
        });
        named
            .or_else(|| lookup(Windows, 0, c))
            .or_else(|| lookup(Windows, 0, 0xF000 + c))
            .or_else(|| lookup(Macintosh, 0, c))
            .or_else(|| lookup(Windows, 1, c))
            .unwrap_or(0)
    };
    Ok((0..=255u8).map(of).collect())
}

/// The CMap `o` names or holds, `files` holding those the caller gives;
/// `deep` is how many extend it already.
fn cmap(
    file: &mut PdfFile,
    o: &Object,
    files: &BTreeMap<String, Vec<u8>>,
    deep: usize,
) -> Result<Result<CMap, String>, PixlError> {
    let s = match o {
        Object::Name(n) => return Ok(CMap::named(n, files)),
        Object::Stream(s) if deep < 8 => s,
        _ => return Ok(Err("a CMap that is not readable".into())),
    };
    let base = match file.get_key(&s.dict, "UseCMap")? {
        Some(o) => match cmap(file, &o, files, deep + 1)? {
            Ok(m) => Some(m),
            Err(why) => return Ok(Err(why)),
        },
        None => None,
    };
    Ok(CMap::parse(&file.stream_bytes(s)?, base, files))
}

/// A CID font's `/DW2` and `/W2`; `None` past [`MAX_WIDTHS`].
fn down(file: &mut PdfFile, own: &Dict) -> Result<Option<Down>, PixlError> {
    let rest = match file.get_key(own, "DW2")? {
        Some(o) => file.numbers(&o)?,
        None => Vec::new(),
    };
    let mut out = Down {
        rest: <[f64; 2]>::try_from(rest).unwrap_or([880.0, -1000.0]),
        own: HashMap::new(),
    };
    let Some(Object::Array(w)) = file.get_key(own, "W2")? else {
        return Ok(Some(out));
    };
    let (mut i, mut left) = (0, MAX_WIDTHS);
    while i + 1 < w.len() {
        let cid = |o: &Object| o.int().and_then(|c| u32::try_from(c).ok());
        let first = cid(&file.resolve(&w[i])?);
        match file.resolve(&w[i + 1])? {
            list @ Object::Array(_) => {
                let v = file.numbers(&list)?;
                let Some(rest) = left.checked_sub(v.len()) else {
                    return Ok(None);
                };
                left = rest;
                for (k, v) in v.as_chunks::<3>().0.iter().enumerate() {
                    if let Some(c) = first {
                        out.own
                            .insert(c.saturating_add(k as u32), [v[0], v[1], v[2]]);
                    }
                }
                i += 2;
            }
            last => {
                let v = file.numbers(&Object::Array(w[i + 2..w.len().min(i + 5)].to_vec()))?;
                if let (Some(c), Some(last), [by, x, y]) = (first, cid(&last), v.as_slice()) {
                    let last = last.min(c.saturating_add(65_535));
                    let n = last.checked_sub(c).map_or(0, |d| d as usize + 1);
                    let Some(rest) = left.checked_sub(n) else {
                        return Ok(None);
                    };
                    left = rest;
                    out.own.extend((c..=last).map(|cid| (cid, [*by, *x, *y])));
                }
                i += 5;
            }
        }
    }
    Ok(Some(out))
}

/// A CID font's `/W`; `None` past [`MAX_WIDTHS`].
fn cid_widths(file: &mut PdfFile, own: &Dict) -> Result<Option<HashMap<u32, f64>>, PixlError> {
    let mut widths = HashMap::new();
    let Some(Object::Array(w)) = file.get_key(own, "W")? else {
        return Ok(Some(widths));
    };
    let (mut i, mut left) = (0, MAX_WIDTHS);
    while i + 1 < w.len() {
        let first = file
            .resolve(&w[i])?
            .int()
            .and_then(|c| u32::try_from(c).ok());
        match file.resolve(&w[i + 1])? {
            Object::Array(list) => {
                let Some(rest) = left.checked_sub(list.len()) else {
                    return Ok(None);
                };
                left = rest;
                for (k, v) in list.iter().enumerate() {
                    if let (Some(c), Some(v)) = (first, file.resolve(v)?.num()) {
                        widths.insert(c.saturating_add(k as u32), v);
                    }
                }
                i += 2;
            }
            last => {
                let last = last.int().and_then(|c| u32::try_from(c).ok());
                let v = match w.get(i + 2) {
                    Some(o) => file.resolve(o)?.num(),
                    None => None,
                };
                if let (Some(c), Some(last), Some(v)) = (first, last, v) {
                    let last = last.min(c.saturating_add(65_535));
                    let n = last.checked_sub(c).map_or(0, |d| d as usize + 1);
                    let Some(rest) = left.checked_sub(n) else {
                        return Ok(None);
                    };
                    left = rest;
                    widths.extend((c..=last).map(|cid| (cid, v)));
                }
                i += 3;
            }
        }
    }
    Ok(Some(widths))
}

fn type3(file: &mut PdfFile, dict: &Dict) -> Result<PdfFont, PixlError> {
    let matrix = match dict.get("FontMatrix") {
        Some(m) => file.numbers(m)?,
        None => Vec::new(),
    };
    let Ok(matrix) = <[f64; 6]>::try_from(matrix) else {
        return Ok(PdfFont::unusable("a Type 3 font with no /FontMatrix"));
    };
    let Some(Object::Dict(procs)) = file.get_key(dict, "CharProcs")? else {
        return Ok(PdfFont::unusable("a Type 3 font with no /CharProcs"));
    };
    let encoding = Encoding::read(file, dict)?;
    let mut glyphs = HashMap::new();
    for code in 0..=255u8 {
        let Some(name) = encoding.name(code) else {
            continue;
        };
        if let Some(Object::Stream(s)) = file.get_key(&procs, name)? {
            glyphs.insert(code.into(), s);
        }
    }
    let resources = match file.get_key(dict, "Resources")? {
        Some(Object::Dict(d)) => Some(d),
        _ => None,
    };
    let mut metrics = simple_metrics(file, dict, &Dict::default())?;
    // Its widths are in glyph space; the others' are in thousandths.
    if let Metrics::Simple { widths, .. } = &mut metrics {
        widths.iter_mut().for_each(|w| *w *= matrix[0] * 1000.0);
    }
    Ok(PdfFont {
        metrics,
        program: Program::Type3(Type3 {
            glyphs,
            matrix: Mat(matrix),
            resources,
        }),
    })
}
