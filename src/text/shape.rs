//! Shaping: styled spans to glyphs (rustybuzz, a HarfBuzz port), with font
//! fallback by the caller's stated list, bidi runs by UAX #9, OpenType
//! features and variable-font axes.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;

use super::{Flow, Glyph, GlyphStyle, GlyphTurn, GlyphsValue, Hyphen, Paragraph, Stage, tag};
use crate::error::PixlError;
use crate::text::font::FontData;

/// The paragraph direction text is shaped and reordered in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Direction {
    /// Base direction left to right; the bidirectional algorithm (UAX #9)
    /// still reorders embedded right-to-left runs.
    LeftToRight,
    /// Base direction right to left.
    RightToLeft,
    /// The base direction of each paragraph is its first strong character
    /// (UAX #9 rules P2 and P3): a stated mode of the algorithm.
    FromText,
    /// Vertical columns, top to bottom.
    TopToBottom {
        /// How characters stand in the column.
        form: VerticalForm,
        /// Which short runs sit level in one em.
        combine: Combine,
    },
}

/// Which short runs of a vertical column are set level in one em of it
/// (tate-chu-yoko), as the day in a date is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Combine {
    /// Nothing is combined.
    None,
    /// Runs of `2..=at_most` ASCII digits; a longer one stays as it stands.
    Digits {
        /// The longest run combined, `2..=4`.
        at_most: u8,
    },
    /// Runs of `2..=at_most` ASCII digits and letters.
    DigitsAndLetters {
        /// The longest run combined, `2..=4`.
        at_most: u8,
    },
}

/// The most characters set level in one em.
const MOST_COMBINED: u8 = 4;

/// The byte ranges of `text` that `combine` sets level.
fn combined(text: &str, combine: Combine) -> Result<Vec<std::ops::Range<usize>>, PixlError> {
    let (joins, at_most): (fn(&u8) -> bool, u8) = match combine {
        Combine::None => return Ok(Vec::new()),
        Combine::Digits { at_most } => (u8::is_ascii_digit, at_most),
        Combine::DigitsAndLetters { at_most } => (u8::is_ascii_alphanumeric, at_most),
    };
    if !(2..=MOST_COMBINED).contains(&at_most) {
        return Err(PixlError::invalid(
            "direction.combine.at_most",
            format!("must be 2..={MOST_COMBINED}, got {at_most}"),
        ));
    }
    let mut out = Vec::new();
    let mut start = 0;
    for run in text.as_bytes().chunk_by(|a, b| joins(a) == joins(b)) {
        let end = start + run.len();
        if joins(&run[0]) && (2..=usize::from(at_most)).contains(&run.len()) {
            out.push(start..end);
        }
        start = end;
    }
    Ok(out)
}

/// How characters stand in a vertical column.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum VerticalForm {
    /// Every one upright, in the order of the text.
    Upright,
    /// By UAX #50: Han, kana, Hangul, symbols and emoji upright, the rest
    /// (Latin, digits, Arabic) turned a quarter clockwise in runs, the bidi
    /// algorithm applied with a left-to-right base. Brackets and the like,
    /// which UAX #50 lets the font turn, stay with the upright ones and take
    /// its `vert` forms.
    Mixed,
}

/// The characters that stand upright in a mixed column: UAX #50's `U`, `Tu`
/// and `Tr`, in whole ranges.
const UPRIGHT: &[(u32, u32)] = &[
    (0xA7, 0xA7),
    (0xA9, 0xA9),
    (0xAE, 0xAE),
    (0xB1, 0xB1),
    (0xBC, 0xBE),
    (0xD7, 0xD7),
    (0xF7, 0xF7),
    (0x2EA, 0x2EB),
    (0x1100, 0x11FF),
    (0x1401, 0x167F),
    (0x18B0, 0x18FF),
    (0x2016, 0x2016),
    (0x2020, 0x2021),
    (0x2030, 0x2031),
    (0x203B, 0x203C),
    (0x2042, 0x2042),
    (0x2047, 0x2049),
    (0x2051, 0x2051),
    (0x20DD, 0x20E0),
    (0x20E2, 0x20E4),
    (0x2100, 0x2101),
    (0x2103, 0x2109),
    (0x210F, 0x210F),
    (0x2113, 0x2114),
    (0x2116, 0x2117),
    (0x211E, 0x2123),
    (0x2125, 0x2125),
    (0x2127, 0x2127),
    (0x2129, 0x2129),
    (0x212E, 0x212E),
    (0x2135, 0x213F),
    (0x2145, 0x214A),
    (0x214C, 0x214D),
    (0x214F, 0x2189),
    (0x218C, 0x218F),
    (0x221E, 0x221E),
    (0x2234, 0x2235),
    (0x2300, 0x2307),
    (0x230C, 0x231F),
    (0x2324, 0x2328),
    (0x232B, 0x232B),
    (0x237D, 0x239A),
    (0x23BE, 0x23CD),
    (0x23CF, 0x23CF),
    (0x23D1, 0x23DB),
    (0x23E2, 0x2422),
    (0x2424, 0x24FF),
    (0x25A0, 0x2619),
    (0x2620, 0x2767),
    (0x2776, 0x2793),
    (0x2B12, 0x2B2F),
    (0x2B50, 0x2B59),
    (0x2BB8, 0x2BD1),
    (0x2BD3, 0x2BEB),
    (0x2BF0, 0x2BFF),
    (0x2E80, 0xA4CF),
    (0xA960, 0xA97F),
    (0xAC00, 0xD7FF),
    (0xE000, 0xFAFF),
    (0xFE10, 0xFE1F),
    (0xFE30, 0xFE48),
    (0xFE50, 0xFE57),
    (0xFE59, 0xFE62),
    (0xFE67, 0xFE6F),
    (0xFF01, 0xFF0C),
    (0xFF0E, 0xFF1B),
    (0xFF1F, 0xFF60),
    (0xFFE0, 0xFFE7),
    (0xFFF0, 0xFFF8),
    (0xFFFC, 0xFFFD),
    (0x13000, 0x1343F),
    (0x16FE0, 0x18DFF),
    (0x1AFF0, 0x1B2FF),
    (0x1D000, 0x1D37F),
    (0x1F000, 0x1F7FF),
    (0x1F900, 0x1FAFF),
    (0x20000, 0x3FFFD),
    (0xF0000, 0x10FFFD),
];

/// How `c` stands in a mixed column; `None` for a mark or a format
/// character, which stands as the one before it does.
fn stands(c: char) -> Option<GlyphTurn> {
    let v = c as u32;
    let mark = matches!(v, 0x300..=0x36F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF
        | 0x302A..=0x302F | 0x3099..=0x309A | 0xFE20..=0xFE2F);
    if mark || is_format(c) {
        return None;
    }
    let next = UPRIGHT.partition_point(|r| r.0 <= v);
    let upright = next > 0 && UPRIGHT[next - 1].1 >= v;
    Some(if upright {
        GlyphTurn::Upright
    } else {
        GlyphTurn::Sideways
    })
}

/// The script a span is shaped as.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ScriptChoice {
    /// Each run takes the script of its first character that has one.
    FromText,
    /// An ISO 15924 tag such as `"Latn"`, `"Arab"`, `"Deva"`.
    Tag(String),
}

/// The language a span is shaped for (it picks `locl` forms).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Language {
    /// No language: the font's default forms.
    Unspecified,
    /// A BCP 47 tag such as `"tr"`, `"sr-Latn"`.
    Bcp47(String),
}

/// One OpenType feature setting.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FeatureRow {
    /// The feature tag, e.g. `"liga"`, `"smcp"`, `"ss01"`.
    pub tag: String,
    /// 0 off, 1 on, higher for features with alternates.
    pub value: u32,
}

/// One variable-font axis setting.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AxisRow {
    /// The axis tag, e.g. `"wght"`, `"wdth"`, `"opsz"`.
    pub tag: String,
    /// In the axis's own units; between the axis's minimum and maximum.
    pub value: f32,
}

/// A run of text in one style.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Span {
    /// At least one character.
    pub text: String,
    /// The `Resources::fonts` key of the font.
    pub font: String,
    /// Further `Resources::fonts` keys tried in order, per character, when
    /// `font` has no glyph for it. A character none covers is refused.
    pub fallback_fonts: Vec<String>,
    /// Em size in pixels; finite and above 0.
    pub size_px: f32,
    /// OpenType feature settings.
    pub features: Vec<FeatureRow>,
    /// Applied to `font` (which must have the axis) and to each fallback
    /// that has it.
    pub variations: Vec<AxisRow>,
    /// The language whose forms are used.
    pub language: Language,
    /// The script the run is shaped as.
    pub script: ScriptChoice,
    /// Pixels added after every cluster (finite; negative tightens).
    /// Disconnects joined scripts: leave 0 for Arabic and the like.
    pub letter_spacing: f32,
    /// Pixels added after every space and no-break space.
    pub word_spacing: f32,
}

/// Characters that break a line by themselves: they take no glyph; layout
/// reads the break from the text.
fn is_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

/// Format characters shaping handles without the font having a glyph.
fn is_format(c: char) -> bool {
    matches!(c as u32,
        0xAD | 0x34F | 0x61C | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064
        | 0x2066..=0x206F | 0xFE00..=0xFE0F | 0xFEFF | 0xE0100..=0xE01EF)
}

struct Run {
    start: usize,
    end: usize,
    span: usize,
    /// 0 is the span's `font`, then its fallbacks in order.
    cand: usize,
    level: u8,
    orientation: GlyphTurn,
    /// Set level in one em of its column.
    level_in_em: bool,
}

/// Shape `spans` (concatenated into one text) under `direction`.
/// Refusals name `spans[i].…`.
pub fn shape(
    spans: &[Span],
    direction: Direction,
    fonts: &HashMap<String, Arc<FontData>>,
) -> Result<GlyphsValue, PixlError> {
    if spans.is_empty() {
        return Err(PixlError::invalid("spans", "state at least one span"));
    }
    let mut text = String::new();
    let mut span_end = Vec::with_capacity(spans.len());
    let mut cands: Vec<Vec<(&str, &FontData)>> = Vec::with_capacity(spans.len());
    #[allow(clippy::type_complexity)]
    let mut variations: Vec<Vec<Vec<([u8; 4], f32)>>> = Vec::with_capacity(spans.len());
    for (i, s) in spans.iter().enumerate() {
        let f = |name: &str| format!("spans[{i}].{name}");
        if s.text.is_empty() {
            return Err(PixlError::invalid(
                &f("text"),
                "state at least one character",
            ));
        }
        if !s.size_px.is_finite() || s.size_px <= 0.0 {
            return Err(PixlError::invalid(
                &f("size_px"),
                "must be finite and above 0",
            ));
        }
        if !s.letter_spacing.is_finite() || !s.word_spacing.is_finite() {
            return Err(PixlError::invalid(
                &f("letter_spacing"),
                "spacings must be finite",
            ));
        }
        let keys = std::iter::once((&s.font, f("font"))).chain(
            s.fallback_fonts
                .iter()
                .enumerate()
                .map(|(j, k)| (k, f(&format!("fallback_fonts[{j}]")))),
        );
        let mut list = Vec::new();
        for (key, field) in keys {
            let d = fonts.get(key).ok_or_else(|| {
                PixlError::invalid(
                    &field,
                    format!("no font {key:?} in the request's resources"),
                )
            })?;
            list.push((key.as_str(), d.as_ref()));
        }
        // Each variation row must name an axis of the primary font and lie
        // inside it; a fallback takes the rows whose axis it has.
        let mut per_font: Vec<Vec<([u8; 4], f32)>> = vec![Vec::new(); list.len()];
        for (j, row) in s.variations.iter().enumerate() {
            let field = f(&format!("variations[{j}]"));
            let t = tag(&format!("{field}.tag"), &row.tag)?;
            if !row.value.is_finite() {
                return Err(PixlError::invalid(
                    &format!("{field}.value"),
                    "must be finite",
                ));
            }
            for (k, (key, d)) in list.iter().enumerate() {
                match d.axes().iter().find(|a| a.tag == t) {
                    Some(a) if (a.min..=a.max).contains(&row.value) => {
                        per_font[k].push((t, row.value))
                    }
                    Some(a) => {
                        return Err(PixlError::invalid(
                            &format!("{field}.value"),
                            format!(
                                "font {key:?} allows {}..={} on axis {:?}, got {}",
                                a.min, a.max, row.tag, row.value
                            ),
                        ));
                    }
                    None if k == 0 => {
                        return Err(PixlError::invalid(
                            &format!("{field}.tag"),
                            format!("font {key:?} has no axis {:?}", row.tag),
                        ));
                    }
                    None => {}
                }
            }
        }
        for (j, row) in s.features.iter().enumerate() {
            tag(&f(&format!("features[{j}].tag")), &row.tag)?;
        }
        if let ScriptChoice::Tag(t) = &s.script {
            script_of(&f("script"), t)?;
        }
        if let Language::Bcp47(l) = &s.language {
            rustybuzz::Language::from_str(l)
                .map_err(|_| PixlError::invalid(&f("language"), "state a BCP 47 tag"))?;
        }
        text.push_str(&s.text);
        span_end.push(text.len());
        cands.push(list);
        variations.push(per_font);
    }
    let span_of = |byte: usize| span_end.partition_point(|&e| e <= byte);

    // Paragraphs and levels (UAX #9).
    let (paragraphs, levels, flow) = match direction {
        Direction::TopToBottom {
            form: VerticalForm::Upright,
            ..
        } => (
            vec![Paragraph {
                text: 0..text.len(),
                rtl: false,
            }],
            vec![0u8; text.len()],
            Flow::Vertical,
        ),
        d => {
            let (base, flow) = match d {
                Direction::LeftToRight => (Some(unicode_bidi::Level::ltr()), Flow::Horizontal),
                Direction::RightToLeft => (Some(unicode_bidi::Level::rtl()), Flow::Horizontal),
                Direction::FromText => (None, Flow::Horizontal),
                Direction::TopToBottom { .. } => (Some(unicode_bidi::Level::ltr()), Flow::Vertical),
            };
            let info = unicode_bidi::BidiInfo::new(&text, base);
            (
                info.paragraphs
                    .iter()
                    .map(|p| Paragraph {
                        text: p.range.clone(),
                        rtl: p.level.is_rtl(),
                    })
                    .collect(),
                info.levels.iter().map(|l| l.number()).collect(),
                flow,
            )
        }
    };

    let (mixed, level) = match direction {
        Direction::TopToBottom { form, combine } => {
            (form == VerticalForm::Mixed, combined(&text, combine)?)
        }
        Direction::LeftToRight | Direction::RightToLeft | Direction::FromText => {
            (false, Vec::new())
        }
    };

    // Itemise: one run per (span, font choice, level, orientation), cut at
    // line breaks.
    let faces: HashMap<&str, rustybuzz::ttf_parser::Face<'_>> = cands
        .iter()
        .flatten()
        .map(|(k, d)| d.face().map(|f| (*k, f)))
        .collect::<Result<_, _>>()?;
    let mut runs: Vec<Run> = Vec::new();
    let mut last_cand = 0usize;
    let mut orientation = GlyphTurn::Upright;
    let mut cut = true;
    for (b, c) in text.char_indices() {
        if is_break(c) {
            (cut, last_cand) = (true, 0);
            continue;
        }
        let span = span_of(b);
        let list = &cands[span];
        let covers = |k: usize| faces[list[k].0].glyph_index(c).is_some();
        // A tab needs no glyph of its own: layout gives it its room.
        let cand = if is_format(c) || c == '\t' {
            last_cand.min(list.len() - 1)
        } else if covers(0) {
            0
        } else if last_cand < list.len() && covers(last_cand) {
            last_cand
        } else {
            (0..list.len()).find(|&k| covers(k)).ok_or_else(|| {
                PixlError::invalid(
                    &format!("spans[{span}].fallback_fonts"),
                    format!(
                        "no stated font has a glyph for {c:?} (U+{:04X}); add a font that does",
                        c as u32
                    ),
                )
            })?
        };
        last_cand = cand;
        // The run set level that holds it, if one does.
        let next = level.partition_point(|r| r.start <= b);
        let within = next > 0 && level[next - 1].contains(&b);
        cut |= within && level[next - 1].start == b;
        if within {
            orientation = GlyphTurn::Upright;
        } else if mixed {
            orientation = stands(c).unwrap_or(orientation);
        }
        let bidi = levels[b];
        let end = b + c.len_utf8();
        match runs.last_mut() {
            Some(r)
                if !cut
                    && r.span == span
                    && r.cand == cand
                    && r.level == bidi
                    && r.orientation == orientation
                    && r.level_in_em == within =>
            {
                r.end = end
            }
            _ => runs.push(Run {
                start: b,
                end,
                span,
                cand,
                level: bidi,
                orientation,
                level_in_em: within,
            }),
        }
        cut = false;
    }

    let mut styles: Vec<GlyphStyle> = Vec::new();
    let mut style_key: Vec<(usize, usize)> = Vec::new();
    let mut glyphs: Vec<Glyph> = Vec::new();
    for run in &runs {
        let s = &spans[run.span];
        let (key, data) = cands[run.span][run.cand];
        let vars = &variations[run.span][run.cand];
        let style = match style_key.iter().position(|k| *k == (run.span, run.cand)) {
            Some(i) => i,
            None => {
                let mut face = data.face()?;
                super::font::set_variations(&mut face, vars);
                let k = s.size_px / f32::from(data.units_per_em());
                styles.push(GlyphStyle {
                    font: key.to_string(),
                    size_px: s.size_px,
                    variations: vars.clone(),
                    ascent: f32::from(face.ascender()) * k,
                    descent: -f32::from(face.descender()) * k,
                    line_gap: f32::from(face.line_gap().max(0)) * k,
                    hyphen: ['\u{2010}', '-']
                        .into_iter()
                        .find_map(|c| face.glyph_index(c))
                        .map(|id| Hyphen {
                            glyph_id: id.0,
                            advance: f32::from(face.glyph_hor_advance(id).unwrap_or(0)) * k,
                        }),
                });
                style_key.push((run.span, run.cand));
                styles.len() - 1
            }
        };
        let scale = s.size_px / f32::from(data.units_per_em());
        let face = data.shaper(vars)?;
        let mut buf = rustybuzz::UnicodeBuffer::new();
        // Shaped as a space, byte for byte, so no font need map U+0009.
        buf.push_str(&text[run.start..run.end].replace('\t', " "));
        let vertical =
            flow == Flow::Vertical && run.orientation == GlyphTurn::Upright && !run.level_in_em;
        buf.set_direction(if vertical {
            rustybuzz::Direction::TopToBottom
        } else if run.level % 2 == 1 {
            rustybuzz::Direction::RightToLeft
        } else {
            rustybuzz::Direction::LeftToRight
        });
        match &s.script {
            ScriptChoice::FromText => buf.guess_segment_properties(),
            ScriptChoice::Tag(t) => buf.set_script(script_of("script", t)?),
        }
        if let Language::Bcp47(l) = &s.language
            && let Ok(l) = rustybuzz::Language::from_str(l)
        {
            buf.set_language(l);
        }
        let features: Vec<rustybuzz::Feature> = s
            .features
            .iter()
            .map(|r| {
                let t = tag("features", &r.tag)?;
                Ok(rustybuzz::Feature::new(
                    rustybuzz::ttf_parser::Tag::from_bytes(&t),
                    r.value,
                    ..,
                ))
            })
            .collect::<Result<_, PixlError>>()?;
        let out = rustybuzz::shape(&face, &features, buf);
        let (infos, pos) = (out.glyph_infos(), out.glyph_positions());
        let mut starts: Vec<u32> = infos.iter().map(|g| g.cluster).collect();
        starts.sort_unstable();
        starts.dedup();
        let cluster_end = |c: u32| {
            let i = starts.partition_point(|&x| x <= c);
            starts.get(i).map_or(run.end, |&n| run.start + n as usize)
        };
        let first = glyphs.len();
        for (g, p) in infos.iter().zip(pos) {
            let (advance, offset) = if vertical {
                (
                    -(p.y_advance as f32) * scale,
                    [p.x_offset as f32 * scale, -(p.y_offset as f32) * scale],
                )
            } else {
                (
                    p.x_advance as f32 * scale,
                    [p.x_offset as f32 * scale, -(p.y_offset as f32) * scale],
                )
            };
            let from = run.start + g.cluster as usize;
            glyphs.push(Glyph {
                glyph_id: g.glyph_id as u16,
                style,
                advance,
                offset,
                cluster: from..cluster_end(g.cluster),
                level: run.level,
                orientation: run.orientation,
            });
        }
        if run.level_in_em {
            set_level(&mut glyphs[first..], &mut styles, run.start..run.end);
        }
        // Visual (right-to-left) output is put back in logical order.
        else if !vertical && run.level % 2 == 1 {
            glyphs[first..].reverse();
        }
        // Spacing: after the last glyph of each cluster; after spaces.
        for i in first..glyphs.len() {
            let last_of_cluster = glyphs
                .get(i + 1)
                .is_none_or(|n| n.cluster != glyphs[i].cluster);
            let of = &text[glyphs[i].cluster.clone()];
            if last_of_cluster && !of.chars().all(is_format) {
                glyphs[i].advance += s.letter_spacing;
            }
            if matches!(&text[glyphs[i].cluster.clone()], " " | "\u{a0}") {
                glyphs[i].advance += s.word_spacing;
            }
        }
    }
    Ok(GlyphsValue {
        text,
        styles,
        flow,
        paragraphs,
        glyphs,
        stage: Stage::Shaped,
    })
}

/// Stand the `run` just shaped along the line in one em of a column: centred
/// on its axis and in its em, and smaller where it is wider than the em. One
/// cluster, whose last glyph takes the em, so no line breaks inside it.
fn set_level(glyphs: &mut [Glyph], styles: &mut Vec<GlyphStyle>, run: std::ops::Range<usize>) {
    let Some(style) = glyphs.first().map(|g| g.style) else {
        return;
    };
    let own = styles[style].clone();
    let wide: f32 = glyphs.iter().map(|g| g.advance).sum();
    let by = if wide > own.size_px {
        own.size_px / wide
    } else {
        1.0
    };
    let style = if by < 1.0 {
        styles.push(GlyphStyle {
            size_px: own.size_px * by,
            ascent: own.ascent * by,
            descent: own.descent * by,
            line_gap: own.line_gap * by,
            hyphen: None,
            ..own.clone()
        });
        styles.len() - 1
    } else {
        style
    };
    let baseline = (own.size_px + by * (own.ascent - own.descent)) / 2.0;
    let mut x = -by * wide / 2.0;
    for g in glyphs.iter_mut() {
        let advance = by * g.advance;
        g.offset = [x + by * g.offset[0], baseline + by * g.offset[1]];
        g.style = style;
        g.cluster = run.clone();
        g.advance = 0.0;
        x += advance;
    }
    if let Some(last) = glyphs.last_mut() {
        last.advance = own.size_px;
    }
}

fn script_of(field: &str, t: &str) -> Result<rustybuzz::Script, PixlError> {
    let bytes = tag(field, t)?;
    rustybuzz::Script::from_iso15924_tag(rustybuzz::ttf_parser::Tag::from_bytes(&bytes))
        .ok_or_else(|| PixlError::invalid(field, format!("{t:?} is not an ISO 15924 script tag")))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A date's day is set level; a year is too long, and one digit stands.
    #[test]
    fn short_runs_are_set_level() {
        let of = |text, combine| combined(text, combine).unwrap();
        let digits = Combine::Digits { at_most: 2 };
        assert_eq!(of("2026 12x3", digits), std::slice::from_ref(&(5..7)));
        let both = Combine::DigitsAndLetters { at_most: 3 };
        assert_eq!(of("2026 12x3 a1", both), std::slice::from_ref(&(10..12)));
        assert!(combined("1", Combine::Digits { at_most: 9 }).is_err());
    }

    /// Two glyphs 15 wide each in an em of 20: at two thirds of the size, from
    /// 10 left of the axis to 10 right, their middle in the em's.
    #[test]
    fn a_wide_run_shrinks_into_its_em() {
        let glyph = Glyph {
            glyph_id: 1,
            style: 0,
            advance: 15.0,
            offset: [0.0; 2],
            cluster: 0..1,
            level: 0,
            orientation: GlyphTurn::Upright,
        };
        let mut glyphs = [glyph.clone(), glyph];
        let mut styles = vec![GlyphStyle {
            font: String::new(),
            size_px: 20.0,
            variations: Vec::new(),
            ascent: 15.0,
            descent: 6.0,
            line_gap: 0.0,
            hyphen: None,
        }];
        set_level(&mut glyphs, &mut styles, 4..6);
        assert_eq!(glyphs[0].offset, [-10.0, 13.0]);
        assert_eq!(glyphs[1].offset, [0.0, 13.0]);
        assert_eq!(glyphs.map(|g| g.advance), [0.0, 20.0]);
        assert_eq!(styles[1].size_px, 20.0 * (20.0 / 30.0));
    }
}
