//! Layout: line breaking (UAX #14), bidirectional reordering (UAX #9, rule
//! L2 with L1 for trailing spaces), alignment, justification, tab stops,
//! frames (a point, a box, a chain of boxes, a path) and overflow.

use std::ops::Range;
use std::sync::OnceLock;

use super::{Flow, GlyphsValue, Stage};
use crate::error::PixlError;

/// Slack for float comparisons of widths, in pixels.
const EPS: f32 = 1e-3;

/// The last line of a justified paragraph is set like this.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LastLine {
    /// Flush to the paragraph's start edge.
    Start,
    /// Centred.
    Centre,
    /// Flush to the paragraph's end edge.
    End,
}

/// Where a line sits along the flow. `Start` and `End` are the paragraph's
/// own: the left edge of a left-to-right paragraph, the right edge of a
/// right-to-left one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Alignment {
    /// The paragraph's start edge.
    Start,
    /// Centred.
    Centre,
    /// The paragraph's end edge.
    End,
    /// Spaces inside every line but a paragraph's last are widened to fill
    /// the frame (a line with no inner space stays as set); the last line
    /// is set as `last_line`. Needs a box or chain frame.
    Justify {
        /// Where a paragraph's last line sits.
        last_line: LastLine,
        /// Which gaps widen.
        gaps: JustifyGaps,
    },
}

/// Which gaps of a justified line take the room it has left, in equal parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum JustifyGaps {
    /// Its spaces.
    Spaces,
    /// Its spaces, and the gap between any two characters of which one is Han,
    /// kana, bopomofo, or their punctuation and full-width forms: how Chinese
    /// and Japanese, which write no spaces, are set.
    SpacesAndCjk,
}

/// Where the lines stand in their box, across the way they stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum BlockAlign {
    /// From the top (vertical text: from the right).
    Start,
    /// Centred in the box.
    Centre,
    /// The last line at the bottom (vertical text: at the left).
    End,
}

/// Han, kana, bopomofo, their punctuation and full-width forms.
fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x2E80..=0x30FF | 0x3100..=0x312F | 0x31A0..=0x31FF | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xFF01..=0xFF60 | 0xFFE0..=0xFFE6
        | 0x20000..=0x3FFFD)
}

/// How tall a line is.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LineHeight {
    /// Ascent + descent + line gap of the tallest font on the line.
    FromFontMetrics,
    /// This many times the largest size on the line.
    Multiple(f32),
    /// Pixels.
    Pixels(f32),
}

/// What text that does not fit its frame does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Overflow {
    /// The layout is refused, naming the first text that does not fit.
    Refuse,
    /// The text that does not fit is dropped, silently.
    Clip,
    /// The text that does not fit is laid out past the frame (after the
    /// last box, beyond the path's ends, past a box's width) and listed in
    /// the metrics.
    Report,
}

/// A box's height.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum BoxHeight {
    /// Lines stack for as long as the text lasts.
    Unbounded,
    /// Pixels, above 0.
    Fixed(f32),
}

/// A rectangle text wraps in. Horizontal text wraps at `width` and stacks
/// down from `origin` (the top-left corner). Vertical text wraps at a
/// `Fixed` height and stacks columns leftward from the right edge
/// (`origin.x + width`); `width` then bounds the columns.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextBox {
    /// The top left corner, in pixels, y down.
    pub origin: [f32; 2],
    /// Pixels, above 0.
    pub width: f32,
    /// Fixed, or as tall as the text needs.
    pub height: BoxHeight,
}

/// Where lines are set (paths are separate: [`lay_out_on_path`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum FlowFrame {
    /// No wrapping; lines end only at line-break characters. `origin` is
    /// the top-left of the first line (vertical: the top-right).
    Point {
        origin: [f32; 2],
    },
    Box(TextBox),
    /// Boxes in order; text that fills one flows into the next.
    Chain(Vec<TextBox>),
}

/// Tab stops, measured from a line's start edge.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TabStops {
    /// Increasing stop positions, pixels.
    pub stops: Vec<f32>,
    /// After the last stop, a stop every `interval` pixels (above 0).
    pub interval: f32,
}

/// Everything layout is told besides the frame.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextLayoutSpec {
    pub align: Alignment,
    /// `Centre` and `End` need a box bounded that way.
    pub block_align: BlockAlign,
    pub line_height: LineHeight,
    /// Pixels before every paragraph but the first of a box.
    pub paragraph_spacing: f32,
    /// Pixels the first line of every paragraph starts in.
    pub first_line_indent: f32,
    pub tabs: TabStops,
    pub overflow: Overflow,
}

impl TextLayoutSpec {
    /// Refusals name the field relative to the spec.
    pub fn validate(&self) -> Result<(), PixlError> {
        let bad = |f: &str, d: &str| Err(PixlError::invalid(f, d));
        match self.line_height {
            LineHeight::Multiple(m) if !(m.is_finite() && m > 0.0) => {
                return bad("line_height", "Multiple must be finite and above 0");
            }
            LineHeight::Pixels(p) if !(p.is_finite() && p > 0.0) => {
                return bad("line_height", "Pixels must be finite and above 0");
            }
            _ => {}
        }
        if !self.paragraph_spacing.is_finite() || self.paragraph_spacing < 0.0 {
            return bad("paragraph_spacing", "must be finite and at least 0");
        }
        if !self.first_line_indent.is_finite() || self.first_line_indent < 0.0 {
            return bad("first_line_indent", "must be finite and at least 0");
        }
        if !(self.tabs.interval.is_finite() && self.tabs.interval > 0.0) {
            return bad("tabs.interval", "must be finite and above 0");
        }
        if self.tabs.stops.iter().any(|s| !s.is_finite() || *s <= 0.0)
            || self.tabs.stops.windows(2).any(|w| w[1] <= w[0])
        {
            return bad("tabs.stops", "must be finite, above 0 and increasing");
        }
        Ok(())
    }
}

/// Where a line's baseline is.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Baseline {
    /// A horizontal line at this `y`.
    Horizontal(f32),
    /// A vertical column axis at this `x`.
    Vertical(f32),
    /// Along the path.
    AlongPath,
}

/// One glyph put in place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlacedGlyph {
    /// Index into `GlyphsValue::glyphs`.
    pub glyph: usize,
    /// Where the outline's origin goes, pixels, `y` down.
    pub origin: [f32; 2],
    /// Radians clockwise (y down) about `origin`; 0 off a path.
    pub rotation_radians: f32,
}

/// One laid line (a column when vertical; the one run of a path).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LaidLine {
    /// Index of the box that holds it (0 for a point and a path).
    pub frame: usize,
    /// Bytes of the text on the line (line-break characters excluded
    /// when they end it). An empty line's is the empty range at its line
    /// break.
    pub text: Range<usize>,
    /// Entries of `Laid::placed`, visual order.
    pub placed: Range<usize>,
    /// `[x0, y0, x1, y1]`: the ink-box-free line box (visible advance by
    /// ascent + descent), pixels.
    pub bounds: [f32; 4],
    /// The line's baseline, or column axis.
    pub baseline: Baseline,
    /// Pixels above the baseline, positive.
    pub ascent: f32,
    /// Pixels below the baseline, positive.
    pub descent: f32,
    /// Visible advance (trailing spaces excluded), pixels.
    pub width: f32,
    /// The paragraph runs right to left.
    pub rtl: bool,
}

/// A layout: the lines, every placed glyph, and the text that did not fit.
#[derive(Debug, Clone, PartialEq)]
pub struct Laid {
    /// The lines, in order.
    pub lines: Vec<LaidLine>,
    /// Every placed glyph; lines index into it.
    pub placed: Vec<PlacedGlyph>,
    /// Text byte ranges that overflowed and, under `Report`, were laid out
    /// anyway (empty when nothing overflowed or when `Clip` dropped it).
    pub overflow: Vec<Range<usize>>,
    /// The contours each placed glyph owns, once the text animators have
    /// counted them (`outline::contour_counts`).
    pub(crate) contours: Counted,
}

/// A layout's counted contours: no part of what it says, so every two are
/// equal, and not taken over by a clone, whose glyphs may then be changed.
#[derive(Debug, Default)]
pub(crate) struct Counted(pub(crate) OnceLock<Box<[usize]>>);

impl Clone for Counted {
    fn clone(&self) -> Counted {
        Counted::default()
    }
}

impl PartialEq for Counted {
    fn eq(&self, _: &Counted) -> bool {
        true
    }
}

/// What a laid [`GlyphsValue`] says of itself, for callers (and the nodes
/// that size auto-layout) to read instead of guessing an advance.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TextMetricsReport {
    /// The laid lines, in order.
    pub lines: Vec<LaidLine>,
    /// Byte ranges of the text that did not fit.
    pub overflow: Vec<Range<usize>>,
    /// Union of the lines' bounds; `None` when no line was laid.
    pub bounds: Option<[f32; 4]>,
}

/// The metrics of a laid value; refused by `glyphs` when it is only shaped.
pub fn metrics(g: &GlyphsValue) -> Result<TextMetricsReport, PixlError> {
    let Stage::Laid(l) = &g.stage else {
        return Err(PixlError::invalid(
            "glyphs",
            "the glyphs are not laid out yet; connect a TextLayout",
        ));
    };
    let bounds = l.lines.iter().map(|x| x.bounds).reduce(|a, b| {
        [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]
    });
    Ok(TextMetricsReport {
        lines: l.lines.clone(),
        overflow: l.overflow.clone(),
        bounds,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Brk {
    Prohibited,
    Allowed,
    Mandatory,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Ink,
    Space,
    Tab,
    /// A soft hyphen: nothing, unless its line ends there.
    SoftHyphen,
}

struct Shaped<'a> {
    g: &'a GlyphsValue,
    brk: Vec<Brk>,
    mandatory: Vec<usize>,
    kind: Vec<Kind>,
    spec: &'a TextLayoutSpec,
}

impl<'a> Shaped<'a> {
    fn new(g: &'a GlyphsValue, spec: &'a TextLayoutSpec) -> Result<Shaped<'a>, PixlError> {
        spec.validate()?;
        if matches!(g.stage, Stage::Laid(_)) {
            return Err(PixlError::invalid(
                "glyphs",
                "already laid out; lay out shaped glyphs once",
            ));
        }
        let mut brk = vec![Brk::Prohibited; g.text.len() + 1];
        let mut mandatory = Vec::new();
        for (i, o) in unicode_linebreak::linebreaks(&g.text) {
            brk[i] = match o {
                unicode_linebreak::BreakOpportunity::Mandatory => {
                    mandatory.push(i);
                    Brk::Mandatory
                }
                unicode_linebreak::BreakOpportunity::Allowed => Brk::Allowed,
            };
        }
        let kind = g
            .glyphs
            .iter()
            .map(|gl| {
                let t = &g.text[gl.cluster.clone()];
                if t == "\t" {
                    Kind::Tab
                } else if t == "\u{ad}" {
                    Kind::SoftHyphen
                } else if t.chars().all(char::is_whitespace) {
                    Kind::Space
                } else {
                    Kind::Ink
                }
            })
            .collect();
        Ok(Shaped {
            g,
            brk,
            mandatory,
            kind,
            spec,
        })
    }

    /// Mandatory breaks in the text between glyph `i - 1` and glyph `i`
    /// (before the first glyph for `i == 0`; after the last for `i == n`).
    /// None inside a cluster.
    fn breaks_before(&self, i: usize) -> usize {
        if i > 0 && !self.starts_cluster(i) {
            return 0;
        }
        let lo = if i == 0 {
            0
        } else {
            self.g.glyphs[i - 1].cluster.end
        };
        let hi = self
            .g
            .glyphs
            .get(i)
            .map_or(self.g.text.len(), |x| x.cluster.start);
        self.mandatory.partition_point(|&p| p <= hi) - self.mandatory.partition_point(|&p| p <= lo)
    }

    /// Whether a new cluster starts at glyph `i` (or the glyphs end there).
    fn starts_cluster(&self, i: usize) -> bool {
        let glyphs = &self.g.glyphs;
        i == 0
            || glyphs
                .get(i)
                .is_none_or(|g| g.cluster != glyphs[i - 1].cluster)
    }

    fn rtl_of(&self, glyph: usize) -> bool {
        let at = self.g.glyphs[glyph].cluster.start;
        self.g
            .paragraphs
            .iter()
            .find(|p| p.text.contains(&at))
            .is_some_and(|p| p.rtl)
    }

    /// Advance of glyph `i` with the pen at `pen` (tab stops resolved).
    fn advance(&self, i: usize, pen: f32) -> f32 {
        match self.kind[i] {
            Kind::Tab => {
                let t = &self.spec.tabs;
                let next = t
                    .stops
                    .iter()
                    .copied()
                    .find(|s| *s > pen + EPS)
                    .unwrap_or_else(|| {
                        let last = t.stops.last().copied().unwrap_or(0.0);
                        let k = ((pen - last) / t.interval + EPS).floor() + 1.0;
                        last + k * t.interval
                    });
                next - pen
            }
            Kind::Ink | Kind::Space | Kind::SoftHyphen => self.g.glyphs[i].advance,
        }
    }

    /// The hyphen a line ending at glyph `end` shows: its glyph, standing for
    /// the soft hyphen it was broken at.
    fn hyphen(&self, start: usize, end: usize) -> Result<Option<super::Glyph>, PixlError> {
        let broken = end.checked_sub(1).filter(|i| *i >= start);
        let Some(at) = broken.filter(|i| self.kind[*i] == Kind::SoftHyphen) else {
            return Ok(None);
        };
        let soft = &self.g.glyphs[at];
        let style = &self.g.styles[soft.style];
        let hyphen = style.hyphen.ok_or_else(|| {
            PixlError::invalid(
                "glyphs",
                format!("font {:?} has no hyphen to break a word with", style.font),
            )
        })?;
        Ok(Some(super::Glyph {
            glyph_id: hyphen.glyph_id,
            advance: hyphen.advance,
            offset: [0.0; 2],
            ..soft.clone()
        }))
    }

    /// Whether the gap after glyph `i` may be widened to justify its line.
    fn widens(&self, i: usize, end: usize, gaps: JustifyGaps) -> bool {
        if self.kind[i] == Kind::Space {
            return true;
        }
        let next = i + 1;
        if gaps == JustifyGaps::Spaces || next >= end {
            return false;
        }
        let (a, b) = (&self.g.glyphs[i].cluster, &self.g.glyphs[next].cluster);
        let last = self.g.text[a.clone()].chars().next_back();
        let first = self.g.text[b.clone()].chars().next();
        self.kind[i] == Kind::Ink
            && self.kind[next] == Kind::Ink
            && a != b
            && (last.is_some_and(is_cjk) || first.is_some_and(is_cjk))
    }

    /// End of the line starting at glyph `start`: `(end, mandatory)`.
    fn break_line(&self, start: usize, limit: f32, indent: f32) -> (usize, bool) {
        let n = self.g.glyphs.len();
        let (mut pen, mut cand, mut overlong) = (indent, None, false);
        let mut i = start;
        // A cluster at a time: a line breaks before one, never inside.
        while i < n {
            if i > start {
                if self.breaks_before(i) > 0 {
                    return (i, true);
                }
                if self.brk[self.g.glyphs[i].cluster.start] == Brk::Allowed {
                    if overlong {
                        return (i, false);
                    }
                    // A soft hyphen needs room to be shown.
                    let before = &self.g.glyphs[i - 1];
                    let shown = match (self.kind[i - 1], self.g.styles[before.style].hyphen) {
                        (Kind::SoftHyphen, Some(h)) => h.advance,
                        (Kind::Ink | Kind::Space | Kind::Tab | Kind::SoftHyphen, _) => 0.0,
                    };
                    if pen + shown <= limit + EPS || self.kind[i - 1] != Kind::SoftHyphen {
                        cand = Some(i);
                    }
                }
            }
            let (mut end, mut w, mut ink) = (i, 0.0, false);
            while end < n && (end == i || !self.starts_cluster(end)) {
                w += self.advance(end, pen + w);
                ink |= self.kind[end] == Kind::Ink;
                end += 1;
            }
            if i > start && ink && pen + w > limit + EPS {
                match cand {
                    Some(c) => return (c, false),
                    None => overlong = true,
                }
            }
            pen += w;
            i = end;
        }
        (n, true)
    }

    /// `(ascent, descent, height, size)` for the glyphs `range`; a blank
    /// line (empty range) takes `near`'s style.
    fn line_box(&self, range: &Range<usize>, near: usize) -> (f32, f32, f32) {
        let styles = &self.g.styles;
        let pick = if range.is_empty() {
            near..near + 1
        } else {
            range.clone()
        };
        let mut m = (0f32, 0f32, 0f32, 0f32);
        for gl in &self.g.glyphs[pick] {
            let s = &styles[gl.style];
            m = (
                m.0.max(s.ascent),
                m.1.max(s.descent),
                m.2.max(s.line_gap),
                m.3.max(s.size_px),
            );
        }
        let h = match self.spec.line_height {
            LineHeight::FromFontMetrics => m.0 + m.1 + m.2,
            LineHeight::Multiple(k) => k * m.3,
            LineHeight::Pixels(p) => p,
        };
        (m.0, m.1, h)
    }
}

/// UAX #9 L2: the visual order of logical indices with these levels.
fn visual_order(levels: &[u8]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..levels.len()).collect();
    let Some(&top) = levels.iter().max() else {
        return order;
    };
    let low_odd = levels.iter().copied().filter(|l| l % 2 == 1).min();
    let Some(low_odd) = low_odd else {
        return order;
    };
    for lvl in (low_odd..=top).rev() {
        let mut i = 0;
        while i < order.len() {
            if levels[order[i]] >= lvl {
                let mut j = i;
                while j < order.len() && levels[order[j]] >= lvl {
                    j += 1;
                }
                order[i..j].reverse();
                i = j;
            } else {
                i += 1;
            }
        }
    }
    order
}

struct Axes {
    vertical: bool,
    /// Box origin and extents (`width`, then the inline limit).
    boxx: TextBox,
    /// Point frames have no limit.
    point: bool,
}

impl Axes {
    fn inline_limit(&self) -> f32 {
        match (self.point, self.vertical, self.boxx.height) {
            (true, _, _) => f32::INFINITY,
            (false, false, _) => self.boxx.width,
            (false, true, BoxHeight::Fixed(h)) => h,
            (false, true, BoxHeight::Unbounded) => f32::INFINITY,
        }
    }
    fn block_limit(&self) -> f32 {
        match (self.point, self.vertical, self.boxx.height) {
            (true, _, _) => f32::INFINITY,
            (false, false, BoxHeight::Fixed(h)) => h,
            (false, false, BoxHeight::Unbounded) => f32::INFINITY,
            (false, true, _) => self.boxx.width,
        }
    }
    /// Physical position of inline offset `x` at block offset `b` (the
    /// line's axis for a column).
    fn to_xy(&self, x: f32, b: f32) -> [f32; 2] {
        let o = self.boxx.origin;
        if self.vertical {
            let right = if self.point {
                o[0]
            } else {
                o[0] + self.boxx.width
            };
            [right - b, o[1] + x]
        } else {
            [o[0] + x, o[1] + b]
        }
    }
}

/// Lay shaped glyphs out in `frame`. A line broken at a soft hyphen (U+00AD)
/// ends with the font's hyphen, a glyph added past the shaped ones. Refused by
/// `frame.…`, `align`, `block_align`, `overflow` and the spec's fields; a glyph value already laid is refused
/// by `glyphs`.
pub fn lay_out_flow(
    g: &GlyphsValue,
    frame: &FlowFrame,
    spec: &TextLayoutSpec,
) -> Result<GlyphsValue, PixlError> {
    let s = Shaped::new(g, spec)?;
    let vertical = g.flow == Flow::Vertical;
    let boxes: Vec<Axes> = match frame {
        FlowFrame::Point { origin } => {
            if !origin.iter().all(|v| v.is_finite()) {
                return Err(PixlError::invalid("frame.origin", "must be finite"));
            }
            if matches!(spec.align, Alignment::Justify { .. }) {
                return Err(PixlError::invalid(
                    "align",
                    "a point frame has no width to justify to; use a box",
                ));
            }
            vec![Axes {
                vertical,
                boxx: TextBox {
                    origin: *origin,
                    width: 0.0,
                    height: BoxHeight::Unbounded,
                },
                point: true,
            }]
        }
        FlowFrame::Box(b) => vec![Axes {
            vertical,
            boxx: *b,
            point: false,
        }],
        FlowFrame::Chain(v) => {
            if v.is_empty() {
                return Err(PixlError::invalid(
                    "frame",
                    "a chain needs at least one box",
                ));
            }
            v.iter()
                .map(|b| Axes {
                    vertical,
                    boxx: *b,
                    point: false,
                })
                .collect()
        }
    };
    for (i, a) in boxes.iter().enumerate() {
        let b = &a.boxx;
        let f = format!("frame.boxes[{i}]");
        if !b.origin.iter().all(|v| v.is_finite()) {
            return Err(PixlError::invalid(&format!("{f}.origin"), "must be finite"));
        }
        if !a.point && (!b.width.is_finite() || b.width <= 0.0) {
            return Err(PixlError::invalid(
                &format!("{f}.width"),
                "must be finite and above 0",
            ));
        }
        match b.height {
            BoxHeight::Fixed(h) if !(h.is_finite() && h > 0.0) => {
                return Err(PixlError::invalid(
                    &format!("{f}.height"),
                    "Fixed must be finite and above 0",
                ));
            }
            BoxHeight::Unbounded if vertical && !a.point => {
                return Err(PixlError::invalid(
                    &format!("{f}.height"),
                    "vertical text wraps against a Fixed height",
                ));
            }
            _ => {}
        }
        if spec.block_align != BlockAlign::Start && !a.block_limit().is_finite() {
            return Err(PixlError::invalid(
                "block_align",
                "placing the lines needs a box bounded across them",
            ));
        }
        if matches!(spec.align, Alignment::Justify { .. }) && !a.inline_limit().is_finite() {
            return Err(PixlError::invalid(
                "align",
                "justifying needs a bounded line length",
            ));
        }
    }

    let n = g.glyphs.len();
    let mut placed: Vec<PlacedGlyph> = Vec::new();
    let mut lines: Vec<LaidLine> = Vec::new();
    let mut overflow: Vec<Range<usize>> = Vec::new();
    let mut cursor = 0usize;
    let mut k = 0usize;
    let mut block = 0.0f32;
    let mut first_in_box = true;
    if n == 0 {
        return Err(PixlError::invalid(
            "glyphs",
            "no glyph to lay out: the text holds only line breaks",
        ));
    }
    let mut pending_blank = s.breaks_before(0);
    let mut para_start = true;
    let mut overflowing = false;
    let mut adv = vec![0f32; n];
    // The hyphens lines end with: glyphs past the `n` that were shaped.
    let mut hyphens: Vec<super::Glyph> = Vec::new();
    // How far each box is filled across its lines.
    let mut filled = vec![0f32; boxes.len()];
    while cursor < n || pending_blank > 0 {
        let ax = &boxes[k.min(boxes.len() - 1)];
        let limit = ax.inline_limit();
        let indent = if para_start {
            spec.first_line_indent
        } else {
            0.0
        };
        let (end, mandatory) = if pending_blank > 0 {
            (cursor, true)
        } else {
            s.break_line(cursor, limit, indent)
        };
        let range = cursor..end;
        let (asc, desc, h) = s.line_box(&range, cursor.min(n.saturating_sub(1)));
        let spacing = if first_in_box || !para_start {
            0.0
        } else {
            spec.paragraph_spacing
        };
        let fits = block + spacing + h <= ax.block_limit() + EPS;
        if !fits && !overflowing {
            if k + 1 < boxes.len() {
                k += 1;
                block = 0.0;
                first_in_box = true;
                continue;
            }
            let from =
                s.g.glyphs
                    .get(cursor)
                    .map_or(s.g.text.len(), |x| x.cluster.start);
            match spec.overflow {
                Overflow::Refuse => return Err(overflow_error(&s, from..s.g.text.len())),
                Overflow::Clip => break,
                Overflow::Report => {
                    overflow.push(from..s.g.text.len());
                    overflowing = true;
                }
            }
        }
        let top = block + spacing;
        // Visible glyphs: drop trailing spaces (L1 hangs them).
        let mut vis_end = end;
        while vis_end > cursor && s.kind[vis_end - 1] != Kind::Ink {
            vis_end -= 1;
        }
        let rtl = if cursor < n { s.rtl_of(cursor) } else { false };
        let para_end = mandatory;
        let mut pen = indent;
        for (i, a) in adv.iter_mut().enumerate().take(end).skip(cursor) {
            *a = s.advance(i, pen);
            pen += *a;
        }
        let hyphen = if mandatory {
            None
        } else {
            s.hyphen(cursor, end)?
        };
        let shown: Vec<usize> = (cursor..vis_end)
            .chain(hyphen.is_some().then_some(n + hyphens.len()))
            .collect();
        if let Some(h) = hyphen {
            adv.push(h.advance);
            hyphens.push(h);
        }
        let mut cw: f32 = shown.iter().map(|i| adv[*i]).sum();
        if let (Alignment::Justify { gaps, .. }, false) = (spec.align, para_end) {
            let inner: Vec<usize> = (cursor..vis_end)
                .filter(|&i| s.widens(i, vis_end, gaps))
                .collect();
            let room = limit - indent - cw;
            if !inner.is_empty() && room > 0.0 {
                let share = room / inner.len() as f32;
                for i in inner {
                    adv[i] += share;
                }
                cw = limit - indent;
            }
        }
        let how = match spec.align {
            Alignment::Justify { last_line, .. } if para_end => match last_line {
                LastLine::Start => Alignment::Start,
                LastLine::Centre => Alignment::Centre,
                LastLine::End => Alignment::End,
            },
            Alignment::Justify { .. } => Alignment::Start,
            a => a,
        };
        let avail = if ax.point { 0.0 } else { limit };
        let lead = match how {
            Alignment::Start | Alignment::Justify { .. } => indent,
            Alignment::End => avail - cw,
            Alignment::Centre => (avail - cw) / 2.0,
        };
        let left = if rtl { avail - lead - cw } else { lead };
        // Visual order of the visible glyphs.
        let glyph = |i: usize| g.glyphs.get(i).unwrap_or_else(|| &hyphens[i - n]);
        let levels: Vec<u8> = shown.iter().map(|i| glyph(*i).level).collect();
        let order = visual_order(&levels);
        let axis = top
            + if vertical {
                h / 2.0
            } else {
                (h - (asc + desc)) / 2.0 + asc
            };
        let first_placed = placed.len();
        let too_wide = !ax.point && indent + cw > limit + EPS;
        let mut x = left;
        for o in order {
            let i = shown[o];
            let gl = glyph(i);
            let inked = s.kind.get(i).is_none_or(|k| *k == Kind::Ink);
            let off_frame = too_wide && inked && (x < -EPS || x + adv[i] > avail + EPS);
            if off_frame {
                match spec.overflow {
                    Overflow::Clip => {
                        x += adv[i];
                        continue;
                    }
                    Overflow::Refuse => {
                        return Err(overflow_error(&s, gl.cluster.clone()));
                    }
                    Overflow::Report => {
                        let r = gl.cluster.clone();
                        match overflow.last_mut() {
                            Some(l) if l.end == r.start => l.end = r.end,
                            _ => overflow.push(r),
                        }
                    }
                }
            }
            // A tab is room, not a glyph.
            if s.kind.get(i) == Some(&Kind::Tab) {
                x += adv[i];
                continue;
            }
            let p = ax.to_xy(x, axis);
            let [ox, oy] = gl.offset;
            placed.push(match gl.orientation {
                super::GlyphTurn::Upright => PlacedGlyph {
                    glyph: i,
                    origin: [p[0] + ox, p[1] + oy],
                    rotation_radians: 0.0,
                },
                // Its middle, half-way between ascent and descent, on the
                // column's axis.
                super::GlyphTurn::Sideways => {
                    let style = &g.styles[gl.style];
                    let middle = (style.ascent - style.descent) / 2.0;
                    PlacedGlyph {
                        glyph: i,
                        origin: [p[0] - middle - oy, p[1] + ox],
                        rotation_radians: std::f32::consts::FRAC_PI_2,
                    }
                }
            });
            x += adv[i];
        }
        let ahead =
            s.g.glyphs
                .get(cursor)
                .map_or(s.g.text.len(), |x| x.cluster.start);
        // An empty line begins at its own break, which is after the one before
        // it; the glyph ahead of it is the next line's.
        let text_start = if pending_blank > 0 {
            let own = s.mandatory.partition_point(|&p| p <= ahead) - pending_blank;
            own.checked_sub(1).map_or(0, |i| s.mandatory[i])
        } else {
            ahead
        };
        let text_end = if vis_end > cursor {
            s.g.glyphs[vis_end - 1].cluster.end
        } else {
            text_start
        };
        let (p0, p1) = if vertical {
            (ax.to_xy(left, top + h), ax.to_xy(left + cw, top))
        } else {
            (ax.to_xy(left, top), ax.to_xy(left + cw, top + h))
        };
        lines.push(LaidLine {
            frame: k,
            text: text_start..text_end,
            placed: first_placed..placed.len(),
            bounds: [
                p0[0].min(p1[0]),
                p0[1].min(p1[1]),
                p0[0].max(p1[0]),
                p0[1].max(p1[1]),
            ],
            baseline: if vertical {
                Baseline::Vertical(ax.to_xy(0.0, axis)[0])
            } else {
                Baseline::Horizontal(ax.to_xy(0.0, axis)[1])
            },
            ascent: asc,
            descent: desc,
            width: cw,
            rtl,
        });
        block = top + h;
        filled[k] = block;
        first_in_box = false;
        if pending_blank > 0 {
            pending_blank -= 1;
            para_start = true;
        } else if mandatory && end < n {
            pending_blank = s.breaks_before(end).saturating_sub(1);
            para_start = true;
        } else {
            para_start = false;
        }
        cursor = end;
        if mandatory && end >= n {
            break;
        }
    }
    let part = match spec.block_align {
        BlockAlign::Start => 0.0,
        BlockAlign::Centre => 0.5,
        BlockAlign::End => 1.0,
    };
    for line in &mut lines {
        // Lines that overflow their box stay where they start.
        let room = (boxes[line.frame].block_limit() - filled[line.frame]).max(0.0);
        if part == 0.0 || room == 0.0 {
            continue;
        }
        let axis = usize::from(!vertical);
        let by = if vertical { -room * part } else { room * part };
        line.bounds[axis] += by;
        line.bounds[axis + 2] += by;
        line.baseline = match line.baseline {
            Baseline::Horizontal(y) => Baseline::Horizontal(y + by),
            Baseline::Vertical(x) => Baseline::Vertical(x + by),
            Baseline::AlongPath => Baseline::AlongPath,
        };
        for p in &mut placed[line.placed.clone()] {
            p.origin[axis] += by;
        }
    }
    let mut out = g.clone();
    out.glyphs.extend(hyphens);
    out.stage = Stage::Laid(Laid {
        lines,
        placed,
        overflow,
        contours: Counted::default(),
    });
    Ok(out)
}

fn overflow_error(s: &Shaped, r: Range<usize>) -> PixlError {
    let t: String = s.g.text[r.clone()].chars().take(24).collect();
    PixlError::invalid(
        "overflow",
        format!(
            "text from byte {} ({t:?}) does not fit its frame; enlarge the frame, shorten the text, or state Clip or Report",
            r.start
        ),
    )
}

/// A polyline text runs along: points in order, at least two, consecutive
/// points distinct is not required (zero-length segments are skipped).
pub struct Polyline {
    pub points: Vec<[f64; 2]>,
}

impl Polyline {
    fn length(&self) -> f64 {
        self.points.windows(2).map(|w| dist(w[0], w[1])).sum()
    }

    /// Position and unit tangent at arc length `s` (extrapolated along the
    /// end tangents outside `0..=length`).
    fn at(&self, s: f64) -> ([f64; 2], [f64; 2]) {
        let segs = || self.points.windows(2).filter(|w| dist(w[0], w[1]) > 0.0);
        let first = segs().next().map_or([1.0, 0.0], |w| unit(w[0], w[1]));
        let Some(lastw) = segs().next_back() else {
            return (self.points[0], first);
        };
        if s <= 0.0 {
            return (
                [
                    self.points[0][0] + first[0] * s,
                    self.points[0][1] + first[1] * s,
                ],
                first,
            );
        }
        let mut acc = 0.0;
        for w in segs() {
            let l = dist(w[0], w[1]);
            if s <= acc + l {
                let t = (s - acc) / l;
                return (
                    [
                        w[0][0] + t * (w[1][0] - w[0][0]),
                        w[0][1] + t * (w[1][1] - w[0][1]),
                    ],
                    unit(w[0], w[1]),
                );
            }
            acc += l;
        }
        let u = unit(lastw[0], lastw[1]);
        let e = lastw[1];
        let over = s - acc;
        ([e[0] + u[0] * over, e[1] + u[1] * over], u)
    }
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
}

fn unit(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = dist(a, b);
    [(b[0] - a[0]) / d, (b[1] - a[1]) / d]
}

/// Lay one line of shaped glyphs along `path`. `start_offset` is where
/// the line's start (Start), middle (Centre) or end (End) sits, in pixels
/// of arc length, the start and end being the paragraph's own (a
/// right-to-left line starts at its right); each glyph is centred by its advance on the path and
/// turned by the tangent there. Line-break characters, vertical text and
/// `Justify` are refused (a path has no lines to break); glyphs off the path's
/// ends are overflow.
pub fn lay_out_on_path(
    g: &GlyphsValue,
    path: &Polyline,
    start_offset: f32,
    spec: &TextLayoutSpec,
) -> Result<GlyphsValue, PixlError> {
    let s = Shaped::new(g, spec)?;
    if g.flow == Flow::Vertical {
        return Err(PixlError::invalid(
            "frame",
            "vertical text cannot run along a path",
        ));
    }
    if matches!(spec.align, Alignment::Justify { .. }) {
        return Err(PixlError::invalid(
            "align",
            "a path line cannot be justified",
        ));
    }
    if spec.block_align != BlockAlign::Start {
        return Err(PixlError::invalid(
            "block_align",
            "a path has no box to stand in",
        ));
    }
    if !start_offset.is_finite() {
        return Err(PixlError::invalid("frame.start_offset", "must be finite"));
    }
    if path.points.len() < 2 || path.length() <= 0.0 {
        return Err(PixlError::invalid("path", "needs a path with length"));
    }
    let n = g.glyphs.len();
    if (0..n).any(|i| s.breaks_before(i) > 0) {
        return Err(PixlError::invalid(
            "text",
            "a path has no lines to break; remove the line-break characters",
        ));
    }
    let mut vis_end = n;
    while vis_end > 0 && s.kind[vis_end - 1] != Kind::Ink {
        vis_end -= 1;
    }
    let mut adv = vec![0f32; n];
    let mut pen = 0.0f32;
    for (i, a) in adv.iter_mut().enumerate() {
        *a = s.advance(i, pen);
        pen += *a;
    }
    let cw: f32 = adv[..vis_end].iter().sum();
    let rtl = n > 0 && s.rtl_of(0);
    // `Start` and `End` are the paragraph's own edges.
    let shift = match (spec.align, rtl) {
        (Alignment::Start | Alignment::Justify { .. }, false) | (Alignment::End, true) => 0.0,
        (Alignment::Centre, _) => -cw / 2.0,
        (Alignment::End, false) | (Alignment::Start | Alignment::Justify { .. }, true) => -cw,
    };
    let levels: Vec<u8> = g.glyphs[..vis_end].iter().map(|x| x.level).collect();
    let total = path.length();
    let mut placed = Vec::new();
    let mut overflow: Vec<Range<usize>> = Vec::new();
    let mut s_pos = f64::from(start_offset + shift);
    let (mut asc, mut desc) = (0f32, 0f32);
    for o in visual_order(&levels) {
        let gl = &g.glyphs[o];
        let st = &g.styles[gl.style];
        asc = asc.max(st.ascent);
        desc = desc.max(st.descent);
        let half = f64::from(adv[o]) / 2.0;
        let mid = s_pos + half;
        s_pos += f64::from(adv[o]);
        if s.kind[o] == Kind::Tab {
            continue;
        }
        if !(0.0..=total).contains(&mid) {
            match spec.overflow {
                Overflow::Clip => continue,
                Overflow::Refuse => return Err(overflow_error(&s, gl.cluster.clone())),
                Overflow::Report => match overflow.last_mut() {
                    Some(l) if l.end == gl.cluster.start => l.end = gl.cluster.end,
                    _ => overflow.push(gl.cluster.clone()),
                },
            }
        }
        let (p, t) = path.at(mid);
        let (c, sn) = (t[0] as f32, t[1] as f32);
        let o_ = [
            gl.offset[0] * c - gl.offset[1] * sn,
            gl.offset[0] * sn + gl.offset[1] * c,
        ];
        placed.push(PlacedGlyph {
            glyph: o,
            origin: [
                p[0] as f32 - c * half as f32 + o_[0],
                p[1] as f32 - sn * half as f32 + o_[1],
            ],
            rotation_radians: sn.atan2(c),
        });
    }
    let mut lines = Vec::new();
    if !placed.is_empty() {
        let xs = placed.iter().map(|p| p.origin[0]);
        let ys = placed.iter().map(|p| p.origin[1]);
        let (x0, x1) = xs.fold((f32::MAX, f32::MIN), |a, v| (a.0.min(v), a.1.max(v)));
        let (y0, y1) = ys.fold((f32::MAX, f32::MIN), |a, v| (a.0.min(v), a.1.max(v)));
        lines.push(LaidLine {
            frame: 0,
            text: g.glyphs[0].cluster.start..g.glyphs[vis_end.saturating_sub(1)].cluster.end,
            placed: 0..placed.len(),
            bounds: [x0 - desc.max(asc), y0 - asc, x1 + desc.max(asc), y1 + desc],
            baseline: Baseline::AlongPath,
            ascent: asc,
            descent: desc,
            width: cw,
            rtl,
        });
    }
    let mut out = g.clone();
    out.stage = Stage::Laid(Laid {
        lines,
        placed,
        overflow,
        contours: Counted::default(),
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::{Glyph, GlyphStyle, GlyphTurn, Hyphen, Paragraph};
    use super::*;

    /// `text` shaped by a font whose every character is 10 pixels wide, a
    /// soft hyphen nothing and its hyphen 6.
    fn shaped(text: &str, flow: Flow, orientation: GlyphTurn) -> GlyphsValue {
        let glyphs = text.char_indices().map(|(at, c)| Glyph {
            glyph_id: 1,
            style: 0,
            advance: if c == '\u{ad}' { 0.0 } else { 10.0 },
            offset: [0.0; 2],
            cluster: at..at + c.len_utf8(),
            level: 0,
            orientation,
        });
        GlyphsValue {
            text: text.into(),
            styles: vec![GlyphStyle {
                font: "made".into(),
                size_px: 10.0,
                variations: Vec::new(),
                ascent: 8.0,
                descent: 2.0,
                line_gap: 0.0,
                hyphen: Some(Hyphen {
                    glyph_id: 9,
                    advance: 6.0,
                }),
            }],
            flow,
            paragraphs: vec![Paragraph {
                text: 0..text.len(),
                rtl: false,
            }],
            glyphs: glyphs.collect(),
            stage: Stage::Shaped,
        }
    }

    fn spec(align: Alignment, block_align: BlockAlign) -> TextLayoutSpec {
        TextLayoutSpec {
            align,
            block_align,
            line_height: LineHeight::Pixels(20.0),
            paragraph_spacing: 0.0,
            first_line_indent: 0.0,
            tabs: TabStops {
                stops: Vec::new(),
                interval: 40.0,
            },
            overflow: Overflow::Refuse,
        }
    }

    /// Every line's glyph ids and origins.
    fn lines(g: &GlyphsValue) -> Vec<Vec<(u16, [f32; 2])>> {
        let Stage::Laid(laid) = &g.stage else {
            panic!("not laid out");
        };
        let of = |p: &PlacedGlyph| (g.glyphs[p.glyph].glyph_id, p.origin);
        laid.lines
            .iter()
            .map(|l| laid.placed[l.placed.clone()].iter().map(of).collect())
            .collect()
    }

    fn boxed(width: f32) -> FlowFrame {
        FlowFrame::Box(TextBox {
            origin: [0.0; 2],
            width,
            height: BoxHeight::Fixed(100.0),
        })
    }

    #[test]
    fn a_word_breaks_at_a_soft_hyphen_and_shows_it() {
        let g = shaped("abc\u{ad}def", Flow::Horizontal, GlyphTurn::Upright);
        let start = spec(Alignment::Start, BlockAlign::Start);
        let laid = lay_out_flow(&g, &boxed(36.0), &start).unwrap();
        let first = &lines(&laid)[0];
        assert_eq!(first.len(), 4);
        assert_eq!(first[3], (9, [30.0, 13.0]));
        // No room for the hyphen: the word stays whole, and is too wide.
        assert!(lay_out_flow(&g, &boxed(35.0), &start).is_err());
        // Room for the word: no hyphen is shown.
        let wide = lay_out_flow(&g, &boxed(60.0), &start).unwrap();
        assert!(lines(&wide)[0].iter().all(|(id, _)| *id == 1));
    }

    #[test]
    fn han_is_justified_between_its_characters() {
        let g = shaped("漢字漢字漢", Flow::Horizontal, GlyphTurn::Upright);
        let justify = Alignment::Justify {
            last_line: LastLine::Start,
            gaps: JustifyGaps::SpacesAndCjk,
        };
        let laid = lay_out_flow(&g, &boxed(46.0), &spec(justify, BlockAlign::Start)).unwrap();
        let xs: Vec<f32> = lines(&laid)[0].iter().map(|(_, p)| p[0]).collect();
        assert_eq!(xs, [0.0, 12.0, 24.0, 36.0]);
    }

    #[test]
    fn a_line_stands_at_the_end_of_its_box() {
        let g = shaped("ab", Flow::Horizontal, GlyphTurn::Upright);
        let laid = lay_out_flow(&g, &boxed(50.0), &spec(Alignment::Start, BlockAlign::End));
        assert_eq!(lines(&laid.unwrap())[0][0].1, [0.0, 93.0]);
    }

    #[test]
    fn sideways_glyphs_centre_on_their_column() {
        let g = shaped("ab", Flow::Vertical, GlyphTurn::Sideways);
        let point = FlowFrame::Point {
            origin: [50.0, 0.0],
        };
        let laid = lay_out_flow(&g, &point, &spec(Alignment::Start, BlockAlign::Start)).unwrap();
        assert_eq!(lines(&laid)[0], [(1, [37.0, 0.0]), (1, [37.0, 10.0])]);
    }
}
