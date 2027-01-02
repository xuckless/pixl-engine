//! A TrueType or CFF font made in memory with known advances and outlines,
//! and the value tests of shaping, layout, outlines and the work budget that
//! read it. Every expected number is the font's own, in closed form: 1000
//! units to the em, set at 10 pixels, so a unit is a hundredth of a pixel.

use std::collections::HashMap;
use std::sync::Arc;

use super::layout::{
    Alignment, BlockAlign, BoxHeight, FlowFrame, LineHeight, Overflow, Polyline, TabStops, TextBox,
    TextLayoutSpec, lay_out_flow, lay_out_on_path,
};
use super::outline::placed_paths;
use super::shape::{Combine, Direction, Language, ScriptChoice, Span, VerticalForm, shape};
use super::{FontData, FontFormat, GlyphsValue, Stage};
use crate::cancel::Cancel;

fn words(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_be_bytes()).collect()
}

fn longs(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_be_bytes()).collect()
}

/// An sfnt of `tables`.
fn sfnt(version: u32, mut tables: Vec<(&[u8; 4], Vec<u8>)>) -> Vec<u8> {
    tables.sort_by_key(|t| *t.0);
    let mut out = longs(&[version]);
    out.extend(words(&[tables.len() as u16, 0, 0, 0]));
    let mut at = 12 + 16 * tables.len();
    let mut body = Vec::new();
    for (tag, data) in &tables {
        out.extend_from_slice(*tag);
        out.extend(longs(&[0, at as u32, data.len() as u32]));
        body.extend_from_slice(data);
        body.resize(body.len().next_multiple_of(4), 0);
        at = 12 + 16 * tables.len() + body.len();
    }
    out.extend(body);
    out
}

/// `(x, y, on the curve)`, one contour; or `(glyph, dx, dy)` components.
#[derive(Clone)]
enum Shape {
    Empty,
    Contour(Vec<(i16, i16, bool)>),
    Parts(Vec<(u16, i16, i16)>),
}

fn glyf_entry(shape: &Shape) -> Vec<u8> {
    match shape {
        Shape::Empty => Vec::new(),
        Shape::Contour(points) => {
            let mut g = words(&[1, 0, 0, 1000, 1000, points.len() as u16 - 1, 0]);
            g.extend(points.iter().map(|p| u8::from(p.2)));
            for axis in [0, 1] {
                let mut last = 0;
                for p in points {
                    let v = [p.0, p.1][axis];
                    g.extend((v - last).to_be_bytes());
                    last = v;
                }
            }
            g.resize(g.len().next_multiple_of(2), 0);
            g
        }
        Shape::Parts(parts) => {
            let mut g = words(&[u16::MAX, 0, 0, 1000, 1000]);
            for (i, (glyph, dx, dy)) in parts.iter().enumerate() {
                let more = if i + 1 < parts.len() { 0x20 } else { 0 };
                g.extend(words(&[0x0003 | more, *glyph, *dx as u16, *dy as u16]));
            }
            g
        }
    }
}

/// The tables every font here needs, for glyphs of `advances` mapping
/// `chars`.
fn common(advances: &[u16], chars: &[(char, u16)]) -> Vec<(&'static [u8; 4], Vec<u8>)> {
    let mut head = vec![0u8; 54];
    head[..4].copy_from_slice(&longs(&[0x0001_0000]));
    head[18..20].copy_from_slice(&words(&[1000]));
    head[50..52].copy_from_slice(&words(&[1]));
    let mut hhea = longs(&[0x0001_0000]);
    hhea.extend(words(&[800, -200i16 as u16, 0]));
    hhea.resize(34, 0);
    hhea.extend(words(&[advances.len() as u16]));
    let hmtx = words(&advances.iter().flat_map(|a| [*a, 0]).collect::<Vec<_>>());
    let mut maxp = longs(&[0x0000_5000]);
    maxp.extend(words(&[advances.len() as u16]));
    let mut chars = chars.to_vec();
    chars.sort_unstable();
    let mut cmap = words(&[0, 1, 3, 10]);
    cmap.extend(longs(&[12]));
    cmap.extend(words(&[12, 0]));
    cmap.extend(longs(&[
        16 + 12 * chars.len() as u32,
        0,
        chars.len() as u32,
    ]));
    for (c, g) in chars {
        cmap.extend(longs(&[c.into(), c.into(), g.into()]));
    }
    vec![
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"maxp", maxp),
        (b"cmap", cmap),
    ]
}

fn truetype(
    glyphs: &[(u16, Shape)],
    chars: &[(char, u16)],
    extra: Vec<(&'static [u8; 4], Vec<u8>)>,
) -> Vec<u8> {
    let advances: Vec<u16> = glyphs.iter().map(|g| g.0).collect();
    let mut tables = common(&advances, chars);
    let (mut glyf, mut loca) = (Vec::new(), vec![0u32]);
    for (_, shape) in glyphs {
        glyf.extend(glyf_entry(shape));
        loca.push(glyf.len() as u32);
    }
    tables.push((b"glyf", glyf));
    tables.push((b"loca", longs(&loca)));
    tables.extend(extra);
    sfnt(0x0001_0000, tables)
}

/// A square from (100, 0) to (400, 500).
fn square() -> Shape {
    Shape::Contour(vec![
        (100, 0, true),
        (100, 500, true),
        (400, 500, true),
        (400, 0, true),
    ])
}

const F: u16 = 4;
const I: u16 = 5;
const FI: u16 = 6;
const A_CAP: u16 = 7;
const V_CAP: u16 = 8;

/// GSUB's `liga`: f, i to `fi`.
fn gsub() -> Vec<u8> {
    // Header: version 1.0, then the three lists' offsets.
    let mut t = words(&[1, 0, 10, 0, 0]);
    let script = {
        let mut s = words(&[1]);
        s.extend_from_slice(b"DFLT");
        s.extend(words(&[8, 4, 0, 0, 0xFFFF, 1, 0]));
        s
    };
    let feature = {
        let mut f = words(&[1]);
        f.extend_from_slice(b"liga");
        f.extend(words(&[8, 0, 1, 0]));
        f
    };
    // One lookup of type 4: coverage {f}, one ligature (i) to fi.
    let lookup = words(&[1, 4, 4, 0, 1, 8, 1, 8, 1, 14, 1, 1, F, 1, 4, FI, 2, I]);
    let s = 10;
    let f = s + script.len();
    let l = f + feature.len();
    t[6..8].copy_from_slice(&words(&[f as u16]));
    t[8..10].copy_from_slice(&words(&[l as u16]));
    t.extend(script);
    t.extend(feature);
    t.extend(lookup);
    t
}

/// `kern` format 0: A V by -100.
fn kern() -> Vec<u8> {
    words(&[0, 1, 0, 20, 1, 1, 6, 0, 0, A_CAP, V_CAP, -100i16 as u16])
}

/// The test font: no glyph for U+0009.
fn font() -> Vec<u8> {
    let triangle = Shape::Contour(vec![(0, 0, true), (300, 600, false), (600, 0, true)]);
    let glyphs = [
        (500, Shape::Empty),
        (250, Shape::Empty),
        (500, square()),
        (600, triangle),
        (300, square()),
        (200, square()),
        (450, square()),
        (700, square()),
        (700, square()),
        (400, square()),
        (500, square()),
        (0, square()),
        (500, square()),
        (500, square()),
        (1000, square()),
    ];
    let chars = [
        (' ', 1),
        ('a', 2),
        ('b', 3),
        ('f', F),
        ('i', I),
        ('A', A_CAP),
        ('V', V_CAP),
        ('\u{5d0}', 9),
        ('\u{5d1}', 10),
        ('\u{301}', 11),
        ('1', 12),
        ('2', 13),
        ('日', 14),
        // What the fuzz target's graph also sets.
        ('\u{645}', 9),
        ('\u{631}', 10),
        ('-', 12),
    ];
    truetype(&glyphs, &chars, vec![(b"GSUB", gsub()), (b"kern", kern())])
}

fn fonts(bytes: Vec<u8>) -> HashMap<String, Arc<FontData>> {
    let data = FontData::parse(bytes, FontFormat::OpenType, 0).unwrap();
    HashMap::from([("f".to_string(), Arc::new(data))])
}

fn shaped(text: &str, direction: Direction) -> GlyphsValue {
    let span = Span {
        text: text.into(),
        font: "f".into(),
        fallback_fonts: Vec::new(),
        size_px: 10.0,
        features: Vec::new(),
        variations: Vec::new(),
        language: Language::Unspecified,
        script: ScriptChoice::FromText,
        letter_spacing: 0.0,
        word_spacing: 0.0,
    };
    shape(&[span], direction, &fonts(font())).unwrap()
}

fn spec(align: Alignment) -> TextLayoutSpec {
    TextLayoutSpec {
        align,
        block_align: BlockAlign::Start,
        line_height: LineHeight::Pixels(20.0),
        paragraph_spacing: 0.0,
        first_line_indent: 0.0,
        tabs: TabStops {
            stops: Vec::new(),
            interval: 40.0,
        },
        overflow: Overflow::Report,
    }
}

const POINT: FlowFrame = FlowFrame::Point { origin: [0.0; 2] };

fn boxed(width: f32) -> TextBox {
    TextBox {
        origin: [0.0; 2],
        width,
        height: BoxHeight::Unbounded,
    }
}

/// Each line's glyph ids and origins' x, to a thousandth.
fn lines(g: &GlyphsValue) -> Vec<Vec<(u16, f32)>> {
    let Stage::Laid(laid) = &g.stage else {
        panic!("not laid out");
    };
    laid.lines
        .iter()
        .map(|l| {
            laid.placed[l.placed.clone()]
                .iter()
                .map(|p| (g.glyphs[p.glyph].glyph_id, near(p.origin[0])))
                .collect()
        })
        .collect()
}

fn near(v: f32) -> f32 {
    (v * 1000.0).round() / 1000.0
}

#[test]
fn shaping_takes_the_fonts_advances_and_clusters() {
    // text, then (glyph, advance, cluster).
    type Row = (&'static str, &'static [(u16, f32, (usize, usize))]);
    let rows: &[Row] = &[
        ("ab", &[(2, 5.0, (0, 1)), (3, 6.0, (1, 2))]),
        ("fi", &[(FI, 4.5, (0, 2))]),
        // HarfBuzz shares a `kern` value of -100 between the pair's advances.
        ("AV", &[(A_CAP, 6.5, (0, 1)), (V_CAP, 6.5, (1, 2))]),
        ("a\u{301}", &[(2, 5.0, (0, 3)), (11, 0.0, (0, 3))]),
        // No font here maps U+0009: a tab is a space's glyph.
        (
            "a\tb",
            &[(2, 5.0, (0, 1)), (1, 2.5, (1, 2)), (3, 6.0, (2, 3))],
        ),
    ];
    for (text, want) in rows {
        let g = shaped(text, Direction::LeftToRight);
        let got: Vec<_> = g
            .glyphs
            .iter()
            .map(|g| {
                (
                    g.glyph_id,
                    near(g.advance),
                    (g.cluster.start, g.cluster.end),
                )
            })
            .collect();
        assert_eq!(got, *want, "{text:?}");
    }
}

#[test]
fn lines_take_bidi_order_tabs_boxes_and_justification() {
    let start = spec(Alignment::Start);
    let justify = spec(Alignment::Justify {
        last_line: super::layout::LastLine::Start,
        gaps: super::layout::JustifyGaps::Spaces,
    });
    let chain = FlowFrame::Chain(vec![
        TextBox {
            height: BoxHeight::Fixed(20.0),
            ..boxed(5.0)
        },
        boxed(5.0),
    ]);
    // text, direction, frame, spec, each line's (glyph, x).
    type Row<'a> = (
        &'a str,
        Direction,
        FlowFrame,
        &'a TextLayoutSpec,
        &'a [&'a [(u16, f32)]],
    );
    let ltr = Direction::LeftToRight;
    let rows: &[Row] = &[
        // UAX #9 L2: the Hebrew run reads from its right.
        (
            "a \u{5d0}\u{5d1} a",
            ltr,
            POINT,
            &start,
            &[&[
                (2, 0.0),
                (1, 5.0),
                (10, 7.5),
                (9, 12.5),
                (1, 16.5),
                (2, 19.0),
            ]],
        ),
        // A right-to-left paragraph starts at its box's right.
        (
            "\u{5d0}\u{5d1}",
            Direction::FromText,
            FlowFrame::Box(boxed(100.0)),
            &start,
            &[&[(10, 91.0), (9, 96.0)]],
        ),
        // The tab goes to the next stop and is no glyph.
        ("a\tb", ltr, POINT, &start, &[&[(2, 0.0), (3, 40.0)]]),
        // A two-glyph cluster ending the text. With no GPOS HarfBuzz centres
        // the mark's ink (100 to 900 units) over its base's 500-unit advance:
        // 250 − 500 units, −2.5 at size 10.
        ("a\u{301}", ltr, POINT, &start, &[&[(2, 0.0), (11, -2.5)]]),
        // Two boxes of one word each.
        ("a a", ltr, chain, &start, &[&[(2, 0.0)], &[(2, 0.0)]]),
        (
            "a a a",
            ltr,
            FlowFrame::Box(boxed(15.0)),
            &justify,
            &[&[(2, 0.0), (1, 5.0), (2, 10.0)], &[(2, 0.0)]],
        ),
    ];
    for (text, direction, frame, spec, want) in rows {
        let laid = lay_out_flow(&shaped(text, *direction), frame, spec).unwrap();
        assert_eq!(lines(&laid), *want, "{text:?}");
    }
}

/// Glyphs 10 wide, `b` and `c` one cluster: the line breaks before both.
#[test]
fn a_line_never_breaks_inside_a_cluster() {
    let mut g = shaped("a ab", Direction::LeftToRight);
    for glyph in &mut g.glyphs {
        glyph.advance = 10.0;
    }
    g.glyphs[2].cluster = 2..4;
    g.glyphs[3].cluster = 2..4;
    let laid = lay_out_flow(&g, &FlowFrame::Box(boxed(35.0)), &spec(Alignment::Start)).unwrap();
    assert_eq!(lines(&laid), [vec![(2, 0.0)], vec![(2, 0.0), (3, 10.0)]]);
}

#[test]
fn a_two_glyph_cluster_may_end_a_path_or_a_column() {
    let path = Polyline {
        points: vec![[0.0, 50.0], [100.0, 50.0]],
    };
    let g = shaped("a\u{301}", Direction::LeftToRight);
    let laid = lay_out_on_path(&g, &path, 0.0, &spec(Alignment::Start)).unwrap();
    assert_eq!(lines(&laid), [vec![(2, 0.0), (11, -2.5)]]);
    // Two digits set level share a cluster and one em of the column.
    let column = Direction::TopToBottom {
        form: VerticalForm::Upright,
        combine: Combine::Digits { at_most: 2 },
    };
    let laid = lay_out_flow(&shaped("12", column), &POINT, &spec(Alignment::Start)).unwrap();
    assert_eq!(lines(&laid)[0].len(), 2);
    assert_eq!(lines(&laid).len(), 1);
}

/// In a mixed column Latin turns a quarter clockwise, its middle (3 above the
/// baseline) on the axis 10 left of the origin; Han stands upright.
#[test]
fn a_mixed_column_turns_latin_and_not_han() {
    let column = Direction::TopToBottom {
        form: VerticalForm::Mixed,
        combine: Combine::None,
    };
    let laid = lay_out_flow(&shaped("a日", column), &POINT, &spec(Alignment::Start)).unwrap();
    let Stage::Laid(l) = &laid.stage else {
        panic!("not laid out");
    };
    assert_eq!(l.placed[0].origin.map(near), [-13.0, 0.0]);
    assert_eq!(
        [l.placed[0].rotation_radians, l.placed[1].rotation_radians],
        [std::f32::consts::FRAC_PI_2, 0.0]
    );
}

/// `start_offset` 30 is where the line's named edge sits, the paragraph's own.
#[test]
fn a_path_takes_the_paragraphs_start_and_end() {
    let path = Polyline {
        points: vec![[0.0, 0.0], [100.0, 0.0]],
    };
    let rows = [
        ("ab", Alignment::Start, [30.0, 35.0]),
        ("ab", Alignment::End, [19.0, 24.0]),
        // Bet (5) then alef (4), 9 in all.
        ("\u{5d0}\u{5d1}", Alignment::Start, [21.0, 26.0]),
        ("\u{5d0}\u{5d1}", Alignment::End, [30.0, 35.0]),
    ];
    for (text, align, want) in rows {
        let g = shaped(text, Direction::FromText);
        let laid = lay_out_on_path(&g, &path, 30.0, &spec(align)).unwrap();
        let xs: Vec<f32> = lines(&laid)[0].iter().map(|p| p.1).collect();
        assert_eq!(xs, want, "{text:?} {align:?}");
    }
}

/// Down the second leg of an L, glyphs turn a quarter.
#[test]
fn a_path_turns_its_glyphs() {
    let path = Polyline {
        points: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 100.0]],
    };
    let g = shaped("aaa", Direction::LeftToRight);
    let laid = lay_out_on_path(&g, &path, 0.0, &spec(Alignment::Start)).unwrap();
    let Stage::Laid(l) = &laid.stage else {
        panic!("not laid out");
    };
    let third = l.placed[2];
    assert_eq!(third.origin.map(near), [10.0, 0.0]);
    assert_eq!(
        near(third.rotation_radians),
        near(std::f32::consts::FRAC_PI_2)
    );
}

/// Line lays at baseline 13: 5 of half-leading and 8 of ascent. A quadratic
/// is raised to the cubic whose controls are two thirds of the way to it.
#[test]
fn outlines_are_the_fonts_contours() {
    let laid = lay_out_flow(
        &shaped("ab", Direction::LeftToRight),
        &POINT,
        &spec(Alignment::Start),
    )
    .unwrap();
    let paths = placed_paths(&laid, &fonts(font()), Cancel::NONE).unwrap();
    let knots = |g: usize| -> Vec<[[f32; 2]; 3]> {
        paths[g].subpaths[0]
            .knots
            .iter()
            .map(|k| [k.in_ctrl, k.anchor, k.out_ctrl].map(|p| p.map(near)))
            .collect()
    };
    let corner = |p: [f32; 2]| [p; 3];
    assert_eq!(
        knots(0),
        [[1.0, 13.0], [1.0, 8.0], [4.0, 8.0], [4.0, 13.0]].map(corner)
    );
    // From x 5: (0,0), off (300,600), (600,0), and back straight.
    assert_eq!(
        knots(1),
        [
            [[5.0, 13.0], [5.0, 13.0], [7.0, 9.0]],
            [[9.0, 9.0], [11.0, 13.0], [11.0, 13.0]],
        ]
    );
}

// --- the work budget --------------------------------------------------------

fn refused(bytes: Vec<u8>) -> bool {
    match FontData::parse(bytes, FontFormat::OpenType, 0) {
        Ok(_) => false,
        Err(crate::error::PixlError::InvalidRequest { field, .. }) => {
            assert_eq!(field, "bytes");
            true
        }
        Err(e) => panic!("{e}"),
    }
}

/// Glyph k is glyph k-1 twice: 2^k squares.
fn doubling(levels: u16) -> Vec<u8> {
    let mut glyphs = vec![(500, square())];
    for k in 0..levels {
        glyphs.push((500, Shape::Parts(vec![(k, 0, 0), (k, 1, 1)])));
    }
    truetype(&glyphs, &[('a', levels)], Vec::new())
}

/// An INDEX of `items`.
fn index(items: &[Vec<u8>], wide: bool) -> Vec<u8> {
    let mut out = if wide {
        longs(&[items.len() as u32])
    } else {
        words(&[items.len() as u16])
    };
    if items.is_empty() {
        return out;
    }
    out.push(4);
    let mut at = 1;
    out.extend(longs(&[at]));
    for i in items {
        at += i.len() as u32;
        out.extend(longs(&[at]));
    }
    out.extend(items.concat());
    out
}

/// An empty INDEX.
const NONE: &[u8] = &[0, 0];

/// A charstring number.
fn num(v: i32) -> u8 {
    (v + 139) as u8
}

/// Ten global subroutines, each calling the next `calls` times, the last
/// drawing a line; glyph 1 calls the first. `strings` is a CFF's String INDEX.
fn cff(calls: usize, two: bool, strings: &[u8]) -> Vec<u8> {
    let (ret, end): (&[u8], &[u8]) = if two { (&[], &[]) } else { (&[11], &[14]) };
    let call = |i: i32| [num(i - 107), 29];
    let mut subrs: Vec<Vec<u8>> = (1..10)
        .map(|next| {
            let mut s = call(next).repeat(calls);
            s.extend_from_slice(ret);
            s
        })
        .collect();
    let mut leaf = vec![num(0), num(0), 21, num(1), num(1), 5];
    leaf.extend_from_slice(ret);
    subrs.push(leaf);
    let mut glyph = call(0).to_vec();
    glyph.extend_from_slice(end);
    let glyphs = index(&[end.to_vec(), glyph], two);
    let subrs = index(&subrs, two);
    let top = |at: usize| {
        let mut d = vec![29];
        d.extend(longs(&[at as u32]));
        d.push(17);
        d
    };
    let table = if two {
        let at = 5 + top(0).len() + subrs.len();
        let mut t = vec![2, 0, 5];
        t.extend(words(&[top(0).len() as u16]));
        t.extend(top(at));
        t.extend(subrs);
        t.extend(glyphs);
        t
    } else {
        let mut t = vec![1, 0, 4, 1];
        t.extend(index(&[b"x".to_vec()], false));
        let tops = index(&[top(0)], false).len();
        let at = t.len() + tops + strings.len() + subrs.len();
        t.extend(index(&[top(at)], false));
        t.extend_from_slice(strings);
        t.extend(subrs);
        t.extend(glyphs);
        t
    };
    let mut tables = common(&[500, 500], &[('a', 1)]);
    tables.push((if two { b"CFF2" } else { b"CFF " }, table));
    sfnt(u32::from_be_bytes(*b"OTTO"), tables)
}

/// A COLR v1 glyph 1: `depth` layers of `fan` of the next, the last filling
/// glyph 0.
fn colr(fan: u8, depth: u32) -> Vec<u8> {
    let layers = u32::from(fan) * depth;
    let base_list = 34u32;
    let layer_list = base_list + 10;
    let paints = layer_list + 4 + 4 * layers;
    let mut t = words(&[1, 0]);
    t.extend(longs(&[0, 0]));
    t.extend(words(&[0]));
    t.extend(longs(&[base_list, layer_list, 0, 0, 0]));
    // Paint k is at `paints + 6 k`: a ColrLayers of the list's k-th `fan`,
    // then the PaintGlyph and its solid.
    t.extend(longs(&[1]));
    t.extend(words(&[1]));
    t.extend(longs(&[paints - base_list]));
    t.extend(longs(&[layers]));
    for level in 0..depth {
        for _ in 0..fan {
            t.extend(longs(&[paints + 6 * (level + 1) - layer_list]));
        }
    }
    for level in 0..depth {
        t.extend([1, fan]);
        t.extend(longs(&[u32::from(fan) * level]));
    }
    t.extend([10, 0, 0, 6, 0, 0]);
    t.extend([2, 0, 0, 0x40, 0]);
    let mut cpal = words(&[0, 1, 1, 1]);
    cpal.extend(longs(&[14]));
    cpal.extend(words(&[0]));
    cpal.extend([0, 0, 255, 255]);
    truetype(
        &[(500, square()), (500, Shape::Empty)],
        &[('a', 1)],
        vec![(b"COLR", t), (b"CPAL", cpal)],
    )
}

#[test]
fn a_glyph_that_asks_for_too_much_is_refused() {
    let looping = truetype(
        &[(500, Shape::Parts(vec![(0, 0, 0)]))],
        &[('a', 0)],
        Vec::new(),
    );
    for (name, bytes, over) in [
        ("glyf, 2^10 squares", doubling(10), false),
        ("glyf, 2^30 squares", doubling(30), true),
        ("glyf loop", looping, true),
        ("CFF, one call each", cff(1, false, NONE), false),
        ("CFF, 100 calls each", cff(100, false, NONE), true),
        // One entry whose last offset is 0: ttf-parser reads on past it.
        (
            "CFF, 100 calls after an odd INDEX",
            cff(100, false, &[0, 1, 1, 1, 0]),
            true,
        ),
        ("CFF2, one call each", cff(1, true, &[]), false),
        ("CFF2, 100 calls each", cff(100, true, &[]), true),
        ("COLR, 2 layers twice", colr(2, 2), false),
        ("COLR, 255 layers thrice", colr(255, 3), true),
    ] {
        assert_eq!(refused(bytes), over, "{name}");
    }
}

/// The counted CFF glyph is the one ttf-parser draws.
#[test]
fn a_counted_cff_glyph_still_draws() {
    let data = FontData::parse(cff(2, false, NONE), FontFormat::OpenType, 0).unwrap();
    let face = data.face().unwrap();
    let mut lines = Lines(0);
    face.outline_glyph(rustybuzz::ttf_parser::GlyphId(1), &mut lines);
    // 2 calls at each of 9 levels: 2^9 runs of the leaf.
    assert_eq!(lines.0, 512);
}

struct Lines(usize);

impl rustybuzz::ttf_parser::OutlineBuilder for Lines {
    fn move_to(&mut self, _: f32, _: f32) {}
    fn line_to(&mut self, _: f32, _: f32) {
        self.0 += 1;
    }
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {}
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
    fn close(&mut self) {}
}

/// The fuzz target's graph runs: shape, layout, outlines and colour.
#[test]
fn the_fuzz_targets_graph_renders() {
    use crate::graph::{Graph, Placement, RenderRequest, RenderSpan, Resources, render};
    let graph: Graph =
        serde_json::from_str(include_str!("../../fuzz/fuzz_targets/web_font_graph.json")).unwrap();
    for output in ["outlines", "colour"] {
        render(RenderRequest {
            graph: graph.clone().into(),
            outputs: vec![output.into()],
            at: crate::time::Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: crate::time::Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: crate::par::Threads::Scoped(2),
            limits: None,
            cancel: None,
            cache: None,
            resources: Resources {
                stills: HashMap::new(),
                plugins: HashMap::new(),
                frame_sources: HashMap::new(),
                audio_sources: HashMap::new(),
                files: HashMap::new(),
                model_sessions: Vec::new(),
                fonts: fonts(font()),
                gpu_frames: HashMap::new(),
                meshes: HashMap::new(),
                pixels: HashMap::new(),
            },
        })
        .unwrap();
    }
}
