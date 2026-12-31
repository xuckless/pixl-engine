//! A TrueType font made by hand: glyph 1 a square, 2 a triangle, 3 a colour
//! glyph (COLR v0) that lays the triangle over the square in two palette
//! colours, the second half transparent. "A", "B" and "C" are glyphs 1 to 3.

fn be16(v: i32) -> [u8; 2] {
    (v as u16).to_be_bytes()
}

/// A one-contour glyph of straight lines, its points on the curve.
fn glyph(points: &[(i32, i32)]) -> Vec<u8> {
    let xs = || points.iter().map(|p| p.0);
    let ys = || points.iter().map(|p| p.1);
    let mut g: Vec<u8> = [
        1,
        xs().min().unwrap_or(0),
        ys().min().unwrap_or(0),
        xs().max().unwrap_or(0),
        ys().max().unwrap_or(0),
        points.len() as i32 - 1,
        0,
    ]
    .into_iter()
    .flat_map(be16)
    .collect();
    g.extend(points.iter().map(|_| 1u8));
    for axis in [xs().collect::<Vec<_>>(), ys().collect()] {
        let mut last = 0;
        for v in axis {
            g.extend(be16(v - last));
            last = v;
        }
    }
    g.resize(g.len().next_multiple_of(2), 0);
    g
}

/// `colour_font` with glyph 3 painted by COLR version 1: a triangle filled by a
/// linear gradient, multiplied onto a square filled by a radial one that
/// repeats.
#[allow(dead_code)] // not every test that has a font paints this one
pub fn layered_font() -> Vec<u8> {
    let mut colr: Vec<u8> = Vec::new();
    let u16s = |v: &[i32]| v.iter().copied().flat_map(be16).collect::<Vec<u8>>();
    let offset = |v: u32| v.to_be_bytes();
    // The header: no version 0 records, then where the base glyphs lie.
    colr.extend(u16s(&[1, 0, 0, 0, 0, 0, 0]));
    colr.extend(offset(34));
    colr.extend([0; 16]);
    // One base glyph, its paint ten bytes past this list.
    colr.extend(offset(1));
    colr.extend(u16s(&[3]));
    colr.extend(offset(10));
    let at = |v: u32| [(v >> 16) as u8, (v >> 8) as u8, v as u8];
    // PaintComposite: the source at 8, Multiply, the backdrop at 14.
    colr.push(32);
    colr.extend(at(8));
    colr.push(23);
    colr.extend(at(14));
    // PaintGlyph 2, its paint 12 on; PaintGlyph 1, its paint 22 on.
    colr.push(10);
    colr.extend(at(12));
    colr.extend(u16s(&[2]));
    colr.push(10);
    colr.extend(at(22));
    colr.extend(u16s(&[1]));
    // PaintLinearGradient, then PaintRadialGradient; their lines follow.
    colr.push(4);
    colr.extend(at(32));
    colr.extend(u16s(&[200, -100, 800, 900, 900, -400]));
    colr.push(6);
    colr.extend(at(31));
    colr.extend(u16s(&[400, 300, 50, 500, 400, 260]));
    // Two colour lines of two stops: pad, then repeat.
    for extend in [0, 1] {
        colr.push(extend);
        colr.extend(u16s(&[2, 0, 0, 0x4000, 0x4000, 1, 0x2000]));
    }
    font_of(colr, &letters())
}

#[allow(dead_code)] // the text importers' tests take the spaced font
pub fn colour_font() -> Vec<u8> {
    let colr: Vec<u8> = [0, 1, 0, 14, 0, 20, 2, 3, 0, 2, 1, 0, 2, 1]
        .into_iter()
        .flat_map(be16)
        .collect();
    font_of(colr, &letters())
}

/// One Unicode subtable (format 6): three codes from "A".
fn letters() -> Vec<u8> {
    [0, 1, 3, 1, 0, 12, 6, 16, 0, 65, 3, 1, 2, 3]
        .into_iter()
        .flat_map(be16)
        .collect()
}

/// The square "A" and the triangle "B" with no colour glyph, and a space that
/// draws nothing (the empty glyph 3).
#[allow(dead_code)] // only the text importers' tests set spaces
pub fn spaced_font() -> Vec<u8> {
    // Format 6, codes 32 (space) to 66 ("B").
    let mut cmap = vec![0, 1, 3, 1, 0, 12, 6, 80, 0, 32, 35, 3];
    cmap.extend([0; 32]);
    cmap.extend([1, 2]);
    let cmap: Vec<u8> = cmap.into_iter().flat_map(be16).collect();
    let none = [0, 0, 0, 14, 0, 14, 0].into_iter().flat_map(be16);
    font_of(none.collect(), &cmap)
}

fn font_of(colr: Vec<u8>, cmap: &[u8]) -> Vec<u8> {
    let square = glyph(&[(100, 0), (900, 0), (900, 800), (100, 800)]);
    let triangle = glyph(&[(200, -100), (800, 300), (300, 900)]);
    let ends = [0, 0, square.len(), square.len() + triangle.len()];
    let loca: Vec<u8> = ends
        .iter()
        .chain([&ends[3]])
        .flat_map(|e| be16((e / 2) as i32))
        .collect();
    let head: Vec<u8> = [
        1, 0, 1, 0, 0, 0, 0x5F0F, 0x3CF5, 0, 1000, 0, 0, 0, 0, 0, 0, 0, 0, 100, -100, 900, 900, 0,
        8, 2, 0, 0,
    ]
    .into_iter()
    .flat_map(be16)
    .collect();
    let hhea: Vec<u8> = [1, 0, 900, -200, 0, 1000, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 4]
        .into_iter()
        .flat_map(be16)
        .collect();
    let maxp: Vec<u8> = [1, 0, 4, 8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        .into_iter()
        .flat_map(be16)
        .collect();
    let hmtx: Vec<u8> = [1000, 0].repeat(4).into_iter().flat_map(be16).collect();
    let mut cpal: Vec<u8> = [0, 2, 1, 2, 0, 14, 0].into_iter().flat_map(be16).collect();
    // Blue, green, red, alpha.
    cpal.extend([200, 80, 30, 255, 20, 220, 240, 128]);
    let tables: [(&[u8; 4], Vec<u8>); 9] = [
        (b"COLR", colr),
        (b"CPAL", cpal),
        (b"cmap", cmap.to_vec()),
        (b"glyf", [square, triangle].concat()),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", maxp),
    ];
    let mut font: Vec<u8> = [1, 0, tables.len() as i32, 128, 3, 16]
        .into_iter()
        .flat_map(be16)
        .collect();
    let mut at = 12 + 16 * tables.len();
    for (tag, data) in &tables {
        font.extend(*tag);
        for v in [0, at as u32, data.len() as u32] {
            font.extend(v.to_be_bytes());
        }
        at += data.len().next_multiple_of(4);
    }
    for (_, data) in tables {
        font.extend(&data);
        font.resize(font.len().next_multiple_of(4), 0);
    }
    font
}
