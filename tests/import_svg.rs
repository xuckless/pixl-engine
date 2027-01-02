//! Import through the public API: small files written here, whose pixels
//! follow from what they say. Every picture is 20 × 20.

#[path = "common/import.rs"]
mod import;

#[path = "common/font.rs"]
mod font;

use import::{alpha, picture};
use pixl_engine::graph::{ImageValue, NodeKind, Resources, Uid};
use pixl_engine::{
    FontData, FontFormat, Limits, PixlError, Resampler, Source, SvgFontFamily, SvgFonts,
    SvgImportReport, SvgImportRequest, SvgSlant, SvgWeightAxis, Time, UnknownFamily, import_svg,
};
use std::sync::Arc;

/// The elements `body` as an SVG of `view`, read. Family `A` is the made
/// font `f`.
fn read_svg(view: &str, body: &str) -> Result<SvgImportReport, PixlError> {
    let source =
        format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view}">{body}</svg>"#);
    import_svg(request(&source), Uid(1))
}

fn request(source: &str) -> SvgImportRequest {
    SvgImportRequest {
        source: Source::Bytes(source.as_bytes().to_vec()),
        threads: 2,
        limits: None,
        cancel: None,
        resampler: Resampler::Bilinear,
        fonts: SvgFonts {
            families: vec![SvgFontFamily {
                family: "A".into(),
                weights: [1, 1000],
                weight_axis: SvgWeightAxis::Fixed,
                slant: SvgSlant::Upright,
                font: "f".into(),
                fallback_fonts: Vec::new(),
            }],
            unknown: UnknownFamily::Refuse,
        },
    }
}

/// What an import draws.
fn drawn_svg(report: SvgImportReport) -> Arc<ImageValue> {
    let mut resources = Resources::empty();
    let made = FontData::parse(font::spaced_font(), FontFormat::OpenType, 0).unwrap();
    resources.fonts.insert("f".into(), Arc::new(made));
    picture(report.graph, resources, Time::ZERO)
}

/// The elements `body` as an SVG, all of it taken, drawn.
fn svg_in(view: &str, body: &str) -> Arc<ImageValue> {
    let report = read_svg(view, body).unwrap();
    assert_eq!(report.skipped, Vec::<String>::new(), "{body}");
    drawn_svg(report)
}

fn svg(body: &str) -> Arc<ImageValue> {
    svg_in("0 0 20 20", body)
}

/// Every `(x, y)` of `rows` has its alpha.
fn assert_alpha(i: &ImageValue, rows: &[(usize, usize, f32)], of: &str) {
    for &(x, y, want) in rows {
        let got = alpha(i, x, y);
        assert!((got - want).abs() < 1e-3, "({x}, {y}) of {of}: {got}");
    }
}

/// A sheet's heavier rule wins over a lighter one and over an attribute; a
/// clip in the box's own units lets the left half through.
#[test]
fn an_svg_sheet_and_clip() {
    let i = svg(
        r##"<style>/* sheet */ g > .on { fill: #000 } rect { fill: none }</style>
        <clipPath id="Half" clipPathUnits="objectBoundingBox"><rect width="0.5" height="1"/></clipPath>
        <g><rect class="on" fill="none" width="20" height="10" clip-path="url(#Half)"/></g>
        <path d="M0 10H20V20H0z" fill="none" style="fill:#000"/>"##,
    );
    for (x, y, want) in [(3, 3, 1.0), (16, 3, 0.0), (3, 15, 1.0), (16, 15, 1.0)] {
        assert_eq!(alpha(&i, x, y), want, "({x}, {y})");
    }
}

/// A mask of mid grey squares over half the box, and a pattern whose
/// transform doubles a five-unit tile, painted on its left half.
#[test]
fn an_svg_mask_and_pattern() {
    let i = svg(
        r##"<mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="10" height="20"><rect width="20" height="20" fill="#808080"/></mask>
        <pattern id="p" patternUnits="userSpaceOnUse" width="5" height="5" patternTransform="scale(2)"><rect width="2.5" height="5"/></pattern>
        <rect width="20" height="10" mask="url(#m)"/>
        <rect y="10" width="20" height="10" fill="url(#p)"/>"##,
    );
    assert!((alpha(&i, 3, 3) - 128.0 / 255.0).abs() < 2e-3);
    assert_eq!(alpha(&i, 15, 3), 0.0);
    for (x, want) in [(2, 1.0), (7, 0.0), (12, 1.0), (17, 0.0)] {
        assert_eq!(alpha(&i, x, 15), want, "{x}");
    }
}

/// Selectors by place and attribute, a nested viewport that cuts and scales
/// its content, and a clip on the document itself.
#[test]
fn an_svg_viewport_and_selectors() {
    let i = svg(r##"<style>
            svg { clip-path: url(#c) }
            rect { opacity: 0 }
            svg > rect:nth-of-type(2n+1) { opacity: 1 }
            g + svg rect[data-k~="b"]:not(.off) { opacity: 1 }
        </style>
        <clipPath id="c"><rect width="20" height="15" class="off"/></clipPath>
        <rect width="4" height="4"/><rect x="8" width="4" height="4"/>
        <g/>
        <svg x="10" y="10" width="50%" height="10" viewBox="0 0 2 2"><g><rect data-k="a b" x="1" width="9" height="9"/></g></svg>"##);
    for (x, y, want) in [
        (2, 2, 1.0),
        (9, 2, 0.0),
        (12, 12, 0.0),
        (17, 12, 1.0),
        (17, 17, 0.0),
    ] {
        assert_eq!(alpha(&i, x, y), want, "({x}, {y})");
    }
}

/// A ramp that fades from its focus out: half way to the circle's edge is
/// half as opaque, on either side of an off-centre focus.
#[test]
fn an_svg_gradient_fades_from_its_focus() {
    let i = svg(
        r##"<radialGradient id="r" gradientUnits="userSpaceOnUse" cx="10.5" cy="10.5" r="8" fx="6.5" fy="10.5">
            <stop offset="0" stop-opacity="1"/><stop offset="1" stop-opacity="0"/></radialGradient>
        <rect width="20" height="20" fill="url(#r)"/>"##,
    );
    for (x, want) in [(6, 1.0), (4, 0.5), (12, 0.5), (18, 0.0)] {
        assert!((alpha(&i, x, 10) - want).abs() < 1e-3, "{x}");
    }
}

/// The made font's "A" is the square from 0.1 to 0.9 em across and from the
/// baseline to 0.8 em above it, one em to a character.
#[test]
fn svg_text_stands_where_it_says() {
    // Size 10 on a baseline at 10, from each anchor: 8 columns, rows 2 to 10.
    for (anchor, left) in [("start", 11), ("middle", 6), ("end", 1)] {
        let body = format!(
            r#"<text x="10" y="10" font-family="A" font-size="10" text-anchor="{anchor}">A</text>"#
        );
        assert_alpha(
            &svg(&body),
            &[
                (left, 2, 1.0),
                (left + 7, 9, 1.0),
                (left - 1, 5, 0.0),
                (left + 8, 5, 0.0),
                (left, 1, 0.0),
                (left, 10, 0.0),
            ],
            anchor,
        );
    }
    // Left of and above a viewBox about the origin.
    let i = svg_in(
        "-10 -10 20 20",
        r#"<text x="-9" y="0" font-family="A" font-size="10">A</text>"#,
    );
    let want = [(2, 2, 1.0), (9, 9, 1.0), (1, 5, 0.0), (10, 5, 0.0)];
    assert_alpha(&i, &want, "a negative viewBox");
    // Scaled twice: filled at its size on the canvas, so its edges are sharp.
    let i = svg(
        r#"<g transform="scale(2)"><text x="0" y="8" font-family="A" font-size="5">A</text></g>"#,
    );
    let want = [
        (1, 8, 1.0),
        (8, 15, 1.0),
        (0, 10, 0.0),
        (9, 10, 0.0),
        (4, 16, 0.0),
    ];
    assert_alpha(&i, &want, "scale(2)");
    // Sheared by 45 degrees: the square's sides lean with x + y.
    let i = svg(
        r#"<g transform="skewX(45)"><text x="0" y="10" font-family="A" font-size="10">A</text></g>"#,
    );
    let want = [(5, 2, 1.0), (16, 8, 1.0), (2, 8, 0.0), (15, 2, 0.0)];
    assert_alpha(&i, &want, "skewX(45)");
    // Half way along a path.
    let i = svg(r##"<defs><path id="p" d="M0 10H20"/></defs>
        <text font-family="A" font-size="10"><textPath href="#p" startOffset="50%">A</textPath></text>"##);
    assert_alpha(&i, &[(12, 5, 1.0), (18, 9, 1.0), (8, 5, 0.0)], "textPath");
}

/// At size 6 a character is 6 wide: the second "A" of a run has its square
/// from 6.6 to 11.4, the third from 12.6 to 17.4, rows 5.2 to 10. "B" is a
/// triangle that leaves (10, 5) of its cell empty.
#[test]
fn svg_text_keeps_document_order_and_collapses_white_space() {
    let text = |attrs: &str, body: &str| {
        svg(&format!(
            r#"<text x="0" y="10" font-family="A" font-size="6" {attrs}>{body}</text>"#
        ))
    };
    for body in [
        "B<tspan>A</tspan>B",
        "B<tspan><tspan>A</tspan></tspan>B",
        "<tspan x=\"0\"><tspan>BAB</tspan></tspan>",
    ] {
        assert_alpha(&text("", body), &[(10, 7, 1.0), (16, 5, 0.0)], body);
    }
    // A line break and the indent after it are one space.
    for body in ["\n  B\n      A  ", "B <tspan> A</tspan>", "B\tA"] {
        assert_alpha(&text("", body), &[(10, 7, 0.0), (16, 7, 1.0)], body);
    }
    // Preserved, two spaces stand before the square.
    let i = text(r#"xml:space="preserve""#, "  A");
    assert_alpha(&i, &[(2, 7, 0.0), (16, 7, 1.0)], "preserve");
    // A span of its own size: 4 wide, after one 6 wide.
    let i = text("", r#"A<tspan font-size="12">A</tspan>"#);
    assert_alpha(
        &i,
        &[(15, 2, 1.0), (6, 2, 0.0), (3, 7, 1.0)],
        "a larger tspan",
    );
}

/// What a `<text>` or a shape states that is not taken is listed, and a value
/// no node takes leaves its element out rather than the render.
#[test]
fn svg_lists_what_it_leaves_and_still_renders() {
    for (body, want) in [
        (
            r#"<text y="10" font-family="A" font-size="6">A<tspan fill="red">A</tspan></text>"#,
            "its own fill",
        ),
        (
            r#"<text y="10" font-family="A" font-size="6">A<tspan display="none">A</tspan></text>"#,
            "display:none",
        ),
        (
            r#"<text x="1 9" y="10" rotate="30" font-family="A" font-size="6">A</text>"#,
            "rotate",
        ),
        (
            r#"<text font-family="A" font-size="0">A</text>"#,
            "font-size 0",
        ),
        (r#"<rect width="1e39" height="1"/>"#, "f32"),
        (
            r#"<image width="1e39" height="1" href="data:image/png;base64,PNG"/>"#,
            "f32",
        ),
        (r#"<rect width="4" height="4" filter="url(#b)"/>"#, "filter"),
        (
            r#"<path d="M0 0H9" stroke="red" marker-end="url(#a)"/>"#,
            "names no <marker>",
        ),
        (
            r##"<marker id="m"/><rect width="4" height="4" marker-end="url(#m)" style="marker-end:url(#m)"/>"##,
            "path, line, polyline and polygon only",
        ),
        (
            r##"<marker id="m"><path d="M0 0H1" style="marker-start:url(#m)"/></marker>
            <path d="M0 0H9" style="marker-start:url(#m)"/>"##,
            "cyclic",
        ),
        (r#"<marker id="m" orient="north"/>"#, "orient"),
        (
            r#"<rect width="4" height="4" vector-effect="fixed-position"/>"#,
            "vector-effect",
        ),
        (
            r#"<rect width="4" height="4" style="transform:translate(1px)"/>"#,
            "CSS transform",
        ),
        (
            r#"<rect width="4" height="4" style="display:none"/>"#,
            "display:none",
        ),
        (
            r#"<foreignObject width="10" height="10"><div/></foreignObject>"#,
            "foreignObject",
        ),
        (
            r##"<linearGradient id="g"><stop stop-color="hsl(0,100%,50%)"/></linearGradient>
            <rect width="4" height="4" fill="url(#g)"/>"##,
            "stop-color",
        ),
    ] {
        let report = read_svg("0 0 20 20", &body.replace("PNG", BLACK_PNG)).unwrap();
        assert!(
            report.skipped.len() == 1 && report.skipped[0].contains(want),
            "{body}: {:?}",
            report.skipped
        );
        drawn_svg(report);
    }
}

/// SVG 2: a symbol's `refX`/`refY`, in its viewBox's units, lands where the
/// viewport's corner would. The viewBox is 10 units about the origin in 8
/// pixels, so a point `p` of it is `(p + 5) * 0.8` into the viewport.
#[test]
fn an_svg_symbol_stands_on_its_reference_point() {
    for (stated, x0, y0) in [
        ("", 10, 10),
        (r#"refX="0" refY="0""#, 6, 6),
        (r#"refX="25%" refY="bottom""#, 8, 2),
        (r#"refX="right""#, 2, 10),
        (r#"refX="center" refY="top""#, 6, 10),
    ] {
        let i = svg(&format!(
            r##"<symbol id="s" viewBox="-5 -5 10 10" {stated}><rect x="-5" y="-5" width="10" height="10"/></symbol>
            <use href="#s" x="10" y="10" width="8" height="8"/>"##
        ));
        let rows = [
            (x0, y0, 1.0),
            (x0 + 7, y0 + 7, 1.0),
            (x0 - 1, y0, 0.0),
            (x0, y0 - 1, 0.0),
            (x0 + 8, y0, 0.0),
            (x0, y0 + 8, 0.0),
        ];
        assert_alpha(&i, &rows, stated);
    }
}

/// Squares of 2, 4 and 6 user units, each centred on its vertex.
const SQUARES: &str = r#"<marker id="s" markerUnits="userSpaceOnUse" markerWidth="2" markerHeight="2" refX="1" refY="1"><rect width="2" height="2"/></marker>
    <marker id="m" markerUnits="userSpaceOnUse" markerWidth="4" markerHeight="4" refX="2" refY="2"><rect width="4" height="4"/></marker>
    <marker id="e" markerUnits="userSpaceOnUse" markerWidth="6" markerHeight="6" refX="3" refY="3"><rect width="6" height="6"/></marker>"#;

/// Which vertices get which marker, how large, and cut to its viewport.
#[test]
fn an_svg_marker_stands_on_its_vertices() {
    let three = r#"<polyline points="4,4 16,4 16,16" fill="none" marker-start="url(#s)" marker-mid="url(#m)" marker-end="url(#e)"/>"#;
    // An arc is one segment: it has no vertex at its top.
    let arc = r#"<path d="M4 10A6 6 0 0 1 16 10" fill="none" style="marker:url(#s)"/>"#;
    for (body, rows) in [
        (
            three,
            &[
                (3, 3, 1.0),
                (2, 3, 0.0),
                (5, 4, 0.0),
                (14, 2, 1.0),
                (13, 2, 0.0),
                (13, 13, 1.0),
                (18, 18, 1.0),
                (12, 13, 0.0),
            ][..],
        ),
        (arc, &[(4, 10, 1.0), (16, 10, 1.0), (10, 4, 0.0)][..]),
        // The content reaches past the viewport, which cuts it.
        (
            r#"<marker id="c" markerUnits="userSpaceOnUse" markerWidth="2" markerHeight="2"><rect width="9" height="9"/></marker>
            <path d="M10 10" fill="none" marker-start="url(#c)"/>"#,
            &[(11, 11, 1.0), (12, 11, 0.0), (11, 12, 0.0)][..],
        ),
        // The viewBox in the viewport, `refX` in the viewBox's units.
        (
            r#"<marker id="v" markerUnits="userSpaceOnUse" markerWidth="4" markerHeight="4" viewBox="0 0 10 10" refX="center" refY="50%"><rect width="10" height="10"/></marker>
            <path d="M10 10" fill="none" marker-start="url(#v)"/>"#,
            &[(8, 8, 1.0), (11, 11, 1.0), (7, 8, 0.0), (12, 11, 0.0)][..],
        ),
    ] {
        assert_alpha(&svg(&format!("{SQUARES}{body}")), rows, body);
    }
    // `markerUnits` is the stroke width, on the canvas where the stroke does
    // not scale: 1 unit of the marker is 8 pixels, then 4.
    for (effect, left) in [("none", 6), ("non-scaling-stroke", 8)] {
        let body = format!(
            r#"<marker id="u" markerWidth="1" markerHeight="1" refX="0.5" refY="0.5"><rect width="1" height="1"/></marker>
            <g transform="scale(2)"><path d="M5 5" fill="none" stroke-width="4" vector-effect="{effect}" marker-start="url(#u)"/></g>"#
        );
        let rows = [(left, 10, 1.0), (left - 1, 10, 0.0)];
        assert_alpha(&svg(&body), &rows, effect);
    }
}

/// A bar 4 long and 2 wide from the vertex along the marker's x axis, so the
/// pixels it covers say which way it was turned (SVG 2, `orient`).
#[test]
fn an_svg_marker_turns_as_the_path_heads() {
    const DOWN: &str = "M10 10V16";
    for (orient, at, d, inside, outside) in [
        ("auto", "end", DOWN, (9, 17), (9, 14)),
        ("auto", "start", DOWN, (9, 11), (9, 7)),
        ("auto-start-reverse", "start", DOWN, (9, 7), (9, 11)),
        ("auto-start-reverse", "end", DOWN, (9, 17), (9, 14)),
        ("90", "start", "M10 10H16", (9, 11), (12, 10)),
        ("0.25turn", "start", "M10 10H16", (9, 11), (12, 10)),
        ("100grad", "start", "M10 10H16", (9, 11), (12, 10)),
        // A segment of no length heads as the next one does.
        ("auto", "start", "M10 10L10 10V16", (9, 11), (12, 10)),
        // Where a closed path starts, between what closes it (up) and what
        // leaves (right).
        ("auto", "start", "M4 4H16V16H4Z", (5, 2), (6, 6)),
        // At a corner, half way: right then down.
        ("auto", "mid", "M2 10H10V18", (11, 11), (12, 9)),
        // An arc leaves along its tangent: up, from its left end.
        ("auto", "start", "M4 10A6 6 0 0 1 16 10", (3, 7), (6, 9)),
    ] {
        let i = svg(&format!(
            r#"<marker id="a" markerUnits="userSpaceOnUse" overflow="visible" orient="{orient}"><rect y="-1" width="4" height="2"/></marker>
            <path d="{d}" fill="none" marker-{at}="url(#a)"/>"#
        ));
        let rows = [(inside.0, inside.1, 1.0), (outside.0, outside.1, 0.0)];
        assert_alpha(&i, &rows, &format!("{orient} {at} {d}"));
    }
}

/// `paint-order` puts what it names first underneath, and a non-scaling
/// stroke keeps its width and dashes in canvas pixels.
#[test]
fn an_svg_stroke_paints_in_order_and_need_not_scale() {
    let square =
        r#"<rect x="4" y="4" width="12" height="12" fill="red" stroke="blue" stroke-width="4""#;
    let marked = r#"<marker id="g" markerUnits="userSpaceOnUse" markerWidth="4" markerHeight="4" refX="2" refY="2"><rect width="4" height="4" fill="lime"/></marker>
        <path d="M4 10H16" fill="none" stroke="blue" stroke-width="4" marker-start="url(#g)""#;
    // The colours are linear PixlRGB: compared with a plain square of each.
    let plain = |colour: &str| {
        let i = svg(&format!(
            r#"<rect width="20" height="20" fill="{colour}"/>"#
        ));
        let all = i.rgb.cpu().unwrap();
        [all[0], all[1], all[2]]
    };
    for (body, order, want) in [
        (square, "normal", "blue"),
        (square, "stroke", "red"),
        (square, "markers stroke", "red"),
        (marked, "normal", "lime"),
        (marked, "markers", "blue"),
    ] {
        let i = svg(&format!(r#"{body} paint-order="{order}"/>"#));
        let at = (10 * 20 + 5) * 3;
        let got = &i.rgb.cpu().unwrap()[at..at + 3];
        for (g, w) in got.iter().zip(plain(want)) {
            assert!((g - w).abs() < 1e-3, "{order}: {got:?} of {body}");
        }
    }
    for (effect, rows) in [
        ("none", [(4, 8, 1.0), (7, 9, 1.0), (8, 9, 0.0)]),
        (
            "non-scaling-stroke",
            [(4, 8, 0.0), (7, 9, 0.0), (8, 9, 1.0)],
        ),
    ] {
        let body = format!(
            r#"<path d="M2 5H8" stroke="red" stroke-width="2" stroke-dasharray="2" vector-effect="{effect}" transform="scale(2)"/>"#
        );
        assert_alpha(&svg(&body), &rows, effect);
    }
}

/// A black PNG of 10 × 10.
const BLACK_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAoAAAAKCAIAAAACUFjqAAAADUlEQVR42mNgGAWkAwABNgABiY9t2AAAAABJRU5ErkJggg==";

/// Points that follow from the path, transform and shape rules.
#[test]
fn svg_points_follow_the_rules() {
    let knots = |body: &str| {
        let report = read_svg("0 0 20 20", body).unwrap();
        let paths = report.graph.nodes.into_iter();
        // `e0/blank` is the empty canvas the drawing goes on.
        let paths = paths.filter(|n| !n.name.contains("blank"));
        let paths = paths.filter_map(|n| match (*n.kind).clone() {
            NodeKind::PathLiteral(p) => Some(p.path),
            _ => None,
        });
        paths
            .flat_map(|p| p.subpaths)
            .flat_map(|s| s.knots)
            .collect::<Vec<_>>()
    };
    let near = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-4;
    for (transform, want) in [
        ("translate(10,0) rotate(90)", [[8.0, 2.0], [8.0, 6.0]]),
        ("skewX(45)", [[4.0, 2.0], [8.0, 2.0]]),
        ("matrix(1 0 0 2 3 4)", [[5.0, 8.0], [9.0, 8.0]]),
    ] {
        let got = knots(&format!(
            r#"<path d="M2 2h4" stroke="red" transform="{transform}"/>"#
        ));
        assert!(
            got.windows(2)
                .any(|k| near(k[0].anchor, want[0]) && near(k[1].anchor, want[1])),
            "{transform}: {got:?}"
        );
    }
    // Half a circle about (10, 10), over the top.
    let arc = knots(r#"<path d="M4 10A6 6 0 0 1 16 10"/>"#);
    assert!(
        arc.iter()
            .all(|k| ((k.anchor[0] - 10.0).hypot(k.anchor[1] - 10.0) - 6.0).abs() < 1e-4)
    );
    assert!(arc.iter().any(|k| near(k.anchor, [10.0, 4.0])));
    // `S` mirrors the control before it through the point between.
    let smooth = knots(r#"<path d="M0 8C0 12 4 12 4 8S8 4 8 8"/>"#);
    assert!(near(smooth[1].out_ctrl, [4.0, 4.0]));
    // Relative commands and the close reach what the absolute ones do.
    let absolute = knots(r#"<path d="M10 40C10 15 30 5 50 15L60 40Z"/>"#);
    let relative = knots(r#"<path d="m10 40c0 -25 20 -35 40 -25l10 25z"/>"#);
    assert_eq!(relative, absolute);
    assert!(near(absolute[0].out_ctrl, [10.0, 15.0]));
    for want in [[10.0, 40.0], [50.0, 15.0], [60.0, 40.0]] {
        assert!(
            absolute.iter().any(|k| near(k.anchor, want)),
            "{want:?}: {absolute:?}"
        );
    }
}

/// Shapes, images, strokes and `<use>` as their numbers say.
#[test]
fn svg_shapes_cover_what_they_say() {
    let image = format!(r#"<image width="20" href="data:image/png;base64,{BLACK_PNG}"/>"#);
    let placed = format!(
        r#"<image x="2" y="3" width="4" height="4" href="data:image/png;base64,{BLACK_PNG}"/>"#
    );
    for (body, want) in [
        // `rx` follows `ry`.
        (
            r#"<rect width="20" height="20" ry="8"/>"#,
            &[(0, 0, 0.0), (19, 0, 0.0), (10, 0, 1.0)][..],
        ),
        // A side not stated keeps the picture's shape.
        (image.as_str(), &[(1, 1, 1.0), (1, 18, 1.0), (18, 18, 1.0)]),
        (
            r##"<defs><rect id="r" width="4" height="4"/></defs><use href="#r" x="10" y="10"/>"##,
            &[(12, 12, 1.0), (2, 2, 0.0)],
        ),
        // The definition draws nothing; each use of it draws.
        (
            r##"<defs><rect id="r" width="4" height="4"/></defs><use href="#r" x="6"/><use href="#r" x="12" y="12"/>"##,
            &[(7, 1, 1.0), (13, 13, 1.0), (1, 1, 0.0), (7, 13, 0.0)],
        ),
        (
            placed.as_str(),
            &[(3, 4, 1.0), (1, 4, 0.0), (7, 4, 0.0), (3, 8, 0.0)],
        ),
        // A ring of radius 6 and width 3 about (10, 10).
        (
            r#"<circle cx="10" cy="10" r="6" fill="none" stroke="black" stroke-width="3"/>"#,
            &[(16, 10, 1.0), (10, 10, 0.0), (1, 1, 0.0)],
        ),
        // A group's translate and scale: the rect stands at x 6..14, y 4..12.
        (
            r#"<g transform="translate(4 2) scale(2)"><rect x="1" y="1" width="4" height="4"/></g>"#,
            &[(10, 8, 1.0), (2, 2, 0.0), (5, 8, 0.0), (15, 8, 0.0)],
        ),
        // A width of 2 under scale(2).
        (
            r#"<path d="M0 5H10" transform="scale(2)" stroke="black" stroke-width="2" fill="none"/>"#,
            &[(5, 8, 1.0), (5, 11, 1.0), (5, 7, 0.0), (5, 12, 0.0)],
        ),
        // Offset by one dash, so it starts in the gap.
        (
            r#"<path d="M0 10H20" stroke="black" stroke-width="4" stroke-dasharray="5 5" stroke-dashoffset="5"/>"#,
            &[(2, 10, 0.0), (7, 10, 1.0), (12, 10, 0.0), (17, 10, 1.0)],
        ),
    ] {
        assert_alpha(&svg(body), want, body);
    }
}

/// Colours by the sRGB curve, mixed on its codes along a gradient and in a
/// blend mode.
#[test]
fn svg_colours_are_srgb_codes() {
    let light = |code: f32| ((code + 0.055) / 1.055).powf(2.4);
    let grey = 128.0 / 255.0;
    let multiplied = r#"<rect width="20" height="20" fill="gray"/><rect x="10" width="10" height="20" fill="gray" style="mix-blend-mode:multiply"/>"#;
    for (body, x, want) in [
        (
            r#"<rect width="20" height="20" fill="gray"/>"#,
            9,
            light(grey),
        ),
        (multiplied, 5, light(grey)),
        (multiplied, 15, light(grey * grey)),
        (
            r##"<linearGradient id="g" gradientUnits="userSpaceOnUse" x2="20"><stop offset="0"/><stop offset="1" stop-color="white"/></linearGradient>
            <rect width="20" height="20" fill="url(#g)"/>"##,
            9,
            light(9.5 / 20.0),
        ),
        // `currentColor` in a stop is the gradient's, not the shape's.
        (
            r##"<g color="#808080"><linearGradient id="g"><stop stop-color="currentColor"/></linearGradient></g>
            <rect width="20" height="20" fill="url(#g)" color="white"/>"##,
            9,
            light(grey),
        ),
    ] {
        let i = svg(body);
        let got = i.rgb.cpu().unwrap()[(5 * 20 + x) * 3];
        assert!((got - want).abs() < 2e-3, "{got} for {want}: {body}");
    }
}

/// A full square inside `depth` groups that are each drawn by itself.
fn nested(depth: usize) -> String {
    format!(
        r#"{}<rect width="20" height="20"/>{}"#,
        r#"<g opacity="0.99">"#.repeat(depth),
        "</g>".repeat(depth)
    )
}

/// The deepest groups taken render, each scaling the alpha under it once.
#[test]
fn svg_renders_its_deepest_groups() {
    assert_alpha(
        &svg(&nested(32)),
        &[(10, 10, 0.99f32.powi(32))],
        "32 groups",
    );
}

/// Files made to take the process down are refused by `source`.
#[test]
fn svg_refuses_what_it_would_not_survive() {
    let many = |n: usize, one: &dyn Fn(usize) -> String| (0..n).map(one).collect::<String>();
    let uses = many(200, &|i: usize| {
        format!(r##"<use id="u{i}" href="#u{}"/>"##, i + 1)
    });
    let patterns = many(200, &|i: usize| {
        format!(
            r##"<pattern id="p{i}" width="1" height="1"><rect width="4" height="4" fill="url(#p{})"/></pattern>"##,
            i + 1
        )
    });
    let clips = many(200, &|i: usize| {
        format!(
            r##"<clipPath id="c{i}" clip-path="url(#c{})"><rect width="4" height="4"/></clipPath>"##,
            i + 1
        )
    });
    let gradients = many(40, &|i: usize| {
        format!(r##"<linearGradient id="g{i}" href="#g{}"/>"##, i + 1)
    });
    // A megabyte drawn 600 times.
    let heavy = format!(
        r##"<defs><rect id="r" width="1" height="1" data-x="{}"/></defs>{}"##,
        "x".repeat(1 << 20),
        r##"<use href="#r"/>"##.repeat(600)
    );
    for (body, want) in [
        (
            format!(
                r##"<defs>{uses}<rect id="u200" width="1" height="1"/></defs><use href="#u0"/>"##
            ),
            "references",
        ),
        (
            format!(r##"{patterns}<rect width="4" height="4" fill="url(#p0)"/>"##),
            "isolated groups",
        ),
        (
            format!(r##"{clips}<rect width="4" height="4" clip-path="url(#c0)"/>"##),
            "references",
        ),
        (
            format!(
                r##"{gradients}<linearGradient id="g40"/><rect width="4" height="4" fill="url(#g0)"/>"##
            ),
            "href chain",
        ),
        (heavy, "bytes"),
        (nested(33), "isolated groups"),
    ] {
        let refused = read_svg("0 0 20 20", &body).err().map(|e| e.to_string());
        assert!(
            refused
                .as_ref()
                .is_some_and(|e| e.contains("source") && e.contains(want)),
            "{want}: {refused:?}"
        );
    }
}

/// What the request states wrong, or the file cannot give, is refused by its
/// field.
#[test]
fn an_svg_is_refused_by_field() {
    let empty = r#"<svg viewBox="0 0 10 10"/>"#;
    for (name, asked, field, says) in [
        (
            "no threads",
            SvgImportRequest {
                threads: 0,
                ..request(empty)
            },
            "threads",
            "",
        ),
        (
            "a model resampler",
            SvgImportRequest {
                resampler: Resampler::Ai,
                ..request(empty)
            },
            "resampler",
            "",
        ),
        (
            "malformed XML",
            request(r#"<svg viewBox="0 0 10 10"><rect"#),
            "source",
            "byte",
        ),
        (
            "no canvas",
            request(r#"<svg><rect width="5" height="5"/></svg>"#),
            "source.viewBox",
            "viewBox",
        ),
    ] {
        match import_svg(asked, Uid(1)) {
            Err(PixlError::InvalidRequest { field: f, detail }) => {
                assert_eq!(f, field, "{name}");
                assert!(detail.contains(says), "{name}: {detail}");
            }
            other => panic!("{name}: {:?}", other.map(|r| r.line)),
        }
    }
    let large = SvgImportRequest {
        limits: Some(Limits {
            max_pixels: 100,
            max_side: 100,
        }),
        ..request(r#"<svg viewBox="0 0 1000 1000"><rect width="5" height="5"/></svg>"#)
    };
    let refused = import_svg(large, Uid(1)).map(|r| r.line);
    assert!(
        matches!(refused, Err(PixlError::TooLarge { .. })),
        "{refused:?}"
    );
}

// ── Filters ─────────────────────────────────────────────────────────────────

/// sRGB code values in linear light (IEC 61966-2-1); a grey is the same
/// numbers in linear sRGB and in PixlRGB.
fn linear(code: f64) -> f32 {
    if code <= 0.040_45 {
        (code / 12.92) as f32
    } else {
        ((code + 0.055) / 1.055).powf(2.4) as f32
    }
}

/// A rectangle of `fill` at 4..12 both ways through a filter of `primitives`
/// over the canvas, computing in `space`.
fn filtered(space: &str, fill: &str, primitives: &str) -> Arc<ImageValue> {
    svg(&format!(
        r#"<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="20" height="20" color-interpolation-filters="{space}">{primitives}</filter><rect x="4" y="4" width="8" height="8" fill="{fill}" filter="url(#f)"/>"#
    ))
}

/// The alpha, and the grey where one is stated, at each place.
fn assert_pixels(i: &ImageValue, rows: &[(usize, usize, f32, Option<f32>)], of: &str) {
    for &(x, y, a, grey) in rows {
        let got = alpha(i, x, y);
        assert!(
            (got - a).abs() < 2e-3,
            "alpha ({x}, {y}) of {of}: {got}, not {a}"
        );
        if let Some(grey) = grey {
            for got in &i.rgb.cpu().unwrap()[(y * 20 + x) * 3..][..3] {
                assert!(
                    (got - grey).abs() < 2e-3,
                    "grey ({x}, {y}) of {of}: {got}, not {grey}"
                );
            }
        }
    }
}

/// Each primitive against its formula in Filter Effects 1.
#[test]
fn an_svg_filter_primitive_follows_its_formula() {
    let code = 128.0 / 255.0;
    // A Gaussian of σ 1 cut at three, and what of it falls in 4..12.
    let weight = |j: i64| (-((j * j) as f64) / 2.0).exp();
    let total: f64 = (-3..=3).map(weight).sum();
    let inside = |x: i64| {
        (-3..=3)
            .filter(|j| (4..12).contains(&(x + j)))
            .map(weight)
            .sum::<f64>()
            / total
    };
    let blur = |x: i64, y: i64| (inside(x) * inside(y)) as f32;
    let rows: [(
        &str,
        &str,
        &str,
        &str,
        Vec<(usize, usize, f32, Option<f32>)>,
    ); 16] = [
        (
            "flood",
            "sRGB",
            "black",
            r##"<feFlood flood-color="#808080" flood-opacity="0.5"/>"##,
            vec![(1, 1, 0.5, Some(linear(code)))],
        ),
        (
            "offset",
            "sRGB",
            "black",
            r#"<feOffset dx="3" dy="1"/>"#,
            vec![(5, 4, 0.0, None), (14, 12, 1.0, None), (7, 5, 1.0, None)],
        ),
        (
            "drop shadow",
            "sRGB",
            "white",
            r#"<feDropShadow dx="6" dy="0" stdDeviation="0"/>"#,
            vec![
                (2, 8, 0.0, None),
                (8, 8, 1.0, Some(1.0)),
                (16, 8, 1.0, Some(0.0)),
            ],
        ),
        (
            "luminance to alpha, in linear light",
            "linearRGB",
            "#808080",
            r#"<feColorMatrix type="luminanceToAlpha"/>"#,
            vec![(8, 8, linear(code) * (0.2125 + 0.7154 + 0.0721), Some(0.0))],
        ),
        (
            "linear and table transfer",
            "sRGB",
            "white",
            r#"<feComponentTransfer><feFuncR type="linear" slope="0.5"/><feFuncG type="linear" slope="0.5"/><feFuncB type="linear" slope="0.5"/><feFuncA type="table" tableValues="0 0.5"/></feComponentTransfer>"#,
            vec![(8, 8, 0.5, Some(linear(0.5))), (1, 1, 0.0, None)],
        ),
        (
            "gamma transfer",
            "sRGB",
            "#808080",
            r#"<feComponentTransfer><feFuncR type="gamma" exponent="2"/><feFuncG type="gamma" exponent="2"/><feFuncB type="gamma" exponent="2"/></feComponentTransfer>"#,
            vec![(8, 8, 1.0, Some(linear(code * code)))],
        ),
        (
            "arithmetic",
            "sRGB",
            "white",
            r##"<feFlood flood-color="#808080" result="g"/><feComposite in="g" in2="SourceGraphic" operator="arithmetic" k1="1" k4="0.2"/>"##,
            // k1·g·1 + k4 inside, k4 alone (colour held to it) outside.
            vec![
                (8, 8, 1.0, Some(linear(code + 0.2))),
                (1, 1, 0.2, Some(1.0)),
            ],
        ),
        (
            "out",
            "sRGB",
            "black",
            r#"<feFlood result="g"/><feComposite in="g" in2="SourceGraphic" operator="out"/>"#,
            vec![(8, 8, 0.0, None), (1, 1, 1.0, Some(0.0))],
        ),
        (
            "multiply",
            "sRGB",
            "#808080",
            r##"<feFlood flood-color="#808080"/><feBlend in2="SourceGraphic" mode="multiply"/>"##,
            vec![(8, 8, 1.0, Some(linear(code * code)))],
        ),
        (
            "blur",
            "sRGB",
            "black",
            r#"<feGaussianBlur stdDeviation="1"/>"#,
            vec![
                (3, 8, blur(3, 8), None),
                (4, 4, blur(4, 4), None),
                (12, 13, blur(12, 13), None),
            ],
        ),
        (
            "dilate",
            "sRGB",
            "black",
            r#"<feMorphology operator="dilate" radius="2"/>"#,
            vec![(1, 8, 0.0, None), (2, 8, 1.0, None), (13, 8, 1.0, None)],
        ),
        (
            "erode",
            "sRGB",
            "black",
            r#"<feMorphology radius="2"/>"#,
            vec![(5, 8, 0.0, None), (6, 8, 1.0, None), (10, 8, 0.0, None)],
        ),
        (
            "tile",
            "sRGB",
            "black",
            r#"<feFlood x="0" y="0" width="1" height="1"/><feOffset x="0" y="0" width="2" height="2"/><feTile/>"#,
            vec![
                (0, 0, 1.0, None),
                (1, 0, 0.0, None),
                (2, 2, 1.0, None),
                (3, 2, 0.0, None),
            ],
        ),
        (
            // A red map moves by scale·(1 − ½) across and, its alpha being ½,
            // not at all down.
            "displacement",
            "sRGB",
            "black",
            r#"<feFlood flood-color="red" flood-opacity="0.5" result="m"/><feDisplacementMap in="SourceGraphic" in2="m" scale="8" xChannelSelector="R"/>"#,
            vec![(1, 8, 1.0, None), (7, 8, 1.0, None), (9, 8, 0.0, None)],
        ),
        (
            // The kernel is turned half round: the 1 right of the target
            // reads one to the left.
            "convolve",
            "sRGB",
            "black",
            r#"<feConvolveMatrix order="3" kernelMatrix="0 0 0 0 0 1 0 0 0"/>"#,
            vec![(4, 8, 0.0, None), (5, 8, 1.0, None), (12, 8, 1.0, None)],
        ),
        (
            // Noise at frequency 0 is 0, so fractal noise is ½ everywhere.
            "flat turbulence",
            "sRGB",
            "black",
            r#"<feTurbulence type="fractalNoise"/>"#,
            vec![(3, 3, 0.5, Some(linear(0.5)))],
        ),
    ];
    for (name, space, fill, primitives, want) in rows {
        assert_pixels(&filtered(space, fill, primitives), &want, name);
    }
}

/// The surface's normal is the Sobel kernels', the light's direction each
/// source's.
#[test]
fn an_svg_filter_lights_a_surface() {
    let flat = r#"<feFlood result="s"/>"#;
    let diffuse = |input: &str, light: &str| {
        format!(r#"<feDiffuseLighting in="{input}" surfaceScale="0">{light}</feDiffuseLighting>"#)
    };
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let rows: [(&str, String, Vec<(usize, usize, f32, Option<f32>)>); 5] = [
        (
            "distant at 30 degrees",
            format!(
                "{flat}{}",
                diffuse("s", r#"<feDistantLight elevation="30"/>"#)
            ),
            vec![
                (0, 0, 1.0, Some(linear(0.5))),
                (9, 9, 1.0, Some(linear(0.5))),
            ],
        ),
        (
            // Beside the rectangle the alpha climbs by 1 in a pixel: the
            // interior kernel gives a slope of 1, so N·L is 1/√2.
            "a step in the surface",
            r#"<feDiffuseLighting in="SourceAlpha" surfaceScale="1"><feDistantLight elevation="90"/></feDiffuseLighting>"#.to_string(),
            vec![(3, 8, 1.0, Some(linear(half))), (8, 8, 1.0, Some(1.0))],
        ),
        (
            "specular from above",
            format!(
                r#"{flat}<feSpecularLighting in="s" surfaceScale="0" specularConstant="0.5" specularExponent="4"><feDistantLight elevation="90"/></feSpecularLighting>"#
            ),
            vec![(9, 9, 0.5, Some(1.0))],
        ),
        (
            "a point",
            format!(
                "{flat}{}",
                diffuse("s", r#"<fePointLight x="10.5" y="10.5" z="10"/>"#)
            ),
            vec![
                (10, 10, 1.0, Some(1.0)),
                (0, 10, 1.0, Some(linear(half))),
            ],
        ),
        (
            "a spot's cone",
            format!(
                "{flat}{}",
                diffuse(
                    "s",
                    r#"<feSpotLight x="10.5" y="10.5" z="10" pointsAtX="10.5" pointsAtY="10.5" limitingConeAngle="30"/>"#
                )
            ),
            vec![(10, 10, 1.0, Some(1.0)), (0, 10, 1.0, Some(0.0))],
        ),
    ];
    for (name, primitives, want) in rows {
        assert_pixels(&filtered("sRGB", "black", &primitives), &want, name);
    }
}

/// The specification's reference turbulence, for the alpha channel at `point`.
fn reference_noise(
    seed: i64,
    mut frequency: f64,
    octaves: u32,
    fractal: bool,
    stitch: Option<f64>,
    point: [f64; 2],
) -> f64 {
    let (m, a, q, r) = (2_147_483_647i64, 16_807, 127_773, 2_836);
    let next = |s: i64| {
        let v = a * (s % q) - r * (s / q);
        if v <= 0 { v + m } else { v }
    };
    let mut seed = seed;
    let mut lattice = vec![0usize; 514];
    let mut gradient = vec![[[0.0f64; 2]; 4]; 514];
    for k in 0..4 {
        for i in 0..256 {
            lattice[i] = i;
            let mut g = [0.0; 2];
            for v in &mut g {
                seed = next(seed);
                *v = ((seed % 512) - 256) as f64 / 256.0;
            }
            let s = f64::hypot(g[0], g[1]);
            gradient[i][k] = [g[0] / s, g[1] / s];
        }
    }
    let mut i = 255;
    while i > 0 {
        seed = next(seed);
        lattice.swap(i, (seed % 256) as usize);
        i -= 1;
    }
    for i in 0..258 {
        lattice[256 + i] = lattice[i];
        gradient[256 + i] = gradient[i];
    }
    // A stitched tile of `size` from 0: the nearer whole number of periods.
    let mut wrap = stitch.map(|size| {
        let low = (size * frequency).floor() / size;
        let high = (size * frequency).ceil() / size;
        frequency = if frequency / low < high / frequency {
            low
        } else {
            high
        };
        let width = (size * frequency + 0.5) as i64;
        (width, 4096 + width)
    });
    let mut at = [point[0] * frequency, point[1] * frequency];
    let (mut sum, mut ratio) = (0.0, 1.0);
    for _ in 0..octaves {
        let axis = |v: f64| {
            let t = v + 4096.0;
            let (mut b0, mut b1) = (t as i64, t as i64 + 1);
            if let Some((width, edge)) = wrap {
                b0 -= if b0 >= edge { width } else { 0 };
                b1 -= if b1 >= edge { width } else { 0 };
            }
            let r0 = t - (t as i64) as f64;
            ((b0 & 255) as usize, (b1 & 255) as usize, r0, r0 - 1.0)
        };
        let ((x0, x1, rx0, rx1), (y0, y1, ry0, ry1)) = (axis(at[0]), axis(at[1]));
        let (i, j) = (lattice[x0], lattice[x1]);
        let dot = |b: usize, x: f64, y: f64| {
            let g = gradient[lattice[b]][3];
            x * g[0] + y * g[1]
        };
        let (sx, sy) = (rx0 * rx0 * (3.0 - 2.0 * rx0), ry0 * ry0 * (3.0 - 2.0 * ry0));
        let (u, v) = (dot(i + y0, rx0, ry0), dot(j + y0, rx1, ry0));
        let top = u + sx * (v - u);
        let (u, v) = (dot(i + y1, rx0, ry1), dot(j + y1, rx1, ry1));
        let noise = top + sy * (u + sx * (v - u) - top);
        sum += if fractal { noise } else { noise.abs() } / ratio;
        at = [at[0] * 2.0, at[1] * 2.0];
        ratio *= 2.0;
        wrap = wrap.map(|(width, edge)| (width * 2, edge * 2 - 4096));
    }
    (if fractal { (sum + 1.0) / 2.0 } else { sum }).clamp(0.0, 1.0)
}

#[test]
fn an_svg_filter_makes_the_specifications_noise() {
    for (kind, stitch) in [
        ("fractalNoise", false),
        ("turbulence", false),
        ("turbulence", true),
    ] {
        let tiles = if stitch { "stitch" } else { "noStitch" };
        let i = filtered(
            "sRGB",
            "black",
            &format!(
                r#"<feTurbulence type="{kind}" baseFrequency="0.13" numOctaves="3" seed="7" stitchTiles="{tiles}"/>"#
            ),
        );
        for (x, y) in [(0, 0), (5, 9), (19, 13)] {
            let want = reference_noise(
                7,
                0.13,
                3,
                kind == "fractalNoise",
                stitch.then_some(20.0),
                [x as f64 + 0.5, y as f64 + 0.5],
            );
            let got = alpha(&i, x, y);
            assert!(
                (f64::from(got) - want).abs() < 1e-5,
                "{kind} {tiles} ({x}, {y}): {got}, not {want}"
            );
        }
    }
}

/// `color-interpolation-filters` is where a half-covered white meets black;
/// the CSS functions work on sRGB codes; and the filter comes before the clip
/// and the opacity.
#[test]
fn an_svg_filter_space_functions_and_order() {
    let half = r#"<feFlood result="k"/><feFlood flood-color="white" flood-opacity="0.5"/><feComposite in2="k"/>"#;
    for (space, want) in [("linearRGB", 0.5), ("sRGB", linear(0.5))] {
        let i = filtered(space, "black", half);
        assert_pixels(&i, &[(2, 2, 1.0, Some(want))], space);
    }
    let code = 128.0 / 255.0;
    let grey = |filter: &str| {
        svg(&format!(
            r##"<rect x="4" y="4" width="8" height="8" fill="#808080" filter="{filter}"/>"##
        ))
    };
    for (filter, x, a, want) in [
        ("brightness(50%)", 8, 1.0, Some(linear(code * 0.5))),
        ("invert(1)", 8, 1.0, Some(linear(1.0 - code))),
        ("contrast(0)", 8, 1.0, Some(linear(0.5))),
        ("grayscale(1) sepia(0)", 8, 1.0, Some(linear(code))),
        ("opacity(0.25)", 8, 0.25, Some(linear(code))),
        ("drop-shadow(6px 0px black)", 16, 1.0, Some(0.0)),
    ] {
        assert_pixels(&grey(filter), &[(x, 8, a, want)], filter);
    }
    let i = svg(
        r##"<filter id="d"><feMorphology operator="dilate" radius="1"/></filter>
        <clipPath id="c"><rect width="10" height="20"/></clipPath>
        <rect x="4" y="4" width="8" height="8" filter="url(#d)" clip-path="url(#c)" opacity="0.5"/>"##,
    );
    assert_alpha(&i, &[(3, 8, 0.5), (9, 8, 0.5), (10, 8, 0.0)], "order");
}

/// The region is the element's box, a tenth out each side, where none is
/// stated, and `feImage` draws a file in its subregion.
#[test]
fn an_svg_filter_region_and_image() {
    let i = svg(
        r#"<filter id="f"><feFlood/></filter><rect x="4" y="4" width="8" height="8" filter="url(#f)"/>"#,
    );
    // 3.2..12.8 holds the centres of 3..=12.
    let alphas = [(2, 8, 0.0), (3, 8, 1.0), (12, 8, 1.0), (13, 8, 0.0)];
    assert_alpha(&i, &alphas, "the default region");
    let image = format!(
        r#"<feImage x="2" y="3" width="4" height="4" href="data:image/png;base64,{BLACK_PNG}"/>"#
    );
    let i = filtered("sRGB", "white", &image);
    assert_pixels(
        &i,
        &[(3, 4, 1.0, Some(0.0)), (7, 4, 0.0, None), (8, 8, 0.0, None)],
        "feImage",
    );
}

/// What a filter cannot be, the element is drawn without.
#[test]
fn an_svg_filter_not_taken_is_listed() {
    for (filter, element, want) in [
        ("<feOffset/>", r#"transform="rotate(30 8 8)""#, "rotation"),
        (r#"<feOffset in="FillPaint"/>"#, "", "FillPaint"),
        ("<feSharpen/>", "", "feSharpen"),
        (r#"<feImage href="a.png"/>"#, "", "not fetched"),
        (
            r#"<feConvolveMatrix order="99" kernelMatrix="1"/>"#,
            "",
            "order",
        ),
    ] {
        let body = format!(
            r#"<filter id="f">{filter}</filter><rect x="4" y="4" width="8" height="8" {element} filter="url(#f)"/>"#
        );
        let report = read_svg("0 0 20 20", &body).unwrap();
        assert!(
            report.skipped.len() == 1 && report.skipped[0].contains(want),
            "{body}: {:?}",
            report.skipped
        );
        assert_eq!(alpha(&drawn_svg(report), 8, 8), 1.0, "{body}");
    }
}

/// Three plain paints one after another are one `Shapes`, and a clip between
/// them leaves the two on either side as nodes of their own.
#[test]
fn an_svg_run_of_paints_is_one_node() {
    let square = |x: u32| format!(r#"<rect x="{x}" y="2" width="4" height="4" fill="black"/>"#);
    let (a, b, c) = (square(0), square(6), square(12));
    let report = read_svg("0 0 20 20", &format!("{a}{b}{c}")).unwrap();
    assert!(
        report.line.contains("3 paths in 1 Shapes"),
        "{}",
        report.line
    );
    let runs = report.graph.nodes.iter().filter_map(|n| match &*n.kind {
        NodeKind::Shapes(s) => Some(s.shapes.len()),
        _ => None,
    });
    assert_eq!(runs.collect::<Vec<_>>(), [3]);
    assert_alpha(
        &drawn_svg(report),
        &[(1, 3, 1.0), (5, 3, 0.0), (7, 3, 1.0), (13, 3, 1.0)],
        "a run",
    );
    let cut = r##"<clipPath id="c"><rect width="20" height="20"/></clipPath><rect width="4" height="4" clip-path="url(#c)"/>"##;
    let report = read_svg("0 0 20 20", &format!("{a}{b}{cut}{c}")).unwrap();
    assert!(
        report.line.contains("0 paths in 0 Shapes"),
        "{}",
        report.line
    );
}
