//! Pages: a PDF, an SVG and a PSD opened and drawn, a PDF's and an SVG's page
//! panned and zoomed, and a page of text scrolled. The engine writes no PDF,
//! SVG or PSD, so no export is timed.

use std::collections::HashMap;

use super::*;

use pixl_engine::graph::lower::layered_files::graph_from_psd;
use pixl_engine::graph::lower::pdf::{
    DeviceCmyk, PageBox, PageSelection, PdfAnnotations, PdfImportRequest, PdfLayers, PdfOverprint,
    graph_from_pdf,
};
use pixl_engine::graph::nodes::boxes::{Border, BoxShape, Boxes, Shadow};
use pixl_engine::graph::nodes::pipeline::SourceColour;
use pixl_engine::{
    Resampler, Source, SvgFontFamily, SvgFonts, SvgImportRequest, SvgSlant, SvgWeightAxis,
    UnknownFamily, import_svg,
};

/// The bar an open is held to, in ms.
const OPEN: f64 = 200.0;

/// The dense PDF's page in points: 8/3 pixels each makes it [`SCREEN`].
const SHEET: [u32; 2] = [960, 540];
/// The dense PDF's and SVG's filled and stroked paths.
const PATHS: usize = 300;
/// Their columns; the rows follow.
const COLUMNS: usize = 20;
/// Their lines of text, and the characters of each.
const LINES: usize = 60;
const LETTERS: usize = 80;
/// The text page's lines, characters a line and height.
const SCROLL_LINES: usize = 120;
const SCROLL_LETTERS: usize = 90;
const SCROLL_HEIGHT: u32 = 3600;

/// A file as an app holds it before it is opened.
#[derive(Clone)]
enum File {
    Pdf {
        bytes: Vec<u8>,
        pixels_per_point: f32,
    },
    Svg(Vec<u8>),
    Psd(Vec<u8>),
}

/// A file brought in: its graph, output `out`, and what that reads.
struct Opened {
    graph: Graph,
    stills: HashMap<String, Arc<Image>>,
    fonts: HashMap<String, Arc<FontData>>,
}

impl File {
    /// Import it whole. Anything left out is refused: the row would time less
    /// than its file.
    fn open(&self, threads: u32) -> Res<Opened> {
        let (opened, skipped) = match self {
            File::Pdf {
                bytes,
                pixels_per_point,
            } => {
                let request = PdfImportRequest {
                    source: Source::Bytes(bytes.clone()),
                    password: None,
                    layers: PdfLayers::FileDefault,
                    threads,
                    limits: None,
                    cancel: None,
                    pixels_per_point: *pixels_per_point,
                    page_box: PageBox::Crop,
                    pages: PageSelection::All,
                    cmyk: DeviceCmyk::Refuse,
                    overprint: PdfOverprint::Knockout,
                    resampler: Resampler::Bilinear,
                    max_paint_operations: 10_000,
                    annotations: PdfAnnotations::Leave,
                    cmaps: Default::default(),
                    fonts: Default::default(),
                };
                let report = graph_from_pdf(request, Uid(1))?;
                let mut skipped = report.skipped;
                let page = report
                    .pages
                    .into_iter()
                    .next()
                    .ok_or_else(|| PixlError::invalid("pages", "the file has none"))?;
                skipped.extend(page.skipped);
                let opened = Opened {
                    graph: out_of(page.graph, "picture"),
                    stills: report.stills.into_iter().collect(),
                    fonts: report.fonts.into_iter().collect(),
                };
                (opened, skipped)
            }
            File::Svg(bytes) => {
                let request = SvgImportRequest {
                    source: Source::Bytes(bytes.clone()),
                    threads,
                    limits: None,
                    cancel: None,
                    resampler: Resampler::Bilinear,
                    fonts: SvgFonts {
                        families: vec![SvgFontFamily {
                            family: FONT.into(),
                            weights: [1, 1000],
                            weight_axis: SvgWeightAxis::Fixed,
                            slant: SvgSlant::Upright,
                            font: FONT.into(),
                            fallback_fonts: Vec::new(),
                        }],
                        unknown: UnknownFamily::Refuse,
                    },
                };
                let report = import_svg(request, Uid(1))?;
                let opened = Opened {
                    graph: out_of(report.graph, "picture"),
                    stills: HashMap::new(),
                    fonts: HashMap::new(),
                };
                (opened, report.skipped)
            }
            File::Psd(bytes) => {
                let srgb = ColourSpaceRef::Srgb;
                let colour = SourceColour::Stated {
                    space: ColourSpaceRef::Srgb,
                };
                let read = graph_from_psd(bytes, &colour, &srgb, None, Uid(1))?;
                let opened = Opened {
                    graph: out_of(read.graph, "image"),
                    stills: read.stills,
                    fonts: HashMap::new(),
                };
                (opened, read.notes)
            }
        };
        if skipped.is_empty() {
            Ok(opened)
        } else {
            Err(PixlError::invalid("skipped", skipped.join("; ")))
        }
    }
}

// ── The files ────────────────────────────────────────────────────────────────

/// `len` characters of the made font, which has "A", "B" and a space.
fn words(line: usize, len: usize) -> String {
    "ABBA BAAB ABAB BABA "
        .chars()
        .cycle()
        .skip(line)
        .take(len)
        .collect()
}

/// Path `i`'s outline on a `w` × `h` page, in the numbers PDF and SVG both
/// write: the start, then four cubics' six.
fn outline(i: usize, [w, h]: [u32; 2]) -> [String; 5] {
    let cell = [
        f64::from(w) / COLUMNS as f64,
        f64::from(h) / (PATHS / COLUMNS) as f64,
    ];
    let x = ((i % COLUMNS) as f64 + 0.5) * cell[0];
    let y = ((i / COLUMNS) as f64 + 0.5) * cell[1];
    let r = 0.7 * cell[0].min(cell[1]);
    let k = 0.5523;
    let at = |points: &[[f64; 2]]| {
        points
            .iter()
            .map(|[dx, dy]| format!("{:.1} {:.1}", x + r * dx, y + r * dy))
            .collect::<Vec<_>>()
            .join(" ")
    };
    [
        at(&[[1.0, 0.0]]),
        at(&[[1.0, k], [k, 1.0], [0.0, 1.0]]),
        at(&[[-k, 1.0], [-1.0, k], [-1.0, 0.0]]),
        at(&[[-1.0, -k], [-k, -1.0], [0.0, -1.0]]),
        at(&[[k, -1.0], [1.0, -k], [1.0, 0.0]]),
    ]
}

/// Path `i`'s colour, each part in `0..1`.
fn tint(i: usize) -> [f64; 3] {
    [(i % 7) as f64 / 7.0, (i % 5) as f64 / 5.0, 0.6]
}

/// One page: [`PATHS`] filled and stroked outlines, a quarter of them half
/// transparent, four pictures and [`LINES`] lines in the embedded made font.
fn dense_pdf() -> Res<File> {
    const PICTURE: [usize; 2] = [320, 180];
    let mut content = String::new();
    for i in 0..PATHS {
        let [start, a, b, c, d] = outline(i, SHEET);
        let [red, green, blue] = tint(i);
        let paint = ["f", "S", "B"][i % 3];
        let drawn = format!(
            "{red:.2} {green:.2} {blue:.2} rg 0.1 0.1 0.2 RG 1.5 w {start} m {a} c {b} c {c} c {d} c h {paint}"
        );
        content += &match i % 4 {
            0 => format!("q /Half gs {drawn} Q\n"),
            _ => format!("{drawn}\n"),
        };
    }
    for k in 0..4 {
        content += &format!("q 220 0 0 124 {} 40 cm /Im{k} Do Q\n", 20 + 235 * k);
    }
    for n in 0..LINES {
        content += &format!(
            "BT 0 0 0 rg /F 7 Tf 20 {:.1} Td ({}) Tj ET\n",
            525.0 - 8.5 * n as f64,
            words(n, LETTERS)
        );
    }
    let stream = |dict: &str, data: &[u8]| {
        let mut object = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
        object.extend(data);
        object.extend(b"\nendstream");
        object
    };
    let [w, h] = SHEET;
    // Object 1 up: the catalogue, the tree, the page, its content, the font,
    // its descriptor and program, then the pictures.
    let mut objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Resources << /Font << /F 5 0 R >> /ExtGState << /Half << /ca 0.5 /CA 0.5 >> >> /XObject << /Im0 8 0 R /Im1 9 0 R /Im2 10 0 R /Im3 11 0 R >> >> /Contents 4 0 R >>"
        )
        .into_bytes(),
        stream("", content.as_bytes()),
        format!(
            "<< /Type /Font /Subtype /TrueType /BaseFont /Made /Encoding /WinAnsiEncoding /FirstChar 32 /LastChar 66 /Widths [{}] /FontDescriptor 6 0 R >>",
            "1000 ".repeat(35)
        )
        .into_bytes(),
        b"<< /Type /FontDescriptor /FontName /Made /Flags 32 /FontFile2 7 0 R >>".to_vec(),
        stream("", &font::spaced_font()),
    ];
    let [pw, ph] = PICTURE;
    let image = format!(
        "/Type /XObject /Subtype /Image /Width {pw} /Height {ph} /ColorSpace /DeviceRGB /BitsPerComponent 8"
    );
    objects.extend((0..4).map(|k| {
        let samples: Vec<u8> = (0..pw * ph)
            .flat_map(|i| {
                let (x, y) = (i % pw, i / pw);
                [(x + 60 * k) as u8, (y + 40 * k) as u8, ((x + y) / 2) as u8]
            })
            .collect();
        stream(&image, &samples)
    }));
    let mut bytes = b"%PDF-1.7\n".to_vec();
    let mut table = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for (number, object) in (1..).zip(&objects) {
        table += &format!("{:010} 00000 n \n", bytes.len());
        bytes.extend(format!("{number} 0 obj\n").into_bytes());
        bytes.extend(object);
        bytes.extend(b"\nendobj\n");
    }
    let at = bytes.len();
    bytes.extend(table.into_bytes());
    bytes.extend(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{at}\n%%EOF\n",
            objects.len() + 1
        )
        .into_bytes(),
    );
    Ok(File::Pdf {
        bytes,
        pixels_per_point: SCREEN[0] as f32 / SHEET[0] as f32,
    })
}

/// The same page as SVG, at [`SCREEN`]: gradient and flat fills, strokes, four
/// embedded PNGs and [`LINES`] lines of text.
fn dense_svg() -> Res<File> {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let [w, h] = SCREEN;
    let mut text = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ffcc00"/><stop offset="1" stop-color="#3322aa"/></linearGradient></defs>"##
    );
    for i in 0..PATHS {
        let [start, a, b, c, d] = outline(i, SCREEN);
        let [red, green, blue] = tint(i).map(|v| (255.0 * v) as u8);
        let fill = match i % 5 {
            0 => "url(#g)".to_string(),
            _ => format!("rgb({red},{green},{blue})"),
        };
        let stroke = ["none", "#223344", "#223344"][i % 3];
        let opacity = [0.5, 1.0, 1.0, 1.0][i % 4];
        text += &format!(
            r#"<path d="M {start} C {a} {b} {c} {d} Z" fill="{fill}" fill-opacity="{opacity}" stroke="{stroke}" stroke-width="3"/>"#
        );
    }
    let picture = png()?;
    let data: String = picture
        .chunks(3)
        .flat_map(|c| {
            let n = c
                .iter()
                .enumerate()
                .fold(0u32, |n, (k, b)| n | u32::from(*b) << (16 - 8 * k));
            (0..4).map(move |k| match k <= c.len() {
                true => char::from(ABC[(n >> (18 - 6 * k)) as usize & 63]),
                false => '=',
            })
        })
        .collect();
    for k in 0..4 {
        text += &format!(
            r#"<image x="{}" y="100" width="480" height="270" href="data:image/png;base64,{data}"/>"#,
            60 + 620 * k
        );
    }
    for n in 0..LINES {
        text += &format!(
            r##"<text x="40" y="{}" font-family="{FONT}" font-size="18" fill="#000000">{}</text>"##,
            40 + 23 * n,
            words(n, LETTERS)
        );
    }
    text += "</svg>";
    Ok(File::Svg(text.into_bytes()))
}

/// A PSD of [`SCREEN`], its planes stored raw: an opaque ground under eleven
/// part-transparent layers of 960 × 540 in four blend modes.
fn dense_psd() -> Res<File> {
    const BLENDS: [&[u8; 4]; 4] = [b"norm", b"mul ", b"scrn", b"over"];
    let [w, h] = SCREEN;
    // `[left, top, width, height]`.
    let layers: Vec<[u32; 4]> = [[0, 0, w, h]]
        .into_iter()
        .chain((0..11).map(|k| [140 * k, 35 * k, 960, 540]))
        .collect();
    let mut info = (layers.len() as i16).to_be_bytes().to_vec();
    let mut planes = Vec::new();
    for (k, &[left, top, width, height]) in layers.iter().enumerate() {
        info.extend(
            [top, left, top + height, left + width]
                .map(u32::to_be_bytes)
                .concat(),
        );
        info.extend(4u16.to_be_bytes());
        // Alpha, then red, green and blue.
        for channel in [-1i16, 0, 1, 2] {
            info.extend(channel.to_be_bytes());
            info.extend((2 + width * height).to_be_bytes());
            planes.extend(0u16.to_be_bytes());
            planes.extend((0..width * height).map(|i| {
                let (x, y) = (i % width, i / width);
                match (channel, k) {
                    (-1, 0) => 255,
                    (-1, _) => (255 * x / width) as u8,
                    _ => ((x * (channel as u32 + 1) + y) / 4 + 23 * k as u32) as u8,
                }
            }));
        }
        info.extend(b"8BIM");
        info.extend(BLENDS[k % BLENDS.len()]);
        // Opacity, clipping, flags, filler.
        info.extend([if k == 0 { 255 } else { 200 }, 0, 0, 0]);
        // No mask, no blending ranges, an empty name padded to four bytes.
        info.extend(12u32.to_be_bytes());
        info.extend([0; 12]);
    }
    info.extend(planes);
    let mut bytes = b"8BPS".to_vec();
    bytes.extend(1u16.to_be_bytes());
    bytes.extend([0; 6]);
    bytes.extend(3u16.to_be_bytes());
    bytes.extend([h, w].map(u32::to_be_bytes).concat());
    // 8 bits, RGB, no colour mode data, no resources.
    bytes.extend([8u16, 3].map(u16::to_be_bytes).concat());
    bytes.extend([0; 8]);
    bytes.extend((4 + info.len() as u32).to_be_bytes());
    bytes.extend((info.len() as u32).to_be_bytes());
    bytes.extend(info);
    // The merged picture, raw and black.
    bytes.extend(vec![0; 2 + 3 * (w * h) as usize]);
    Ok(File::Psd(bytes))
}

// ── The rows ─────────────────────────────────────────────────────────────────

type Make = fn() -> Res<File>;

/// A fresh import and its first render each frame, nothing kept between them.
fn open_frames(mut host: Host, file: File) -> Res<Ready> {
    let cache = host.cache.clone();
    let step: Step = Box::new(move |_| {
        let opened = file.open(host.threads)?;
        host.resources.stills.extend(opened.stills);
        host.resources.fonts.extend(opened.fonts);
        let graph = host.held(opened.graph);
        host.frame(&graph, Time::ZERO, None)
    });
    Ok(Ready {
        step,
        cache: Some(cache),
        heard: None,
    })
}

/// A `[dense, light]` pair of files, each opened.
fn opens(b: &mut Bench, session: &'static str, files: [(&str, Make); 2]) -> Res<()> {
    for (name, make) in files {
        for &mode in b.modes {
            let host = b.host(mode, 0, resources()?);
            b.row(session, name.into(), mode, budgeted(OPEN), move || {
                open_frames(host, make()?)
            });
        }
    }
    Ok(())
}

/// The page of `file`, [`SCREEN`] pixels at 1/1, imported once and then seen
/// through `view`.
fn view_frames(mut host: Host, file: File, view: fn(usize) -> (Rational, Rect)) -> Res<Ready> {
    let opened = file.open(host.threads)?;
    host.resources.stills.extend(opened.stills);
    host.resources.fonts.extend(opened.fonts);
    frames(host, opened.graph, Change::View(view))
}

/// A screen over the page zoomed to between 65/64 and 95/64, drifting. The
/// drift stays inside the zoomed page.
fn zoomed(i: usize) -> (Rational, Rect) {
    // Odd over 64: a reduced fraction.
    let num = 65 + 2 * (i % 16) as i64;
    let [x, y] = [(SCREEN[0], 13), (SCREEN[1], 11)]
        .map(|(side, drift)| i64::from(side) * (num - 64) / 128 + i as i64 % drift);
    (
        Rational { num, den: 64 },
        Rect::new(x, y, SCREEN[0], SCREEN[1]),
    )
}

/// The same views of the page drawn once at 1/1, kept where it was made, pinned
/// and stretched: what an app shows until the hand stops.
fn stretched_frames(mut host: Host, file: File) -> Res<Ready> {
    let opened = file.open(host.threads)?;
    host.resources.stills.extend(opened.stills);
    host.resources.fonts.extend(opened.fonts);
    let out = ["out".to_string()];
    let kept = host.render(&Arc::new(opened.graph), &out, Time::ZERO, None, &out)?;
    for (_, page) in kept.outputs {
        host.cache.pin(Uid(FIRST.into()), page);
    }
    // The page's own nodes are not in the graph that follows.
    host.cpu_nodes.clear();
    let [width, height] = SCREEN;
    let moved = FIRST + 1;
    // What the page is pinned on: its size, never painted.
    let held = json!({"Solid": {"rect": {"x": 0, "y": 0, "width": width, "height": height},
        "rgb": [0.0, 0.0, 0.0], "alpha": 1.0,
        "colour": {"headroom_nits": 203.0, "referred": "Display", "unbounded": true}}});
    let stretched = nodes(json!([
        [held, []],
        still_transform([0.0; 3], [0.0; 3], 1.0, [0.0; 3]),
        [{"Place": {"resampler": "Bilinear"}}, [["image", FIRST], ["transform", moved]]],
    ]))?;
    let change = Change::Edits(Arc::new(move |i| {
        let (Rational { num, den }, view) = zoomed(i);
        let scale = num as f64 / den as f64;
        let moved = Uid(moved.into());
        vec![
            set(moved, "/scale", json!([scale, scale, scale])),
            set(moved, "/translate", json!([-view.x, -view.y, 0])),
        ]
    }));
    host.roi = Some(Rect::new(0, 0, width, height));
    frames(host, stretched, change)
}

fn views(b: &mut Bench, session: &'static str, name: &str, make: Make) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        b.row(session, name.into(), mode, budgeted(HZ60), move || {
            view_frames(host, make()?, zoomed)
        });
        let host = b.host(mode, CACHE, resources()?);
        b.row(
            session,
            format!("{name}, stretched"),
            mode,
            budgeted(HZ60),
            move || stretched_frames(host, make()?),
        );
    }
    Ok(())
}

const PDF: &str = "300 paths, 4800 glyphs, 4 pictures";

pub(super) fn pdf_open(b: &mut Bench) -> Res<()> {
    let seed: Make = || {
        Ok(File::Pdf {
            bytes: include_bytes!("../../fuzz/parser-seeds/pdf/basic.pdf").to_vec(),
            // 64 × 48 points, 1440 pixels high.
            pixels_per_point: 30.0,
        })
    };
    opens(
        b,
        "pdf_open",
        [(PDF, dense_pdf), ("basic.pdf, two paths", seed)],
    )
}

pub(super) fn pdf_view(b: &mut Bench) -> Res<()> {
    views(b, "pdf_view", PDF, dense_pdf)
}

const SVG: &str = "300 paths, 4800 glyphs, 4 PNGs";

pub(super) fn svg_open(b: &mut Bench) -> Res<()> {
    let seed: Make = || {
        Ok(File::Svg(
            include_bytes!("../../fuzz/parser-seeds/svg/basic.svg").to_vec(),
        ))
    };
    opens(
        b,
        "svg_open",
        [(SVG, dense_svg), ("basic.svg, 32x24", seed)],
    )
}

pub(super) fn svg_view(b: &mut Bench) -> Res<()> {
    views(b, "svg_view", SVG, dense_svg)
}

pub(super) fn psd_open(b: &mut Bench) -> Res<()> {
    let seed: Make = || {
        Ok(File::Psd(
            include_bytes!("../../fuzz/parser-seeds/psd/two_layers.psd").to_vec(),
        ))
    };
    opens(
        b,
        "psd_open",
        [
            ("12 layers 2560x1440", dense_psd),
            ("two_layers.psd, 4x4", seed),
        ],
    )
}

// ── A page of text scrolled ──────────────────────────────────────────────────

/// A screen down the text page, no place seen twice in 2160 frames.
fn scrolled(i: usize) -> (Rational, Rect) {
    let y = (i * 37) % (SCROLL_HEIGHT - SCREEN[1]) as usize;
    (
        Rational { num: 1, den: 1 },
        Rect::new(0, y as i64, SCREEN[0], SCREEN[1]),
    )
}

pub(super) fn text_page(b: &mut Bench) -> Res<()> {
    for &mode in b.modes {
        let host = b.host(mode, CACHE, resources()?);
        b.row(
            "text_page",
            format!("{SCROLL_LINES} lines of {SCROLL_LETTERS} letters, scrolled"),
            mode,
            budgeted(HZ60),
            move || {
                let text: Vec<String> = (0..SCROLL_LINES)
                    .map(|n| words(n, SCROLL_LETTERS))
                    .collect();
                let kind = text_kind(text.join("\n"), [100.0, 40.0], 26.0);
                let graph = document(SCREEN[0], SCROLL_HEIGHT, vec![layer(kind, json!({}))])?;
                frames(host, graph, Change::View(scrolled))
            },
        );
    }
    Ok(())
}

// ── 2,000 boxes ──────────────────────────────────────────────────────────────

/// A page of cards as a web page draws them: 40 across and 50 down, each
/// rounded, with a border and a shadow; `hovered` is lit and casts further.
fn cards(hovered: usize) -> Node {
    let boxes = (0..2000)
        .map(|k| {
            let lit = k == hovered;
            BoxShape {
                rect: [
                    8.0 + 64.0 * (k % 40) as f64,
                    8.0 + 72.0 * (k / 40) as f64,
                    56.0,
                    60.0,
                ],
                radii: [8.0; 4],
                fill: Some(match lit {
                    true => [0.9, 0.93, 1.0, 1.0],
                    false => [0.8, 0.8, 0.82, 1.0],
                }),
                border: Some(Border {
                    widths: [1.0; 4],
                    colour: [0.2, 0.22, 0.3, 1.0],
                }),
                shadow: Some(Shadow {
                    offset: [0.0, 2.0],
                    sigma: if lit { 6.0 } else { 2.0 },
                    spread: 0.0,
                    colour: [0.0, 0.0, 0.0, 0.35],
                }),
            }
        })
        .collect();
    Node {
        uid: Uid(FIRST.into()),
        name: "cards".into(),
        kind: NodeKind::Boxes(Boxes {
            width: SCREEN[0],
            height: SCROLL_HEIGHT,
            boxes,
        })
        .into(),
        curves: Vec::new(),
        inputs: Vec::new(),
    }
}

pub(super) fn boxes(b: &mut Bench) -> Res<()> {
    let hover: fn(usize) -> Change = |_| {
        Change::Edits(Arc::new(|i| {
            // A card of the first screen, another each frame.
            vec![Edit::ReplaceNode {
                uid: Uid(FIRST.into()),
                node: cards((i * 41) % 800),
            }]
        }))
    };
    let rows: [(&str, fn(usize) -> Change); 2] = [
        ("2,000 boxes, one hovered", hover),
        ("2,000 boxes, scrolled", |_| Change::View(scrolled)),
    ];
    for (name, change) in rows {
        for &mode in b.modes {
            let mut host = b.host(mode, CACHE, resources()?);
            host.roi = Some(Rect::new(0, 0, SCREEN[0], SCREEN[1]));
            b.row("boxes", name.into(), mode, budgeted(HZ120), move || {
                let graph = Graph {
                    nodes: vec![cards(0)],
                    outputs: vec![Output {
                        name: "out".into(),
                        from: Uid(FIRST.into()),
                    }],
                };
                frames(host, graph, change(0))
            });
        }
    }
    Ok(())
}
