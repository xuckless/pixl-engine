//! Import through the public API: small files written here, whose pixels
//! follow from what they say. Every picture is 20 × 20.

#[path = "common/font.rs"]
mod font;
#[path = "common/import.rs"]
mod import;

use import::{alpha, picture};
use pixl_engine::graph::lower::pdf::{
    DeviceCmyk, PageBox, PageSelection, PdfAnnotations, PdfFieldKind, PdfFieldValue, PdfFontAsked,
    PdfFontFile, PdfGlyphsBy, PdfImportReport, PdfImportRequest, PdfLayers, PdfOverprint,
    graph_from_pdf,
};
use pixl_engine::graph::{ImageValue, NodeKind, Resources, Uid};
use pixl_engine::{FontFormat, Resampler, Source, Time};
use std::sync::Arc;

/// A 20 × 20 page whose resources are `resources` and whose content is
/// `content`, with `objects` (from 10 on) beside them. It has no cross
/// reference: the reader finds the objects by scanning.
fn page(resources: &str, content: &str, objects: &[String]) -> Vec<u8> {
    let mut out = String::from("%PDF-1.7\n1 0 obj <</Type/Catalog/Pages 2 0 R>> endobj\n");
    out += "2 0 obj <</Type/Pages/Kids[3 0 R]/Count 1>> endobj\n";
    out += &format!(
        "3 0 obj <</Type/Page/Parent 2 0 R/MediaBox[0 0 20 20]/Contents 4 0 R/Resources<<{resources}>>>> endobj\n"
    );
    out += &stream(4, "", content);
    for o in objects {
        out += o;
    }
    out += "trailer <</Root 1 0 R>>\n%%EOF";
    out.into_bytes()
}

fn stream(n: u32, dict: &str, data: &str) -> String {
    format!(
        "{n} 0 obj <<{dict}/Length {}>> stream\n{data}\nendstream endobj\n",
        data.len()
    )
}

fn request(pdf: Vec<u8>) -> PdfImportRequest {
    PdfImportRequest {
        source: Source::Bytes(pdf),
        password: None,
        layers: PdfLayers::FileDefault,
        threads: 2,
        limits: None,
        cancel: None,
        pixels_per_point: 1.0,
        page_box: PageBox::Media,
        pages: PageSelection::All,
        cmyk: DeviceCmyk::Refuse,
        overprint: PdfOverprint::Multiply,
        resampler: Resampler::Bilinear,
        max_paint_operations: 1000,
        annotations: PdfAnnotations::Leave,
        cmaps: Default::default(),
        fonts: Default::default(),
    }
}

fn imported(pdf: Vec<u8>) -> PdfImportReport {
    graph_from_pdf(request(pdf), Uid(1)).unwrap()
}

/// The first page of `report`, drawn.
fn rendered(report: PdfImportReport) -> Arc<ImageValue> {
    let resources = Resources {
        stills: report.stills.into_iter().collect(),
        fonts: report.fonts.into_iter().collect(),
        ..Resources::empty()
    };
    picture(report.pages[0].graph.clone(), resources, Time::ZERO)
}

fn drawn(pdf: Vec<u8>) -> Arc<ImageValue> {
    let report = imported(pdf);
    assert_eq!(report.pages[0].skipped, Vec::<String>::new());
    rendered(report)
}

/// A cell whose left half is painted, every 10 units: columns in tens.
#[test]
fn a_tiling_pattern_repeats_its_cell() {
    let tile = stream(
        10,
        "/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 10 10]/XStep 10/YStep 10/Resources<<>>",
        "0 0 5 10 re f",
    );
    let i = drawn(page(
        "/Pattern<</P 10 0 R>>",
        "/Pattern cs /P scn 0 0 20 20 re f",
        &[tile],
    ));
    for (x, want) in [(2, 1.0), (7, 0.0), (12, 1.0), (17, 0.0)] {
        for y in [2, 12] {
            assert_eq!(alpha(&i, x, y), want, "({x}, {y})");
        }
    }
}

/// A square drawn through a mask that is half grey, and an inner square that
/// an even-odd fill leaves open.
#[test]
fn a_soft_mask_and_a_hole_let_through_what_they_say() {
    let mask = stream(
        10,
        "/Type/XObject/Subtype/Form/BBox[0 0 20 20]/Group<</S/Transparency/CS/DeviceGray>>",
        "0.5 g 0 0 10 20 re f 1 g 10 0 10 20 re f",
    );
    let i = drawn(page(
        "/ExtGState<</M<</SMask<</S/Luminosity/G 10 0 R>>>>>>",
        "/M gs 0 0 20 20 re 4 4 12 12 re f*",
        &[mask],
    ));
    assert!((alpha(&i, 1, 1) - 0.5).abs() < 2e-3);
    assert!((alpha(&i, 18, 1) - 1.0).abs() < 2e-3);
    assert_eq!(alpha(&i, 10, 10), 0.0);
}

/// A free-form triangle mesh over the lower left half, and a fax image: one
/// Group 4 line of eight pixels, three of them black.
#[test]
fn a_mesh_and_a_fax_image() {
    // Flags and coordinates are whole bytes: (0,0) (20,0) (0,20), one colour.
    let mesh = stream(
        10,
        "/ShadingType 4/ColorSpace/DeviceGray/BitsPerCoordinate 8/BitsPerComponent 8/BitsPerFlag 8/Decode[0 255 0 255 0 1]/Filter/ASCIIHexDecode",
        "00000080 00140080 00001480>",
    );
    let i = drawn(page("/Shading<</S 10 0 R>>", "/S sh", &[mesh]));
    assert_eq!(alpha(&i, 2, 15), 1.0);
    assert_eq!(alpha(&i, 15, 2), 0.0);

    let fax = stream(
        10,
        "/Type/XObject/Subtype/Image/Width 8/Height 1/ImageMask true/BitsPerComponent 1/Filter[/ASCIIHexDecode/CCITTFaxDecode]/DecodeParms[null<</K -1/Columns 8>>]",
        "2F40>",
    );
    let i = drawn(page(
        "/XObject<</F 10 0 R>>",
        "16 0 0 20 2 0 cm /F Do",
        &[fax],
    ));
    // Pixels 2, 3 and 4 of eight, two units each from 2 on. The one row is
    // spread over all twenty by a line, whose middle is 0.025 of a row off.
    assert!((alpha(&i, 9, 10) - 0.975).abs() < 1e-6);
    assert_eq!(alpha(&i, 3, 10), 0.0);
    assert_eq!(alpha(&i, 16, 10), 0.0);
}

/// A spot that is pure red, over a blue square: overprinted the two leave
/// almost no light, knocked out (no `OP`) the red stands.
#[test]
fn a_spot_overprints_in_a_pdf() {
    let space = "/ColorSpace<</S[/Separation/Red/DeviceRGB<</FunctionType 2/Domain[0 1]/C0[1 1 1]/C1[1 0 0]/N 1>>]>>/ExtGState<</O<</OP true>>>>";
    let red = |state: &str| {
        let content = format!("0 0 1 rg 0 0 20 20 re f {state} /S cs 1 scn 0 0 20 20 re f");
        let i = drawn(page(space, &content, &[]));
        i.rgb.cpu().unwrap()[..3].iter().sum::<f32>()
    };
    let (over, out) = (red("/O gs"), red(""));
    assert!(over < 0.5 * out, "{over} of {out}");
}

/// The light of an sRGB code (IEC 61966-2-1).
fn srgb(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// The red channel at `(x, y)`, y down.
fn light(i: &ImageValue, x: usize, y: usize) -> f32 {
    let rgb = i.rgb.cpu().unwrap();
    // A picture of greys only may be one channel.
    rgb[(y * 20 + x) * (rgb.len() / 400)]
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect::<String>() + ">"
}

/// A grey ICC profile with a linear curve, as ICC.1 lays it out.
fn linear_grey_icc() -> Vec<u8> {
    let d50 = [0x0000_F6D6u32, 0x0001_0000, 0x0000_D32D];
    let mut p = vec![0u8; 128];
    p[8..12].copy_from_slice(&0x0210_0000u32.to_be_bytes());
    p[12..24].copy_from_slice(b"mntrGRAYXYZ ");
    p[36..40].copy_from_slice(b"acsp");
    p[68..80].copy_from_slice(&d50.map(u32::to_be_bytes).concat());
    p.extend(2u32.to_be_bytes());
    for (tag, at, len) in [(b"wtpt", 156u32, 20u32), (b"kTRC", 176, 12)] {
        p.extend(tag);
        p.extend(at.to_be_bytes());
        p.extend(len.to_be_bytes());
    }
    p.extend(b"XYZ \0\0\0\0");
    p.extend(d50.map(u32::to_be_bytes).concat());
    // A `curv` of no entries is the identity.
    p.extend(b"curv\0\0\0\0\0\0\0\0");
    let size = (p.len() as u32).to_be_bytes();
    p[..4].copy_from_slice(&size);
    p
}

/// An 8 × 8 baseline grey JPEG whose one DC and no AC make every sample 128.
fn grey_jpeg() -> Vec<u8> {
    let mut j = vec![0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00];
    j.extend([1; 64]);
    j.extend([0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    // A DC and an AC table of one code each, for symbol 0.
    for class in [0x00, 0x10] {
        j.extend([0xFF, 0xC4, 0, 20, class, 1]);
        j.extend([0; 15]);
        j.push(0);
    }
    j.extend([0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0, 0x3F, 0xFF, 0xD9]);
    j
}

fn image(dict: &str, data: &[u8]) -> String {
    stream(
        10,
        &format!("/Type/XObject/Subtype/Image/BitsPerComponent 8/{dict}"),
        &hex(data),
    )
}

/// A picture and a paint in one space make one light, and it is the stated
/// space's: a DCT image in an Indexed space, DeviceGray as sRGB both ways, a
/// grey ICC profile through its own curve both ways.
#[test]
fn a_pdf_colour_is_read_in_its_stated_space() {
    let icc = stream(11, "/N 1/Filter/ASCIIHexDecode", &hex(&linear_grey_icc()));
    let white = format!("<{}>", "FF".repeat(256));
    let dct = image(
        &format!(
            "Width 8/Height 8/Filter[/ASCIIHexDecode/DCTDecode]/ColorSpace[/Indexed/DeviceGray 255 {white}]"
        ),
        &grey_jpeg(),
    );
    let dot = |space: &str| {
        image(
            &format!("Width 1/Height 1/Filter/ASCIIHexDecode/ColorSpace {space}"),
            &[128],
        )
    };
    let whole = "20 0 0 20 0 0 cm /I Do";
    let code = 128.0f32 / 255.0;
    for (name, object, content, want) in [
        ("dct", dct, whole, 1.0),
        ("gray image", dot("/DeviceGray"), whole, srgb(code)),
        (
            "gray paint",
            String::new(),
            "0.50196078 g 0 0 20 20 re f",
            srgb(code),
        ),
        ("icc image", dot("[/ICCBased 11 0 R]"), whole, code),
        (
            "icc paint",
            String::new(),
            "/C cs 0.5 sc 0 0 20 20 re f",
            0.5,
        ),
    ] {
        let resources = if object.is_empty() {
            "/ColorSpace<</C[/ICCBased 11 0 R]>>"
        } else {
            "/XObject<</I 10 0 R>>"
        };
        let i = drawn(page(resources, content, &[object, icc.clone()]));
        let got = light(&i, 10, 10);
        assert!((got - want).abs() < 1e-3, "{name}: {got} for {want}");
    }
}

/// A page's JPEGs, decoded side by side before they are drawn, are each the
/// picture its own stream says.
#[test]
fn a_pdf_page_of_two_jpegs_keeps_each() {
    let jpeg = |n| {
        stream(
            n,
            "/Type/XObject/Subtype/Image/BitsPerComponent 8/Width 8/Height 8/ColorSpace/DeviceGray/Filter[/ASCIIHexDecode/DCTDecode]",
            &hex(&grey_jpeg()),
        )
    };
    let report = imported(page(
        "/XObject<</I 10 0 R/J 11 0 R>>",
        "q 10 0 0 10 0 0 cm /I Do Q q 10 0 0 10 10 0 cm /J Do Q",
        &[jpeg(10), jpeg(11)],
    ));
    assert_eq!(report.pages[0].skipped, Vec::<String>::new());
    assert_eq!(report.stills.len(), 2);
    for (_, still) in &report.stills {
        assert_eq!((still.width, still.height, still.channels), (8, 8, 1));
        assert!(still.data.iter().all(|v| *v == 128));
    }
}

/// Spaces made and dropped one after another never answer for each other.
#[test]
fn a_pdf_paint_keeps_its_own_space() {
    let space = "/ColorSpace<</S[/Separation/K/DeviceGray<</FunctionType 2/Domain[0 1]/C0[1]/C1[0]/N 1>>]>>";
    let pair = "1 1 1 rg 0 0 1 1 re f 0 g /S cs 1 1 1 rg /S cs 1 scn 0 0 20 20 re f ";
    let i = drawn(page(space, &pair.repeat(8), &[]));
    assert!(light(&i, 10, 10).abs() < 1e-6);
}

/// A pattern lies in the space of the form that uses it: moved 5 with the
/// form, its painted halves are columns 5..10 and 15..20.
#[test]
fn a_pdf_pattern_in_a_form_moves_with_it() {
    let tile = stream(
        11,
        "/PatternType 1/PaintType 1/TilingType 1/BBox[0 0 10 10]/XStep 10/YStep 10/Resources<<>>",
        "0 0 5 10 re f",
    );
    let form = stream(
        10,
        "/Type/XObject/Subtype/Form/BBox[-5 0 15 20]/Matrix[1 0 0 1 5 0]/Resources<</Pattern<</P 11 0 R>>>>",
        "/Pattern cs /P scn -5 0 20 20 re f",
    );
    let i = drawn(page("/XObject<</F 10 0 R>>", "/F Do", &[form, tile]));
    for (x, want) in [(2, 0.0), (7, 1.0), (12, 0.0), (17, 1.0)] {
        assert_eq!(alpha(&i, x, 10), want, "{x}");
    }
}

/// A mesh's function is read over the parameter range its /Decode states.
#[test]
fn a_pdf_mesh_function_covers_its_decode_range() {
    let mesh = stream(
        10,
        "/ShadingType 4/ColorSpace/DeviceGray/BitsPerCoordinate 8/BitsPerComponent 8/BitsPerFlag 8/Decode[0 255 0 255 0 100]/Function<</FunctionType 2/Domain[0 100]/C0[0]/C1[0.01]/N 1>>/Filter/ASCIIHexDecode",
        "00000080 00140080 00001480>",
    );
    let i = drawn(page("/Shading<</S 10 0 R>>", "/S sh", &[mesh]));
    let want = srgb(128.0 / 255.0);
    assert!((light(&i, 2, 15) - want).abs() < 1e-3);
}

/// Bad input is listed, not drawn and not a panic.
#[test]
fn a_pdf_says_what_it_does_not_draw() {
    let fax = stream(
        10,
        "/Type/XObject/Subtype/Image/Width 8/Height 1/ColorSpace/DeviceRGB/Mask[0 0 0 0 0 0]/BitsPerComponent 1/Filter[/ASCIIHexDecode/CCITTFaxDecode]/DecodeParms[null<</K -1/Columns 8>>]",
        "2F40>",
    );
    let flat = image(
        "Width 1/Height 1/Filter/ASCIIHexDecode/ColorSpace/DeviceGray",
        &[0],
    );
    let font = stream(10, "/N 0", "");
    let cid = format!(
        "/Font<</F<</Type/Font/Subtype/Type0/Encoding/Identity-H/DescendantFonts[<</FontDescriptor<<>>/W[{}]>>]>>>>",
        "0 65535 500 ".repeat(20)
    );
    let selfmask = stream(
        10,
        "/Type/XObject/Subtype/Form/BBox[0 0 20 20]/Group<</S/Transparency/CS/DeviceGray>>/Resources<</ExtGState<</M<</SMask<</S/Alpha/G 10 0 R>>>>>>>>",
        "/M gs /M gs 0 0 20 20 re f",
    );
    for (resources, content, object, why) in [
        (
            "/XObject<</I 10 0 R>>",
            "/I Do",
            fax,
            "space of 3 components",
        ),
        (
            "/XObject<</I 10 0 R>>",
            "q 0 0 0 0 0 0 cm /I Do Q",
            flat,
            "no area",
        ),
        (cid.as_str(), "BT /F 10 Tf (ab) Tj ET", font, "CID widths"),
        (
            "/ExtGState<</M<</SMask<</S/Alpha/G 10 0 R>>>>>>",
            "/M gs 0 0 20 20 re f",
            selfmask,
            "uses itself",
        ),
    ] {
        let report = imported(page(resources, content, &[object]));
        let skipped = report.pages[0].skipped.join("; ");
        assert!(skipped.contains(why), "{why}: {skipped}");
        rendered(report);
    }
}

/// Forms that run forms are held to the caller's cap though they paint
/// nothing.
#[test]
fn a_pdf_form_tree_is_capped() {
    let form = |n: u32, resources: &str, content: &str| {
        stream(
            n,
            &format!("/Type/XObject/Subtype/Form/BBox[0 0 20 20]/Resources<<{resources}>>"),
            content,
        )
    };
    let pdf = page(
        "/XObject<</A 10 0 R>>",
        "/A Do",
        &[
            form(10, "/XObject<</B 11 0 R>>", &"/B Do ".repeat(20)),
            form(11, "/XObject<</C 12 0 R>>", &"/C Do ".repeat(20)),
            form(12, "", ""),
        ],
    );
    let mut capped = request(pdf);
    capped.max_paint_operations = 100;
    let e = graph_from_pdf(capped, Uid(1)).unwrap_err().to_string();
    assert!(e.contains("max_paint_operations"), "{e}");
}

/// The same shading pattern set fifty times is one picture.
#[test]
fn a_pdf_pattern_is_built_once() {
    let object = "10 0 obj <</PatternType 2/Shading<</ShadingType 2/ColorSpace/DeviceGray/Coords[0 0 20 0]/Function<</FunctionType 2/Domain[0 1]/N 1>>>>>> endobj\n".to_string();
    let content = format!("/Pattern cs {}", "/P scn ".repeat(50));
    let report = imported(page("/Pattern<</P 10 0 R>>", &content, &[object]));
    assert_eq!(report.stills.len(), 1);
}

/// A TrueType program of one empty glyph.
fn bare_truetype() -> Vec<u8> {
    let mut head = vec![0u8; 54];
    head[..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    head[18..20].copy_from_slice(&1000u16.to_be_bytes());
    let mut hhea = vec![0u8; 36];
    hhea[..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    let maxp = [0, 0, 0x50, 0, 0, 1].to_vec();
    let mut out = [0, 1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0].to_vec();
    let mut at = 12 + 3 * 16;
    let tables = [(b"head", head), (b"hhea", hhea), (b"maxp", maxp)];
    for (tag, t) in &tables {
        out.extend(*tag);
        out.extend([0; 4]);
        out.extend((at as u32).to_be_bytes());
        out.extend((t.len() as u32).to_be_bytes());
        at += t.len().next_multiple_of(4);
    }
    for (_, t) in tables {
        out.extend(&t);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    out
}

/// A font is read once however often it is set, and two written in place
/// never share a key.
#[test]
fn a_pdf_font_is_read_once() {
    let program = stream(11, "/Filter/ASCIIHexDecode", &hex(&bare_truetype()));
    let font = |name: &str| {
        format!(
            "<</Type/Font/Subtype/TrueType/BaseFont/{name}/FontDescriptor<</Flags 32/FontFile2 11 0 R>>>>"
        )
    };
    let resources = format!(
        "/Font<</A{}/B{}>>/ExtGState<</G<</Font[10 0 R 9]>>>>",
        font("A"),
        font("B")
    );
    let object = format!("10 0 obj {} endobj\n", font("C"));
    let content = "BT /A 10 Tf /B 10 Tf /A 10 Tf /B 10 Tf /G gs /G gs ET ".repeat(3);
    let report = imported(page(&resources, &content, &[object, program]));
    let mut keys: Vec<&String> = report.fonts.iter().map(|f| &f.0).collect();
    keys.sort();
    keys.dedup();
    assert_eq!((report.fonts.len(), keys.len()), (3, 3));
}

/// Dotted and dashed strokes: a dash of no length is a dot under round caps,
/// and an odd list of lengths alternates.
#[test]
fn a_pdf_dash_takes_its_caps() {
    // A line that lies wholly in a gap paints nothing, and the page renders.
    let gap = drawn(page("", "4 w 1 J [4 40] 4 d 2 10 m 18 10 l S", &[]));
    assert_eq!(alpha(&gap, 10, 9), 0.0);
    for (content, samples) in [
        (
            "4 w 1 J [0 8] 0 d 2 10 m 18 10 l S",
            [(2, 1.0), (6, 0.0), (9, 1.0), (14, 0.0)],
        ),
        (
            "4 w [4] 0 d 0 10 m 20 10 l S",
            [(1, 1.0), (5, 0.0), (9, 1.0), (13, 0.0)],
        ),
    ] {
        let i = drawn(page("", content, &[]));
        for (x, want) in samples {
            assert_eq!(alpha(&i, x, 9), want, "{content}: {x}");
        }
    }
}

/// `W*` clips by even-odd whatever paints with it.
#[test]
fn a_pdf_clip_keeps_its_own_rule() {
    let i = drawn(page(
        "/ExtGState<</Z<</ca 0>>/O<</ca 1>>>>",
        "/Z gs 0 0 20 20 re 4 4 12 12 re W* f /O gs 0 0 20 20 re f",
        &[],
    ));
    assert_eq!((alpha(&i, 1, 1), alpha(&i, 10, 10)), (1.0, 0.0));
}

/// An isolated group's own Multiply does not see the page: cyan stays cyan
/// over red.
#[test]
fn a_pdf_isolated_group_is_drawn_by_itself() {
    let form = stream(
        10,
        "/Type/XObject/Subtype/Form/BBox[0 0 20 20]/Group<</S/Transparency/I true>>/Resources<</ExtGState<</M<</BM/Multiply>>>>>>",
        "/M gs 0 1 1 rg 0 0 20 20 re f",
    );
    let over = drawn(page(
        "/XObject<</F 10 0 R>>",
        "1 0 0 rg 0 0 20 20 re f /F Do",
        &[form],
    ));
    let alone = drawn(page("", "0 1 1 rg 0 0 20 20 re f", &[]));
    for (a, b) in over.rgb.cpu().unwrap()[..3]
        .iter()
        .zip(alone.rgb.cpu().unwrap())
    {
        assert!((a - b).abs() < 1e-5, "{a} {b}");
    }
}

/// The soft mask is drawn in the state the other entries leave, in whatever
/// order the dictionary is read: 8 wide, it covers three above its line.
#[test]
fn a_pdf_soft_mask_comes_after_the_other_entries() {
    let mask = stream(
        10,
        "/Type/XObject/Subtype/Form/BBox[0 0 20 20]/Group<</S/Transparency>>",
        "0 10 m 20 10 l S",
    );
    for _ in 0..16 {
        let i = drawn(page(
            "/ExtGState<</M<</LW 8/SMask<</S/Alpha/G 10 0 R>>>>>>",
            "/M gs 0 0 20 20 re f",
            std::slice::from_ref(&mask),
        ));
        assert_eq!(alpha(&i, 10, 7), 1.0);
    }
}

/// A crop box is held to the media box, and annotations left out are listed.
#[test]
fn a_pdf_page_is_its_boxes_and_says_what_it_leaves() {
    let pdf = String::from_utf8(page("", "", &[])).unwrap().replace(
        "/MediaBox[0 0 20 20]",
        "/MediaBox[0 0 20 20]/CropBox[-10 -10 10 30]/Annots[<<>>]",
    );
    let mut cropped = request(pdf.into_bytes());
    cropped.page_box = PageBox::Crop;
    let report = graph_from_pdf(cropped, Uid(1)).unwrap();
    assert_eq!((report.pages[0].width, report.pages[0].height), (10, 20));
    assert!(report.pages[0].skipped[0].contains("/Annots"));
}

/// An RGB ICC profile with linear curves and the sRGB primaries as they stand
/// under D50 (IEC 61966-2-1 adapted), so equal codes are that much white.
fn linear_rgb_icc() -> Vec<u8> {
    let fixed = |v: [f64; 3]| {
        v.map(|x| ((x * 65536.0).round() as u32).to_be_bytes())
            .concat()
    };
    let d50 = [0.9642, 1.0, 0.8249];
    let columns = [
        d50,
        [0.4361, 0.2225, 0.0139],
        [0.3851, 0.7169, 0.0971],
        [0.1430, 0.0606, 0.7139],
    ];
    let mut p = vec![0u8; 128];
    p[8..12].copy_from_slice(&0x0210_0000u32.to_be_bytes());
    p[12..24].copy_from_slice(b"mntrRGB XYZ ");
    p[36..40].copy_from_slice(b"acsp");
    p[68..80].copy_from_slice(&fixed(d50));
    p.extend(7u32.to_be_bytes());
    // Seven tags: four XYZ of 20 bytes, then one curve the three share.
    let data = 128 + 4 + 7 * 12u32;
    for (i, tag) in [b"wtpt", b"rXYZ", b"gXYZ", b"bXYZ"].into_iter().enumerate() {
        p.extend(tag);
        p.extend((data + 20 * i as u32).to_be_bytes());
        p.extend(20u32.to_be_bytes());
    }
    for tag in [b"rTRC", b"gTRC", b"bTRC"] {
        p.extend(tag);
        p.extend((data + 80).to_be_bytes());
        p.extend(12u32.to_be_bytes());
    }
    for c in columns {
        p.extend(b"XYZ \0\0\0\0");
        p.extend(fixed(c));
    }
    p.extend(b"curv\0\0\0\0\0\0\0\0");
    let size = (p.len() as u32).to_be_bytes();
    p[..4].copy_from_slice(&size);
    p
}

/// Neutral paints of each kind of space make the light their space states.
#[test]
fn a_pdf_colour_space_states_its_light() {
    let objects = [
        stream(11, "/N 3/Filter/ASCIIHexDecode", &hex(&linear_rgb_icc())),
        stream(12, "/FunctionType 4/Domain[0 1]/Range[0 1]", "{ dup mul }"),
    ];
    let spaces = "/ColorSpace<<\
        /L[/Lab<</WhitePoint[0.9505 1 1.089]>>]\
        /I[/Indexed/DeviceRGB 1<000000808080>]\
        /T[/Separation/K/DeviceGray<</FunctionType 2/Domain[0 1]/C0[1]/C1[0]/N 1>>]\
        /S[/Separation/K/DeviceGray<</FunctionType 3/Domain[0 1]/Bounds[0.5]/Encode[0 1 0 1]\
            /Functions[<</FunctionType 2/Domain[0 1]/C0[0]/C1[0.5]/N 1>>\
            <</FunctionType 2/Domain[0 1]/C0[0.2]/C1[1]/N 1>>]>>]\
        /C[/Separation/K/DeviceGray 12 0 R]\
        /R[/ICCBased 11 0 R]>>";
    for (paint, want) in [
        ("0.5 0.5 0.5 rg", srgb(0.5)),
        ("0.25 g", srgb(0.25)),
        // ((50 + 16) / 116)^3.
        ("/L cs 50 0 0 sc", 0.184_187),
        ("/I cs 1 sc", srgb(128.0 / 255.0)),
        ("/T cs 0.25 scn", srgb(0.75)),
        ("/S cs 0.75 scn", srgb(0.6)),
        ("/C cs 0.5 scn", srgb(0.25)),
        ("/R cs 0.5 0.5 0.5 sc", 0.5),
    ] {
        let i = drawn(page(spaces, &format!("{paint} 0 0 20 20 re f"), &objects));
        let got = light(&i, 10, 10);
        assert!((got - want).abs() < 1e-3, "{paint}: {got} for {want}");
    }
}

/// DeviceCMYK with no profile is refused by `cmyk`, or listed.
#[test]
fn a_pdf_cmyk_paint_is_not_guessed() {
    let pdf = page("", "0 0 0 1 k 0 0 20 20 re f", &[]);
    let e = graph_from_pdf(request(pdf.clone()), Uid(1))
        .unwrap_err()
        .to_string();
    assert!(e.contains("`cmyk`"), "{e}");
    let mut listed = request(pdf);
    listed.cmyk = DeviceCmyk::ListInSkipped;
    let report = graph_from_pdf(listed, Uid(1)).unwrap();
    assert!(report.pages[0].skipped.join("; ").contains("DeviceCMYK"));
}

/// Every type of shading against its parameter worked by hand, as grey on the
/// sRGB curve. A pixel is named by its column and row, y down.
#[test]
fn a_pdf_shading_of_each_type() {
    let ramp = "/ColorSpace/DeviceGray/Function<</FunctionType 2/Domain[0 1]/N 1>>";
    let dict = |body: &str| format!("10 0 obj <<{body}>> endobj\n");
    let mesh = |kind: &str, data: &str| {
        stream(
            10,
            &format!(
                "{kind}/ColorSpace/DeviceGray/BitsPerCoordinate 8/BitsPerComponent 8/BitsPerFlag 8/Filter/ASCIIHexDecode"
            ),
            data,
        )
    };
    let whole = "/Decode[0 255 0 255 0 1]";
    // Sixtieths of a coordinate byte, so that a side's thirds are whole.
    let thirds = "/Decode[0 85 0 85 0 1]";
    let edge = "0000 0014 0028 003C 143C 283C 3C3C 3C28 3C14 3C00 2800 1400";
    let inner = "1414 1428 2828 2814";
    // Across the canvas, at the centre of column x.
    let across = |x: f32| srgb((x + 0.5) / 20.0);
    let d = 20.5f32.sqrt();
    let k = 128.0f32 / 255.0;
    let calculator = stream(
        11,
        "/FunctionType 4/Domain[0 20 0 20]/Range[0 1]",
        "{ pop 20 div }",
    );
    let pattern = dict(&format!(
        "/PatternType 2/Shading<</ShadingType 2{ramp}/Coords[5 0 15 0]/Background[0.5]>>"
    ));
    let sh = "/S sh";
    for (name, object, content, (x, y), want) in [
        (
            "axial gradient",
            dict(&format!(
                "/ShadingType 2{ramp}/Coords[0 0 20 0]/Extend[true true]"
            )),
            sh,
            (5, 10),
            across(5.0),
        ),
        (
            "axial picture",
            dict(&format!("/ShadingType 2{ramp}/Coords[0 0 20 0]")),
            sh,
            (5, 10),
            across(5.0),
        ),
        (
            "radial gradient",
            dict(&format!(
                "/ShadingType 3{ramp}/Coords[10 10 0 10 10 10]/Extend[true true]"
            )),
            sh,
            (14, 9),
            srgb(d / 10.0),
        ),
        (
            "two circles",
            dict(&format!("/ShadingType 3{ramp}/Coords[10 10 2 10 10 8]")),
            sh,
            (14, 9),
            srgb((d - 2.0) / 6.0),
        ),
        (
            "function",
            dict("/ShadingType 1/ColorSpace/DeviceGray/Domain[0 20 0 20]/Function 11 0 R"),
            sh,
            (5, 10),
            across(5.0),
        ),
        (
            "background",
            pattern,
            "/Pattern cs /P scn 0 0 20 20 re f",
            (1, 10),
            srgb(0.5),
        ),
        (
            "free form, flag 1",
            mesh(
                &format!("/ShadingType 4{whole}"),
                "00000000 001400FF 00001400 011414FF>",
            ),
            sh,
            (15, 4),
            across(15.0),
        ),
        (
            "free form, flag 2",
            mesh(
                &format!("/ShadingType 4{whole}"),
                "001400FF 00000000 00001400 021414FF>",
            ),
            sh,
            (15, 4),
            across(15.0),
        ),
        (
            "lattice",
            mesh(
                &format!("/ShadingType 5/VerticesPerRow 2{whole}"),
                "000000 1400FF 001400 1414FF>",
            ),
            sh,
            (5, 10),
            across(5.0),
        ),
        (
            "coons",
            mesh(
                &format!("/ShadingType 6{thirds}"),
                &format!("00 {edge} 00 00 FF FF>"),
            ),
            sh,
            (5, 10),
            across(5.0),
        ),
        (
            "tensor",
            mesh(
                &format!("/ShadingType 7{thirds}"),
                &format!("00 {edge} {inner} 00 00 FF FF>"),
            ),
            sh,
            (5, 10),
            across(5.0),
        ),
        (
            // The left half, then a patch on its right edge.
            "shared edge",
            mesh(
                &format!("/ShadingType 6{thirds}"),
                "00 0000 0014 0028 003C 0A3C 143C 1E3C 1E28 1E14 1E00 1400 0A00 00 00 80 80 \
                 02 2800 3200 3C00 3C14 3C28 3C3C 323C 283C FF FF>",
            ),
            sh,
            (15, 10),
            srgb(k + (1.0 - k) * 0.55),
        ),
    ] {
        let resources = "/Shading<</S 10 0 R>>/Pattern<</P 10 0 R>>";
        let i = drawn(page(resources, content, &[object, calculator.clone()]));
        let got = light(&i, x, y);
        assert!((got - want).abs() < 2e-3, "{name}: {got} for {want}");
    }
    // A box cuts it, and nothing lies inside the inner circle.
    for (body, shown, bare) in [
        (
            "/ShadingType 2/Coords[0 0 20 0]/BBox[0 0 10 20]",
            (5, 10),
            (15, 10),
        ),
        ("/ShadingType 3/Coords[10 10 2 10 10 8]", (14, 9), (10, 10)),
    ] {
        let object = dict(&format!("{body}{ramp}"));
        let i = drawn(page("/Shading<</S 10 0 R>>", sh, &[object]));
        assert_eq!(
            (alpha(&i, shown.0, shown.1), alpha(&i, bare.0, bare.1)),
            (1.0, 0.0),
            "{body}"
        );
    }
}

/// Where each text operator puts a glyph: a Type 3 square, 4 units a side and
/// 4 wide. A pixel is named by its column and its row from the page's foot.
#[test]
fn a_pdf_text_operator_places_its_glyphs() {
    let glyph = stream(11, "", "1000 0 d0 0 0 1000 1000 re f");
    let font = "/Font<</F<</Type/Font/Subtype/Type3/FontMatrix[0.001 0 0 0.001 0 0]/CharProcs<</a 11 0 R>>/Encoding<</Differences[97/a]>>/FirstChar 97/Widths[1000]>>>>";
    for (text, (x, y), (bare_x, bare_y)) in [
        ("1 0 0 1 2 2 Tm (a) Tj", (3, 3), (7, 3)),
        ("2 2 Td 6 4 Td (a) Tj", (9, 7), (3, 3)),
        ("2 14 Td 0 -6 TD (a) Tj T* (a) Tj", (3, 3), (3, 15)),
        ("2 14 Td 0 -6 TD (a) Tj T* (a) Tj", (3, 9), (7, 9)),
        ("8 TL 2 10 Td (a) '", (3, 3), (3, 11)),
        ("4 TL 2 10 Td 0 6 (aa) \"", (13, 7), (8, 7)),
        ("4 Tc 2 2 Td (aa) Tj", (11, 3), (7, 3)),
        ("6 Tw 2 2 Td (a a) Tj", (13, 3), (8, 3)),
        ("200 Tz 2 2 Td (a) Tj", (8, 3), (11, 3)),
        ("6 Ts 2 2 Td (a) Tj", (3, 9), (3, 3)),
        ("2 2 Td [(a) -2000 (a)] TJ", (15, 3), (8, 3)),
    ] {
        let content = format!("BT /F 4 Tf {text} ET");
        let i = drawn(page(font, &content, std::slice::from_ref(&glyph)));
        assert_eq!(
            (alpha(&i, x, 19 - y), alpha(&i, bare_x, 19 - bare_y)),
            (1.0, 0.0),
            "{text}"
        );
    }
}

/// Image samples, masks and decode arrays, one image pixel to a canvas pixel:
/// the light and opacity in columns 5 and 15 of row 10.
#[test]
fn a_pdf_image_is_read_by_its_masks_and_decode() {
    let halves = |left: u8, right: u8| -> Vec<u8> {
        (0..400)
            .map(|i| if i % 20 < 10 { left } else { right })
            .collect()
    };
    let gray = |dict: &str, data: &[u8]| {
        image(
            &format!("Width 20/Height 20/Filter/ASCIIHexDecode/ColorSpace/DeviceGray{dict}"),
            data,
        )
    };
    let soft = |w: u32, h: u32, extra: &str, data: &[u8]| {
        stream(
            11,
            &format!(
                "/Type/XObject/Subtype/Image/Width {w}/Height {h}/BitsPerComponent 8/ColorSpace/DeviceGray/Filter/ASCIIHexDecode{extra}"
            ),
            &hex(data),
        )
    };
    // Rows of 20 bits, padded to three bytes: the left half 0.
    let stencil = |extra: &str| {
        stream(
            10,
            &format!(
                "/Type/XObject/Subtype/Image/Width 20/Height 20/ImageMask true/Filter/ASCIIHexDecode{extra}"
            ),
            &hex(&[0x00u8, 0x3F, 0xF0].repeat(20)),
        )
    };
    let half = 128.0f32 / 255.0;
    let white = 1.0f32;
    for (name, objects, want) in [
        (
            "soft mask of another size",
            vec![
                gray("/SMask 11 0 R", &halves(255, 255)),
                soft(2, 1, "", &[0, 255]),
            ],
            [(None, 0.0), (Some(white), 1.0)],
        ),
        (
            // c = m + (c' - m) / a, with m = 0.
            "matte",
            vec![
                gray("/SMask 11 0 R", &[64; 400]),
                soft(20, 20, "/Matte[0]", &[128; 400]),
            ],
            [(Some(srgb(half)), half), (Some(srgb(half)), half)],
        ),
        (
            "colour key",
            vec![gray("/Mask[128 128]", &halves(128, 255))],
            [(None, 0.0), (Some(white), 1.0)],
        ),
        (
            "decode",
            vec![gray("/Decode[1 0]", &[64; 400])],
            [
                (Some(srgb(191.0 / 255.0)), 1.0),
                (Some(srgb(191.0 / 255.0)), 1.0),
            ],
        ),
        (
            "stencil",
            vec![stencil("")],
            [(Some(0.0), 1.0), (None, 0.0)],
        ),
        (
            "stencil turned over",
            vec![stencil("/Decode[1 0]")],
            [(None, 0.0), (Some(0.0), 1.0)],
        ),
    ] {
        let i = drawn(page(
            "/XObject<</I 10 0 R>>",
            "20 0 0 20 0 0 cm /I Do",
            &objects,
        ));
        for (x, (colour, opacity)) in [5, 15].into_iter().zip(want) {
            let a = alpha(&i, x, 10);
            assert!((a - opacity).abs() < 1e-3, "{name} at {x}: alpha {a}");
            if let Some(c) = colour {
                let got = light(&i, x, 10);
                assert!((got - c).abs() < 1e-3, "{name} at {x}: {got} for {c}");
            }
        }
    }
    // An inline image of 400 codes 'A'.
    let inline = format!(
        "20 0 0 20 0 0 cm BI /W 20 /H 20 /CS /G /BPC 8 ID {} EI",
        "A".repeat(400)
    );
    let i = drawn(page("", &inline, &[]));
    assert!((light(&i, 10, 10) - srgb(65.0 / 255.0)).abs() < 1e-3);
}

/// A rectangle in the foot's left corner, turned clockwise by `/Rotate` and
/// scaled by `/UserUnit`.
#[test]
fn a_pdf_page_turns_and_scales() {
    for (entry, content, inside, outside) in [
        ("/Rotate 90", "0 0 5 10 re f", (8, 2), (2, 8)),
        ("/Rotate 180", "0 0 5 10 re f", (17, 2), (2, 17)),
        ("/Rotate 270", "0 0 5 10 re f", (12, 17), (17, 12)),
        ("/UserUnit 1", "0 0 5 10 re f", (2, 17), (8, 17)),
    ] {
        let pdf = String::from_utf8(page("", content, &[])).unwrap().replace(
            "/MediaBox[0 0 20 20]",
            &format!("/MediaBox[0 0 20 20]{entry}"),
        );
        let i = drawn(pdf.into_bytes());
        assert_eq!(
            (
                alpha(&i, inside.0, inside.1),
                alpha(&i, outside.0, outside.1)
            ),
            (1.0, 0.0),
            "{entry}"
        );
    }
    let pdf = String::from_utf8(page("", "0 0 2.5 5 re f", &[]))
        .unwrap()
        .replace("/MediaBox[0 0 20 20]", "/MediaBox[0 0 10 10]/UserUnit 2");
    let i = drawn(pdf.into_bytes());
    assert_eq!((alpha(&i, 2, 17), alpha(&i, 8, 17)), (1.0, 0.0));
}

/// A page of optional content: group 10 "A" is on, group 11 "B" (named in
/// UTF-16) off.
fn layered(resources: &str, content: &str, objects: &[String]) -> Vec<u8> {
    let mut all = vec![
        "1 0 obj <</Type/Catalog/Pages 2 0 R/OCProperties<</OCGs[10 0 R 11 0 R]/D<</OFF[11 0 R]>>>>>> endobj\n".to_string(),
        "10 0 obj <</Type/OCG/Name(A)>> endobj\n".to_string(),
        "11 0 obj <</Type/OCG/Name<FEFF0042>>> endobj\n".to_string(),
    ];
    all.extend_from_slice(objects);
    page(resources, content, &all)
}

fn switched(pdf: &[u8], layers: &PdfLayers) -> PdfImportReport {
    let mut r = request(pdf.to_vec());
    r.layers = layers.clone();
    graph_from_pdf(r, Uid(1)).unwrap()
}

/// A layer that is off paints nothing, but its state and its clip stay.
#[test]
fn a_pdf_layer_is_switched_as_stated() {
    let pdf = layered(
        "/Properties<</a 10 0 R/b 11 0 R>>",
        "/OC /a BDC 0 0 10 10 re f EMC \
         /OC /b BDC 10 0 10 10 re f EMC \
         /OC /b BDC 1 0 0 rg EMC 0 10 10 10 re f \
         q /OC /b BDC 10 10 5 10 re W n EMC 10 10 10 10 re f Q",
        &[],
    );
    // Alpha at (5, 15), (15, 15), (5, 5), (12, 5) and (17, 5).
    for (stated, want) in [
        (PdfLayers::FileDefault, [1.0, 0.0, 1.0, 1.0, 0.0]),
        (PdfLayers::On(vec![10, 11]), [1.0, 1.0, 1.0, 1.0, 0.0]),
        (PdfLayers::On(vec![11]), [0.0, 1.0, 1.0, 1.0, 0.0]),
        (PdfLayers::On(vec![]), [0.0, 0.0, 1.0, 1.0, 0.0]),
    ] {
        let report = switched(&pdf, &stated);
        let on = |id: u32| match &stated {
            PdfLayers::FileDefault => id == 10,
            PdfLayers::On(ids) => ids.contains(&id),
        };
        let listed: Vec<(u32, &str, bool)> = report
            .layers
            .iter()
            .map(|l| (l.id, l.name.as_str(), l.on))
            .collect();
        assert_eq!(listed, [(10, "A", on(10)), (11, "B", on(11))]);
        let i = rendered(report);
        let got = [(5, 15), (15, 15), (5, 5), (12, 5), (17, 5)].map(|(x, y)| alpha(&i, x, y));
        assert_eq!(got, want, "{stated:?}");
    }
    let mut r = request(pdf);
    r.layers = PdfLayers::On(vec![12]);
    let e = graph_from_pdf(r, Uid(1)).unwrap_err().to_string();
    assert!(e.contains("layers"), "{e}");
}

/// Each membership policy and a visibility expression by its own truth table
/// (10 on, 11 off), and a form whose `/OC` is off.
#[test]
fn a_pdf_membership_shows_by_its_policy() {
    let member = |n: u32, body: &str| format!("{n} 0 obj <</Type/OCMD{body}>> endobj\n");
    let both = "/OCGs[10 0 R 11 0 R]";
    let mut objects = vec![
        member(12, &format!("{both}/P/AnyOn")),
        member(13, &format!("{both}/P/AllOn")),
        member(14, &format!("{both}/P/AnyOff")),
        member(15, &format!("{both}/P/AllOff")),
        member(16, "/VE[/And 10 0 R[/Not 11 0 R]]/OCGs 11 0 R/P/AllOn"),
        stream(
            17,
            "/Type/XObject/Subtype/Form/BBox[0 0 20 20]/OC 11 0 R",
            "15 0 5 20 re f",
        ),
    ];
    // Columns 3 wide, one for each dictionary.
    let content: String = (0..5)
        .map(|k| format!("/OC /m{k} BDC {} 0 3 20 re f EMC ", 3 * k))
        .collect::<String>()
        + "/F Do";
    let names: String = (0..5).map(|k| format!("/m{k} {} 0 R", 12 + k)).collect();
    let resources = format!("/Properties<<{names}>>/XObject<</F 17 0 R>>");
    let pdf = layered(&resources, &content, &objects);
    for (stated, want) in [
        (PdfLayers::FileDefault, [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]),
        (PdfLayers::On(vec![10, 11]), [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
        (PdfLayers::On(vec![]), [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
    ] {
        let i = rendered(switched(&pdf, &stated));
        let got = [1, 4, 7, 10, 13, 17].map(|x| alpha(&i, x, 10));
        assert_eq!(got, want, "{stated:?}");
    }
    // An expression that names itself is refused, not followed.
    objects[4] = "16 0 obj <</Type/OCMD/VE 18 0 R>> endobj\n18 0 obj [/Not 18 0 R] endobj\n".into();
    let mut r = request(layered(&resources, &content, &objects));
    r.layers = PdfLayers::FileDefault;
    let e = graph_from_pdf(r, Uid(1)).unwrap_err().to_string();
    assert!(e.contains("visibility expression"), "{e}");
}
/// `page` with `entries` added to its page dictionary.
fn with_page(entries: &str, objects: &[String]) -> Vec<u8> {
    let bare = String::from_utf8(page("", "", objects)).unwrap();
    let with = format!("/MediaBox[0 0 20 20]{entries}");
    bare.replace("/MediaBox[0 0 20 20]", &with).into_bytes()
}

fn dictionary(n: u32, entries: &str) -> String {
    format!("{n} 0 obj <<{entries}>> endobj\n")
}

/// An appearance's `BBox` under its `Matrix` is laid on the annotation's
/// `Rect` (§12.5.5): the box [0 10]², turned a quarter, fills [-10 0] × [0 10]
/// and is stretched to [2 18] × [2 10], so its left half is the bottom half of
/// the rectangle, y 2 to 6 from the page's foot.
#[test]
fn a_pdf_annotation_is_drawn_from_its_appearance() {
    let form = "/Type/XObject/Subtype/Form/BBox[0 0 10 10]/Matrix[0 1 -1 0 0 0]";
    let objects = [stream(10, form, "0 0 5 10 re f"), stream(11, form, "")];
    let annot = |more: &str| format!("/Annots[<</Subtype/Stamp/Rect[2 2 18 10]{more}>>]");
    for (more, painted, why) in [
        ("/AP<</N 10 0 R>>", true, None),
        ("/AP<</N<</On 10 0 R/Off 11 0 R>>>>/AS/On", true, None),
        ("/AP<</N<</On 10 0 R/Off 11 0 R>>>>/AS/Off", false, None),
        ("/AP<</N 10 0 R>>/F 2", false, Some("hidden")),
        ("/AP<</N 10 0 R>>/F 32", false, Some("hidden")),
        (
            "/AP<</N<</On 10 0 R>>>>/AS/Off",
            false,
            Some("for its state"),
        ),
        ("", false, Some("no appearance")),
    ] {
        let mut asked = request(with_page(&annot(more), &objects));
        asked.annotations = PdfAnnotations::Draw;
        let report = graph_from_pdf(asked, Uid(1)).unwrap();
        let skipped = report.pages[0].skipped.join("; ");
        match why {
            Some(why) => assert!(skipped.contains(why), "{more}: {skipped}"),
            None => assert_eq!(skipped, "", "{more}"),
        }
        let i = rendered(report);
        let want = if painted { 1.0 } else { 0.0 };
        // Inside the painted half, and in the rectangle above it.
        assert_eq!(
            (alpha(&i, 10, 15), alpha(&i, 10, 11)),
            (want, 0.0),
            "{more}"
        );
    }
    let left = imported(with_page(&annot("/AP<</N 10 0 R>>"), &objects));
    assert!(left.pages[0].skipped[0].contains("/Annots"));
    assert_eq!(alpha(&rendered(left), 10, 15), 0.0);
}

/// Field names join from the root; type and value are inherited; text is
/// UTF-16BE by its mark, else PDFDocEncoding.
#[test]
fn a_pdf_form_reports_its_fields() {
    let objects = [
        dictionary(10, "/T(a)/FT/Tx/Kids[11 0 R 12 0 R]"),
        dictionary(11, "/T(b)/V(\\376\\377\\000H\\000i)"),
        dictionary(12, "/T(c)/FT/Btn/V/Yes"),
        dictionary(13, "/T(d)/FT/Ch/V[(x)(\\200)]"),
        dictionary(14, "/T(e)/FT/Sig/V<<>>/Kids[15 0 R]"),
        dictionary(15, "/Subtype/Widget"),
        dictionary(16, "/T(f)/FT/Tx"),
    ];
    let pdf = String::from_utf8(page("", "", &objects)).unwrap().replace(
        "/Type/Catalog",
        "/Type/Catalog/AcroForm<</Fields[10 0 R 13 0 R 14 0 R 16 0 R]>>",
    );
    let report = imported(pdf.into_bytes());
    let got: Vec<_> = report
        .fields
        .iter()
        .map(|f| (f.name.as_str(), f.kind, f.value.clone()))
        .collect();
    use PdfFieldKind::{Button, Choice, Signature, Text};
    let list = vec!["x".to_string(), "\u{2022}".to_string()];
    assert_eq!(
        got,
        [
            ("a.b", Text, PdfFieldValue::Text("Hi".into())),
            ("a.c", Button, PdfFieldValue::Name("Yes".into())),
            ("d", Choice, PdfFieldValue::List(list)),
            ("e", Signature, PdfFieldValue::Signed),
            ("f", Text, PdfFieldValue::Unstated),
        ]
    );
}

/// The test font: "A" is a square 0.8 em a side, its left edge
/// 0.1 em from the origin, on the baseline; it advances 1 em.
fn supplied(glyphs_by: PdfGlyphsBy) -> PdfFontFile {
    PdfFontFile {
        bytes: font::spaced_font(),
        format: FontFormat::OpenType,
        index: 0,
        glyphs_by,
    }
}

/// A font the file does not carry is the one stated under its name, and the
/// name is reported either way. With no widths in the file, the font's.
#[test]
fn a_pdf_font_it_does_not_carry_is_the_one_stated() {
    let pdf = page(
        "/Font<</F<</Type/Font/Subtype/TrueType/BaseFont/Plain>>>>",
        "BT /F 10 Tf 2 2 Td (AA) Tj ET",
        &[],
    );
    let asked = |supplied| {
        vec![PdfFontAsked {
            name: "Plain".into(),
            supplied,
        }]
    };
    let bare = imported(pdf.clone());
    assert_eq!(bare.fonts_asked, asked(false));
    assert!(bare.pages[0].skipped[0].contains("`Plain`"));

    let mut stated = request(pdf);
    stated
        .fonts
        .insert("Plain".into(), supplied(PdfGlyphsBy::Unicode));
    let report = graph_from_pdf(stated, Uid(1)).unwrap();
    assert_eq!(report.fonts_asked, asked(true));
    assert_eq!(report.pages[0].skipped, Vec::<String>::new());
    let i = rendered(report);
    // Squares from x 3 to 11 and from 13 on, y 2 to 10 from the foot.
    for (x, y, want) in [(7, 14, 1.0), (15, 14, 1.0), (12, 14, 0.0), (7, 8, 0.0)] {
        assert_eq!(alpha(&i, x, y), want, "({x}, {y})");
    }
}

/// Composite fonts under named CMaps and `/ToUnicode`. Down the page, a glyph
/// hangs from the pen by half its width and 0.88 em, and the pen falls 1 em
/// (`DW2` [880 -1000]).
#[test]
fn a_pdf_composite_font_reads_named_cmaps() {
    let across: &[u8] = b"1 begincodespacerange <0000> <FFFF> endcodespacerange
        1 begincidrange <0041> <0042> 900 endcidrange";
    let down: &[u8] = b"/UniJIS-UTF16-H usecmap /WMode 1 def";
    let to_unicode = stream(10, "", "1 beginbfchar <0001> <0041> endbfchar");
    for (encoding, extra, content, inked, bare) in [
        (
            "UniJIS-UTF16-H",
            "",
            "BT /F 10 Tf 2 2 Td <0041> Tj ET",
            [(7, 14), (7, 14)],
            (7, 8),
        ),
        (
            "Identity-H",
            "/ToUnicode 10 0 R",
            "BT /F 10 Tf 2 2 Td <0001> Tj ET",
            [(7, 14), (7, 14)],
            (7, 8),
        ),
        (
            "UniJIS-UTF16-V",
            "",
            "BT /F 10 Tf 10 18 Td <00410041> Tj ET",
            // y 9.2 to 17.2, and from -0.8 to 7.2.
            [(10, 6), (10, 16)],
            (10, 11),
        ),
    ] {
        let font = format!(
            "/Font<</F<</Type/Font/Subtype/Type0/BaseFont/Mincho/Encoding/{encoding}{extra}/DescendantFonts[<<>>]>>>>"
        );
        let mut asked = request(page(&font, content, std::slice::from_ref(&to_unicode)));
        asked.cmaps = [
            ("UniJIS-UTF16-H".to_string(), across.to_vec()),
            ("UniJIS-UTF16-V".to_string(), down.to_vec()),
        ]
        .into();
        asked
            .fonts
            .insert("Mincho".into(), supplied(PdfGlyphsBy::Unicode));
        let report = graph_from_pdf(asked, Uid(1)).unwrap();
        assert_eq!(report.pages[0].skipped, Vec::<String>::new(), "{encoding}");
        let i = rendered(report);
        for (x, y) in inked {
            assert_eq!(alpha(&i, x, y), 1.0, "{encoding} ({x}, {y})");
        }
        assert_eq!(alpha(&i, bare.0, bare.1), 0.0, "{encoding}");
    }
    let unnamed = imported(page(
        "/Font<</F<</Type/Font/Subtype/Type0/Encoding/UniGB-UTF16-H/DescendantFonts[<<>>]>>>>",
        "BT /F 10 Tf <0041> Tj ET",
        &[],
    ));
    let skipped = unnamed.pages[0].skipped.join("; ");
    assert!(skipped.contains("UniGB-UTF16-H"), "{skipped}");
}

/// Three paints one after another are one `Shapes`: a fill and the stroke of
/// its path are one item of it.
#[test]
fn a_pdf_run_of_paints_is_one_node() {
    let content = "0 0 4 4 re f 6 0 4 4 re B 12 0 4 4 re f";
    let report = imported(page("", content, &[]));
    let runs = report.pages[0]
        .graph
        .nodes
        .iter()
        .filter_map(|n| match &*n.kind {
            NodeKind::Shapes(s) => Some(s.shapes.len()),
            _ => None,
        });
    assert_eq!(runs.collect::<Vec<_>>(), [3]);
    let i = rendered(report);
    for (x, want) in [(2, 1.0), (4, 0.0), (8, 1.0), (14, 1.0)] {
        assert_eq!(alpha(&i, x, 18), want, "{x}");
    }
}
