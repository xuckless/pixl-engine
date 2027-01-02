//! PDF and Illustrator (`.ai`) import: a page's content stream interpreted
//! into graph nodes, one [`Graph`] per page. The parser is `crate::pdf` (pure,
//! untrusted input); this is the lowering. The supported subset and what
//! lands in `skipped` are tabled in `docs/engine/import.md`; in short: paths
//! (fill, stroke, even-odd, clips as mask planes), every colour space, every
//! shading type, tiling patterns, images of every filter with their masks,
//! form XObjects, soft masks, constant alpha and blend modes, and embedded
//! text of every font type laid at the file's own glyph positions, with the
//! CMaps and the fonts the caller supplies for those the file only names, and
//! annotations by their appearance streams. Everything else is listed in
//! `skipped`, never dropped silently and never guessed.

mod annot;
mod colour;
mod encoding;
mod font;
mod image;
mod layers;
mod ops;
mod shading;

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::cancel::{Cancel, CancelToken};
use crate::error::PixlError;
use crate::graph::nodes::crop::Crop;
use crate::graph::nodes::document::canvas_rect;
use crate::graph::{Graph, NodeKind, Uid};
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::pdf::{Object, PdfFile};
use crate::request::{Resampler, Source};
use crate::text::{FontData, FontFormat};

pub use crate::pdf::crypt::{PdfAccess, PdfEncryption, PdfPermission};
pub use colour::DeviceCmyk;
pub use layers::{PdfLayer, PdfLayers};

use super::{LowerBuilder, runs};

/// The glyph name at `code` in StandardEncoding.
pub(crate) fn standard_name(code: u8) -> Option<&'static str> {
    encoding::Base::Standard.name(code)
}

/// Which page box becomes the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PageBox {
    /// `/MediaBox`: the physical page.
    Media,
    /// `/CropBox` (the media box where a page states none): what a viewer shows.
    Crop,
}

/// Which pages are imported.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PageSelection {
    /// Every page.
    All,
    /// 1-based page numbers, each at most the page count (refused by `pages`).
    Only(Vec<u32>),
}

/// An encrypted file's password. It is not printed by `Debug`, so that a
/// logged request does not tell it.
#[derive(Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(transparent)]
pub struct PdfPassword(pub String);

impl std::fmt::Debug for PdfPassword {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("PdfPassword(..)")
    }
}

/// What one PDF or AI import needs.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PdfImportRequest {
    /// The file's bytes or path.
    pub source: Source,
    /// An encrypted file's password, the user's or the owner's; an empty one
    /// is stated as `""`. Refused by `password` when an encrypted file has
    /// none or a wrong one, and when another file has one. Revisions 2 to 4
    /// read it in PDFDocEncoding; 5 and 6 as UTF-8, its first 127 bytes, with
    /// no SASLprep.
    pub password: Option<PdfPassword>,
    /// Which optional content groups are on.
    pub layers: PdfLayers,
    /// `1..=1024`: colour conversions and image decodes use it.
    pub threads: u32,
    /// The largest canvas or image the import may make (`TooLarge`, checked
    /// before the buffer).
    pub limits: Option<Limits>,
    /// Looked at every 64 operators.
    #[serde(skip)]
    pub cancel: Option<Arc<CancelToken>>,
    /// Pixels per PDF point (1/72 inch), finite and above 0, times the page's
    /// `UserUnit`: 1.0 makes a 612 x 792 page 612 x 792 px.
    pub pixels_per_point: f32,
    /// The page box the canvas is.
    pub page_box: PageBox,
    /// The pages imported.
    pub pages: PageSelection,
    /// What DeviceCMYK colours do.
    pub cmyk: DeviceCmyk,
    /// What an overprinting object does to the page below it.
    pub overprint: PdfOverprint,
    /// The kernel imported images are placed with (`Ai` is refused by `resampler`).
    pub resampler: Resampler,
    /// The most painting operators (fills, strokes, text shows, images,
    /// shadings, patterns built) one page may make, and apart from them the
    /// most form, soft mask and tiling cell streams it may run; past either the
    /// import is refused by this field (each is a handful of nodes).
    pub max_paint_operations: u32,
    /// Whether annotations and form fields are drawn.
    pub annotations: PdfAnnotations,
    /// CMap files by name, for the predefined ones of ISO 32000-2 table 116
    /// (`UniJIS-UTF16-H` and the like), whose data is not in PIXL: a font or a
    /// CMap that names one not here is listed, naming it. `Identity-H` and
    /// `Identity-V` need none.
    pub cmaps: BTreeMap<String, Vec<u8>>,
    /// Fonts for those the file does not carry, by the file's `/BaseFont`
    /// name exactly. Refused by `fonts` when one asked for is no font. Every
    /// name asked for is in [`PdfImportReport::fonts_asked`].
    pub fonts: BTreeMap<String, PdfFontFile>,
}

/// What a page's annotations (form fields' widgets among them) do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PdfAnnotations {
    /// They are not drawn, and a page that has some says so.
    Leave,
    /// Each is drawn over the page from its normal appearance stream
    /// (`/AP /N`, in the state `/AS` names); a hidden or no-view one is not,
    /// and one with no appearance is listed in `skipped`.
    Draw,
}

/// A font the caller supplies for one the file does not carry.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PdfFontFile {
    /// The font file's bytes.
    pub bytes: Vec<u8>,
    /// What the file is.
    pub format: FontFormat,
    /// The face in a collection, 0 for a single font.
    pub index: u32,
    /// How a composite (`Type0`) font's glyphs are found in it; a simple
    /// font's are found by its encoding, whatever this says.
    pub glyphs_by: PdfGlyphsBy,
}

/// How a composite font's codes find glyphs in a supplied font.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PdfGlyphsBy {
    /// By character: the font's `/ToUnicode` map, else the codes of a `Uni*`
    /// CMap. For a font of another make than the one named. With neither, the
    /// font is listed.
    Unicode,
    /// By CID, as for an embedded program (`/CIDToGIDMap`, a CID-keyed
    /// charset, else the CID is the glyph number). Only for the very font the
    /// file was made with, or one of the same character collection.
    Cid,
}

/// A font the file does not carry.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PdfFontAsked {
    /// Its `/BaseFont` name.
    pub name: String,
    /// Whether the request states a font for it.
    pub supplied: bool,
}

/// One form field of a file.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct PdfFormField {
    /// The full name: the partial names from the root, joined by full stops.
    pub name: String,
    /// What it is.
    pub kind: PdfFieldKind,
    /// What it holds (`/V`).
    pub value: PdfFieldValue,
}

/// A form field's type (`/FT`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum PdfFieldKind {
    /// A push button, check box or radio buttons.
    Button,
    /// Text.
    Text,
    /// A list or combo box.
    Choice,
    /// A signature.
    Signature,
}

/// A form field's value.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum PdfFieldValue {
    /// The file states none.
    Unstated,
    /// A button's state.
    Name(String),
    /// Text.
    Text(String),
    /// The chosen entries of a list of several.
    List(Vec<String>),
    /// A signature is there; it is not verified.
    Signed,
}

/// What the file's overprint parameters (`OP`, `op`, `OPM`) do to the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PdfOverprint {
    /// Nothing: every object knocks out what is below, and an object that asks
    /// to overprint is listed in `skipped`.
    Knockout,
    /// An object that overprints is multiplied, in linear light, onto what is
    /// below: a proof of both inks. It overprints when its colour names only
    /// some of the press's inks: a Separation or DeviceN one, or a DeviceCMYK
    /// one under `OPM` 1. The page is a picture by then, not plates, so an ink
    /// that both hold counts twice, where on press the object's own replaces
    /// it; separate and use `PlateOverprint` for the exact plates.
    Multiply,
}

/// One page as a graph.
#[derive(Debug, Clone)]
pub struct PdfPageGraph {
    /// The page's number, 1-based.
    pub page: u32,
    /// Output `picture`: the page, cropped to the canvas, transparent where
    /// nothing paints.
    pub graph: Graph,
    /// The canvas width in pixels.
    pub width: u32,
    /// The canvas height in pixels.
    pub height: u32,
    /// What this page has that the graph leaves out, with the reason.
    pub skipped: Vec<String>,
}

/// What an import made.
#[derive(Debug, Clone)]
pub struct PdfImportReport {
    /// The imported pages, in the order asked.
    pub pages: Vec<PdfPageGraph>,
    /// Pictures the graphs' `Still`s read: merge into `Resources::stills`.
    pub stills: Vec<(String, Arc<Image>)>,
    /// Embedded font programs the text nodes read: merge into `Resources::fonts`.
    pub fonts: Vec<(String, Arc<FontData>)>,
    /// What concerns the file, not one page (a repaired cross reference, an
    /// Illustrator file's private data).
    pub skipped: Vec<String>,
    /// The file's optional content groups, as this import had them.
    pub layers: Vec<PdfLayer>,
    /// How an encrypted file was opened; `None` for one that is not.
    pub encryption: Option<PdfEncryption>,
    /// The file's form fields and their values, drawn or not.
    pub fields: Vec<PdfFormField>,
    /// Every font name asked for that the file does not carry, on the pages
    /// imported, by name.
    pub fonts_asked: Vec<PdfFontAsked>,
    /// Pages, nodes and skip counts, in words.
    pub line: String,
}

/// A PDF as graphs, one per page; ids derive from `namespace`.
pub fn graph_from_pdf(
    request: PdfImportRequest,
    namespace: Uid,
) -> Result<PdfImportReport, PixlError> {
    import(request, namespace, false)
}

/// An Adobe Illustrator file as graphs: a `.ai` saved with PDF compatibility
/// is a PDF, read by the same importer, and its Illustrator-private data
/// (`/PieceInfo`) is noted in `skipped`. A file with no PDF stream (saved
/// without "Create PDF Compatible File", an old PostScript-based `.ai`) is
/// refused by `source` with that reason.
pub fn graph_from_ai(
    request: PdfImportRequest,
    namespace: Uid,
) -> Result<PdfImportReport, PixlError> {
    import(request, namespace, true)
}

fn import(
    request: PdfImportRequest,
    namespace: Uid,
    illustrator: bool,
) -> Result<PdfImportReport, PixlError> {
    if !(1..=1024).contains(&request.threads) {
        return Err(PixlError::invalid(
            "threads",
            format!("must be 1-1024, got {}", request.threads),
        ));
    }
    if request.resampler == Resampler::Ai {
        return Err(PixlError::invalid(
            "resampler",
            "an imported image is placed through a kernel, not a model",
        ));
    }
    if !request.pixels_per_point.is_finite() || request.pixels_per_point <= 0.0 {
        return Err(PixlError::invalid(
            "pixels_per_point",
            "must be finite and above 0",
        ));
    }
    if request.max_paint_operations == 0 {
        return Err(PixlError::invalid(
            "max_paint_operations",
            "must be at least 1",
        ));
    }
    if let Some(l) = &request.limits {
        l.validate("limits")?;
    }
    let cancel = Cancel::of(request.cancel.as_ref());
    cancel.check("pdf import")?;
    let (bytes, _) = crate::read_source(request.source.clone())?;
    if illustrator && !bytes.windows(5).take(1024).any(|w| w == b"%PDF-") {
        return Err(PixlError::invalid(
            "source",
            "this Illustrator file carries no PDF stream (it was saved without PDF compatibility, or is an old PostScript-based .ai): re-save it with \"Create PDF Compatible File\", or export a PDF or SVG from Illustrator; PIXL does not interpret PostScript",
        ));
    }
    let mut file = PdfFile::open_with(&bytes, request.password.as_ref().map(|p| p.0.as_str()))?;
    let mut doc_skipped = Vec::new();
    if file.repaired {
        doc_skipped.push("the cross-reference table was damaged: objects were found by scanning the file, which can pick an outdated revision of an object".to_string());
    }
    if illustrator {
        doc_skipped.push("Illustrator's private data (/PieceInfo, artboards beyond the page boxes) is not read: the pages are the PDF's".to_string());
    }
    let pages = file.pages()?;
    let root = file.root()?;
    let (layers, listed) =
        layers::Layers::read(&mut file, &root, &request.layers, &mut doc_skipped)?;
    let fields = annot::fields(&mut file, &root, request.annotations, &mut doc_skipped)?;
    let wanted: Vec<u32> = match &request.pages {
        PageSelection::All => (1..=pages.len() as u32).collect(),
        PageSelection::Only(list) => {
            if let Some(p) = list.iter().find(|p| **p == 0 || **p as usize > pages.len()) {
                return Err(PixlError::invalid(
                    "pages",
                    format!("page {p} is not in a {}-page file", pages.len()),
                ));
            }
            list.clone()
        }
    };
    let mut out = PdfImportReport {
        pages: Vec::new(),
        stills: Vec::new(),
        fonts: Vec::new(),
        skipped: doc_skipped,
        layers: listed,
        encryption: file.encryption().cloned(),
        fields,
        fonts_asked: Vec::new(),
        line: String::new(),
    };
    let mut shared = ops::Shared::default();
    shared.layers = layers;
    let mut nodes = 0usize;
    for number in wanted {
        let page = &pages[number as usize - 1];
        let (canvas, base) = page_geometry(page, &request)?;
        Cap::new(request.limits.as_ref(), "limits")
            .check(u64::from(canvas.0), u64::from(canvas.1))?;
        let ns = Uid::derive(namespace, &format!("page{number}"));
        let mut interp = ops::Interp::new(
            &mut file,
            &request,
            &mut shared,
            ns,
            namespace,
            canvas,
            base,
            cancel,
        );
        let picture = interp.run_page(page)?;
        let (b, mut skipped) = interp.finish();
        match request.annotations {
            PdfAnnotations::Leave => {
                let annots = file.get_key(&page.dict, "Annots")?;
                if annots.is_some_and(|a| a.array().is_some_and(|a| !a.is_empty())) {
                    skipped.push("the page's annotations (/Annots) are not drawn".to_string());
                }
            }
            PdfAnnotations::Draw => {}
        }
        let mut b: LowerBuilder = b;
        let picture = match picture {
            Some(p) => p,
            None => super::document::blank(canvas, "empty", &mut b),
        };
        let crop = b.add(
            "crop",
            NodeKind::Crop(Crop {
                rect: canvas_rect([canvas.0, canvas.1]),
            }),
            &[("image", picture)],
            Vec::new(),
        );
        runs::gather(b.nodes_mut());
        let graph = b.finish(&[("picture", crop)]);
        nodes += graph.nodes.len();
        out.pages.push(PdfPageGraph {
            page: number,
            graph,
            width: canvas.0,
            height: canvas.1,
            skipped,
        });
    }
    out.stills = shared.stills;
    out.fonts = shared.programs;
    out.fonts_asked = shared
        .asked
        .into_iter()
        .map(|(name, made)| PdfFontAsked {
            name,
            supplied: made.is_some(),
        })
        .collect();
    let graphs: Vec<_> = out.pages.iter().map(|p| &p.graph).collect();
    out.line = format!(
        "pdf import: {} page(s), {nodes} nodes, {}, {} skipped",
        out.pages.len(),
        runs::said(&graphs),
        out.skipped.len() + out.pages.iter().map(|p| p.skipped.len()).sum::<usize>()
    );
    Ok(out)
}

/// A 2-D affine in PDF's row convention: `(x, y) -> (a x + c y + e, b x + d y + f)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Mat(pub [f64; 6]);

impl Mat {
    pub(crate) const IDENTITY: Mat = Mat([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    /// `self` first, then `o`.
    pub(crate) fn then(self, o: Mat) -> Mat {
        let (a, b) = (self.0, o.0);
        Mat([
            a[0] * b[0] + a[1] * b[2],
            a[0] * b[1] + a[1] * b[3],
            a[2] * b[0] + a[3] * b[2],
            a[2] * b[1] + a[3] * b[3],
            a[4] * b[0] + a[5] * b[2] + b[4],
            a[4] * b[1] + a[5] * b[3] + b[5],
        ])
    }

    pub(crate) fn apply(self, p: [f64; 2]) -> [f64; 2] {
        let m = self.0;
        [
            m[0] * p[0] + m[2] * p[1] + m[4],
            m[1] * p[0] + m[3] * p[1] + m[5],
        ]
    }

    pub(crate) fn translate(x: f64, y: f64) -> Mat {
        Mat([1.0, 0.0, 0.0, 1.0, x, y])
    }

    pub(crate) fn det(self) -> f64 {
        self.0[0] * self.0[3] - self.0[1] * self.0[2]
    }

    /// The mean length scale, `sqrt(|det|)`.
    pub(crate) fn scale_mag(self) -> f64 {
        self.det().abs().sqrt()
    }
}

/// The canvas size and the matrix from default user space to canvas pixels
/// (y down, the page's `Rotate` applied).
fn page_geometry(
    page: &crate::pdf::Page,
    request: &PdfImportRequest,
) -> Result<((u32, u32), Mat), PixlError> {
    // A crop box is what it shares with the media box (§14.11.2), else none.
    let bx = match request.page_box {
        PageBox::Media => page.media_box,
        PageBox::Crop => {
            let (c, m) = (page.crop_box, page.media_box);
            let both = [
                c[0].max(m[0]),
                c[1].max(m[1]),
                c[2].min(m[2]),
                c[3].min(m[3]),
            ];
            if both[0] < both[2] && both[1] < both[3] {
                both
            } else {
                m
            }
        }
    };
    let s = f64::from(request.pixels_per_point) * page.user_unit;
    let (w0, h0) = ((bx[2] - bx[0]) * s, (bx[3] - bx[1]) * s);
    if !(w0.is_finite() && h0.is_finite() && w0 >= 0.5 && h0 >= 0.5 && w0 < 1.0e9 && h0 < 1.0e9) {
        return Err(PixlError::invalid(
            "pixels_per_point",
            format!(
                "the page box is {w0} x {h0} px at this scale: it must be at least 1 px and below a billion"
            ),
        ));
    }
    // y-up box origin to the origin, scale, flip to y-down.
    let up = Mat::translate(-bx[0], -bx[1]).then(Mat([s, 0.0, 0.0, -s, 0.0, h0]));
    let (m, w, h) = match page.rotate {
        90 => (up.then(Mat([0.0, 1.0, -1.0, 0.0, h0, 0.0])), h0, w0),
        180 => (up.then(Mat([-1.0, 0.0, 0.0, -1.0, w0, h0])), w0, h0),
        270 => (up.then(Mat([0.0, -1.0, 1.0, 0.0, 0.0, w0])), h0, w0),
        _ => (up, w0, h0),
    };
    Ok(((w.round().max(1.0) as u32, h.round().max(1.0) as u32), m))
}

/// A page's object number for font and image caches (direct objects have none).
pub(crate) fn object_number(o: &Object) -> Option<u32> {
    match o {
        Object::Ref(r) => Some(r.num),
        _ => None,
    }
}
