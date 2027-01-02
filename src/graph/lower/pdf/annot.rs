//! Annotations and form fields (ISO 32000-2 §12.5 and §12.7): where an
//! annotation's normal appearance lies on its page, and what the fields hold.
//! Nothing is invented: an annotation with no appearance stream is listed.

use std::collections::HashSet;
use std::sync::Arc;

use super::encoding::text_string;
use super::{Mat, PdfAnnotations, PdfFieldKind, PdfFieldValue, PdfFormField};
use crate::error::PixlError;
use crate::pdf::{Dict, Object, PdfFile, Stream};

/// An annotation's `/F` flags (table 167).
const INVISIBLE: i64 = 1;
const HIDDEN: i64 = 2;
const NO_ROTATE: i64 = 16;
const NO_VIEW: i64 = 32;

/// The annotation types of table 171: `Invisible` hides only others.
const STANDARD: &[&str] = &[
    "Text",
    "Link",
    "FreeText",
    "Line",
    "Square",
    "Circle",
    "Polygon",
    "PolyLine",
    "Highlight",
    "Underline",
    "Squiggly",
    "StrikeOut",
    "Caret",
    "Stamp",
    "Ink",
    "Popup",
    "FileAttachment",
    "Sound",
    "Movie",
    "Screen",
    "Widget",
    "PrinterMark",
    "TrapNet",
    "Watermark",
    "3D",
    "Redact",
    "Projection",
    "RichMedia",
];

/// The deepest field tree, and the most fields and kids of one file read.
const MAX_FIELD_DEPTH: usize = 32;
const MAX_FIELDS: usize = 65_536;
/// The most bytes of names and values reported: many fields may name one.
const MAX_FIELD_BYTES: usize = 16 << 20;

/// An appearance to be drawn.
pub(super) struct Appearance {
    /// The form XObject.
    pub stream: Arc<Stream>,
    /// What follows the form's own `/Matrix` into default user space.
    pub place: Mat,
    /// It is not to turn with the page.
    pub upright: bool,
}

/// What the annotation `annot` draws (§12.5.5): `None` when a viewer shows
/// nothing of it, an error when it is to be listed.
pub(super) fn appearance(
    file: &mut PdfFile,
    annot: &Dict,
) -> Result<Result<Option<Appearance>, String>, PixlError> {
    let subtype = file.get_key(annot, "Subtype")?;
    let subtype = subtype.as_ref().and_then(Object::name).unwrap_or("?");
    // A popup is shown only once it is opened.
    if subtype == "Popup" {
        return Ok(Ok(None));
    }
    let not = |why: &str| {
        Ok(Err(format!(
            "an annotation of subtype {subtype} {why}: it is not drawn"
        )))
    };
    let flags = file.get_key(annot, "F")?.and_then(|o| o.int()).unwrap_or(0);
    if flags & (HIDDEN | NO_VIEW) != 0 {
        return not("is hidden or not for viewing (/F)");
    }
    if flags & INVISIBLE != 0 && !STANDARD.contains(&subtype) {
        return not("is marked invisible");
    }
    let rect = match annot.get("Rect") {
        Some(o) => file.numbers(o)?,
        None => Vec::new(),
    };
    let [x0, y0, x1, y1] = rect[..] else {
        return not("has no /Rect");
    };
    // No area: nothing of it can be seen.
    if x0 == x1 || y0 == y1 {
        return Ok(Ok(None));
    }
    let normal = match file.get_key(annot, "AP")? {
        Some(Object::Dict(ap)) => file.get_key(&ap, "N")?,
        _ => None,
    };
    let stream = match normal {
        Some(Object::Stream(s)) => s,
        // One appearance a state; `/AS` names the one in force.
        Some(Object::Dict(states)) => {
            let state = file.get_key(annot, "AS")?;
            let of = match state.as_ref().and_then(Object::name) {
                Some(name) => file.get_key(&states, name)?,
                None => None,
            };
            match of {
                Some(Object::Stream(s)) => s,
                _ => return not("has no appearance for its state (/AS)"),
            }
        }
        _ => return not("has no appearance (/AP /N)"),
    };
    let bbox = match stream.dict.get("BBox") {
        Some(o) => file.numbers(o)?,
        None => Vec::new(),
    };
    let [bx0, by0, bx1, by1] = bbox[..] else {
        return not("has an appearance with no /BBox");
    };
    let own = match stream.dict.get("Matrix") {
        Some(o) => file.numbers(o)?,
        None => Vec::new(),
    };
    let own = <[f64; 6]>::try_from(own).map_or(Mat::IDENTITY, Mat);
    // The upright box round the transformed `BBox` is laid on `Rect`.
    let corners = [[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]].map(|p| own.apply(p));
    let low = [0, 1].map(|c| corners.iter().map(|p| p[c]).fold(f64::MAX, f64::min));
    let high = [0, 1].map(|c| corners.iter().map(|p| p[c]).fold(f64::MIN, f64::max));
    let scale = [
        (x1 - x0).abs() / (high[0] - low[0]),
        (y1 - y0).abs() / (high[1] - low[1]),
    ];
    if !scale.iter().all(|s| s.is_finite() && *s > 0.0) {
        return not("has an appearance with no area");
    }
    let place = Mat::translate(-low[0], -low[1])
        .then(Mat([scale[0], 0.0, 0.0, scale[1], 0.0, 0.0]))
        .then(Mat::translate(x0.min(x1), y0.min(y1)));
    Ok(Ok(Some(Appearance {
        stream,
        place,
        upright: flags & NO_ROTATE != 0,
    })))
}

/// What a walk of the field tree has read.
struct Walk<'a> {
    seen: HashSet<u32>,
    /// Bytes of names and values still to be reported.
    left: usize,
    out: Vec<PdfFormField>,
    skipped: &'a mut Vec<String>,
}

/// What a field inherits from those above it.
#[derive(Clone)]
struct Above {
    name: String,
    kind: Option<PdfFieldKind>,
    value: Option<Object>,
}

/// The file's form fields by their full names, with what concerns the form
/// joining `skipped`.
pub(super) fn fields(
    file: &mut PdfFile,
    root: &Dict,
    annotations: PdfAnnotations,
    skipped: &mut Vec<String>,
) -> Result<Vec<PdfFormField>, PixlError> {
    let Some(Object::Dict(form)) = file.get_key(root, "AcroForm")? else {
        return Ok(Vec::new());
    };
    if form.get("XFA").is_some() {
        skipped.push("the form's XFA description is not read".to_string());
    }
    let stale = file.get_key(&form, "NeedAppearances")? == Some(Object::Bool(true));
    match annotations {
        PdfAnnotations::Draw if stale => skipped.push(
            "the form asks for its appearances to be rebuilt (/NeedAppearances): they are drawn as stored"
                .to_string(),
        ),
        PdfAnnotations::Draw | PdfAnnotations::Leave => {}
    }
    let mut walk = Walk {
        seen: HashSet::new(),
        left: MAX_FIELD_BYTES,
        out: Vec::new(),
        skipped,
    };
    let above = Above {
        name: String::new(),
        kind: None,
        value: None,
    };
    if let Some(Object::Array(top)) = file.get_key(&form, "Fields")? {
        for node in &top {
            field(file, node, &above, 0, &mut walk)?;
        }
    }
    Ok(walk.out)
}

fn field(
    file: &mut PdfFile,
    node: &Object,
    above: &Above,
    depth: usize,
    walk: &mut Walk,
) -> Result<(), PixlError> {
    let again = matches!(node, Object::Ref(r) if !walk.seen.insert(r.num));
    if again || depth > MAX_FIELD_DEPTH || walk.out.len() >= MAX_FIELDS {
        walk.skipped.push(
            "a form field that repeats, lies deeper than 32 or is past the first 65536 is not reported"
                .to_string(),
        );
        return Ok(());
    }
    let Object::Dict(d) = file.resolve(node)? else {
        return Ok(());
    };
    let mut own = above.clone();
    if let Some(Object::Str(t)) = file.get_key(&d, "T")? {
        if !own.name.is_empty() {
            own.name.push('.');
        }
        own.name.push_str(&text_string(&t));
    }
    if let Some(kind) = file.get_key(&d, "FT")? {
        own.kind = match kind.name() {
            Some("Btn") => Some(PdfFieldKind::Button),
            Some("Tx") => Some(PdfFieldKind::Text),
            Some("Ch") => Some(PdfFieldKind::Choice),
            Some("Sig") => Some(PdfFieldKind::Signature),
            _ => None,
        };
    }
    if let Some(v) = d.get("V") {
        own.value = Some(v.clone());
    }
    // Kids that name themselves are fields; the others are its widgets.
    let mut parent = false;
    if let Some(Object::Array(kids)) = file.get_key(&d, "Kids")? {
        for kid in kids.iter().take(MAX_FIELDS) {
            if file
                .resolve(kid)?
                .dict()
                .is_some_and(|k| k.get("T").is_some())
            {
                parent = true;
                field(file, kid, &own, depth + 1, walk)?;
            }
        }
    }
    if parent {
        return Ok(());
    }
    let Some(kind) = own.kind else {
        walk.skipped.push(format!(
            "the form field `{}` of no known type is not reported",
            own.name
        ));
        return Ok(());
    };
    let value = match &own.value {
        Some(v) => value(file, v)?,
        None => PdfFieldValue::Unstated,
    };
    let size = own.name.len()
        + match &value {
            PdfFieldValue::Unstated | PdfFieldValue::Signed => 0,
            PdfFieldValue::Name(s) | PdfFieldValue::Text(s) => s.len(),
            PdfFieldValue::List(l) => l.iter().map(|s| s.len() + 1).sum(),
        };
    match walk.left.checked_sub(size) {
        Some(left) => {
            walk.left = left;
            walk.out.push(PdfFormField {
                name: own.name,
                kind,
                value,
            });
        }
        None => walk
            .skipped
            .push("form fields past 16 MiB of names and values are not reported".to_string()),
    }
    Ok(())
}

fn value(file: &mut PdfFile, o: &Object) -> Result<PdfFieldValue, PixlError> {
    Ok(match file.resolve(o)? {
        Object::Name(n) => PdfFieldValue::Name(n),
        Object::Str(s) => PdfFieldValue::Text(text_string(&s)),
        Object::Stream(s) => PdfFieldValue::Text(text_string(&file.stream_bytes(&s)?)),
        Object::Array(a) => {
            let mut out = Vec::new();
            for item in a.iter().take(MAX_FIELDS) {
                if let Object::Str(s) = file.resolve(item)? {
                    out.push(text_string(&s));
                }
            }
            PdfFieldValue::List(out)
        }
        // A signature dictionary.
        Object::Dict(_) => PdfFieldValue::Signed,
        Object::Null | Object::Bool(_) | Object::Int(_) | Object::Real(_) | Object::Ref(_) => {
            PdfFieldValue::Unstated
        }
    })
}
