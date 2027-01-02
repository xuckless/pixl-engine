//! What a PSD layer record says of how the layer looks, beyond its pixels:
//! layer effects (`lfx2`, `lmfx`), fill layers (`SoCo`, `GdFl`, `PtFl`),
//! the vector mask (`vmsk`, `vsms`), Blend If and the patterns they tile, from
//! the Adobe Photoshop File Formats Specification. What is not taken is said
//! in the notes, a sentence each.

use super::psd::{Held, Reader, err};
use super::psd_descriptor::{Descriptor, Value, descriptor, unicode};
use crate::color::mask::FillRule;
use crate::document::{Knot, PathOp, StrokeAlign, Subpath, VectorPath};
use crate::error::PixlError;
use crate::image::Image;
use crate::request::Depth;

/// The most effects one layer may list: Photoshop allows ten of a kind.
const MAX_EFFECTS: usize = 64;

/// A colour a descriptor states, in the document's own encoded values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PsdColour {
    /// `0..=1` each.
    Rgb([f32; 3]),
    /// `0..=1`, 1 white.
    Grey(f32),
    /// L `0..=100`, then a and b.
    Lab([f64; 3]),
}

/// How a gradient runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PsdRamp {
    Linear,
    Radial,
}

/// A gradient of an overlay, a stroke or a fill layer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PsdGradient {
    pub ramp: PsdRamp,
    /// Position `0..=1` and colour, as the file lists them.
    pub stops: Vec<(f32, PsdColour)>,
    /// Counter-clockwise from the positive x axis, y up.
    pub angle_degrees: f32,
    /// 1 is 100%.
    pub scale: f32,
    pub reverse: bool,
    /// Measured on the layer's box, not the canvas.
    pub align: bool,
    /// The centre moved, as fractions of that box.
    pub offset: [f32; 2],
}

/// What an effect or a fill layer paints with.
#[derive(Debug, Clone)]
pub(crate) enum PsdPaint {
    Colour(PsdColour),
    Gradient(PsdGradient),
    /// An 8-bit grey or RGB tile with no profile, and how much it is enlarged.
    Pattern {
        tile: Image,
        scale: f32,
    },
}

/// One layer effect as the file states it, lengths in pixels.
#[derive(Debug, Clone)]
pub(crate) enum PsdEffect {
    DropShadow {
        colour: PsdColour,
        opacity: f32,
        /// The light's angle, counter-clockwise, y up.
        angle_degrees: f32,
        distance: f32,
        size: f32,
    },
    OuterGlow {
        colour: PsdColour,
        opacity: f32,
        size: f32,
    },
    InnerGlow {
        colour: PsdColour,
        opacity: f32,
        size: f32,
    },
    Stroke {
        paint: PsdPaint,
        opacity: f32,
        width: f32,
        align: StrokeAlign,
    },
    Overlay {
        paint: PsdPaint,
        opacity: f32,
    },
    Bevel {
        size: f32,
        highlight: (PsdColour, f32),
        shadow: (PsdColour, f32),
        /// The light's angle, counter-clockwise, y up; a bevel that presses
        /// down is lit from the other side.
        angle_degrees: f32,
    },
}

/// One channel of Blend If.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PsdRange {
    /// What of red, green and blue the channel is.
    pub weights: [f32; 3],
    /// Where it starts to show and shows in full, then starts to go and is
    /// gone, `0..=1`.
    pub range: [f32; 4],
}

/// How a layer cuts through what is below it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PsdKnockout {
    None,
    /// To what lies below the group.
    Shallow,
    /// To the background.
    Deep,
}

/// A layer's tagged blocks by key, in record order.
pub(super) type Tags<'a> = [([u8; 4], &'a [u8])];

pub(super) fn tag<'a>(tags: &Tags<'a>, key: &[u8; 4]) -> Option<&'a [u8]> {
    tags.iter().find(|(k, _)| k == key).map(|(_, d)| *d)
}

// ── Vector masks ─────────────────────────────────────────────────────────────

/// A vector mask block as a path in canvas pixels, and whether the record
/// disables it. `None` when it holds no shape.
pub(super) fn vector_mask(
    data: &[u8],
    width: u32,
    height: u32,
) -> Result<Option<(VectorPath, bool)>, PixlError> {
    let mut r = Reader::new(data);
    r.skip(4, "a vector mask's version")?;
    let flags = r.u32("a vector mask's flags")?;
    let mut inverted = flags & 1 != 0;
    let mut subpaths: Vec<Subpath> = Vec::new();
    // Selector and 24 bytes a record; a block is padded past the last.
    while let Ok(record) = r.bytes(26, "a path record") {
        let mut p = Reader::new(record);
        let selector = p.u16("a path selector")?;
        match selector {
            0 | 3 => {
                p.skip(2, "a subpath's knot count")?;
                let op = match p.i16("a subpath's operation")? {
                    -1 => PathOp::Join,
                    0 => PathOp::Exclude,
                    2 => PathOp::Subtract,
                    3 => PathOp::Intersect,
                    _ => PathOp::Combine,
                };
                subpaths.push(Subpath {
                    closed: selector == 0,
                    knots: Vec::new(),
                    op,
                });
            }
            1 | 2 | 4 | 5 => {
                let mut point = || -> Result<[f32; 2], PixlError> {
                    let y = p.u32("a knot")? as i32;
                    let x = p.u32("a knot")? as i32;
                    let on = |v: i32, side: u32| {
                        (f64::from(v) / f64::from(1 << 24) * f64::from(side)) as f32
                    };
                    Ok([on(x, width), on(y, height)])
                };
                let (in_ctrl, anchor, out_ctrl) = (point()?, point()?, point()?);
                let Some(open) = subpaths.last_mut() else {
                    return Err(err("a path knot before any subpath"));
                };
                open.knots.push(Knot {
                    anchor,
                    in_ctrl,
                    out_ctrl,
                });
            }
            8 => inverted ^= p.u16("the initial fill")? == 1,
            _ => {}
        }
    }
    subpaths.retain(|s| !s.knots.is_empty());
    if subpaths.is_empty() {
        return Ok(None);
    }
    let path = VectorPath {
        subpaths,
        fill_rule: FillRule::EvenOdd,
        inverted,
    };
    Ok(Some((path, flags & 4 != 0)))
}

// ── Blend If ─────────────────────────────────────────────────────────────────

const OPEN: [u8; 4] = [0, 0, 255, 255];

/// A record's blending ranges as `(this layer, underlying)`: the composite
/// grey and then each channel, eight bytes each. A grey document's one
/// channel is its second entry. Ranges of channels PIXL cannot compare (a
/// CMYK or Lab document's, an alpha's) are noted.
pub(super) fn blend_if(
    ranges: &[u8],
    colour_channels: usize,
    converted: bool,
    notes: &mut Vec<String>,
) -> (Vec<PsdRange>, Vec<PsdRange>) {
    const GREY: [f32; 3] = [0.3, 0.59, 0.11];
    let weights: &[Option<[f32; 3]>] = match colour_channels {
        1 => &[None, Some(GREY)],
        _ => &[
            Some(GREY),
            Some([1.0, 0.0, 0.0]),
            Some([0.0, 1.0, 0.0]),
            Some([0.0, 0.0, 1.0]),
        ],
    };
    let (mut this, mut under) = (Vec::new(), Vec::new());
    let mut left = false;
    for (i, entry) in ranges.as_chunks::<8>().0.iter().enumerate() {
        let sides = [
            [entry[0], entry[1], entry[2], entry[3]],
            [entry[4], entry[5], entry[6], entry[7]],
        ];
        for (bytes, out) in sides.into_iter().zip([&mut this, &mut under]) {
            if bytes == OPEN {
                continue;
            }
            match weights.get(i) {
                Some(Some(weights)) if !converted => out.push(PsdRange {
                    weights: *weights,
                    range: bytes.map(|b| f32::from(b) / 255.0),
                }),
                // A grey document's first entry says nothing.
                Some(None) => {}
                Some(Some(_)) | None => left = true,
            }
        }
    }
    if left {
        notes.push("Blend If on channels PIXL does not compare".into());
    }
    (this, under)
}

// ── Patterns ─────────────────────────────────────────────────────────────────

/// The file's patterns by id, their bytes unread.
#[derive(Default)]
pub(super) struct Patterns<'a> {
    found: Vec<(String, &'a [u8])>,
}

impl<'a> Patterns<'a> {
    /// The patterns of a `Patt`, `Pat2` or `Pat3` block: each a length and
    /// that much, padded to four bytes. Damage ends the block's list.
    pub(super) fn add(&mut self, block: &'a [u8]) {
        let mut r = Reader::new(block);
        while let Ok(len) = r.u32("a pattern's length") {
            let len = len as usize;
            let Ok(body) = r.bytes(len, "a pattern") else {
                return;
            };
            if let Ok((id, _)) = pattern_head(body) {
                self.found.push((id, body));
            }
            if r.skip((4 - len % 4) % 4, "a pattern's padding").is_err() {
                return;
            }
        }
    }

    /// The pattern `id` as an 8-bit grey or RGB tile; `Ok(None)` when the
    /// file has none of that id or it is of a form not read.
    fn tile(&self, id: &str, held: &mut Held<'_>) -> Result<Option<Image>, PixlError> {
        let Some((_, body)) = self.found.iter().find(|(i, _)| i == id) else {
            return Ok(None);
        };
        let Ok((_, head)) = pattern_head(body) else {
            return Ok(None);
        };
        let (w, h) = (u64::from(head.width), u64::from(head.height));
        if w == 0 || h == 0 {
            return Ok(None);
        }
        held.take(w * h, w, h)?;
        Ok(pattern_tile(head).ok().flatten())
    }
}

/// A pattern past its id.
struct PatternHead<'a> {
    mode: u32,
    width: u16,
    height: u16,
    rest: Reader<'a>,
}

fn pattern_head(body: &[u8]) -> Result<(String, PatternHead<'_>), PixlError> {
    let mut r = Reader::new(body);
    r.skip(4, "a pattern's version")?;
    let mode = r.u32("a pattern's mode")?;
    let height = r.u16("a pattern's height")?;
    let width = r.u16("a pattern's width")?;
    unicode(&mut r)?;
    let n = r.u8("a pattern's id length")? as usize;
    let id = String::from_utf8_lossy(r.bytes(n, "a pattern's id")?).into_owned();
    Ok((
        id,
        PatternHead {
            mode,
            width,
            height,
            rest: r,
        },
    ))
}

/// The tile of a pattern's virtual memory array list: a written flag, a
/// length, a depth, a rectangle, a depth again, a compression and the data
/// per channel. `None` for another mode or depth than 8-bit grey and RGB, and
/// for a pattern with channels past its colour (transparency).
fn pattern_tile(head: PatternHead<'_>) -> Result<Option<Image>, PixlError> {
    let colour = match head.mode {
        1 => 1,
        3 => 3,
        _ => return Ok(None),
    };
    let (w, h) = (usize::from(head.width), usize::from(head.height));
    let mut r = head.rest;
    r.skip(8, "a pattern's array list")?;
    r.skip(16, "a pattern's rectangle")?;
    let max = r.u32("a pattern's channel count")?;
    let mut planes: Vec<Vec<u8>> = Vec::new();
    for _ in 0..max.min(64) + 2 {
        if r.u32("a channel's written flag")? == 0 {
            continue;
        }
        let len = r.u32("a channel's length")? as usize;
        if len == 0 {
            continue;
        }
        if planes.len() == colour {
            return Ok(None);
        }
        let mut c = Reader::new(r.bytes(len, "a pattern channel")?);
        c.skip(20, "a channel's depth and rectangle")?;
        if c.u16("a channel's depth")? != 8 {
            return Ok(None);
        }
        let compression = u16::from(c.u8("a channel's compression")?);
        let data = c.bytes(len.saturating_sub(23), "a channel's data")?;
        planes.push(super::psd::decode_planes(
            compression,
            data,
            1,
            w,
            h,
            1,
            false,
        )?);
    }
    if planes.len() != colour {
        return Ok(None);
    }
    let mut data = Vec::with_capacity(w * h * colour);
    for i in 0..w * h {
        data.extend(planes.iter().map(|p| p[i]));
    }
    Ok(Some(Image {
        width: w as u32,
        height: h as u32,
        channels: colour as u8,
        depth: Depth::Eight,
        data,
        meta: super::psd::meta(None),
    }))
}

// ── Colours, gradients and paints ────────────────────────────────────────────

/// The descriptor of a block: `skip` words of versions, then the descriptor.
pub(super) fn block(data: &[u8], words: usize) -> Result<Descriptor, PixlError> {
    let mut r = Reader::new(data);
    r.skip(words * 4, "a descriptor block's version")?;
    descriptor(&mut r, 0)
}

fn colour(d: Option<&Descriptor>) -> Option<PsdColour> {
    let d = d?;
    let of = |key: &str, full: f64| d.number(key).map(|v| (v / full).clamp(0.0, 1.0) as f32);
    match d.class.as_str() {
        "RGBC" => Some(PsdColour::Rgb([
            of("Rd  ", 255.0)?,
            of("Grn ", 255.0)?,
            of("Bl  ", 255.0)?,
        ])),
        // Grey is stated as its black ink, in percent.
        "Grsc" => Some(PsdColour::Grey(1.0 - of("Gry ", 100.0)?)),
        "LbCl" => Some(PsdColour::Lab([
            d.number("Lmnc")?,
            d.number("A   ")?,
            d.number("B   ")?,
        ])),
        _ => None,
    }
}

/// The gradient `d` states (its `Grad` and how it is laid), or why it is not
/// taken.
fn gradient(d: &Descriptor, notes: &mut Vec<String>) -> Result<PsdGradient, &'static str> {
    let g = d.object("Grad").ok_or("a gradient with no stops")?;
    if g.word("GrdF").is_some_and(|f| f != "CstS") {
        return Err("a noise gradient");
    }
    let opaque = g.list("Trns").unwrap_or_default().iter().all(|t| match t {
        Value::Object(t) => t.number("Opct").is_none_or(|o| o == 100.0),
        _ => true,
    });
    if !opaque {
        return Err("a gradient with transparency stops");
    }
    let mut stops = Vec::new();
    let mut middles = false;
    for stop in g.list("Clrs").unwrap_or_default() {
        let Value::Object(stop) = stop else {
            return Err("a gradient stop that is no object");
        };
        if stop.word("Type").is_some_and(|t| t != "UsrS") {
            return Err("a gradient of the foreground or background colour");
        }
        let position = stop.number("Lctn").ok_or("a gradient stop with no place")?;
        middles |= stop.number("Mdpn").is_some_and(|m| m != 50.0);
        let colour = colour(stop.object("Clr ")).ok_or("a gradient stop of another colour model")?;
        stops.push(((position / 4096.0).clamp(0.0, 1.0) as f32, colour));
    }
    if stops.is_empty() {
        return Err("a gradient with no stops");
    }
    if middles {
        notes.push("gradient midpoints".into());
    }
    let ramp = match d.word("Type") {
        None | Some("Lnr ") => PsdRamp::Linear,
        Some("Rdl ") => PsdRamp::Radial,
        Some(_) => return Err("an angle, reflected or diamond gradient"),
    };
    let offset = d.object("Ofst");
    let shift = |key: &str| offset.and_then(|o| o.number(key)).unwrap_or(0.0) as f32 / 100.0;
    Ok(PsdGradient {
        ramp,
        stops,
        angle_degrees: d.number("Angl").unwrap_or(90.0) as f32,
        scale: d.number("Scl ").unwrap_or(100.0) as f32 / 100.0,
        reverse: d.flag("Rvrs").unwrap_or(false),
        align: d.flag("Algn").unwrap_or(true),
        offset: [shift("Hrzn"), shift("Vrtc")],
    })
}

/// A fill layer's or an effect's paint of the kind `kind` (`SoCo`, `GdFl` or
/// `PtFl`, as a fill layer's block is named), or why it is not taken.
pub(super) fn paint(
    kind: &[u8; 4],
    d: &Descriptor,
    patterns: &Patterns<'_>,
    held: &mut Held<'_>,
    notes: &mut Vec<String>,
) -> Result<Result<PsdPaint, &'static str>, PixlError> {
    Ok(match kind {
        b"SoCo" => colour(d.object("Clr "))
            .map(PsdPaint::Colour)
            .ok_or("a colour of another colour model"),
        b"GdFl" => gradient(d, notes).map(PsdPaint::Gradient),
        _ => {
            let id = d.object("Ptrn").and_then(|p| p.word("Idnt"));
            let tile = match id {
                Some(id) => patterns.tile(id, held)?,
                None => None,
            };
            let scale = d.number("Scl ").unwrap_or(100.0) as f32 / 100.0;
            match tile {
                Some(tile) if scale > 0.0 => {
                    notes.push("pattern origin (tiled from the canvas corner)".into());
                    Ok(PsdPaint::Pattern { tile, scale })
                }
                Some(_) | None => Err("a pattern the file does not hold in a form read"),
            }
        }
    })
}

// ── Layer effects ────────────────────────────────────────────────────────────

/// The kinds of effect in the order they are laid, bottom first: the key of
/// one, the key of a list of several, and what it is.
const EFFECTS: [(&str, &str, Kind); 10] = [
    ("DrSh", "dropShadowMulti", Kind::DropShadow),
    ("OrGl", "outerGlowMulti", Kind::OuterGlow),
    ("patternFill", "patternFillMulti", Kind::Overlay(*b"PtFl")),
    ("GrFl", "gradientFillMulti", Kind::Overlay(*b"GdFl")),
    ("SoFi", "solidFillMulti", Kind::Overlay(*b"SoCo")),
    ("ChFX", "satinMulti", Kind::Satin),
    ("IrGl", "innerGlowMulti", Kind::InnerGlow),
    ("IrSh", "innerShadowMulti", Kind::InnerShadow),
    ("FrFX", "frameFXMulti", Kind::Stroke),
    ("ebbl", "bevelMulti", Kind::Bevel),
];

#[derive(Clone, Copy)]
enum Kind {
    DropShadow,
    OuterGlow,
    /// By the fill layer's block of the same paint.
    Overlay([u8; 4]),
    Satin,
    InnerGlow,
    InnerShadow,
    Stroke,
    Bevel,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::DropShadow => "drop shadow",
            Kind::OuterGlow => "outer glow",
            Kind::Overlay(_) => "overlay",
            Kind::Satin => "satin",
            Kind::InnerGlow => "inner glow",
            Kind::InnerShadow => "inner shadow",
            Kind::Stroke => "stroke",
            Kind::Bevel => "bevel",
        }
    }
}

/// What reading the effects needs besides the block.
pub(super) struct EffectsIn<'a, 'b> {
    /// The image resource's global light angle, when the file states one.
    pub global_angle: Option<f32>,
    pub patterns: &'a Patterns<'b>,
}

/// The layer's effects, bottom first. Effects switched off are not drawn;
/// one with a parameter PIXL has no style for is drawn without it and noted,
/// one PIXL has no style for at all is noted and left out.
pub(super) fn effects(
    tags: &Tags<'_>,
    input: &EffectsIn<'_, '_>,
    held: &mut Held<'_>,
    notes: &mut Vec<String>,
) -> Result<Vec<PsdEffect>, PixlError> {
    let Some(data) = tag(tags, b"lmfx").or_else(|| tag(tags, b"lfx2")) else {
        if tag(tags, b"lrFX").is_some() {
            notes.push("layer effects in the old form (lrFX)".into());
        }
        return Ok(Vec::new());
    };
    let Ok(root) = block(data, 2) else {
        notes.push("layer effects that cannot be read".into());
        return Ok(Vec::new());
    };
    if root.flag("masterFXSwitch") == Some(false) {
        return Ok(Vec::new());
    }
    if root.number("Scl ").is_some_and(|s| s != 100.0) {
        notes.push("the layer effects' scale".into());
    }
    let mut out = Vec::new();
    for (one, many, kind) in EFFECTS {
        let listed: Vec<&Descriptor> = match (root.list(many), root.object(one)) {
            (Some(list), _) => list
                .iter()
                .filter_map(|v| match v {
                    Value::Object(d) => Some(d),
                    _ => None,
                })
                .collect(),
            (None, Some(d)) => vec![d],
            (None, None) => Vec::new(),
        };
        for d in listed {
            if d.flag("enab") == Some(false) {
                continue;
            }
            if out.len() == MAX_EFFECTS {
                return Err(PixlError::invalid(
                    "data",
                    format!("a layer lists more than {MAX_EFFECTS} effects"),
                ));
            }
            let mut left = Vec::new();
            match effect(kind, d, input, held, &mut left)? {
                Ok(e) => out.push(e),
                Err(why) => notes.push(format!("{}: {why}", kind.name())),
            }
            if !left.is_empty() {
                notes.push(format!("{}: {}", kind.name(), left.join(", ")));
            }
        }
    }
    Ok(out)
}

/// One switched-on effect. `left` collects what of it is not applied.
fn effect(
    kind: Kind,
    d: &Descriptor,
    input: &EffectsIn<'_, '_>,
    held: &mut Held<'_>,
    left: &mut Vec<String>,
) -> Result<Result<PsdEffect, &'static str>, PixlError> {
    let percent = |key: &str| (d.number(key).unwrap_or(100.0) / 100.0).clamp(0.0, 1.0) as f32;
    let length = |key: &str| d.number(key).unwrap_or(0.0).max(0.0) as f32;
    let mode = |key: &str, left: &mut Vec<String>| {
        if d.word(key).is_some_and(|m| m != "Nrml") {
            left.push("blend mode (applied as Normal)".into());
        }
    };
    if d.number("Nose").is_some_and(|n| n != 0.0) {
        left.push("noise".into());
    }
    if d.number("Ckmt").is_some_and(|c| c != 0.0) {
        left.push("spread or choke".into());
    }
    if d.object("TrnS")
        .and_then(|c| c.word("Nm  "))
        .is_some_and(|n| n != "Linear")
    {
        left.push("contour".into());
    }
    let light = if d.flag("uglg") == Some(true) {
        input.global_angle
    } else {
        d.number("lagl").map(|a| a as f32)
    };
    const NO_LIGHT: &str = "lit by an angle the file does not state";
    let shade = colour(d.object("Clr "));
    const OTHER: &str = "a colour of another colour model";
    Ok(match kind {
        Kind::DropShadow => {
            mode("Md  ", left);
            match (shade, light) {
                (Some(colour), Some(angle_degrees)) => Ok(PsdEffect::DropShadow {
                    colour,
                    opacity: percent("Opct"),
                    angle_degrees,
                    distance: length("Dstn"),
                    size: length("blur"),
                }),
                (None, _) => Err(OTHER),
                (_, None) => Err(NO_LIGHT),
            }
        }
        // With no distance, the shadow inside the edge is the inner glow's sum.
        Kind::InnerShadow if length("Dstn") != 0.0 => Err("a distance from the edge"),
        Kind::OuterGlow | Kind::InnerGlow | Kind::InnerShadow => {
            mode("Md  ", left);
            if d.word("glwS") == Some("SrcC") {
                return Ok(Err("a glow from the centre"));
            }
            match shade {
                Some(colour) => {
                    let (opacity, size) = (percent("Opct"), length("blur"));
                    Ok(match kind {
                        Kind::OuterGlow => PsdEffect::OuterGlow {
                            colour,
                            opacity,
                            size,
                        },
                        _ => PsdEffect::InnerGlow {
                            colour,
                            opacity,
                            size,
                        },
                    })
                }
                None => Err("a gradient or another colour model"),
            }
        }
        Kind::Overlay(fill) => {
            mode("Md  ", left);
            paint(&fill, d, input.patterns, held, left)?.map(|paint| PsdEffect::Overlay {
                paint,
                opacity: percent("Opct"),
            })
        }
        Kind::Satin => Err("PIXL has no such style"),
        Kind::Stroke => {
            mode("Md  ", left);
            let fill = match d.word("PntT") {
                Some("GrFl") => *b"GdFl",
                Some("Ptrn") => *b"PtFl",
                _ => *b"SoCo",
            };
            let align = match d.word("Styl") {
                Some("InsF") => StrokeAlign::Inside,
                Some("CtrF") => StrokeAlign::Centre,
                _ => StrokeAlign::Outside,
            };
            paint(&fill, d, input.patterns, held, left)?.map(|paint| PsdEffect::Stroke {
                paint,
                opacity: percent("Opct"),
                width: length("Sz  "),
                align,
            })
        }
        Kind::Bevel => {
            if d.word("bvlS").is_some_and(|s| s != "InrB") {
                return Ok(Err("another style than the inner bevel"));
            }
            mode("hglM", left);
            mode("sdwM", left);
            if length("Sftn") != 0.0 {
                left.push("soften".into());
            }
            // Depth, altitude and the technique shape Photoshop's own profile.
            left.push("depth, altitude and technique".into());
            let down = d.word("bvlD") == Some("Out ");
            match (
                colour(d.object("hglC")),
                colour(d.object("sdwC")),
                light,
            ) {
                (Some(highlight), Some(shadow), Some(angle)) => Ok(PsdEffect::Bevel {
                    size: length("blur"),
                    highlight: (highlight, percent("hglO")),
                    shadow: (shadow, percent("sdwO")),
                    angle_degrees: if down { angle + 180.0 } else { angle },
                }),
                (_, _, None) => Err(NO_LIGHT),
                _ => Err(OTHER),
            }
        }
    })
}
