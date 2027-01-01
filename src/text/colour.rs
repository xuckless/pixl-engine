//! Colour glyphs, as the font states them: COLR v0 and v1 become a list of
//! painting steps in layout space, a bitmap or an SVG glyph the picture's
//! bytes and where they go. `graph::nodes::text::glyph_colour_layers` paints
//! both. Colours are sRGB-encoded here, as CPAL holds them.

use std::collections::HashMap;
use std::sync::Arc;

use rustybuzz::ttf_parser::{self, GlyphId, RasterImageFormat, colr};

use super::font::FontData;
use super::layout::PlacedGlyph;
use super::outline::{contours_for, each_placed, knots, outline_of};
use super::{Glyph, GlyphStyle, GlyphsValue};
use crate::cancel::Cancel;
use crate::color::grade::BlendMode;
use crate::document::Subpath;
use crate::error::PixlError;

/// `x' = a·x + c·y + e`, `y' = b·x + d·y + f`.
pub type Affine = [f64; 6];

/// `first`, then `then`.
pub(crate) fn after(first: Affine, then: Affine) -> Affine {
    let [a, b, c, d, e, f] = first;
    let [ta, tb, tc, td, te, tf] = then;
    [
        ta * a + tc * b,
        tb * a + td * b,
        ta * c + tc * d,
        tb * c + td * d,
        ta * e + tc * f + te,
        tb * e + td * f + tf,
    ]
}

/// The way back, when there is one.
pub(crate) fn inverse([a, b, c, d, e, f]: Affine) -> Option<Affine> {
    let det = a * d - b * c;
    (det != 0.0 && det.is_finite()).then_some({
        [
            d / det,
            -b / det,
            -c / det,
            a / det,
            (c * f - d * e) / det,
            (b * e - a * f) / det,
        ]
    })
}

pub(crate) fn mapped([a, b, c, d, e, f]: Affine, [x, y]: [f64; 2]) -> [f64; 2] {
    [a * x + c * y + e, b * x + d * y + f]
}

/// How much of one side of a Porter–Duff operator is kept: none, all, where
/// the other side covers, or where it does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kept {
    Nothing,
    All,
    Under,
    Outside,
}

impl Kept {
    fn of(self, other: f32) -> f32 {
        match self {
            Kept::Nothing => 0.0,
            Kept::All => 1.0,
            Kept::Under => other,
            Kept::Outside => 1.0 - other,
        }
    }
}

/// How a layer of a glyph meets what is under it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Meeting {
    /// Porter–Duff: the parts of the source and of the backdrop kept.
    Cover { source: Kept, backdrop: Kept },
    /// Source over, the overlap's colour by a blend formula (on linear light,
    /// as every picture of the engine meets).
    Blend(BlendMode),
}

impl Meeting {
    fn of(mode: colr::CompositeMode) -> Meeting {
        use Kept::{All, Nothing, Outside, Under};
        use colr::CompositeMode as M;
        let cover = |source, backdrop| Meeting::Cover { source, backdrop };
        match mode {
            M::Clear => cover(Nothing, Nothing),
            M::Source => cover(All, Nothing),
            M::Destination => cover(Nothing, All),
            M::SourceOver => cover(All, Outside),
            M::DestinationOver => cover(Outside, All),
            M::SourceIn => cover(Under, Nothing),
            M::DestinationIn => cover(Nothing, Under),
            M::SourceOut => cover(Outside, Nothing),
            M::DestinationOut => cover(Nothing, Outside),
            M::SourceAtop => cover(Under, Outside),
            M::DestinationAtop => cover(Outside, Under),
            M::Xor => cover(Outside, Outside),
            M::Plus => cover(All, All),
            M::Screen => Meeting::Blend(BlendMode::Screen),
            M::Overlay => Meeting::Blend(BlendMode::Overlay),
            M::Darken => Meeting::Blend(BlendMode::Darken),
            M::Lighten => Meeting::Blend(BlendMode::Lighten),
            M::ColorDodge => Meeting::Blend(BlendMode::ColourDodge),
            M::ColorBurn => Meeting::Blend(BlendMode::ColourBurn),
            M::HardLight => Meeting::Blend(BlendMode::HardLight),
            M::SoftLight => Meeting::Blend(BlendMode::SoftLight),
            M::Difference => Meeting::Blend(BlendMode::Difference),
            M::Exclusion => Meeting::Blend(BlendMode::Exclusion),
            M::Multiply => Meeting::Blend(BlendMode::Multiply),
            M::Hue => Meeting::Blend(BlendMode::Hue),
            M::Saturation => Meeting::Blend(BlendMode::Saturation),
            M::Color => Meeting::Blend(BlendMode::Colour),
            M::Luminosity => Meeting::Blend(BlendMode::Luminosity),
        }
    }

    /// `source` on `backdrop`, premultiplied, where `cover` of the pixel is
    /// inside the clip the layer was made under.
    pub(crate) fn meet(self, backdrop: [f32; 4], source: [f32; 4], cover: f32) -> [f32; 4] {
        let (sa, ba) = (source[3], backdrop[3]);
        let met: [f32; 4] = match self {
            Meeting::Cover {
                source: s,
                backdrop: b,
            } => {
                let (s, b) = (s.of(ba), b.of(sa));
                let sum = std::array::from_fn(|c| source[c] * s + backdrop[c] * b);
                // Only Plus can pass full cover.
                let [r, g, b, a]: [f32; 4] = sum;
                [r, g, b, a.min(1.0)]
            }
            Meeting::Blend(mode) => {
                let straight = |v: [f32; 4]| {
                    let by = if v[3] > 0.0 { 1.0 / v[3] } else { 0.0 };
                    [v[0] * by, v[1] * by, v[2] * by]
                };
                let mixed = mode.apply_rgb(straight(backdrop), straight(source));
                let both = sa * ba;
                std::array::from_fn(|c| {
                    let blended = mixed.get(c).copied().unwrap_or(1.0);
                    source[c] * (1.0 - ba) + backdrop[c] * (1.0 - sa) + blended * both
                })
            }
        };
        std::array::from_fn(|c| backdrop[c] + (met[c] - backdrop[c]) * cover)
    }
}

/// What a colour line does past its ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Extend {
    Pad,
    Repeat,
    Reflect,
}

/// Where along its colour line a gradient is at a point, in the glyph's own
/// (transformed) units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GradientShape {
    /// 0 at `from`, 1 a whole `along` further, constant across it.
    Linear { from: [f64; 2], along: [f64; 2] },
    /// Circles from the first (centre, radius) to the second.
    Radial {
        from: ([f64; 2], f64),
        to: ([f64; 2], f64),
    },
    /// Turns anticlockwise about `centre`, from and to in whole turns.
    Sweep {
        centre: [f64; 2],
        from: f64,
        to: f64,
    },
}

impl GradientShape {
    /// `None` where the gradient paints nothing.
    fn along(&self, p: [f64; 2]) -> Option<f64> {
        let sub = |a: [f64; 2], b: [f64; 2]| [a[0] - b[0], a[1] - b[1]];
        let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
        match *self {
            GradientShape::Linear { from, along } => {
                let long = dot(along, along);
                (long > 0.0).then(|| dot(sub(p, from), along) / long)
            }
            GradientShape::Radial {
                from: (c0, r0),
                to: (c1, r1),
            } => {
                // The largest t whose circle, of a radius at least 0, holds p.
                let (cd, pd, dr) = (sub(c1, c0), sub(p, c0), r1 - r0);
                let a = dot(cd, cd) - dr * dr;
                let b = dot(pd, cd) + r0 * dr;
                let c = dot(pd, pd) - r0 * r0;
                let roots = if a == 0.0 {
                    [c / (2.0 * b), f64::NAN]
                } else {
                    let root = (b * b - a * c).sqrt();
                    let (t0, t1) = ((b + root) / a, (b - root) / a);
                    [t0.max(t1), t0.min(t1)]
                };
                roots
                    .into_iter()
                    .find(|t| t.is_finite() && r0 + t * dr >= 0.0)
            }
            GradientShape::Sweep { centre, from, to } => {
                let d = sub(p, centre);
                let turns = (d[1].atan2(d[0]) / std::f64::consts::TAU).rem_euclid(1.0);
                (to != from).then_some((turns - from) / (to - from))
            }
        }
    }
}

/// What a step paints with.
#[derive(Debug, Clone, PartialEq)]
pub enum Brush {
    /// Straight RGBA.
    Solid([f32; 4]),
    Gradient {
        shape: GradientShape,
        /// From layout space to the shape's units.
        back: Affine,
        extend: Extend,
        /// `(where, straight RGBA)`, rising, at least one.
        stops: Vec<(f64, [f32; 4])>,
    },
}

impl Brush {
    /// The premultiplied colour at a point of the layout; `None` where the
    /// brush paints nothing.
    pub(crate) fn at(&self, p: [f64; 2]) -> Option<[f32; 4]> {
        let whole = |[r, g, b, a]: [f32; 4]| [r * a, g * a, b * a, a];
        let (shape, back, extend, stops) = match self {
            Brush::Solid(rgba) => return Some(whole(*rgba)),
            Brush::Gradient {
                shape,
                back,
                extend,
                stops,
            } => (shape, back, extend, stops),
        };
        let t = shape.along(mapped(*back, p))?;
        let (first, last) = (stops.first()?, stops.last()?);
        let long = last.0 - first.0;
        let t = match extend {
            Extend::Repeat if long > 0.0 => first.0 + (t - first.0).rem_euclid(long),
            Extend::Reflect if long > 0.0 => {
                let t = (t - first.0).rem_euclid(2.0 * long);
                first.0 + t.min(2.0 * long - t)
            }
            Extend::Pad | Extend::Repeat | Extend::Reflect => t,
        };
        let next = stops.partition_point(|s| s.0 <= t);
        Some(match (next.checked_sub(1), stops.get(next)) {
            (Some(i), Some(b)) => {
                let a = &stops[i];
                let part = ((t - a.0) / (b.0 - a.0)) as f32;
                let (from, to) = (whole(a.1), whole(b.1));
                std::array::from_fn(|c| from[c] + (to[c] - from[c]) * part)
            }
            (Some(_), None) => whole(last.1),
            (None, _) => whole(first.1),
        })
    }
}

/// One step of painting a glyph, in layout space. Clips and layers nest and
/// are closed in the order they were opened.
#[derive(Debug, Clone, PartialEq)]
pub enum ColourStep {
    /// Fill an outline (non-zero) with straight RGBA.
    Fill {
        subpaths: Vec<Subpath>,
        rgba: [f32; 4],
    },
    /// Keep what follows inside an outline as well.
    Clip(Vec<Subpath>),
    Unclip,
    /// Start an empty layer that will meet what is under it so.
    Layer(Meeting),
    Unlayer,
    /// Paint everything inside the clips.
    Paint(Brush),
}

impl ColourStep {
    /// The step's own colours.
    pub(crate) fn colours(&mut self) -> Vec<&mut [f32; 4]> {
        match self {
            ColourStep::Fill { rgba, .. } | ColourStep::Paint(Brush::Solid(rgba)) => vec![rgba],
            ColourStep::Paint(Brush::Gradient { stops, .. }) => {
                stops.iter_mut().map(|s| &mut s.1).collect()
            }
            ColourStep::Clip(_)
            | ColourStep::Unclip
            | ColourStep::Layer(_)
            | ColourStep::Unlayer => Vec::new(),
        }
    }
}

/// A glyph the font holds as a picture.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphPicture {
    /// From font units (up) to layout space (down).
    pub place: Affine,
    pub units_per_em: f64,
    pub kind: PictureKind,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PictureKind {
    /// A PNG, sRGB. `at` is its lower left corner, up from the baseline, in
    /// its own pixels, of which the em is `per_em` tall.
    Png {
        data: Vec<u8>,
        at: [f64; 2],
        per_em: f64,
    },
    /// Samples already apart: straight sRGB RGBA.
    Pixels {
        size: [u32; 2],
        rgba: Vec<f32>,
        at: [f64; 2],
        per_em: f64,
    },
    /// The element `glyph{id}` of an SVG document (gzipped or not) in font
    /// units, its y down from the baseline.
    Svg {
        document: Vec<u8>,
        id: u16,
        /// What its `var(--colorN)` are: the entries of the CPAL palette,
        /// sRGB with straight alpha; none without that table.
        palette: Vec<[u8; 4]>,
        /// `[left, top, right, bottom]` shown, in those units: the glyph's
        /// line box and half an em around it.
        shown: [f64; 4],
    },
}

/// A placed glyph with its colours.
#[derive(Debug, Clone, PartialEq)]
pub enum ColourGlyph {
    Steps(Vec<ColourStep>),
    Picture(GlyphPicture),
}

/// Colour stops as the brush reads them: rising, and with the encoded ramp
/// between two of them cut into this many straight pieces, so that light can
/// be interpolated on what is really an sRGB ramp.
const PIECES: usize = 16;

fn ramp(stops: impl Iterator<Item = colr::ColorStop>) -> Vec<(f64, [f32; 4])> {
    let mut read: Vec<(f64, [f32; 4])> = stops
        .map(|s| (f64::from(s.stop_offset), rgba_of(s.color)))
        .collect();
    read.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, [f32; 4])> = read.first().copied().into_iter().collect();
    for pair in read.windows(2) {
        let ((at, a), (to, b)) = (pair[0], pair[1]);
        if a == b || at == to {
            out.push(pair[1]);
            continue;
        }
        out.extend((1..=PIECES).map(|k| {
            let part = k as f32 / PIECES as f32;
            let alpha = a[3] + (b[3] - a[3]) * part;
            let mix = |c: usize| {
                let whole = a[c] * a[3] * (1.0 - part) + b[c] * b[3] * part;
                if alpha > 0.0 { whole / alpha } else { 0.0 }
            };
            let at = at + (to - at) * (k as f64 / PIECES as f64);
            (at, [mix(0), mix(1), mix(2), alpha])
        }));
    }
    out
}

fn rgba_of(c: ttf_parser::RgbaColor) -> [f32; 4] {
    [c.red, c.green, c.blue, c.alpha].map(|v| f32::from(v) / 255.0)
}

/// Collects a COLR glyph's painting.
struct Steps<'a, 'f> {
    face: &'a ttf_parser::Face<'f>,
    style: &'a GlyphStyle,
    placed: &'a PlacedGlyph,
    palette: u16,
    /// The transforms in force, the last one whole.
    transforms: Vec<Affine>,
    /// The outline just given, until a clip or a paint takes it.
    outline: Option<Vec<Subpath>>,
    steps: Vec<ColourStep>,
}

impl Steps<'_, '_> {
    fn transform(&self) -> Affine {
        let none = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        self.transforms.last().copied().unwrap_or(none)
    }

    fn gradient(
        &mut self,
        shape: GradientShape,
        extend: colr::GradientExtend,
        stops: Vec<(f64, [f32; 4])>,
    ) {
        // A transform that flattens the paint leaves nothing to see.
        let whole = after(
            self.transform(),
            place_of(self.style, self.placed, self.face),
        );
        let (Some(back), false) = (inverse(whole), stops.is_empty()) else {
            return;
        };
        let extend = match extend {
            colr::GradientExtend::Pad => Extend::Pad,
            colr::GradientExtend::Repeat => Extend::Repeat,
            colr::GradientExtend::Reflect => Extend::Reflect,
        };
        self.steps.push(ColourStep::Paint(Brush::Gradient {
            shape,
            back,
            extend,
            stops,
        }));
    }
}

impl<'f> colr::Painter<'f> for Steps<'_, 'f> {
    fn outline_glyph(&mut self, glyph_id: GlyphId) {
        let build = contours_for(self.face, self.style, self.placed, self.transform());
        self.outline = Some(outline_of(self.face, glyph_id, build));
    }
    fn paint(&mut self, paint: colr::Paint<'f>) {
        let coords = self.face.variation_coordinates();
        let point = |x: f32, y: f32| [f64::from(x), f64::from(y)];
        match paint {
            // COLR v0 fills the outline it just gave; v1 has made a clip of it.
            colr::Paint::Solid(c) => {
                let rgba = rgba_of(c);
                self.steps.push(match self.outline.take() {
                    Some(subpaths) => ColourStep::Fill { subpaths, rgba },
                    None => ColourStep::Paint(Brush::Solid(rgba)),
                });
            }
            colr::Paint::LinearGradient(g) => {
                let (p0, p1, p2) = (point(g.x0, g.y0), point(g.x1, g.y1), point(g.x2, g.y2));
                // Colour is constant along p0–p2: the way it changes is
                // p0–p1 less its part along that.
                let across = [p2[1] - p0[1], p0[0] - p2[0]];
                let way = [p1[0] - p0[0], p1[1] - p0[1]];
                let long = across[0] * across[0] + across[1] * across[1];
                if long > 0.0 {
                    let by = (way[0] * across[0] + way[1] * across[1]) / long;
                    let shape = GradientShape::Linear {
                        from: p0,
                        along: [across[0] * by, across[1] * by],
                    };
                    self.gradient(shape, g.extend, ramp(g.stops(self.palette, coords)));
                }
            }
            colr::Paint::RadialGradient(g) => {
                let shape = GradientShape::Radial {
                    from: (point(g.x0, g.y0), f64::from(g.r0)),
                    to: (point(g.x1, g.y1), f64::from(g.r1)),
                };
                self.gradient(shape, g.extend, ramp(g.stops(self.palette, coords)));
            }
            colr::Paint::SweepGradient(g) => {
                // The table counts half turns, less one.
                let turns = |v: f32| (f64::from(v) + 1.0) / 2.0;
                let shape = GradientShape::Sweep {
                    centre: point(g.center_x, g.center_y),
                    from: turns(g.start_angle),
                    to: turns(g.end_angle),
                };
                self.gradient(shape, g.extend, ramp(g.stops(self.palette, coords)));
            }
        }
    }
    fn push_clip(&mut self) {
        let outline = self.outline.take().unwrap_or_default();
        self.steps.push(ColourStep::Clip(outline));
    }
    fn push_clip_box(&mut self, b: colr::ClipBox) {
        let mut build = contours_for(self.face, self.style, self.placed, self.transform());
        let corners = [
            (b.x_min, b.y_min),
            (b.x_max, b.y_min),
            (b.x_max, b.y_max),
            (b.x_min, b.y_max),
        ];
        use ttf_parser::OutlineBuilder;
        build.move_to(corners[0].0, corners[0].1);
        for (x, y) in &corners[1..] {
            build.line_to(*x, *y);
        }
        build.close();
        self.steps.push(ColourStep::Clip(build.into_subpaths()));
    }
    fn pop_clip(&mut self) {
        self.steps.push(ColourStep::Unclip);
    }
    fn push_layer(&mut self, mode: colr::CompositeMode) {
        self.steps.push(ColourStep::Layer(Meeting::of(mode)));
    }
    fn pop_layer(&mut self) {
        self.steps.push(ColourStep::Unlayer);
    }
    fn push_transform(&mut self, t: ttf_parser::Transform) {
        let own = [t.a, t.b, t.c, t.d, t.e, t.f].map(f64::from);
        self.transforms.push(after(own, self.transform()));
    }
    fn pop_transform(&mut self) {
        self.transforms.pop();
    }
}

/// From font units (up) to layout space (down).
fn place_of(style: &GlyphStyle, placed: &PlacedGlyph, face: &ttf_parser::Face<'_>) -> Affine {
    let k = f64::from(style.size_px) / f64::from(face.units_per_em());
    let (sin, cos) = f64::from(placed.rotation_radians).sin_cos();
    let [x, y] = placed.origin.map(f64::from);
    [k * cos, k * sin, k * sin, -k * cos, x, y]
}

/// An uncompressed strike's samples as straight RGBA, ink in `ink`; `None`
/// when there are too few.
fn unpacked(image: &ttf_parser::RasterGlyphImage<'_>, ink: [f32; 3]) -> Option<Vec<f32>> {
    use RasterImageFormat as F;
    let (w, h) = (usize::from(image.width), usize::from(image.height));
    let (bits, packed) = match image.format {
        F::PNG => return None,
        F::BitmapPremulBgra32 => {
            let px = image.data.get(..w * h * 4)?.as_chunks::<4>().0;
            return Some(
                px.iter()
                    .flat_map(|p| {
                        let a = f32::from(p[3]);
                        let of = |v: u8| if a > 0.0 { f32::from(v) / a } else { 0.0 };
                        [of(p[2]), of(p[1]), of(p[0]), a / 255.0]
                    })
                    .collect(),
            );
        }
        F::BitmapMono => (1, false),
        F::BitmapMonoPacked => (1, true),
        F::BitmapGray2 => (2, false),
        F::BitmapGray2Packed => (2, true),
        F::BitmapGray4 => (4, false),
        F::BitmapGray4Packed => (4, true),
        F::BitmapGray8 => (8, false),
    };
    let row = if packed {
        w * bits
    } else {
        (w * bits).next_multiple_of(8)
    };
    let full = f32::from(u8::MAX >> (8 - bits));
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let at = y * row + x * bits;
            let byte = *image.data.get(at / 8)?;
            let sample = (byte << (at % 8)) >> (8 - bits);
            out.extend([ink[0], ink[1], ink[2], f32::from(sample) / full]);
        }
    }
    Some(out)
}

/// The most bytes from `var(` to the `,` or `)` after its name; custom
/// property names in glyph documents are a dozen.
const MAX_VAR_NAME: usize = 256;

/// An SVG glyph's `text` with every `var(--name, fallback)` written out: a
/// `--colorN` as entry N of `palette`, any other by its fallback, one with
/// neither as `inherit`.
pub(crate) fn with_palette(text: &str, palette: &[[u8; 4]]) -> String {
    let mut out = String::with_capacity(text.len());
    // Whether each parenthesis still open is a `var`'s, to be left out.
    let mut open: Vec<bool> = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let variable = rest.strip_prefix("var(").and_then(|inside| {
            // Bounded, so a document of unclosed ones stays linear.
            let end = inside
                .bytes()
                .take(MAX_VAR_NAME)
                .position(|b| b == b',' || b == b')')?;
            let entry = inside[..end].trim().strip_prefix("--color");
            let entry = entry.and_then(|n| palette.get(n.parse::<usize>().ok()?));
            Some((entry, &inside[end..]))
        });
        match variable {
            Some((Some([r, g, b, a]), after)) => {
                let alpha = f32::from(*a) / 255.0;
                out.push_str(&format!("rgba({r},{g},{b},{alpha})"));
                rest = past_close(after);
            }
            Some((None, after)) => match after.strip_prefix(',') {
                Some(fallback) => {
                    open.push(true);
                    rest = fallback.trim_start();
                }
                None => {
                    out.push_str("inherit");
                    rest = &after[1..];
                }
            },
            None => {
                let dropped = match c {
                    '(' => {
                        open.push(false);
                        false
                    }
                    ')' => open.pop() == Some(true),
                    _ => false,
                };
                if !dropped {
                    out.push(c);
                }
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    out
}

/// What follows the parenthesis that closes one opened before `text`.
fn past_close(text: &str) -> &str {
    let mut depth = 1usize;
    for (i, b) in text.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' if depth == 1 => return &text[i + 1..],
            b')' => depth -= 1,
            _ => {}
        }
    }
    ""
}

/// The entries of the font's CPAL palette `nth` as RGBA; empty for a font
/// without the table, `None` when it has no such palette.
fn palette_of(face: &ttf_parser::Face<'_>, nth: u16) -> Option<Vec<[u8; 4]>> {
    let Some(table) = face.raw_face().table(ttf_parser::Tag::from_bytes(b"CPAL")) else {
        return Some(Vec::new());
    };
    let u16_at = |at: usize| {
        let b = table.get(at..at + 2)?;
        Some(u16::from_be_bytes([b[0], b[1]]))
    };
    // version, entries a palette, palettes, records, the records' offset, then
    // each palette's first record.
    let (entries, palettes) = (u16_at(2)?, u16_at(4)?);
    let records = usize::from(u16_at(8)?) << 16 | usize::from(u16_at(10)?);
    if nth >= palettes {
        return None;
    }
    let first = usize::from(u16_at(12 + 2 * usize::from(nth))?);
    let from = records.checked_add(4 * first)?;
    let of = table.get(from..from.checked_add(4 * usize::from(entries))?)?;
    Some(
        of.as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[2], c[1], c[0], c[3]])
            .collect(),
    )
}

/// One placed glyph's colours, or `None` when the font gives it none.
fn colour_glyph(
    placed: &PlacedGlyph,
    face: &ttf_parser::Face<'_>,
    gl: &Glyph,
    style: &GlyphStyle,
    (palette, foreground): (u16, [f32; 3]),
) -> Result<Option<ColourGlyph>, PixlError> {
    let id = GlyphId(gl.glyph_id);
    let refuse = |why: &str| {
        let what = format!("glyph {} of font {:?} {why}", gl.glyph_id, style.font);
        PixlError::invalid("glyphs", what)
    };
    if face.is_color_glyph(id) {
        if face.color_palettes().is_none_or(|n| palette >= n.get()) {
            return Err(PixlError::invalid(
                "palette",
                format!("font {:?} has no CPAL palette {palette}", style.font),
            ));
        }
        let mut painter = Steps {
            face,
            style,
            placed,
            palette,
            transforms: Vec::new(),
            outline: None,
            steps: Vec::new(),
        };
        let [r, g, b] = foreground.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
        let ink = ttf_parser::RgbaColor::new(r, g, b, 255);
        face.paint_color_glyph(id, palette, ink, &mut painter)
            .ok_or_else(|| refuse("is a malformed COLR glyph"))?;
        return Ok(Some(ColourGlyph::Steps(painter.steps)));
    }
    let units_per_em = f64::from(face.units_per_em());
    let picture = |kind| {
        Ok(Some(ColourGlyph::Picture(GlyphPicture {
            place: place_of(style, placed, face),
            units_per_em,
            kind,
        })))
    };
    if let Some(svg) = face.glyph_svg_image(id) {
        let half = units_per_em / 2.0;
        let advance = f64::from(face.glyph_hor_advance(id).unwrap_or(0)).max(units_per_em);
        return picture(PictureKind::Svg {
            document: svg.data.to_vec(),
            id: gl.glyph_id,
            palette: palette_of(face, palette).ok_or_else(|| {
                PixlError::invalid(
                    "palette",
                    format!("font {:?} has no CPAL palette {palette}", style.font),
                )
            })?,
            shown: [
                -half,
                -f64::from(face.ascender()) - half,
                advance + half,
                -f64::from(face.descender()) + half,
            ],
        });
    }
    let per_em = style.size_px.ceil().clamp(1.0, f32::from(u16::MAX)) as u16;
    let Some(image) = face.glyph_raster_image(id, per_em) else {
        return Ok(None);
    };
    let at = [f64::from(image.x), f64::from(image.y)];
    let per_em = f64::from(image.pixels_per_em.max(1));
    if image.format == RasterImageFormat::PNG {
        return picture(PictureKind::Png {
            data: image.data.to_vec(),
            at,
            per_em,
        });
    }
    // A strike without colour is a screen's stand-in for the outline.
    let in_colour = image.format == RasterImageFormat::BitmapPremulBgra32;
    if !in_colour && face.glyph_bounding_box(id).is_some() {
        return Ok(None);
    }
    let rgba = unpacked(&image, foreground).ok_or_else(|| refuse("is a malformed bitmap"))?;
    picture(PictureKind::Pixels {
        size: [u32::from(image.width), u32::from(image.height)],
        rgba,
        at,
        per_em,
    })
}

/// Every placed glyph of a laid text in its font's colours, in placed order.
/// COLR paints with CPAL `palette`, its 0xFFFF entries taking `foreground`
/// (sRGB straight); then an SVG glyph, then a bitmap of the strike nearest
/// the size; a glyph the font draws without colour is one fill in
/// `foreground`. Refused by `glyphs` (not laid out, a font missing, a
/// malformed glyph) and by `palette` (the font has no such palette, or its
/// CPAL table is cut short).
pub fn placed_colour(
    g: &GlyphsValue,
    fonts: &HashMap<String, Arc<FontData>>,
    palette: u16,
    foreground: [f32; 3],
    cancel: Cancel<'_>,
) -> Result<Vec<ColourGlyph>, PixlError> {
    let held = |g: &ColourGlyph| match g {
        ColourGlyph::Steps(steps) => steps
            .iter()
            .map(|s| match s {
                ColourStep::Fill { subpaths, .. } | ColourStep::Clip(subpaths) => knots(subpaths),
                ColourStep::Unclip
                | ColourStep::Layer(_)
                | ColourStep::Unlayer
                | ColourStep::Paint(_) => 0,
            })
            .sum(),
        ColourGlyph::Picture(_) => 0,
    };
    each_placed(g, fonts, cancel, |placed, face, gl, style| {
        if let Some(glyph) = colour_glyph(placed, face, gl, style, (palette, foreground))? {
            let n = held(&glyph);
            return Ok((glyph, n));
        }
        let build = contours_for(face, style, placed, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        let [r, g, b] = foreground;
        let glyph = ColourGlyph::Steps(vec![ColourStep::Fill {
            subpaths: outline_of(face, GlyphId(gl.glyph_id), build),
            rgba: [r, g, b, 1.0],
        }]);
        let n = held(&glyph);
        Ok((glyph, n))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: Affine = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

    fn grey_at(shape: GradientShape, extend: Extend, p: [f64; 2]) -> Option<f32> {
        let brush = Brush::Gradient {
            shape,
            back: NONE,
            extend,
            stops: vec![(0.0, [0.0, 0.0, 0.0, 1.0]), (1.0, [1.0; 4])],
        };
        brush.at(p).map(|c| c[0])
    }

    #[test]
    fn gradients_are_their_closed_forms() {
        let linear = GradientShape::Linear {
            from: [0.0, 0.0],
            along: [10.0, 0.0],
        };
        for (extend, want) in [
            (Extend::Pad, 1.0),
            (Extend::Repeat, 0.25),
            (Extend::Reflect, 0.75),
        ] {
            assert_eq!(grey_at(linear, extend, [2.5, 7.0]), Some(0.25));
            assert_eq!(grey_at(linear, extend, [12.5, 7.0]), Some(want));
        }
        let radial = GradientShape::Radial {
            from: ([0.0, 0.0], 0.0),
            to: ([0.0, 0.0], 10.0),
        };
        assert_eq!(grey_at(radial, Extend::Pad, [3.0, 4.0]), Some(0.5));
        let sweep = GradientShape::Sweep {
            centre: [0.0, 0.0],
            from: 0.0,
            to: 1.0,
        };
        assert_eq!(grey_at(sweep, Extend::Pad, [0.0, 5.0]), Some(0.25));
    }

    /// A table of one palette of two entries, stored blue, green, red, alpha.
    #[test]
    fn svg_variables_take_the_palette() {
        let of = |text: &str| with_palette(text, &[[1, 2, 3, 255], [4, 5, 6, 51]]);
        assert_eq!(
            of("fill:var(--color1, red);stroke:var( --color0 )"),
            "fill:rgba(4,5,6,0.2);stroke:rgba(1,2,3,1)"
        );
        assert_eq!(of("var(--color7,var(--x,rgb(1,2,3)))"), "rgb(1,2,3)");
        assert_eq!(of("var(--x)|var(--color0"), "inherit|var(--color0");
        // Unclosed ones are read once each, not to the end each time.
        let unclosed = "var(".repeat(1 << 20);
        assert_eq!(of(&unclosed), unclosed);
    }

    #[test]
    fn layers_meet_by_porter_and_duff() {
        let (red, half) = ([1.0, 0.0, 0.0, 1.0], [0.0, 0.5, 0.0, 0.5]);
        let of = |mode| Meeting::of(mode).meet(red, half, 1.0);
        assert_eq!(of(colr::CompositeMode::SourceOver), [0.5, 0.5, 0.0, 1.0]);
        assert_eq!(of(colr::CompositeMode::DestinationIn), [0.5, 0.0, 0.0, 0.5]);
        assert_eq!(of(colr::CompositeMode::SourceOut), [0.0; 4]);
        assert_eq!(of(colr::CompositeMode::Multiply), [0.5, 0.0, 0.0, 1.0]);
        let outside = Meeting::of(colr::CompositeMode::Clear).meet(red, half, 0.0);
        assert_eq!(outside, red);
    }
}
