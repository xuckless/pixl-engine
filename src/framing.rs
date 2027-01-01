//! Framing: how the picture is turned, straightened and cut — and the region
//! a host can ask for instead of the whole frame.
//!
//! Three steps, in a fixed order, each the caller's statement:
//!
//! 1. **Orientation**, straight after decoding: one of the eight EXIF
//!    orientations, applied exactly (a transpose and/or flips, no resampling).
//!    Everything after it — the grade, every mask, a region — sees the
//!    *oriented frame*, and normalised coordinates are fractions of it.
//! 2. **The grade**, over the whole oriented frame (see `color::grade`), or
//!    over a region's context rectangle of it.
//! 3. **Straighten and crop**, after the grade and before any resize: the
//!    graded frame is rotated by `rotate_degrees` about its centre onto a
//!    canvas of the same size, and `crop` — a rectangle of that canvas — is
//!    kept. A rotation is a resample, done in linear light with alpha
//!    premultiplied; a crop alone is exact. A crop reaching outside the
//!    rotated picture is refused: PIXL does not invent the corners.
//!
//! Masks and looks are defined on the oriented frame, not on the crop, so a
//! crop can change without moving a mask off its subject — which is how a
//! RAW converter behaves.
//!
//! A [`Region`] is the other way to ask for less than the frame: a rectangle
//! of the oriented frame, decoded and graded with a margin of context around
//! it and output alone. It is a preview tool — a 1:1 view — and its edges are
//! honest about it: spatial operations see the region and its margin, not
//! the frame (a denoiser measures the noise it is shown). Masks and
//! normalised coordinates still mean the whole frame: a mask is evaluated
//! over the region's window *of* the frame, in frame pixels, so a pointwise
//! grade gives every pixel of the region exactly the value the full render
//! gives it, and a mask's feather — which sees the region and its margin —
//! does too once the margin is at least the feather's reach.

use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::image::Image;
use crate::par;
use crate::request::Resampler;

/// The eight orientations EXIF names (tag 0x0112), as operations on the
/// decoded frame — what a viewer must do to the stored pixels to show them
/// upright. The EXIF value is in brackets.
///
/// `Normal` is the frame as decoded, wherever a request takes an
/// orientation (`Framing`, `analyze`, `segment`, the prompt and suggestion
/// calls). Three sources are decoded upright already,
/// and stating their tag here would turn them a second time:
/// - a HEIF, whose `irot`/`imir` the decoder applies;
/// - a JPEG XL whose codestream states an orientation, which libjxl applies;
/// - a RAW, which every call develops upright by the camera's orientation.
///
/// `probe`'s `orientation` says 1 for all three, with the file's own value in
/// `exif_orientation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Orientation {
    /// (1) Nothing.
    Normal,
    /// (2) Mirror left to right.
    FlipHorizontal,
    /// (3) Turn half a revolution.
    Rotate180,
    /// (4) Mirror top to bottom.
    FlipVertical,
    /// (5) Mirror across the top-left to bottom-right diagonal.
    Transpose,
    /// (6) Turn a quarter clockwise.
    Rotate90,
    /// (7) Mirror across the top-right to bottom-left diagonal.
    Transverse,
    /// (8) Turn a quarter anticlockwise.
    Rotate270,
}

impl Orientation {
    /// The orientation an EXIF value names, or `None` for anything outside
    /// 1–8 (including the 0 `probe` reports when there is no tag).
    pub fn from_exif(value: u16) -> Option<Orientation> {
        Some(match value {
            1 => Orientation::Normal,
            2 => Orientation::FlipHorizontal,
            3 => Orientation::Rotate180,
            4 => Orientation::FlipVertical,
            5 => Orientation::Transpose,
            6 => Orientation::Rotate90,
            7 => Orientation::Transverse,
            8 => Orientation::Rotate270,
            _ => return None,
        })
    }

    /// The EXIF value.
    pub fn exif(self) -> u16 {
        match self {
            Orientation::Normal => 1,
            Orientation::FlipHorizontal => 2,
            Orientation::Rotate180 => 3,
            Orientation::FlipVertical => 4,
            Orientation::Transpose => 5,
            Orientation::Rotate90 => 6,
            Orientation::Transverse => 7,
            Orientation::Rotate270 => 8,
        }
    }

    /// Whether the output's width is the input's height.
    pub fn swaps_axes(self) -> bool {
        matches!(
            self,
            Orientation::Transpose
                | Orientation::Rotate90
                | Orientation::Transverse
                | Orientation::Rotate270
        )
    }

    /// The source pixel an output pixel reads, for an input of `w × h`.
    #[inline]
    pub(crate) fn source_of(self, dx: usize, dy: usize, w: usize, h: usize) -> (usize, usize) {
        match self {
            Orientation::Normal => (dx, dy),
            Orientation::FlipHorizontal => (w - 1 - dx, dy),
            Orientation::Rotate180 => (w - 1 - dx, h - 1 - dy),
            Orientation::FlipVertical => (dx, h - 1 - dy),
            Orientation::Transpose => (dy, dx),
            Orientation::Rotate90 => (dy, h - 1 - dx),
            Orientation::Transverse => (w - 1 - dy, h - 1 - dx),
            Orientation::Rotate270 => (w - 1 - dy, dx),
        }
    }

    /// [`Orientation::source_of`] as an affine map, for a kernel: the source
    /// pixel is `origin + dx · across + dy · down`.
    pub(crate) fn affine(self, (w, h): (u32, u32)) -> [[i64; 2]; 3] {
        let at = |dx, dy, w: usize, h: usize| {
            let (x, y) = self.source_of(dx, dy, w, h);
            [x as i64, y as i64]
        };
        // The steps are the same on a frame of any size.
        let corner = at(0, 0, 2, 2);
        let step = |to: [i64; 2]| [to[0] - corner[0], to[1] - corner[1]];
        [
            at(0, 0, w as usize, h as usize),
            step(at(1, 0, 2, 2)),
            step(at(0, 1, 2, 2)),
        ]
    }

    /// The rectangle of a `w × h` frame that this orientation turns into
    /// `rect` of its output (held to the output's size; `None` when that
    /// leaves nothing).
    pub(crate) fn rect_before(self, rect: MaskBounds, (w, h): (u32, u32)) -> Option<MaskBounds> {
        let (ow, oh) = if self.swaps_axes() { (h, w) } else { (w, h) };
        let (x1, y1) = (
            rect.x.saturating_add(rect.width).min(ow),
            rect.y.saturating_add(rect.height).min(oh),
        );
        if rect.x >= x1 || rect.y >= y1 {
            return None;
        }
        let (w, h) = (w as usize, h as usize);
        let a = self.source_of(rect.x as usize, rect.y as usize, w, h);
        let b = self.source_of(x1 as usize - 1, y1 as usize - 1, w, h);
        let (sx, sy) = (a.0.min(b.0), a.1.min(b.1));
        Some(MaskBounds {
            x: sx as u32,
            y: sy as u32,
            width: (a.0.max(b.0) - sx + 1) as u32,
            height: (a.1.max(b.1) - sy + 1) as u32,
        })
    }
}

/// What happens where a geometric correction leaves pixels with no picture
/// behind them — the corners a barrel correction pulls in. No default: the
/// caller names it wherever such pixels can occur.
///
/// A pixel is *outside* when the picture point it shows (per colour channel,
/// at the pixel's centre) lies more than half a pixel outside the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Outside {
    /// Keep the largest rectangle with no outside pixel, at the frame's
    /// aspect and centred on it: the output shrinks, and the report gives
    /// the rectangle in pixels.
    Crop,
    /// Keep every pixel and make the outside ones transparent. Alpha is the
    /// picture's coverage, `clamp(½ − d, 0, 1)` for a point `d` pixels
    /// outside (negative inside), times the picture's own alpha; colour
    /// there repeats the edge. The pipeline must carry alpha — refused by
    /// `pixel.channels` otherwise.
    Transparent,
    /// Refuse the request if any pixel is outside, naming the field.
    Refuse,
}

/// A rectangle of the straightened canvas, as fractions of it: `(0, 0)` its
/// top-left corner, `(1, 1)` its bottom-right, the axes scaled independently
/// (the same convention a mask polygon uses). Pixel edges are
/// `round(x × width)` and so on, and the report prints them.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CropRect {
    /// The left edge, `0.0..1.0` of the canvas width; refused by `framing.crop`.
    pub x: f32,
    /// The top edge, `0.0..1.0` of the canvas height.
    pub y: f32,
    /// The width as a fraction of the canvas, above 0; `x + width` at most 1.
    pub width: f32,
    /// The height as a fraction of the canvas, above 0; `y + height` at most 1.
    pub height: f32,
}

/// How the picture is framed. See the module documentation for the order.
///
/// # The geometry, exactly
///
/// Coordinates are continuous, in pixels of the **frame** framing receives
/// (the oriented frame, after any lens correction; `W × H`): `(0, 0)` is the
/// top-left corner of the first pixel, `x` runs right and `y` down, and pixel
/// `(i, j)` covers `[i, i + 1) × [j, j + 1)` with its centre at
/// `(i + ½, j + ½)`.
///
/// * The picture is first **transformed** by `transform` (see
///   [`Transform`]: a homography `H`, the perspective an Upright correction
///   is), then turned by `θ = rotate_degrees` about the canvas centre
///   `c = (W/2, H/2)`, positive **clockwise as seen on screen** (with `y`
///   down, a point to the right of the centre moves down). The **canvas**
///   this lands on is `W × H`: a picture point `p` lands at
///   `c + R(θ)(H(p) − c)`, `R(θ) = [[cos θ, −sin θ], [sin θ, cos θ]]`.
/// * `crop` becomes pixels of the canvas: `x0 = round(x × W)`,
///   `x1 = round((x + width) × W)`, `y0`/`y1` likewise with `H`; the output
///   is `(x1 − x0) × (y1 − y0)` and `FramingReport::crop` prints it (under
///   `Outside::Crop`, the rectangle kept inside it).
/// * Output pixel `(i, j)` is the canvas point `q = (x0 + i + ½, y0 + j + ½)`,
///   which shows the picture point `p = H⁻¹(c + R(−θ)(q − c))` — one map, so
///   a transform and a straighten resample once. That point is sampled with
///   `rotate_resampler`, the kernel centred on `p − (½, ½)` in pixel
///   indices: `Nearest` takes the pixel containing `p`; `Bilinear`,
///   `CatmullRom` (Keys, `a = −½`) and `Lanczos3` weigh 2, 4 or 6 taps per
///   axis at their exact distances, the two axes' weights multiplied and each
///   axis's normalised to sum to 1; a tap past the picture's edge reads the
///   edge pixel. Where the map shrinks the picture (the far side of a
///   keystone) the kernel is stretched by the local minification (see
///   `crate::warp`); a rotation alone never is. Colour is premultiplied by
///   alpha for this, in linear light.
/// * **Pixels with no picture behind them** — a canvas point that maps back
///   more than half a pixel outside `[0, W] × [0, H]`, or behind the camera
///   past a transform's horizon — are what `outside` decides. A rectangle's
///   corners decide it (the map takes straight lines to straight lines, so
///   the set of points with picture behind them is convex).
///   [`Framing::check_fits`] is that test, and a host can call it before
///   asking; [`framing_crop`] gives the rectangle that is kept.
///
/// With no rotation and an identity (or no) transform nothing is resampled:
/// the crop keeps exactly the pixels it covers, on the integer path as on
/// the float one.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Framing {
    /// Applied first, exactly. A host that wants a file shown upright passes
    /// the orientation `probe` reported, composed with any quarter turns and
    /// flips of its own. With `framing` present the output's EXIF orientation
    /// tag, if it has one, is rewritten to 1 (in place, nothing else in the
    /// block changes) because the pixels now are what they say; the report
    /// says when that happened. A developed RAW is already upright.
    pub orientation: Orientation,
    /// `-45.0..=45.0` degrees, positive turning the picture clockwise, about
    /// the centre of the frame. `0.0` is no rotation and no resample.
    pub rotate_degrees: f32,
    /// The kernel a rotation or transform resamples with; ignored when
    /// neither resamples. `Resampler::Ai` is refused.
    pub rotate_resampler: Resampler,
    /// The rectangle kept. Under `Outside::Refuse` a rotation needs one — a
    /// rotated frame has corners with no picture in them, and the crop must
    /// stay clear of them. `None` keeps the whole frame (or, under `Crop`,
    /// the largest clean rectangle of it).
    pub crop: Option<CropRect>,
    /// A perspective correction (an Upright), applied before the rotation in
    /// the same resample. `None` (or the identity) is none.
    pub transform: Option<Transform>,
    /// What happens to canvas pixels with no picture behind them. Required
    /// exactly when the framing rotates or transforms; refused otherwise.
    /// `Crop` keeps the largest rectangle inside `crop` (or the frame) at its
    /// aspect and centre that has none; `Transparent` keeps `crop` and makes
    /// them transparent; `Refuse` refuses a `crop` that reaches them.
    pub outside: Option<Outside>,
}

/// A perspective correction: the picture re-seen by a virtual camera turned
/// about its optical centre, then stretched, scaled and moved. Every number
/// is the caller's; `suggest_upright` and `upright_from_lines` suggest them.
///
/// With `c = (W/2, H/2)` and `f = focal × √(W² + H²)` pixels, a picture
/// point `p` is the ray `d = (p − c, f)`; the camera turns it to
///
/// ```text
/// d' = R_z(rotate) · R_x(vertical) · R_y(horizontal) · d
/// R_x(α) = [[1, 0, 0], [0, cos α, −sin α], [0, sin α, cos α]]
/// R_y(β) = [[cos β, 0, sin β], [0, 1, 0], [−sin β, 0, cos β]]
/// R_z(γ) = [[cos γ, −sin γ, 0], [sin γ, cos γ, 0], [0, 0, 1]]
/// ```
///
/// which lands at `p' = c + f (d'x, d'y) / d'z`, and then
///
/// ```text
/// p'' = c + (s · 2^(a/2) (p'x − cx), s · 2^(−a/2) (p'y − cy)) + (ox W, oy H)
/// ```
///
/// with `s = scale`, `a = aspect`, `(ox, oy) = offset`. That is one
/// homography, inverted at plan time. What each angle does, in degrees:
/// `vertical > 0` spreads the top of the picture and pinches the bottom (what
/// straightens a building shot looking up); `horizontal > 0` spreads the right
/// side; `rotate > 0` turns the picture clockwise on screen, as
/// `rotate_degrees` does. `focal` is the lens's focal length as a fraction of
/// the frame's diagonal — a 35 mm-equivalent focal length over 43.27 mm; it
/// sets how strongly the angles bend the picture. The identity is all angles
/// 0, `aspect` 0, `scale` 1, `offset` (0, 0).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Transform {
    /// Pitch, `-80.0..=80.0` degrees.
    pub vertical: f32,
    /// Yaw, `-80.0..=80.0` degrees.
    pub horizontal: f32,
    /// Roll, `-45.0..=45.0` degrees.
    pub rotate: f32,
    /// `0.05..=20.0`, a fraction of the frame's diagonal.
    pub focal: f32,
    /// `-1.0..=1.0`: the width is multiplied by `2^(aspect/2)` and the height
    /// divided by it.
    pub aspect: f32,
    /// `0.1..=10.0`, about the centre.
    pub scale: f32,
    /// `-1.0..=1.0` each, fractions of the frame's width and height,
    /// positive right and down.
    pub offset: crate::color::mask::Point,
}

impl Transform {
    /// The transform that moves nothing.
    pub const IDENTITY: Transform = Transform {
        vertical: 0.0,
        horizontal: 0.0,
        rotate: 0.0,
        focal: 1.0,
        aspect: 0.0,
        scale: 1.0,
        offset: crate::color::mask::Point { x: 0.0, y: 0.0 },
    };

    /// Whether it moves nothing (`focal` then does not matter).
    pub fn is_identity(&self) -> bool {
        self.vertical == 0.0
            && self.horizontal == 0.0
            && self.rotate == 0.0
            && self.aspect == 0.0
            && self.scale == 1.0
            && self.offset.x == 0.0
            && self.offset.y == 0.0
    }

    fn validate(&self, field: &str) -> Result<(), PixlError> {
        for (name, v, lo, hi) in [
            ("vertical", self.vertical, -80.0, 80.0),
            ("horizontal", self.horizontal, -80.0, 80.0),
            ("rotate", self.rotate, -45.0, 45.0),
            ("focal", self.focal, 0.05, 20.0),
            ("aspect", self.aspect, -1.0, 1.0),
            ("scale", self.scale, 0.1, 10.0),
            ("offset.x", self.offset.x, -1.0, 1.0),
            ("offset.y", self.offset.y, -1.0, 1.0),
        ] {
            if !v.is_finite() || !(lo..=hi).contains(&v) {
                return Err(PixlError::invalid(
                    &format!("{field}.{name}"),
                    format!("must be {lo}–{hi}, got {v}"),
                ));
            }
        }
        Ok(())
    }

    /// The homography picture → canvas on a `w × h` frame (row-major, acting
    /// on `(x, y, 1)`).
    pub(crate) fn homography(&self, w: u32, h: u32) -> [[f64; 3]; 3] {
        let (w, h) = (w as f64, h as f64);
        let (cx, cy) = (w / 2.0, h / 2.0);
        let f = self.focal as f64 * w.hypot(h);
        let (a, b, g) = (
            (self.vertical as f64).to_radians(),
            (self.horizontal as f64).to_radians(),
            (self.rotate as f64).to_radians(),
        );
        let rx = [
            [1.0, 0.0, 0.0],
            [0.0, a.cos(), -a.sin()],
            [0.0, a.sin(), a.cos()],
        ];
        let ry = [
            [b.cos(), 0.0, b.sin()],
            [0.0, 1.0, 0.0],
            [-b.sin(), 0.0, b.cos()],
        ];
        let rz = [
            [g.cos(), -g.sin(), 0.0],
            [g.sin(), g.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ];
        let r = mul3(&rz, &mul3(&rx, &ry));
        let k = [[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]];
        let k_inv = [
            [1.0 / f, 0.0, -cx / f],
            [0.0, 1.0 / f, -cy / f],
            [0.0, 0.0, 1.0],
        ];
        let s = self.scale as f64;
        let stretch = 2f64.powf(self.aspect as f64 / 2.0);
        let (sx, sy) = (s * stretch, s / stretch);
        let (ox, oy) = (self.offset.x as f64 * w, self.offset.y as f64 * h);
        let affine = [
            [sx, 0.0, cx - sx * cx + ox],
            [0.0, sy, cy - sy * cy + oy],
            [0.0, 0.0, 1.0],
        ];
        mul3(&affine, &mul3(&k, &mul3(&r, &k_inv)))
    }
}

/// `a · b` for 3 × 3 matrices.
pub(crate) fn mul3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0f64; 3]; 3];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

/// The inverse of a 3 × 3 matrix, `None` when it has none.
pub(crate) fn invert3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if !det.is_finite() || det.abs() < 1e-300 {
        return None;
    }
    Some([
        [
            (e * i - f * h) / det,
            (c * h - b * i) / det,
            (b * f - c * e) / det,
        ],
        [
            (f * g - d * i) / det,
            (a * i - c * g) / det,
            (c * d - a * f) / det,
        ],
        [
            (d * h - e * g) / det,
            (b * g - a * h) / det,
            (a * e - b * d) / det,
        ],
    ])
}

/// A rectangle of the oriented frame, in its pixels, to output instead of the
/// whole picture: a preview of that part at 1:1 (or resized). `margin` more
/// pixels on every side the frame has are decoded and graded as context and
/// then discarded.
///
/// **The margin is the caller's context, and spatial work sees exactly the
/// region and its margin.** A mask's feather, a qualifier's blur, sharpening
/// and noise reduction read neighbours; inside a region the neighbours are
/// the ones in the context rectangle and no others. Where the context stops
/// short of the frame's edge a feather averages the taps it has (the frame's
/// own edges keep the feather's `FeatherEdge`). A margin of at least an
/// operation's reach — three times a feather's pixel radius, three times a
/// qualifier's `blur_radius` — gives the output rectangle exactly the pixels
/// the full render has, because the feather sums exactly. An operation that
/// *measures* what it is shown (noise reduction's noise estimate) can differ
/// at any margin. Pointwise work needs no margin at all.
///
/// **The engine states the reach** (Pass 129): `RegionReport::reach` is how
/// far the request's grade and masks read past a pixel, and
/// [`region_reach`] says the same from the request before it renders. A
/// margin below it is not refused; `RegionReport::short_by` says by how
/// much it fell short. Retouching, a lens, framing's warp and the model
/// chain need no margin: each decodes what it reads itself. Output
/// sharpening is refused in a region. The SDR rendition's look (`sdr.grade`)
/// needs no margin either (Pass 131): the engine renders the look's reach
/// (`Reach::sdr_edge`) of the output around the region itself, and the look
/// reads it.
///
/// Mask reports speak in frame pixels (`MaskReport::bounds`, `ran_over`);
/// their coverage fractions are of the context rectangle that was evaluated.
///
/// **On a framed photo** (a straighten, a transform or a crop) the rectangle
/// is of the **framed output** — the kept crop's own pixels, before any
/// resize — which is what a host's 1:1 view shows. Framing's warp reads some
/// part of the frame for it (`FramingPlan::source_rect`, every tap of every
/// output pixel), and `margin` is context in frame pixels around that part:
/// the grade, masks and every spatial operation work in frame coordinates
/// as before, and the warp is the full render's, so the region is the full
/// framed render cut, byte for byte, for every kernel and `Outside` mode.
/// `RegionReport::output` is then in the framed output's pixels, `context`
/// in the frame's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Region {
    /// Left edge in pixels of the output (the framed output on a framed photo).
    pub x: u32,
    /// Top edge in the same pixels as `x`.
    pub y: u32,
    /// Width in pixels, at least 1; 0 is refused by `region`.
    pub width: u32,
    /// Height in pixels, at least 1; 0 is refused by `region`.
    pub height: u32,
    /// Context rendered around the rectangle, in frame pixels; 0 is allowed.
    pub margin: u32,
}

/// What framing did, in pixels.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FramingReport {
    pub orientation: Orientation,
    pub rotate_degrees: f32,
    /// The perspective correction applied, when one was.
    pub transform: Option<Transform>,
    /// The rectangle kept, in pixels of the canvas (which is the size of the
    /// frame framing received): the stated crop, or under `Outside::Crop`
    /// the rectangle kept inside it.
    pub crop: MaskBounds,
    /// Whether the output's EXIF orientation tag was rewritten to 1.
    pub exif_orientation_reset: bool,
    pub outside: Option<Outside>,
    /// Output pixels with no picture behind them (made transparent under
    /// `Outside::Transparent`; 0 otherwise).
    pub outside_pixels: u64,
    /// The largest local minification of the map, which widens its kernel
    /// (1 for a rotation alone, or no resample).
    pub max_minification: f32,
}

/// Where a working buffer sits in the frame the request describes. The grade
/// is planned for the frame — normalised coordinates, feathers and grain are
/// fractions of it — and run over the buffer; a region render (or a masked
/// group cropped to its support) runs over a window of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub frame_width: u32,
    pub frame_height: u32,
    /// The buffer's top-left corner in the frame.
    pub x: u32,
    pub y: u32,
    /// The buffer's size.
    pub width: u32,
    pub height: u32,
}

impl Window {
    /// The whole frame.
    pub fn full(width: u32, height: u32) -> Window {
        Window {
            frame_width: width,
            frame_height: height,
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    pub fn is_full(&self) -> bool {
        self.x == 0
            && self.y == 0
            && self.width == self.frame_width
            && self.height == self.frame_height
    }

    /// A rectangle of this window's buffer, as a window of the same frame.
    pub fn sub(&self, rect: MaskBounds) -> Window {
        Window {
            frame_width: self.frame_width,
            frame_height: self.frame_height,
            x: self.x + rect.x,
            y: self.y + rect.y,
            width: rect.width,
            height: rect.height,
        }
    }

    /// The frame's shorter side, in pixels: what a normalised radius is a
    /// fraction of.
    pub fn shorter_side(&self) -> u32 {
        self.frame_width.min(self.frame_height)
    }
}

impl Framing {
    /// Everything that can be checked without the frame's size.
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        let r = self.rotate_degrees;
        if !r.is_finite() || !(-45.0..=45.0).contains(&r) {
            return Err(PixlError::invalid(
                "framing.rotate_degrees",
                format!("must be -45–45, got {r}"),
            ));
        }
        if let Some(t) = &self.transform {
            t.validate("framing.transform")?;
        }
        let moves = self.moves();
        match (moves, self.outside) {
            (true, None) => {
                return Err(PixlError::invalid(
                    "framing.outside",
                    "a rotation or transform leaves canvas pixels with no picture behind them — name Outside::Crop, Transparent or Refuse",
                ));
            }
            (false, Some(_)) => {
                return Err(PixlError::invalid(
                    "framing.outside",
                    "nothing is rotated or transformed, so no pixel is without a picture — set it to None",
                ));
            }
            _ => {}
        }
        if moves && self.rotate_resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                "framing.rotate_resampler",
                "a rotation resamples with a kernel — name Nearest, Bilinear, CatmullRom or Lanczos3",
            ));
        }
        if r != 0.0 && self.crop.is_none() && self.outside == Some(Outside::Refuse) {
            return Err(PixlError::invalid(
                "framing.crop",
                "a rotated frame has corners with no picture in them — state a crop that stays inside the rotated picture, or name Outside::Crop",
            ));
        }
        if let Some(c) = &self.crop {
            for (name, v) in [
                ("x", c.x),
                ("y", c.y),
                ("width", c.width),
                ("height", c.height),
            ] {
                if !v.is_finite() {
                    return Err(PixlError::invalid(
                        &format!("framing.crop.{name}"),
                        format!("must be finite, got {v}"),
                    ));
                }
            }
            if c.x < 0.0 || c.y < 0.0 {
                return Err(PixlError::invalid(
                    "framing.crop",
                    format!("must start inside the frame, got x {} y {}", c.x, c.y),
                ));
            }
            if c.width <= 0.0 || c.height <= 0.0 {
                return Err(PixlError::invalid(
                    "framing.crop",
                    format!("must have a size, got {} × {}", c.width, c.height),
                ));
            }
            // A hair of tolerance: a host computing `1 - x` in f32 lands a
            // ulp over, and that is not a crop outside the frame.
            if c.x + c.width > 1.0 + 1e-6 || c.y + c.height > 1.0 + 1e-6 {
                return Err(PixlError::invalid(
                    "framing.crop",
                    format!(
                        "must end inside the frame, got right {} bottom {}",
                        c.x + c.width,
                        c.y + c.height
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Whether the picture is rotated or transformed (and so needs
    /// `outside`), identity transform or not.
    pub(crate) fn moves(&self) -> bool {
        self.rotate_degrees != 0.0 || self.transform.is_some()
    }

    /// The crop in pixels of a `w × h` canvas, never empty. `None` crop is the
    /// whole canvas.
    pub(crate) fn crop_pixels(&self, w: u32, h: u32) -> Result<MaskBounds, PixlError> {
        let Some(c) = self.crop else {
            return Ok(MaskBounds {
                x: 0,
                y: 0,
                width: w,
                height: h,
            });
        };
        let x0 = ((c.x * w as f32).round() as u32).min(w);
        let y0 = ((c.y * h as f32).round() as u32).min(h);
        let x1 = (((c.x + c.width) * w as f32).round() as u32).min(w);
        let y1 = (((c.y + c.height) * h as f32).round() as u32).min(h);
        if x1 <= x0 || y1 <= y0 {
            return Err(PixlError::invalid(
                "framing.crop",
                format!("is less than a pixel of a {w}x{h} frame"),
            ));
        }
        Ok(MaskBounds {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        })
    }

    /// Whether this framing fits a frame of `w × h`: the crop is at least a
    /// pixel, and — when the picture is turned or transformed — every corner
    /// of the rectangle kept maps back inside the picture, to within half a
    /// pixel, in front of a transform's horizon (see the geometry on
    /// [`Framing`]). Refuses by name, `framing.crop` (saying which corner is
    /// out and by how much), `framing.transform` or `framing.outside`.
    /// `convert` calls this before any pixel work; a host can call it while
    /// the user drags.
    pub fn check_fits(&self, w: u32, h: u32) -> Result<(), PixlError> {
        FramingPlan::new(self, (w, h), 1).map(|_| ())
    }
}

/// The rectangle a framing keeps on a `width × height` frame, in pixels of
/// its canvas: the stated crop, or under `Outside::Crop` the largest
/// rectangle inside it with a picture behind every pixel. Pure: reads
/// nothing. A host's "constrain crop", and the size its output will have.
pub fn framing_crop(framing: Framing, width: u32, height: u32) -> Result<MaskBounds, PixlError> {
    if width == 0 || height == 0 {
        return Err(PixlError::invalid(
            "width",
            format!("the frame must have a size, got {width}x{height}"),
        ));
    }
    Ok(FramingPlan::new(&framing, (width, height), 1)?.crop)
}

/// The turn `θ` about the centre of a `w × h` canvas, and its inverse.
pub(crate) struct Rotation {
    pub(crate) cos: f64,
    pub(crate) sin: f64,
    pub(crate) cx: f64,
    pub(crate) cy: f64,
}

impl Rotation {
    fn new(degrees: f32, w: u32, h: u32) -> Rotation {
        let t = (degrees as f64).to_radians();
        Rotation {
            cos: t.cos(),
            sin: t.sin(),
            cx: w as f64 / 2.0,
            cy: h as f64 / 2.0,
        }
    }

    /// The picture point a canvas point shows: `c + R(−θ)(q − c)`.
    #[inline]
    fn source_of(&self, x: f64, y: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.cx, y - self.cy);
        (
            self.cx + dx * self.cos + dy * self.sin,
            self.cy - dx * self.sin + dy * self.cos,
        )
    }
}

/// Canvas → picture: the rotation's inverse, then the transform's.
pub(crate) struct FrameMap {
    pub(crate) rotation: Option<Rotation>,
    /// `H⁻¹`, canvas → picture.
    pub(crate) inverse: Option<[[f64; 3]; 3]>,
}

impl FrameMap {
    /// The picture point canvas point `q` shows, or `None` behind a
    /// transform's horizon.
    #[inline]
    fn source_of(&self, (x, y): (f64, f64)) -> Option<(f64, f64)> {
        let (x, y) = match &self.rotation {
            Some(r) => r.source_of(x, y),
            None => (x, y),
        };
        match &self.inverse {
            None => Some((x, y)),
            Some(m) => {
                let w = m[2][0] * x + m[2][1] * y + m[2][2];
                if w <= 1e-12 {
                    return None;
                }
                Some((
                    (m[0][0] * x + m[0][1] * y + m[0][2]) / w,
                    (m[1][0] * x + m[1][1] * y + m[1][2]) / w,
                ))
            }
        }
    }

    /// The local minification along each source axis, `‖∇p_x‖` and
    /// `‖∇p_y‖`, by central differences half a pixel either side — exactly
    /// 1 for a rotation alone, which is never widened. A neighbour behind
    /// the horizon has no picture point: the derivative there is
    /// unbounded (the homography's denominator vanishes), so the scale is
    /// infinite — the plan then refuses past its cap and the warp's own
    /// widening cap takes over, instead of a canvas point substituted for
    /// the missing one inventing a finite derivative either way.
    #[inline]
    fn scale_at(&self, (x, y): (f64, f64)) -> (f64, f64) {
        if self.inverse.is_none() {
            return (1.0, 1.0);
        }
        const H: f64 = 0.5;
        let (xp, xm, yp, ym) = (
            self.source_of((x + H, y)),
            self.source_of((x - H, y)),
            self.source_of((x, y + H)),
            self.source_of((x, y - H)),
        );
        let (Some(xp), Some(xm), Some(yp), Some(ym)) = (xp, xm, yp, ym) else {
            return (f64::INFINITY, f64::INFINITY);
        };
        let d = 2.0 * H;
        (
            ((xp.0 - xm.0) / d).hypot((yp.0 - ym.0) / d),
            ((xp.1 - xm.1) / d).hypot((yp.1 - ym.1) / d),
        )
    }
}

/// How far a point lies outside a `w × h` picture, in pixels (negative
/// inside).
#[inline]
fn outside_by((x, y): (f64, f64), (w, h): (u32, u32)) -> f64 {
    (-x).max(x - w as f64).max(-y).max(y - h as f64)
}

/// A framing planned for a frame: the map, the rectangle kept, what is
/// outside, and the report. Built once, before any pixel moves.
pub(crate) struct FramingPlan {
    orientation: Orientation,
    rotate_degrees: f32,
    transform: Option<Transform>,
    /// `None` when nothing resamples.
    pub(crate) map: Option<FrameMap>,
    crop: MaskBounds,
    crops: bool,
    pub(crate) outside: Option<Outside>,
    pub(crate) resampler: Resampler,
    pub(crate) canvas: (u32, u32),
    outside_pixels: u64,
    max_minification: f64,
}

/// The grid the map's derivatives are checked on: every 4th pixel, and every
/// pixel of the rectangle's edge.
const GRID: u32 = 4;

impl FramingPlan {
    /// Plan `framing` for a `w × h` frame. Every refusal that needs the
    /// frame happens here, by name.
    pub(crate) fn new(
        framing: &Framing,
        (w, h): (u32, u32),
        threads: usize,
    ) -> Result<FramingPlan, PixlError> {
        framing.validate()?;
        let stated = framing.crop_pixels(w, h)?;
        let transform = framing.transform.filter(|t| !t.is_identity());
        let rotation =
            (framing.rotate_degrees != 0.0).then(|| Rotation::new(framing.rotate_degrees, w, h));
        let inverse = match &transform {
            Some(t) => Some(invert3(&t.homography(w, h)).ok_or_else(|| {
                PixlError::invalid("framing.transform", "the transform has no inverse")
            })?),
            None => None,
        };
        let map =
            (rotation.is_some() || inverse.is_some()).then_some(FrameMap { rotation, inverse });
        let mut plan = FramingPlan {
            orientation: framing.orientation,
            rotate_degrees: framing.rotate_degrees,
            transform,
            map: None,
            crop: stated,
            crops: framing.crop.is_some(),
            outside: framing.outside,
            resampler: framing.rotate_resampler,
            canvas: (w, h),
            outside_pixels: 0,
            max_minification: 1.0,
        };
        let Some(map) = map else {
            return Ok(plan);
        };
        match framing.outside {
            Some(Outside::Crop) if fits(&map, (w, h), stated).is_err() => {
                plan.crop = largest_fitting(&map, (w, h), stated)?;
                plan.crops = true;
            }
            Some(Outside::Transparent) => {
                plan.outside_pixels = count_outside(&map, (w, h), stated, threads);
            }
            _ => fits(&map, (w, h), stated)?,
        }
        plan.max_minification = max_minification(&map, plan.crop, threads);
        if plan.max_minification > crate::warp::MAX_MINIFICATION {
            return Err(PixlError::invalid(
                "framing.transform",
                format!(
                    "shrinks the picture {:.2}× somewhere, and the sampler widens its kernel at most {}× — reduce the angles or raise focal",
                    plan.max_minification,
                    crate::warp::MAX_MINIFICATION
                ),
            ));
        }
        plan.map = Some(map);
        Ok(plan)
    }

    /// The rectangle kept, in canvas pixels.
    pub(crate) fn crop(&self) -> MaskBounds {
        self.crop
    }

    /// Whether this plan makes pixels transparent, and so needs alpha.
    pub(crate) fn needs_alpha(&self) -> bool {
        self.map.is_some() && self.outside == Some(Outside::Transparent)
    }

    pub(crate) fn report(&self, exif_orientation_reset: bool) -> FramingReport {
        FramingReport {
            orientation: self.orientation,
            rotate_degrees: self.rotate_degrees,
            transform: self.transform,
            crop: self.crop,
            exif_orientation_reset,
            outside: self.outside,
            outside_pixels: self.outside_pixels,
            max_minification: self.max_minification as f32,
        }
    }

    /// The rectangle of the canvas the warp of `out` (canvas pixels) reads:
    /// every tap of every output pixel, clamped to the canvas, as
    /// [`crate::lens::LensPlan::source_rect`] finds the lens's. Without a
    /// warp (a crop alone), `out` itself.
    pub(crate) fn source_rect(&self, out: MaskBounds, threads: usize) -> MaskBounds {
        let Some(map) = &self.map else {
            return out;
        };
        let canvas = self.canvas;
        let kernel = self.resampler;
        // The point `apply` samples behind the horizon.
        let (cx, cy) = (canvas.0 as f64 / 2.0, canvas.1 as f64 / 2.0);
        let spans = par::map_ranges(out.height as usize, threads, |first, count| {
            let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
            for j in first..first + count {
                for i in 0..out.width {
                    let q = ((out.x + i) as f64 + 0.5, (out.y + j as u32) as f64 + 0.5);
                    let p = map.source_of(q).unwrap_or((cx, cy));
                    let scale = map.scale_at(q);
                    let (lx, hx) = crate::warp::tap_span(p.0, kernel, scale.0, canvas.0);
                    let (ly, hy) = crate::warp::tap_span(p.1, kernel, scale.1, canvas.1);
                    x0 = x0.min(lx);
                    x1 = x1.max(hx);
                    y0 = y0.min(ly);
                    y1 = y1.max(hy);
                }
            }
            (x0, y0, x1, y1)
        });
        let (x0, y0, x1, y1) = spans.into_iter().fold(
            (u32::MAX, u32::MAX, 0, 0),
            |(a, b, c, d), (x0, y0, x1, y1)| (a.min(x0), b.min(y0), c.max(x1), d.max(y1)),
        );
        if x0 > x1 || y0 > y1 {
            return out;
        }
        MaskBounds {
            x: x0,
            y: y0,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
        }
    }

    /// Straighten, transform and crop `ch` interleaved colour channels and
    /// their straight alpha, in linear light: one warp (or an exact cut when
    /// nothing resamples). The buffer is `w × h`: the whole canvas, or with
    /// `region` the part of it the region's warp reads (`region.source`).
    /// Returns the kept rectangle's colour and alpha — the whole crop, or the
    /// region's part of it — and its size.
    pub(crate) fn apply(
        &self,
        mut colour: Vec<f32>,
        alpha: Option<Vec<f32>>,
        ch: usize,
        (w, h): (u32, u32),
        region: Option<&FramedRegion>,
        threads: usize,
    ) -> Result<crate::lens::Corrected, PixlError> {
        let (src, rect) = match region {
            Some(r) => (r.source, r.out),
            None => (
                MaskBounds {
                    x: 0,
                    y: 0,
                    width: self.canvas.0,
                    height: self.canvas.1,
                },
                self.crop,
            ),
        };
        if (w, h) != (src.width, src.height) || colour.len() != w as usize * h as usize * ch {
            return Err(PixlError::grade(
                "framing",
                format!(
                    "planned for {}x{} of a {}x{} canvas, handed {w}x{h} with {} samples of {ch} channel(s)",
                    src.width,
                    src.height,
                    self.canvas.0,
                    self.canvas.1,
                    colour.len()
                ),
            ));
        }
        let Some(map) = &self.map else {
            // The kept rectangle, in the buffer's own pixels.
            let rect = MaskBounds {
                x: rect.x - src.x,
                y: rect.y - src.y,
                ..rect
            };
            if rect.x == 0 && rect.y == 0 && rect.width == w && rect.height == h {
                return Ok((colour, alpha, w, h));
            }
            return Ok((
                crop_f32(&colour, ch, w, rect),
                alpha.map(|a| crop_f32(&a, 1, w, rect)),
                rect.width,
                rect.height,
            ));
        };
        if let Some(a) = &alpha {
            crate::resize::premultiply(&mut colour, a, ch as u8, threads);
        }
        let (cx, cy) = (self.canvas.0 as f64 / 2.0, self.canvas.1 as f64 / 2.0);
        let (out, mut out_alpha) = crate::warp::warp(
            &crate::warp::WarpSource {
                colour: &colour,
                alpha: alpha.as_deref(),
                ch,
                rect: src,
                canvas: self.canvas,
            },
            (rect.width, rect.height),
            self.resampler,
            &crate::par::Threads::Scoped(threads as u32),
            || {
                |i, j| {
                    let q = ((rect.x + i) as f64 + 0.5, (rect.y + j) as f64 + 0.5);
                    crate::warp::Sample {
                        at: [map.source_of(q).unwrap_or((cx, cy)); 3],
                        scale: [map.scale_at(q); 3],
                    }
                }
            },
        );
        drop(colour);
        if self.outside == Some(Outside::Transparent) {
            let Some(a) = out_alpha.as_mut() else {
                return Err(PixlError::grade(
                    "framing",
                    "Outside::Transparent reached the warp without an alpha channel",
                ));
            };
            let canvas = self.canvas;
            par::for_each_run(a, 1, threads, |first, run| {
                for (k, v) in run.iter_mut().enumerate() {
                    let idx = first + k;
                    let q = (
                        (rect.x + (idx % rect.width as usize) as u32) as f64 + 0.5,
                        (rect.y + (idx / rect.width as usize) as u32) as f64 + 0.5,
                    );
                    let cover = match map.source_of(q) {
                        Some(p) => (0.5 - outside_by(p, canvas)).clamp(0.0, 1.0),
                        None => 0.0,
                    };
                    *v *= cover as f32;
                }
            });
        }
        Ok((out, out_alpha, rect.width, rect.height))
    }
}

/// Where a region of the framed output is warped from and to, in the canvas's
/// pixels: `out` the region's rectangle of the kept crop, `source` every
/// pixel its warp reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FramedRegion {
    pub source: MaskBounds,
    pub out: MaskBounds,
}

/// Refuse a rectangle (canvas pixels) any of whose pixel centres maps back
/// more than half a pixel outside the picture, or behind the horizon — the
/// extreme centres decide it, since the points with a picture behind them
/// form a convex set. The centres, not the pixel-area corners: "outside"
/// is defined at the centre ([`Outside`]), and `count_outside` and the
/// `Transparent` application both count centres, so the three modes must
/// agree on one geometry.
fn fits(map: &FrameMap, (w, h): (u32, u32), rect: MaskBounds) -> Result<(), PixlError> {
    let (x0, y0) = (rect.x as f64 + 0.5, rect.y as f64 + 0.5);
    let (x1, y1) = (x0 + rect.width as f64 - 1.0, y0 + rect.height as f64 - 1.0);
    for (name, cx, cy) in [
        ("top-left", x0, y0),
        ("top-right", x1, y0),
        ("bottom-right", x1, y1),
        ("bottom-left", x0, y1),
    ] {
        let Some(p) = map.source_of((cx, cy)) else {
            return Err(PixlError::invalid(
                "framing.transform",
                format!(
                    "the crop's {name} corner ({cx}, {cy}) lies past the transform's horizon, where nothing of the picture can be — reduce the angles, raise focal or pull the crop in"
                ),
            ));
        };
        let out = outside_by(p, (w, h));
        if out > 0.5 {
            let how = if map.inverse.is_some() {
                "transformed and turned".to_string()
            } else {
                format!(
                    "turned {}°",
                    map.rotation
                        .as_ref()
                        .map_or(0.0, |r| r.sin.atan2(r.cos).to_degrees() as f32)
                )
            };
            return Err(PixlError::invalid(
                "framing.crop",
                format!(
                    "its {name} corner ({cx}, {cy}) lies {out:.1} px outside the {w}x{h} picture {how} — pull the crop in until every corner is on the picture, or name Outside::Crop"
                ),
            ));
        }
    }
    Ok(())
}

/// The largest rectangle inside `stated`, at its aspect and about its
/// centre, that fits: bisection on the scale `t` of `stated` about its
/// centre, the edges rounded to pixels (so the rectangles grow with `t`, and
/// fitting is monotone in it).
fn largest_fitting(
    map: &FrameMap,
    (w, h): (u32, u32),
    stated: MaskBounds,
) -> Result<MaskBounds, PixlError> {
    let cx = stated.x as f64 + stated.width as f64 / 2.0;
    let cy = stated.y as f64 + stated.height as f64 / 2.0;
    let (hw, hh) = (stated.width as f64 / 2.0, stated.height as f64 / 2.0);
    let rect = |t: f64| -> Option<MaskBounds> {
        let x0 = (cx - t * hw).round().max(0.0) as u32;
        let x1 = ((cx + t * hw).round() as u32).min(w);
        let y0 = (cy - t * hh).round().max(0.0) as u32;
        let y1 = ((cy + t * hh).round() as u32).min(h);
        (x1 > x0 && y1 > y0).then_some(MaskBounds {
            x: x0,
            y: y0,
            width: x1 - x0,
            height: y1 - y0,
        })
    };
    let (mut lo, mut hi) = (0f64, 1f64);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        match rect(mid) {
            None => lo = mid,
            Some(r) if fits(map, (w, h), r).is_ok() => lo = mid,
            Some(_) => hi = mid,
        }
    }
    rect(lo)
        .filter(|r| fits(map, (w, h), *r).is_ok())
        .ok_or_else(|| {
            PixlError::invalid(
                "framing.outside",
                format!(
                    "no rectangle of the {w}x{h} frame at the crop's aspect has a picture behind every pixel — reduce the rotation or transform"
                ),
            )
        })
}

/// Pixels of `rect` with no picture behind them, counted exactly.
fn count_outside(map: &FrameMap, canvas: (u32, u32), rect: MaskBounds, threads: usize) -> u64 {
    par::map_ranges(rect.height as usize, threads, |first, count| {
        let mut n = 0u64;
        for j in first..first + count {
            for i in 0..rect.width {
                let q = ((rect.x + i) as f64 + 0.5, (rect.y + j as u32) as f64 + 0.5);
                let out = match map.source_of(q) {
                    Some(p) => outside_by(p, canvas) > 0.5,
                    None => true,
                };
                n += u64::from(out);
            }
        }
        n
    })
    .into_iter()
    .sum()
}

/// The largest local minification over `rect`, on a grid.
fn max_minification(map: &FrameMap, rect: MaskBounds, threads: usize) -> f64 {
    if map.inverse.is_none() {
        return 1.0;
    }
    let rows: Vec<u32> = (0..rect.height)
        .filter(|y| y.is_multiple_of(GRID) || *y + 1 == rect.height)
        .collect();
    par::map_ranges(rows.len(), threads, |first, count| {
        let mut worst = 1f64;
        for &j in &rows[first..first + count] {
            let edge = j == 0 || j + 1 == rect.height;
            for i in 0..rect.width {
                if !(edge || i.is_multiple_of(GRID) || i + 1 == rect.width) {
                    continue;
                }
                let q = ((rect.x + i) as f64 + 0.5, (rect.y + j) as f64 + 0.5);
                if map.source_of(q).is_none() {
                    continue;
                }
                let (fx, fy) = map.scale_at(q);
                worst = worst.max(fx).max(fy);
            }
        }
        worst
    })
    .into_iter()
    .fold(1f64, f64::max)
}

impl Region {
    /// Everything that can be checked without the frame's size.
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        if self.width == 0 || self.height == 0 {
            return Err(PixlError::invalid(
                "region",
                format!("must have a size, got {}x{}", self.width, self.height),
            ));
        }
        Ok(())
    }
}

/// Apply an orientation to integer pixels, exactly.
pub(crate) fn orient(img: Image, orientation: Orientation) -> Image {
    if orientation == Orientation::Normal {
        return img;
    }
    let px = img.channels as usize * img.depth.bytes();
    let (data, ow, oh) = orient_samples(
        &img.data,
        px,
        img.width as usize,
        img.height as usize,
        orientation,
    );
    Image {
        width: ow as u32,
        height: oh as u32,
        data,
        ..img
    }
}

/// Apply an orientation to any interleaved samples, `unit` per pixel, from a
/// `w × h` buffer: each output pixel is a copy of one input pixel. Returns
/// the samples and the oriented width and height.
pub(crate) fn orient_samples<T: Copy + Default>(
    data: &[T],
    unit: usize,
    w: usize,
    h: usize,
    orientation: Orientation,
) -> (Vec<T>, usize, usize) {
    let (ow, oh) = if orientation.swaps_axes() {
        (h, w)
    } else {
        (w, h)
    };
    if orientation == Orientation::Normal {
        return (data.to_vec(), ow, oh);
    }
    let mut out = vec![T::default(); data.len()];
    for dy in 0..oh {
        for dx in 0..ow {
            let (sx, sy) = orientation.source_of(dx, dy, w, h);
            let src = (sy * w + sx) * unit;
            let dst = (dy * ow + dx) * unit;
            out[dst..dst + unit].copy_from_slice(&data[src..src + unit]);
        }
    }
    (out, ow, oh)
}

/// Keep a rectangle of integer pixels, exactly.
pub(crate) fn crop_image(img: Image, rect: MaskBounds) -> Image {
    if rect.x == 0 && rect.y == 0 && rect.width == img.width && rect.height == img.height {
        return img;
    }
    let px = img.channels as usize * img.depth.bytes();
    let stride = img.width as usize * px;
    let row = rect.width as usize * px;
    let mut out = Vec::with_capacity(row * rect.height as usize);
    for y in rect.y as usize..(rect.y + rect.height) as usize {
        let start = y * stride + rect.x as usize * px;
        out.extend_from_slice(&img.data[start..start + row]);
    }
    Image {
        width: rect.width,
        height: rect.height,
        data: out,
        ..img
    }
}

/// Keep a rectangle of interleaved `f32` samples, `ch` per pixel, from a
/// buffer `width` pixels wide.
pub(crate) fn crop_f32(buf: &[f32], ch: usize, width: u32, rect: MaskBounds) -> Vec<f32> {
    let stride = width as usize * ch;
    let row = rect.width as usize * ch;
    let mut out = Vec::with_capacity(row * rect.height as usize);
    for y in rect.y as usize..(rect.y + rect.height) as usize {
        let start = y * stride + rect.x as usize * ch;
        out.extend_from_slice(&buf[start..start + row]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metadata::Meta;
    use crate::request::Depth;

    fn img(w: u32, h: u32) -> Image {
        Image {
            width: w,
            height: h,
            channels: 1,
            depth: Depth::Eight,
            data: (0..(w * h) as u8).collect(),
            meta: Meta::default(),
        }
    }

    /// The 3x2 test card:
    ///   0 1 2
    ///   3 4 5
    #[test]
    fn every_orientation_moves_the_corners_where_exif_says() {
        let cases = [
            (Orientation::Normal, 3, vec![0, 1, 2, 3, 4, 5]),
            (Orientation::FlipHorizontal, 3, vec![2, 1, 0, 5, 4, 3]),
            (Orientation::Rotate180, 3, vec![5, 4, 3, 2, 1, 0]),
            (Orientation::FlipVertical, 3, vec![3, 4, 5, 0, 1, 2]),
            (Orientation::Transpose, 2, vec![0, 3, 1, 4, 2, 5]),
            (Orientation::Rotate90, 2, vec![3, 0, 4, 1, 5, 2]),
            (Orientation::Transverse, 2, vec![5, 2, 4, 1, 3, 0]),
            (Orientation::Rotate270, 2, vec![2, 5, 1, 4, 0, 3]),
        ];
        for (o, width, expected) in cases {
            let out = orient(img(3, 2), o);
            assert_eq!(out.width, width, "{o:?}");
            assert_eq!(out.data, expected, "{o:?}");
            assert_eq!(Orientation::from_exif(o.exif()), Some(o));
        }
        assert_eq!(Orientation::from_exif(0), None);
    }

    fn framing(degrees: f32, crop: Option<CropRect>) -> Framing {
        Framing {
            orientation: Orientation::Normal,
            rotate_degrees: degrees,
            rotate_resampler: Resampler::Nearest,
            crop,
            transform: None,
            outside: (degrees != 0.0).then_some(Outside::Refuse),
        }
    }

    /// Turn and cut a buffer with no alpha, as a framing plan does.
    #[expect(clippy::too_many_arguments)]
    fn rotate_crop_f32(
        buf: &[f32],
        ch: usize,
        w: u32,
        h: u32,
        degrees: f32,
        rect: MaskBounds,
        resampler: Resampler,
        threads: usize,
    ) -> Result<Vec<f32>, PixlError> {
        let map = FrameMap {
            rotation: Some(Rotation::new(degrees, w, h)),
            inverse: None,
        };
        fits(&map, (w, h), rect)?;
        let plan = FramingPlan {
            orientation: Orientation::Normal,
            rotate_degrees: degrees,
            transform: None,
            map: Some(map),
            crop: rect,
            crops: true,
            outside: Some(Outside::Refuse),
            resampler,
            canvas: (w, h),
            outside_pixels: 0,
            max_minification: 1.0,
        };
        Ok(plan.apply(buf.to_vec(), None, ch, (w, h), None, threads)?.0)
    }

    fn crop(x: f32, y: f32, w: f32, h: f32) -> CropRect {
        CropRect {
            x,
            y,
            width: w,
            height: h,
        }
    }

    /// Positive degrees turn the picture clockwise on screen: a mark right of
    /// the centre moves down. 101x101, centre (50.5, 50.5); the mark's pixel
    /// (80, 50) has its centre 30 px right of it, and 30° clockwise takes that
    /// to (50.5 + 30 cos 30°, 50.5 + 30 sin 30°) = (76.48, 65.5): pixel (76, 65).
    #[test]
    fn a_positive_rotation_turns_the_picture_clockwise_about_the_centre() {
        let (w, h) = (101u32, 101u32);
        let mut buf = vec![0f32; (w * h) as usize];
        buf[50 * w as usize + 80] = 1.0;
        buf[50 * w as usize + 50] = 0.5; // the centre stays put
        let rect = framing(30.0, Some(crop(0.3, 0.3, 0.5, 0.5)))
            .crop_pixels(w, h)
            .unwrap();
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (30, 30, 51, 51));
        let out = rotate_crop_f32(&buf, 1, w, h, 30.0, rect, Resampler::Nearest, 1).unwrap();
        let at = |x: u32, y: u32| out[((y - rect.y) * rect.width + x - rect.x) as usize];
        assert_eq!(
            at(76, 65),
            1.0,
            "the mark lands below and left of where it was"
        );
        assert_eq!(at(50, 50), 0.5, "the centre does not move");
        assert_eq!(out.iter().filter(|&&v| v == 1.0).count(), 1);
        // And the other way round for a negative angle: above.
        let out = rotate_crop_f32(&buf, 1, w, h, -30.0, rect, Resampler::Nearest, 1).unwrap();
        let at = |x: u32, y: u32| out[((y - rect.y) * rect.width + x - rect.x) as usize];
        assert_eq!(at(76, 35), 1.0);
    }

    #[test]
    fn every_kernel_keeps_a_flat_picture_flat_and_threads_change_nothing() {
        let (w, h) = (150u32, 110u32);
        let buf: Vec<f32> = (0..w * h).flat_map(|_| [0.25f32, 0.5, 0.75]).collect();
        let rect = framing(7.5, Some(crop(0.1, 0.1, 0.8, 0.8)))
            .crop_pixels(w, h)
            .unwrap();
        for kernel in [
            Resampler::Nearest,
            Resampler::Bilinear,
            Resampler::CatmullRom,
            Resampler::Lanczos3,
        ] {
            let one = rotate_crop_f32(&buf, 3, w, h, 7.5, rect, kernel, 1).unwrap();
            for px in one.as_chunks::<3>().0 {
                for (v, want) in px.iter().zip([0.25f32, 0.5, 0.75]) {
                    assert!((v - want).abs() < 1e-5, "{kernel:?}: {v} for {want}");
                }
            }
            let many = rotate_crop_f32(&buf, 3, w, h, 7.5, rect, kernel, 7).unwrap();
            assert!(
                one.iter()
                    .zip(&many)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn interpolating_kernels_reproduce_a_ramp_between_the_samples() {
        // A linear ramp is reproduced exactly (to rounding) by bilinear and
        // Catmull–Rom anywhere inside it — a check on the tap positions.
        let (w, h) = (64u32, 64u32);
        let buf: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| x as f32 * 0.01 + y as f32 * 0.002))
            .collect();
        let rect = MaskBounds {
            x: 20,
            y: 20,
            width: 24,
            height: 24,
        };
        let rot = Rotation::new(5.0, w, h);
        for kernel in [Resampler::Bilinear, Resampler::CatmullRom] {
            let out = rotate_crop_f32(&buf, 1, w, h, 5.0, rect, kernel, 2).unwrap();
            for j in 0..24 {
                for i in 0..24 {
                    let (sx, sy) = rot.source_of(20.5 + i as f64, 20.5 + j as f64);
                    let want = (sx - 0.5) * 0.01 + (sy - 0.5) * 0.002;
                    let got = out[j * 24 + i] as f64;
                    assert!(
                        (got - want).abs() < 1e-5,
                        "{kernel:?} ({i}, {j}): {got} for {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_crop_outside_the_rotated_picture_is_refused_by_name() {
        let whole = framing(3.0, Some(crop(0.0, 0.0, 1.0, 1.0)));
        match whole.check_fits(3084, 1344) {
            Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "framing.crop"),
            other => panic!("{other:?}"),
        }
        // The largest centred crop of the same aspect is about 92.6% at 2°.
        framing(2.0, Some(crop(0.04, 0.04, 0.92, 0.92)))
            .check_fits(3084, 1344)
            .unwrap();
        framing(-2.0, Some(crop(0.04, 0.04, 0.92, 0.92)))
            .check_fits(3084, 1344)
            .unwrap();
        assert!(
            framing(2.0, Some(crop(0.02, 0.02, 0.96, 0.96)))
                .check_fits(3084, 1344)
                .is_err()
        );
        // No turn, any crop inside the frame fits; and nothing at all fits.
        framing(0.0, Some(crop(0.0, 0.0, 1.0, 1.0)))
            .check_fits(10, 10)
            .unwrap();
        framing(0.0, None).check_fits(10, 10).unwrap();
        // Less than a pixel is refused too.
        assert!(
            framing(0.0, Some(crop(0.5, 0.5, 0.01, 0.01)))
                .check_fits(10, 10)
                .is_err()
        );
    }

    #[test]
    fn scale_at_a_horizon_is_infinite_not_a_substituted_canvas_point() {
        // H⁻¹ with denominator 1 − x/10: the horizon is the line x = 10.
        // A centre just in front of it has neighbours behind it, where the
        // derivative is unbounded — not whatever substituting the canvas
        // point for the missing picture point invents.
        let map = FrameMap {
            rotation: None,
            inverse: Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.1, 0.0, 1.0]]),
        };
        assert_eq!(map.scale_at((9.8, 5.0)), (f64::INFINITY, f64::INFINITY));
        assert_eq!(map.scale_at((10.5, 5.0)), (f64::INFINITY, f64::INFINITY));
        let (fx, fy) = map.scale_at((5.0, 5.0));
        assert!(fx.is_finite() && fx > 1.0 && fy.is_finite(), "({fx}, {fy})");
        // A rotation alone is exactly 1, as it was.
        let rot = FrameMap {
            rotation: Some(Rotation::new(20.0, 40, 30)),
            inverse: None,
        };
        assert_eq!(rot.scale_at((20.0, 15.0)), (1.0, 1.0));
    }

    #[test]
    fn fits_agrees_with_counting_pixel_centres_outside() {
        // "Outside" is defined at pixel centres, and count_outside (the
        // Transparent mode's count) evaluates centres. fits() used to
        // test the pixel-area corners, so the modes disagreed: a
        // rotation Refuse rejected (or Crop shrank) could report zero
        // outside pixels under Transparent. The extreme centres are the
        // corners of the centre rectangle, so the two now agree at
        // every angle.
        let (w, h) = (40u32, 30u32);
        let rect = MaskBounds {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        for tenth in 0..=200 {
            let degrees = tenth as f32 * 0.1;
            let map = FrameMap {
                rotation: Some(Rotation::new(degrees, w, h)),
                inverse: None,
            };
            let counted = count_outside(&map, (w, h), rect, 1);
            assert_eq!(
                fits(&map, (w, h), rect).is_ok(),
                counted == 0,
                "at {degrees}°: fits disagrees with {counted} outside centres"
            );
        }
    }
}
