//! A DNG's OpcodeList3 as a [`LensCorrection`] (Pass 61).
//!
//! OpcodeList3 holds the lens corrections a DNG states for after the
//! demosaic: WarpRectilinear (1), WarpFisheye (2), FixVignetteRadial (3) and
//! WarpRectilinear2 (14). PIXL never runs them. [`dng_lens_correction`]
//! translates them, pure and advisory like `suggest_encode`, into the
//! correction the caller passes (or edits) as `ConvertRequest::lens`, so
//! nothing is applied unasked.
//!
//! # The translation, exactly
//!
//! The opcodes act on OpcodeList3's image, the demosaiced active area (DNG
//! 1.7.1 chapter 7), in its pixel coordinates: pixel `i`'s centre is `i`,
//! the optical centre is `c = ĉ (W − 1)` per axis, and `m` is the distance
//! from it to the farthest pixel's centre. The developed frame is that image
//! cut to the develop's crop (the default crop under `DngCrop::Best`), or
//! the whole stored image under `DngCrop::None`, in cells under
//! `RawResolution::Cell`, then turned by IFD0's Orientation. So:
//!
//! - the centre is carried into the frame's own coordinates (pixel `k`'s
//!   centre at `k + ½`): stored `active.x + c + ½`, less the frame's origin,
//!   over the cell's size, turned with the frame;
//! - `r = 1` is `m` (over the cell's size): `RadiusUnit::Focal` with `x = y =
//!   m / the frame's longer side`;
//! - the radial terms are unchanged by a turn or a mirror; WarpRectilinear's
//!   tangential terms are turned with the frame (`p1 = kt0`, `p2 = kt1` on
//!   the stored image);
//! - a coefficient set per plane follows the planes' colours
//!   (CFAPlaneColor's order), and becomes the per-plane model, which a
//!   developed RAW runs in the camera's own planes (`Meta::camera_planes`);
//! - FixVignetteRadial is `Vignetting { apply: Multiply }`, `at: Source`
//!   when it comes before the list's warp and `Corrected` after it.
//!
//! An identity carries nothing and is reported as one: a warp of `kr0 = 1`
//! and nothing else, a vignetting of zeros, a GainMap whose every gain is 1.
//! What a `LensCorrection` cannot carry: a second warp or a second
//! vignetting, a WarpRectilinear2 with odd or high radial terms, a valid
//! radius the frame passes or the reciprocal form, any other opcode (a
//! GainMap in OpcodeList3), an opcode of a later DNG version. A required one
//! is refused, every one named; an optional one is left out and its line
//! says why, as Pass 60 leaves out optional opcodes. The spec's rule for an
//! optional WarpRectilinear2 followed by a WarpRectilinear or WarpFisheye is
//! kept: the second is skipped when the first is taken. The spec clips the
//! image to `0..=1` after each opcode; a `LensCorrection` does not, so a
//! Scene develop keeps what lies above white.

use crate::color::mask::Point;
use crate::error::PixlError;
use crate::framing::Orientation;
use crate::lens::{
    Distortion, DistortionModel, LensCorrection, LensGeometry, RadiusUnit, Vignetting,
    VignettingApply, VignettingAt, WarpFisheye, WarpRectilinear,
};
use crate::raw::bands::CellGrid;
use crate::raw::sensor::Area;
use crate::request::{DngOpcodeLine, OpcodeUse, RawMode, RawResolution, SourceInfo};
use crate::source_info::{DngGeometry, DngOpcode, DngOpcodeParams};

/// What [`dng_lens_correction`] found in a DNG's OpcodeList3.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DngLensSuggestion {
    /// The correction the file states, for `ConvertRequest::lens`, with
    /// `outside` and `resampler` left `None` for the caller to name. `None`
    /// when OpcodeList3 states nothing to correct: no list, or only
    /// identities and opcodes left out.
    pub lens: Option<LensCorrection>,
    /// One line per OpcodeList3 opcode (`list` 3): `ran` when the
    /// suggestion carries it, and what it became or why not.
    pub lines: Vec<DngOpcodeLine>,
}

/// Translate a DNG's OpcodeList3 into the [`LensCorrection`] that applies it
/// to the frame `raw` develops (`Develop` or `Scene`: its crop, resolution
/// and opcode lists decide where the frame lies). Pure: reads `source`, what
/// [`crate::probe`] returned for the file, and nothing else.
///
/// Refused: a source that is not a DNG (`source`), an embedded preview
/// (`raw`), a frame a TrimBounds of OpcodeList1 or 2 cuts under `Apply`, an
/// optical centre outside the developed frame, and a required opcode the
/// correction cannot carry (every such one named).
pub fn dng_lens_correction(
    source: SourceInfo,
    raw: RawMode,
) -> Result<DngLensSuggestion, PixlError> {
    let dng = source.dng.as_ref().ok_or_else(|| {
        PixlError::invalid(
            "source",
            format!(
                "is {}, not a DNG: only a DNG states lens corrections in OpcodeList3",
                source.format
            ),
        )
    })?;
    raw.check()?;
    let (crop, resolution, opcodes) = match &raw {
        RawMode::Develop {
            crop,
            resolution,
            dng_opcodes,
            ..
        }
        | RawMode::Scene {
            crop,
            resolution,
            dng_opcodes,
            ..
        } => (*crop, *resolution, *dng_opcodes),
        RawMode::EmbeddedPreview => {
            return Err(PixlError::invalid(
                "raw",
                "an embedded preview is the camera's own rendering, which OpcodeList3 does not describe — name the Develop or Scene mode the picture is developed with",
            ));
        }
    };
    let geometry = dng.geometry.as_ref().ok_or_else(|| {
        PixlError::invalid(
            "source",
            "the DNG's ActiveArea, DefaultCrop or colour filter array do not read, so its frame cannot be placed (a develop refuses the file too)",
        )
    })?;
    for (n, ids, used) in [
        (1, &dng.opcodes1, opcodes.list1),
        (2, &dng.opcodes2, opcodes.list2),
    ] {
        if used == OpcodeUse::Apply && ids.contains(&6) {
            return Err(PixlError::unsupported(
                "dng lens correction",
                format!(
                    "OpcodeList{n}'s TrimBounds cuts the frame OpcodeList3 is stated for, by a rectangle this call does not read — develop with raw.dng_opcodes.list{n} Skip"
                ),
            ));
        }
    }
    let frame = Frame::of(geometry, crop, resolution)?;

    let mut lines = Vec::new();
    let mut refused = Vec::new();
    let mut warp: Option<Distortion> = None;
    let mut vignettes: Vec<Vignetting> = Vec::new();
    // The spec's skip rule: an optional WarpRectilinear2 that was taken
    // skips the WarpRectilinear or WarpFisheye right after it.
    let mut skip_next_warp = false;
    for (index, op) in dng.opcode_list3.iter().enumerate() {
        let skip = std::mem::take(&mut skip_next_warp);
        let mut line = DngOpcodeLine {
            list: 3,
            index: index as u32,
            id: op.id,
            name: op.name.clone(),
            optional: op.optional,
            preview_may_skip: op.preview_may_skip,
            ran: false,
            detail: String::new(),
            area: None,
        };
        if skip && matches!(op.id, 1 | 2) {
            line.detail =
                "skipped: it follows an optional WarpRectilinear2 that was taken (the spec's skip rule)"
                    .into();
            lines.push(line);
            continue;
        }
        match translate(op, &frame, warp.is_some(), vignettes.len()) {
            Ok(Taken::Warp(d, what)) => {
                skip_next_warp = op.id == 14 && op.optional;
                line.ran = true;
                line.detail = what;
                warp = Some(d);
            }
            Ok(Taken::Vignetting(v, what)) => {
                line.ran = true;
                line.detail = what;
                vignettes.push(v);
            }
            Ok(Taken::Identity(what)) => line.detail = what,
            Err(why) if op.optional => line.detail = format!("left out (optional): {why}"),
            Err(why) => {
                refused.push(format!("#{index} {} (required): {why}", op.name));
                line.detail = format!("refused: {why}");
            }
        }
        lines.push(line);
    }
    if !refused.is_empty() {
        return Err(PixlError::unsupported(
            "dng lens correction",
            format!(
                "OpcodeList3 states what a LensCorrection cannot carry: {}",
                refused.join("; ")
            ),
        ));
    }
    let lens = (warp.is_some() || !vignettes.is_empty()).then(|| LensCorrection {
        distortion: warp,
        lateral_ca: None,
        vignetting: vignettes.pop(),
        outside: None,
        resampler: None,
        flat_field: None,
    });
    Ok(DngLensSuggestion { lens, lines })
}

enum Taken {
    Warp(Distortion, String),
    Vignetting(Vignetting, String),
    Identity(String),
}

/// One opcode as a correction, given whether a warp was taken before it and
/// how many vignettings; `Err` says why it cannot be carried.
fn translate(
    op: &DngOpcode,
    frame: &Frame,
    warped: bool,
    vignettes: usize,
) -> Result<Taken, String> {
    if !version_known(&op.version) {
        return Err(format!(
            "it is defined by DNG {}, past the 1.7.1 PIXL reads",
            op.version
        ));
    }
    let Some(params) = &op.params else {
        return Err(op
            .problem
            .clone()
            .unwrap_or_else(|| "PIXL does not know this opcode".into()));
    };
    // Every number the correction carries must survive `f32` (Pass 98).
    let numbers: Vec<f64> = match params {
        DngOpcodeParams::WarpRectilinear { planes, centre } => {
            planes.iter().flatten().chain(centre).copied().collect()
        }
        DngOpcodeParams::WarpFisheye { planes, centre } => {
            planes.iter().flatten().chain(centre).copied().collect()
        }
        DngOpcodeParams::FixVignetteRadial { k, centre } => {
            k.iter().chain(centre).copied().collect()
        }
        DngOpcodeParams::WarpRectilinear2 { planes, centre, .. } => planes
            .iter()
            .flat_map(|p| {
                p.radial
                    .iter()
                    .chain(p.tangential.iter())
                    .copied()
                    .chain([p.min_valid_radius, p.max_valid_radius])
            })
            .chain(centre.iter().copied())
            .collect(),
        _ => Vec::new(),
    };
    if let Some(bad) = numbers.iter().find(|v| !(**v as f32).is_finite()) {
        return Err(format!(
            "it states {bad}, which is not a number PIXL can hold"
        ));
    }
    let one_warp = || {
        if warped {
            Err("a LensCorrection carries one warp, and an earlier one was taken".to_string())
        } else {
            Ok(())
        }
    };
    match params {
        DngOpcodeParams::WarpRectilinear { planes, centre } => {
            one_warp()?;
            let planes: Vec<WarpRectilinear> = planes
                .iter()
                .map(|k| frame.rectilinear(k[0], k[1], k[2], k[3], k[4], k[5]))
                .collect();
            rectilinear(planes, frame, *centre)
        }
        DngOpcodeParams::WarpRectilinear2 {
            planes,
            centre,
            reciprocal_radial,
        } => {
            one_warp()?;
            if *reciprocal_radial {
                return Err("its radial term divides (reciprocalRadial), which WarpRectilinear has no form for".into());
            }
            let reach = frame.farthest_centre(*centre);
            let mut set = Vec::with_capacity(planes.len());
            for (i, p) in planes.iter().enumerate() {
                if let Some(k) = p
                    .radial
                    .iter()
                    .enumerate()
                    .find(|(k, v)| **v != 0.0 && (k % 2 == 1 || *k > 6))
                {
                    return Err(format!(
                        "plane {i} has a radial term in r^{} (WarpRectilinear has r⁰, r², r⁴ and r⁶ only)",
                        k.0
                    ));
                }
                if p.min_valid_radius > 0.0 || p.max_valid_radius < reach {
                    return Err(format!(
                        "plane {i}'s valid radius {}..{} does not cover the frame (out to {reach:.4}), and WarpRectilinear has no clamp",
                        p.min_valid_radius, p.max_valid_radius
                    ));
                }
                set.push(frame.rectilinear(
                    p.radial[0],
                    p.radial[2],
                    p.radial[4],
                    p.radial[6],
                    p.tangential[0],
                    p.tangential[1],
                ));
            }
            rectilinear(set, frame, *centre).map(|t| match t {
                Taken::Warp(d, what) => Taken::Warp(
                    d,
                    format!("{what} (as WarpRectilinear: its terms are WarpRectilinear's)"),
                ),
                other => other,
            })
        }
        DngOpcodeParams::WarpFisheye { planes, centre } => {
            one_warp()?;
            let set: Vec<WarpFisheye> = planes
                .iter()
                .map(|k| WarpFisheye {
                    kr0: k[0] as f32,
                    kr1: k[1] as f32,
                    kr2: k[2] as f32,
                    kr3: k[3] as f32,
                })
                .collect();
            let model = match frame.per_plane(&set)? {
                PerPlane::One(w) => DistortionModel::WarpFisheye(w),
                PerPlane::Three([red, green, blue]) => {
                    DistortionModel::WarpFisheyePlanes { red, green, blue }
                }
            };
            Ok(Taken::Warp(
                distortion(model, frame.geometry(*centre)?),
                format!("→ {}", describe_planes(planes.len())),
            ))
        }
        DngOpcodeParams::FixVignetteRadial { k, centre } => {
            if vignettes > 0 {
                return Err(
                    "a LensCorrection carries one vignetting, and an earlier one was taken".into(),
                );
            }
            if k.iter().all(|v| *v == 0.0) {
                return Ok(Taken::Identity(
                    "the identity (every k is 0): nothing to correct".into(),
                ));
            }
            let at = if warped {
                VignettingAt::Corrected
            } else {
                VignettingAt::Source
            };
            Ok(Taken::Vignetting(
                Vignetting {
                    k: k.iter().map(|v| *v as f32).collect(),
                    apply: VignettingApply::Multiply,
                    at,
                    geometry: frame.geometry(*centre)?,
                    amount: 1.0,
                },
                format!("→ Vignetting, Multiply, at {at:?}"),
            ))
        }
        // A gain map of ones changes nothing (the Sigma fp writes one after
        // an identity warp).
        DngOpcodeParams::GainMap(g) if g.gains.iter().all(|v| *v == 1.0) => Ok(Taken::Identity(
            "the identity (every gain is 1): nothing to correct".into(),
        )),
        _ => Err("it is not a lens correction a LensCorrection carries".into()),
    }
}

/// WarpRectilinear (or a reduced WarpRectilinear2) from its planes.
fn rectilinear(
    planes: Vec<WarpRectilinear>,
    frame: &Frame,
    centre: [f64; 2],
) -> Result<Taken, String> {
    if planes.iter().all(|p| *p == WarpRectilinear::IDENTITY) {
        return Ok(Taken::Identity(
            "the identity (kr0 1, every other term 0): nothing to correct".into(),
        ));
    }
    let n = planes.len();
    let model = match frame.per_plane(&planes)? {
        PerPlane::One(w) => DistortionModel::Rectilinear(w),
        PerPlane::Three([red, green, blue]) => {
            DistortionModel::RectilinearPlanes { red, green, blue }
        }
    };
    Ok(Taken::Warp(
        distortion(model, frame.geometry(centre)?),
        format!("→ {}", describe_planes(n)),
    ))
}

fn describe_planes(n: usize) -> String {
    if n == 1 {
        "one warp for every plane".into()
    } else {
        format!("{n} coefficient sets")
    }
}

fn distortion(model: DistortionModel, geometry: LensGeometry) -> Distortion {
    Distortion {
        model,
        geometry,
        amount: 1.0,
        scale: 1.0,
    }
}

/// Whether an opcode's stated DNG version is one PIXL reads (≤ 1.7.1).
fn version_known(version: &str) -> bool {
    let parts: Vec<u32> = version
        .split('.')
        .map(|p| p.parse().unwrap_or(u32::MAX))
        .collect();
    parts.as_slice() <= [1, 7, 1, u32::MAX].as_slice()
}

enum PerPlane<T> {
    One(T),
    Three([T; 3]),
}

/// Where the developed frame lies: its origin on the stored image (corner
/// coordinates), photosites per frame pixel, its size before the turn, the
/// turn, and OpcodeList3's image.
struct Frame {
    origin: (f64, f64),
    k: f64,
    size: (f64, f64),
    turn: Orientation,
    /// OpcodeList3's image, the active area.
    image: Area,
    /// Each stored plane's colour.
    plane_colours: Vec<u8>,
}

impl Frame {
    fn of(
        g: &DngGeometry,
        crop: crate::request::DngCrop,
        resolution: RawResolution,
    ) -> Result<Frame, PixlError> {
        let area = |b: &crate::color::mask::MaskBounds| Area {
            x: b.x as usize,
            y: b.y as usize,
            width: b.width as usize,
            height: b.height as usize,
        };
        let stored = (g.stored_width as usize, g.stored_height as usize);
        let active = area(&g.active_area);
        let default_crop = g.default_crop.as_ref().map(area);
        let (origin, k, size) = match resolution {
            RawResolution::Full => {
                let (a, keep) = crate::raw_scene::areas_in(stored, active, default_crop, crop);
                let keep = keep.unwrap_or(Area { x: 0, y: 0, ..a });
                (
                    ((a.x + keep.x) as f64, (a.y + keep.y) as f64),
                    1.0,
                    (keep.width as f64, keep.height as f64),
                )
            }
            RawResolution::Cell | RawResolution::Binned { .. } => {
                let c = g.cell.ok_or_else(|| {
                    PixlError::invalid(
                        "raw.resolution",
                        "the colour filter array has no square cell holding every colour, so a half-size or binned develop refuses this file",
                    )
                })?;
                let grid = CellGrid {
                    k: c.size as usize,
                    ox: c.x as usize,
                    oy: c.y as usize,
                }
                .blocks(resolution)?;
                let (a, keep) =
                    crate::raw_scene::cell_areas_in(stored, active, default_crop, crop, grid)?;
                let (cx0, cy0, _, _) = grid.cells(a);
                (
                    (
                        (grid.ox + (cx0 + keep.x) * grid.k) as f64,
                        (grid.oy + (cy0 + keep.y) * grid.k) as f64,
                    ),
                    grid.k as f64,
                    (keep.width as f64, keep.height as f64),
                )
            }
        };
        Ok(Frame {
            origin,
            k,
            size,
            turn: Orientation::from_exif(g.orientation).unwrap_or(Orientation::Normal),
            image: active,
            plane_colours: g.plane_colours.clone(),
        })
    }

    /// The opcode's optical centre in stored corner coordinates, and `m`
    /// in photosites.
    fn centre_and_m(&self, [cx, cy]: [f64; 2]) -> ((f64, f64), f64) {
        let (w1, h1) = (
            self.image.width as f64 - 1.0,
            self.image.height as f64 - 1.0,
        );
        let (x, y) = (cx * w1, cy * h1);
        let m = x.max(w1 - x).hypot(y.max(h1 - y));
        (
            (self.image.x as f64 + x + 0.5, self.image.y as f64 + y + 0.5),
            m,
        )
    }

    /// The farthest a frame pixel's centre lies from the opcode's centre,
    /// in its normalised radius.
    fn farthest_centre(&self, centre: [f64; 2]) -> f64 {
        let ((sx, sy), m) = self.centre_and_m(centre);
        let half = self.k / 2.0;
        let xs = [
            self.origin.0 + half,
            self.origin.0 + self.size.0 * self.k - half,
        ];
        let ys = [
            self.origin.1 + half,
            self.origin.1 + self.size.1 * self.k - half,
        ];
        xs.iter()
            .flat_map(|x| ys.iter().map(move |y| (x - sx).hypot(y - sy)))
            .fold(0.0, f64::max)
            / m
    }

    /// The oriented frame's size.
    fn turned_size(&self) -> (f64, f64) {
        if turns_sides(self.turn) {
            (self.size.1, self.size.0)
        } else {
            self.size
        }
    }

    /// The opcode's geometry on the developed, turned frame.
    fn geometry(&self, centre: [f64; 2]) -> Result<LensGeometry, String> {
        let ((sx, sy), m) = self.centre_and_m(centre);
        let at = ((sx - self.origin.0) / self.k, (sy - self.origin.1) / self.k);
        let (x, y) = turn(self.turn, self.size, at);
        let (w, h) = self.turned_size();
        let (fx, fy) = (x / w, y / h);
        if !(0.0..=1.0).contains(&fx) || !(0.0..=1.0).contains(&fy) {
            return Err(format!(
                "its optical centre ({x:.1}, {y:.1}) lies outside the developed {w}×{h} frame"
            ));
        }
        let unit = (m / self.k / w.max(h)) as f32;
        // A frame of one pixel has no radius to normalise by (Pass 98).
        if !(unit.is_finite() && unit > 0.0) {
            return Err(format!("its area of {w}×{h} has no radius to normalise by"));
        }
        Ok(LensGeometry {
            centre: Point {
                x: fx as f32,
                y: fy as f32,
            },
            unit: RadiusUnit::Focal { x: unit, y: unit },
        })
    }

    /// One WarpRectilinear plane with its tangential terms turned with the
    /// frame. The tangential field `t(w)` turns as `B t(Bᵀ w)` (`B` the
    /// turn's linear part, a signed permutation); at `w = (1, 0)` a plane
    /// states `t = (3 p2, p1)`, which reads the turned terms back.
    fn rectilinear(&self, k0: f64, k1: f64, k2: f64, k3: f64, p1: f64, p2: f64) -> WarpRectilinear {
        let t = |(u, v): (f64, f64)| {
            let r2 = u * u + v * v;
            (
                p1 * (2.0 * u * v) + p2 * (r2 + 2.0 * u * u),
                p2 * (2.0 * u * v) + p1 * (r2 + 2.0 * v * v),
            )
        };
        let b = |d: (f64, f64)| {
            let o = turn(self.turn, self.size, (0.0, 0.0));
            let p = turn(self.turn, self.size, d);
            (p.0 - o.0, p.1 - o.1)
        };
        // Bᵀ = B⁻¹ for a signed permutation: the stored direction that turns
        // to (1, 0).
        let back = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
            .into_iter()
            .find(|&d| b(d) == (1.0, 0.0))
            .unwrap_or((1.0, 0.0));
        let turned = b(t(back));
        WarpRectilinear {
            k0: k0 as f32,
            k1: k1 as f32,
            k2: k2 as f32,
            k3: k3 as f32,
            p1: turned.1 as f32,
            p2: (turned.0 / 3.0) as f32,
        }
    }

    /// One coefficient set for every plane, or one per plane put in red,
    /// green, blue order by the planes' colours.
    fn per_plane<T: Copy + PartialEq>(&self, sets: &[T]) -> Result<PerPlane<T>, String> {
        match sets {
            [one] => Ok(PerPlane::One(*one)),
            [first, rest @ ..] if rest.iter().all(|s| s == first) => Ok(PerPlane::One(*first)),
            _ if sets.len() != self.plane_colours.len() => Err(format!(
                "it states {} coefficient sets for an image of {} planes",
                sets.len(),
                self.plane_colours.len()
            )),
            _ => {
                let mut rgb: [Option<T>; 3] = [None; 3];
                for (set, &colour) in sets.iter().zip(&self.plane_colours) {
                    match rgb.get_mut(usize::from(colour)) {
                        Some(slot @ None) => *slot = Some(*set),
                        _ => {
                            return Err(format!(
                                "a coefficient set per plane needs one red, one green and one blue plane, and the planes are {:?}",
                                self.plane_colours
                            ));
                        }
                    }
                }
                match rgb {
                    [Some(r), Some(g), Some(b)] => Ok(PerPlane::Three([r, g, b])),
                    _ => Err(format!(
                        "a coefficient set per plane needs one red, one green and one blue plane, and the planes are {:?}",
                        self.plane_colours
                    )),
                }
            }
        }
    }
}

fn turns_sides(o: Orientation) -> bool {
    matches!(
        o,
        Orientation::Transpose
            | Orientation::Rotate90
            | Orientation::Transverse
            | Orientation::Rotate270
    )
}

/// Where a point of a `w × h` frame (corner coordinates) lands when the
/// frame is turned by `o`: the inverse of `Orientation::source_of`.
fn turn(o: Orientation, (w, h): (f64, f64), (x, y): (f64, f64)) -> (f64, f64) {
    match o {
        Orientation::Normal => (x, y),
        Orientation::FlipHorizontal => (w - x, y),
        Orientation::Rotate180 => (w - x, h - y),
        Orientation::FlipVertical => (x, h - y),
        Orientation::Transpose => (y, x),
        Orientation::Rotate90 => (h - y, x),
        Orientation::Transverse => (h - y, w - x),
        Orientation::Rotate270 => (y, w - x),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_turns_as_the_frame_does() {
        // A 5 × 3 frame with one marked pixel, turned by `orient`: the
        // marked pixel's centre goes where `turn` sends it.
        let (w, h) = (5usize, 3usize);
        for code in 1..=8u16 {
            let o = Orientation::from_exif(code).unwrap();
            for (mx, my) in [(0usize, 0usize), (3, 1), (4, 2)] {
                let (tx, ty) = turn(o, (w as f64, h as f64), (mx as f64 + 0.5, my as f64 + 0.5));
                let (ow, oh) = if turns_sides(o) { (h, w) } else { (w, h) };
                let mut found = None;
                for dy in 0..oh {
                    for dx in 0..ow {
                        if o.source_of(dx, dy, w, h) == (mx, my) {
                            found = Some((dx as f64 + 0.5, dy as f64 + 0.5));
                        }
                    }
                }
                assert_eq!(
                    found,
                    Some((tx, ty)),
                    "orientation {code}, pixel ({mx}, {my})"
                );
            }
        }
    }

    #[test]
    fn a_warp_rectilinear2_coefficient_past_f32_is_refused() {
        // The finiteness gate collects every opcode's numbers; a 1e300
        // radial term used to cast to infinity f32 unnoticed and land in
        // the returned LensCorrection (Pass 98: every number is a number).
        let frame = Frame {
            origin: (0.0, 0.0),
            k: 1.0,
            size: (100.0, 80.0),
            turn: Orientation::Normal,
            image: Area {
                x: 0,
                y: 0,
                width: 100,
                height: 80,
            },
            plane_colours: vec![0, 1, 2],
        };
        let plane = |radial0: f64| crate::source_info::DngWarpRectilinear2Plane {
            radial: [
                radial0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            tangential: [0.0, 0.0],
            min_valid_radius: 0.0,
            max_valid_radius: 1e6,
        };
        let op = |radial0: f64| DngOpcode {
            id: 14,
            name: "WarpRectilinear2".into(),
            version: "1.4.0.0".into(),
            optional: false,
            preview_may_skip: false,
            params: Some(DngOpcodeParams::WarpRectilinear2 {
                planes: vec![plane(radial0)],
                centre: [0.5, 0.5],
                reciprocal_radial: false,
            }),
            problem: None,
        };
        let refused = match translate(&op(1e300), &frame, false, 0) {
            Err(why) => why,
            Ok(_) => panic!("a 1e300 coefficient must refuse"),
        };
        assert!(refused.contains("not a number PIXL can hold"), "{refused}");
        // A finite plane translates (the identity warp, here); only the
        // past-f32 coefficient refuses.
        match translate(&op(1.0), &frame, false, 0) {
            Ok(_) => {}
            Err(why) => panic!("a finite radial term must translate: {why}"),
        }
    }

    #[test]
    fn versions_past_1_7_1_are_unknown() {
        assert!(version_known("1.3.0.0"));
        assert!(version_known("1.7.1.0"));
        assert!(!version_known("1.7.2.0"));
        assert!(!version_known("1.8.0.0"));
        assert!(!version_known("2.0.0.0"));
    }
}
