//! A DNG's opcode lists (DNG 1.7.1 chapter 7, Pass 60): read as the file
//! states them, and OpcodeList1 and OpcodeList2 run on the mosaic as a
//! develop's `dng_opcodes` asks ([`crate::request::OpcodeUse`] states each
//! opcode's maths, [`crate::request::DngOpcodes`] where each list runs).
//!
//! Both lists run in the reader over the whole frame:
//! List1 on the stored values before the LinearizationTable,
//! List2 on linear reference values over the active area. Each opcode reads
//! the frame as the one before it left it, and writes every sample from its
//! own value, or, for the bad-pixel opcodes, from its neighbours' values
//! before the opcode. So the result is the same at any thread count.

use super::container::err;
use crate::error::PixlError;
use crate::par;
use crate::raw::sensor::{Area, SampleData};
use crate::request::{DngOpcodeLine, OpcodeUse};
use crate::source_info::{
    DngGainMap, DngOpcode, DngOpcodeArea, DngOpcodeParams, DngWarpRectilinear2Plane,
};

/// The DNG version this reader was written to: an opcode stating a later
/// one is never run (chapter 7).
const KNOWN: [u8; 4] = [1, 7, 1, 0];

/// One opcode of an opcode list, as stored.
pub(crate) struct Opcode<'a> {
    pub id: u32,
    pub version: [u8; 4],
    pub flags: u32,
    pub params: &'a [u8],
}

impl Opcode<'_> {
    fn optional(&self) -> bool {
        self.flags & 1 != 0
    }

    fn preview_may_skip(&self) -> bool {
        self.flags & 2 != 0
    }

    fn version_text(&self) -> String {
        let v = self.version;
        format!("{}.{}.{}.{}", v[0], v[1], v[2], v[3])
    }
}

/// The opcodes of an opcode list (always big-endian: a count, then per
/// opcode its ID, version, flags, parameter length and parameters). An
/// opcode whose parameters run past the list ends it.
pub(crate) fn opcodes(list: &[u8]) -> Vec<Opcode<'_>> {
    let be =
        |at: usize| -> Option<u32> { Some(u32::from_be_bytes(*list.get(at..)?.first_chunk()?)) };
    let mut out = Vec::new();
    let Some(count) = be(0) else { return out };
    let mut at = 4usize;
    for _ in 0..count.min(1024) {
        let (Some(id), Some(version), Some(flags), Some(len)) =
            (be(at), be(at + 4), be(at + 8), be(at + 12))
        else {
            break;
        };
        let start = at + 16;
        let Some(params) = start
            .checked_add(len as usize)
            .and_then(|end| list.get(start..end))
        else {
            break;
        };
        out.push(Opcode {
            id,
            version: version.to_be_bytes(),
            flags,
            params,
        });
        at = start + len as usize;
    }
    out
}

/// The opcode IDs of an opcode list.
pub(crate) fn opcode_ids(list: &[u8]) -> Vec<u32> {
    opcodes(list).iter().map(|o| o.id).collect()
}

/// An opcode's name in the specification.
pub(crate) fn name(id: u32) -> String {
    match id {
        1 => "WarpRectilinear",
        2 => "WarpFisheye",
        3 => "FixVignetteRadial",
        4 => "FixBadPixelsConstant",
        5 => "FixBadPixelsList",
        6 => "TrimBounds",
        7 => "MapTable",
        8 => "MapPolynomial",
        9 => "GainMap",
        10 => "DeltaPerRow",
        11 => "DeltaPerColumn",
        12 => "ScalePerRow",
        13 => "ScalePerColumn",
        14 => "WarpRectilinear2",
        _ => return format!("opcode {id}"),
    }
    .to_string()
}

/// A list's opcodes with their parameters, as `probe` reports them.
pub(crate) fn describe(list: &[u8]) -> Vec<DngOpcode> {
    opcodes(list)
        .iter()
        .map(|o| {
            let (params, problem) = match parse(o) {
                Ok(p) => (Some(p), None),
                Err(e) => (None, Some(e)),
            };
            DngOpcode {
                id: o.id,
                name: name(o.id),
                version: o.version_text(),
                optional: o.optional(),
                preview_may_skip: o.preview_may_skip(),
                params,
                problem,
            }
        })
        .collect()
}

// ── parameters ───────────────────────────────────────────────────────────────

/// The most values one opcode's parameters may hold (a gain map's gains, a
/// table, bad points): far past any camera's, short of an allocation a
/// forged length could make hurt.
const MOST_VALUES: usize = 1 << 24;

/// A big-endian reader over an opcode's parameters.
struct Be<'a> {
    p: &'a [u8],
    at: usize,
}

impl Be<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let b = self
            .p
            .get(self.at..self.at + N)
            .and_then(|b| <[u8; N]>::try_from(b).ok())
            .ok_or_else(|| "its parameters are cut short".to_string())?;
        self.at += N;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32, String> {
        self.bytes().map(u32::from_be_bytes)
    }

    fn u16(&mut self) -> Result<u16, String> {
        self.bytes().map(u16::from_be_bytes)
    }

    fn f32(&mut self) -> Result<f32, String> {
        let v = self.bytes().map(f32::from_be_bytes)?;
        v.is_finite()
            .then_some(v)
            .ok_or_else(|| "a value that is not a finite number".to_string())
    }

    fn f64(&mut self) -> Result<f64, String> {
        let v = self.bytes().map(f64::from_be_bytes)?;
        v.is_finite()
            .then_some(v)
            .ok_or_else(|| "a value that is not a finite number".to_string())
    }

    fn f64s<const N: usize>(&mut self) -> Result<[f64; N], String> {
        let mut out = [0.0; N];
        for v in &mut out {
            *v = self.f64()?;
        }
        Ok(out)
    }

    /// `n` values of `each` bytes are still there (checked before
    /// allocating for them).
    fn room(&self, n: usize, each: usize) -> Result<(), String> {
        if n > MOST_VALUES {
            return Err(format!("{n} values (at most {MOST_VALUES})"));
        }
        if n * each > self.p.len().saturating_sub(self.at) {
            return Err("its parameters are cut short".to_string());
        }
        Ok(())
    }

    fn area(&mut self) -> Result<DngOpcodeArea, String> {
        let a = DngOpcodeArea {
            top: self.u32()?,
            left: self.u32()?,
            bottom: self.u32()?,
            right: self.u32()?,
            plane: self.u32()?,
            planes: self.u32()?,
            row_pitch: self.u32()?,
            col_pitch: self.u32()?,
        };
        if a.row_pitch == 0 || a.col_pitch == 0 {
            return Err("an area with a pitch of 0".to_string());
        }
        Ok(a)
    }

    /// A warp's coefficient-set count: 1, or one per plane (at most 4).
    fn sets(&mut self) -> Result<usize, String> {
        let n = self.u32()?;
        if !(1..=4).contains(&n) {
            return Err(format!("{n} coefficient sets (1 to 4)"));
        }
        Ok(n as usize)
    }
}

/// How many rows (or columns) `lo..hi` holds at `pitch`.
fn span_count(lo: u32, hi: u32, pitch: u32) -> usize {
    if hi <= lo {
        0
    } else {
        (hi - lo).div_ceil(pitch) as usize
    }
}

/// An opcode's parameters, in the specification's terms; the error says
/// what is wrong with them.
fn parse(o: &Opcode<'_>) -> Result<DngOpcodeParams, String> {
    let mut b = Be { p: o.params, at: 0 };
    Ok(match o.id {
        1 => {
            let n = b.sets()?;
            let mut planes = Vec::with_capacity(n);
            for _ in 0..n {
                planes.push(b.f64s::<6>()?);
            }
            DngOpcodeParams::WarpRectilinear {
                planes,
                centre: b.f64s()?,
            }
        }
        2 => {
            let n = b.sets()?;
            let mut planes = Vec::with_capacity(n);
            for _ in 0..n {
                planes.push(b.f64s::<4>()?);
            }
            DngOpcodeParams::WarpFisheye {
                planes,
                centre: b.f64s()?,
            }
        }
        3 => DngOpcodeParams::FixVignetteRadial {
            k: b.f64s()?,
            centre: b.f64s()?,
        },
        4 => {
            let constant = b.u32()?;
            let bayer_phase = phase(b.u32()?)?;
            DngOpcodeParams::FixBadPixelsConstant {
                constant,
                bayer_phase,
            }
        }
        5 => {
            let bayer_phase = phase(b.u32()?)?;
            let n_points = b.u32()? as usize;
            let n_rects = b.u32()? as usize;
            b.room(n_points, 8)?;
            let mut points = Vec::with_capacity(n_points);
            for _ in 0..n_points {
                points.push([b.u32()?, b.u32()?]);
            }
            b.room(n_rects, 16)?;
            let mut rects = Vec::with_capacity(n_rects);
            for _ in 0..n_rects {
                rects.push([b.u32()?, b.u32()?, b.u32()?, b.u32()?]);
            }
            DngOpcodeParams::FixBadPixelsList {
                bayer_phase,
                points,
                rects,
            }
        }
        6 => {
            let rect = [b.u32()?, b.u32()?, b.u32()?, b.u32()?];
            if rect[2] <= rect[0] || rect[3] <= rect[1] {
                return Err(format!("an empty rectangle {rect:?}"));
            }
            DngOpcodeParams::TrimBounds { rect }
        }
        7 => {
            let area = b.area()?;
            let n = b.u32()? as usize;
            if !(1..=65536).contains(&n) {
                return Err(format!("a table of {n} entries (1 to 65 536)"));
            }
            b.room(n, 2)?;
            let mut table = Vec::with_capacity(n);
            for _ in 0..n {
                table.push(b.u16()?);
            }
            DngOpcodeParams::MapTable { area, table }
        }
        8 => {
            let area = b.area()?;
            let degree = b.u32()? as usize;
            if degree > 8 {
                return Err(format!("a polynomial of degree {degree} (at most 8)"));
            }
            let mut coefficients = Vec::with_capacity(degree + 1);
            for _ in 0..=degree {
                coefficients.push(b.f64()?);
            }
            DngOpcodeParams::MapPolynomial { area, coefficients }
        }
        9 => {
            let area = b.area()?;
            let (points_v, points_h) = (b.u32()?, b.u32()?);
            let [spacing_v, spacing_h, origin_v, origin_h] = b.f64s()?;
            let map_planes = b.u32()?;
            if points_v == 0 || points_h == 0 || map_planes == 0 {
                return Err(format!(
                    "a map of {points_v} × {points_h} points and {map_planes} planes"
                ));
            }
            if (points_v > 1 && spacing_v <= 0.0) || (points_h > 1 && spacing_h <= 0.0) {
                return Err(format!(
                    "a map spacing of {spacing_v}, {spacing_h} (above 0)"
                ));
            }
            let n = (points_v as usize)
                .checked_mul(points_h as usize)
                .and_then(|n| n.checked_mul(map_planes as usize))
                .unwrap_or(usize::MAX);
            b.room(n, 4)?;
            let mut gains = Vec::with_capacity(n);
            for _ in 0..n {
                gains.push(b.f32()?);
            }
            DngOpcodeParams::GainMap(DngGainMap {
                area,
                points_v,
                points_h,
                spacing_v,
                spacing_h,
                origin_v,
                origin_h,
                map_planes,
                gains,
            })
        }
        10..=13 => {
            let area = b.area()?;
            let per_row = matches!(o.id, 10 | 12);
            let n = b.u32()? as usize;
            let expected = if per_row {
                span_count(area.top, area.bottom, area.row_pitch)
            } else {
                span_count(area.left, area.right, area.col_pitch)
            };
            if n != expected {
                return Err(format!(
                    "{n} values for the {expected} {} its area reaches",
                    if per_row { "rows" } else { "columns" }
                ));
            }
            b.room(n, 4)?;
            let mut values = Vec::with_capacity(n);
            for _ in 0..n {
                values.push(b.f32()?);
            }
            DngOpcodeParams::PerRowOrColumn {
                area,
                per_row,
                scale: o.id >= 12,
                values,
            }
        }
        14 => {
            let n = b.sets()?;
            let mut planes = Vec::with_capacity(n);
            for _ in 0..n {
                planes.push(DngWarpRectilinear2Plane {
                    radial: b.f64s()?,
                    tangential: b.f64s()?,
                    min_valid_radius: b.f64()?,
                    max_valid_radius: b.f64()?,
                });
            }
            let centre = b.f64s()?;
            let reciprocal_radial = b.u32()? != 0;
            DngOpcodeParams::WarpRectilinear2 {
                planes,
                centre,
                reciprocal_radial,
            }
        }
        _ => return Err("not an opcode this reader knows".to_string()),
    })
}

fn phase(p: u32) -> Result<u32, String> {
    (p <= 3)
        .then_some(p)
        .ok_or_else(|| format!("a BayerPhase of {p} (0 to 3)"))
}

/// The rectangle an opcode acts on, for its report line.
fn area_of(p: &DngOpcodeParams) -> Option<[u32; 4]> {
    let a = match p {
        DngOpcodeParams::MapTable { area, .. }
        | DngOpcodeParams::MapPolynomial { area, .. }
        | DngOpcodeParams::PerRowOrColumn { area, .. } => area,
        DngOpcodeParams::GainMap(g) => &g.area,
        DngOpcodeParams::TrimBounds { rect } => return Some(*rect),
        _ => return None,
    };
    Some([a.top, a.left, a.bottom, a.right])
}

// ── deciding ─────────────────────────────────────────────────────────────────

/// What a list runs on.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Frame {
    /// The buffer: rows of `width` photosites, `spp` samples each, packed.
    pub width: usize,
    pub spp: usize,
    /// The list's image inside it: the stored image for OpcodeList1, the
    /// active area for OpcodeList2.
    pub view: Area,
    /// The samples are floats now.
    pub float: bool,
    /// The file stored integers (OpcodeList2's deltas are then in
    /// 1/65 535 of the range, as the DNG SDK's 16-bit stage 2 reads them).
    pub integer_source: bool,
}

/// One opcode, decided before a sample is touched: its report line, and
/// its parameters when it runs.
pub(crate) struct Planned {
    line: DngOpcodeLine,
    run: Option<DngOpcodeParams>,
}

/// Decide each opcode of `list` (1 or 2) under `usage`: run, skip (the line
/// says why), or refuse the request.
/// `bayer`: the frame is a 2 × 2 Bayer colour filter array; `float`: its
/// samples are floats when the list runs.
pub(crate) fn plan(
    list: u8,
    bytes: &[u8],
    usage: OpcodeUse,
    bayer: bool,
    float: bool,
) -> Result<Vec<Planned>, PixlError> {
    let field = if list == 1 {
        "raw.dng_opcodes.list1"
    } else {
        "raw.dng_opcodes.list2"
    };
    let to_skip = format!("set {field} to OpcodeUse::Skip to develop without it");
    let mut out = Vec::new();
    for (i, o) in opcodes(bytes).iter().enumerate() {
        let what = format!("OpcodeList{list}'s opcode {i}, {}", name(o.id));
        let is_map = matches!(o.id, 7 | 8);
        let parsed = parse(o);
        let mut line = DngOpcodeLine {
            list,
            index: i as u32,
            id: o.id,
            name: name(o.id),
            optional: o.optional(),
            preview_may_skip: o.preview_may_skip(),
            ran: false,
            detail: String::new(),
            area: parsed.as_ref().ok().and_then(area_of),
        };
        let mut skip = |line: &mut DngOpcodeLine, why: String| {
            line.detail = why;
            out.push(Planned {
                line: line.clone(),
                run: None,
            });
        };
        if usage == OpcodeUse::Skip && !is_map {
            skip(&mut line, format!("skipped: {field} is Skip"));
            continue;
        }
        if o.version > KNOWN {
            let v = o.version_text();
            if o.optional() {
                skip(
                    &mut line,
                    format!(
                        "skipped: optional, and it states DNG {v}, past the 1.7.1 this reader was written to"
                    ),
                );
                continue;
            }
            return Err(if is_map {
                PixlError::unsupported(
                    "raw decode",
                    format!(
                        "a DNG whose {what} states DNG {v}, past the 1.7.1 PIXL's reader was written to, and is required: it says what the stored values mean"
                    ),
                )
            } else {
                PixlError::invalid(
                    field,
                    format!(
                        "{what} states DNG {v}, past the 1.7.1 PIXL's reader was written to, and the file marks it required; {to_skip}"
                    ),
                )
            });
        }
        let refusal = match (list, o.id) {
            (2, 4) => Some(
                "FixBadPixelsConstant marks bad photosites by a stored value, which OpcodeList2's linear reference values no longer hold".to_string(),
            ),
            (_, 4..=13) => None,
            _ => Some(format!("PIXL does not run {} on the mosaic", name(o.id))),
        };
        let refusal = refusal.or_else(|| {
            if !matches!(o.id, 4 | 5) {
                None
            } else if !bayer {
                Some(format!(
                    "{} is defined on a Bayer colour filter array, and this frame is not one",
                    name(o.id)
                ))
            } else if o.id == 4 && float {
                Some("FixBadPixelsConstant is defined on integer samples, and these are floating point".to_string())
            } else {
                None
            }
        });
        if let Some(why) = refusal {
            if o.optional() {
                skip(&mut line, format!("skipped: optional, and {why}"));
                continue;
            }
            return Err(PixlError::invalid(
                field,
                format!("{what}: {why}, and the file marks it required; {to_skip}"),
            ));
        }
        let params = match parsed {
            Ok(p) => p,
            Err(e) if o.optional() => {
                skip(
                    &mut line,
                    format!("skipped: optional, and its parameters do not read: {e}"),
                );
                continue;
            }
            Err(e) if is_map => return Err(err(format!("{what}: {e}"))),
            Err(e) => return Err(err(format!("{what}: {e} ({to_skip})"))),
        };
        out.push(Planned {
            line,
            run: Some(params),
        });
    }
    Ok(out)
}

/// Whether any opcode of a plan runs.
pub(crate) fn any_runs(planned: &[Planned]) -> bool {
    planned.iter().any(|p| p.run.is_some())
}

/// A plan's report lines without running it (nothing in it runs).
pub(crate) fn lines(planned: Vec<Planned>) -> Vec<DngOpcodeLine> {
    planned.into_iter().map(|p| p.line).collect()
}

/// The view a plan's running TrimBounds opcodes leave `view` in, folded in
/// order exactly as [`run`] narrows it (each rect clamped to the view it
/// meets, refused when it keeps nothing) — what a header-only geometry read
/// states for the frame the list leaves.
pub(crate) fn trimmed_view(planned: &[Planned], list: u8, view: Area) -> Result<Area, PixlError> {
    let mut view = view;
    for p in planned {
        if let Some(DngOpcodeParams::TrimBounds { rect }) = &p.run {
            let [t, l, b, r] = rect.map(|v| v as usize);
            let (b, r) = (b.min(view.height), r.min(view.width));
            if b <= t || r <= l {
                return Err(err(format!(
                    "OpcodeList{list}'s TrimBounds {rect:?} keeps nothing of its {}×{} image",
                    view.width, view.height
                )));
            }
            view = Area {
                x: view.x + l,
                y: view.y + t,
                width: r - l,
                height: b - t,
            };
        }
    }
    Ok(view)
}

// ── running ──────────────────────────────────────────────────────────────────

/// Run what [`plan`] kept, in order, on `data` (`frame` describes it).
/// Returns the report lines and the list's image as the list leaves it (a
/// TrimBounds narrows it).
pub(crate) fn run(
    list: u8,
    planned: Vec<Planned>,
    data: &mut SampleData<'static>,
    frame: Frame,
    threads: usize,
) -> Result<(Vec<DngOpcodeLine>, Area), PixlError> {
    let mut view = frame.view;
    let mut out = Vec::with_capacity(planned.len());
    for p in planned {
        let mut line = p.line;
        if let Some(params) = p.run {
            let f = Frame {
                view,
                float: matches!(data, SampleData::F32(_)),
                ..frame
            };
            line.detail = apply(list, &params, data, &f, threads, &mut view)?;
            line.ran = true;
        }
        out.push(line);
    }
    Ok((out, view))
}

/// How a list's results are held to its image's range (chapter 7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Clip {
    /// OpcodeList1: integers rounded into `0..=65535`, floats into `0..=1`.
    Stored,
    /// OpcodeList2: at most 1 (sensor clip), negatives kept (decided
    /// 2026-10-03: the spec clips to `0..=1`, but Scene keeps
    /// read noise below black).
    Top,
}

/// A sample an opcode reads and writes.
trait Sample: Copy + Send + Sync {
    fn get(self) -> f64;
    /// `v` held to `clip`, and whether it had to be.
    fn put(v: f64, clip: Clip) -> (Self, bool);
    /// A value map's result (`lut` for integers, the map itself for floats).
    fn mapped(self, map: &ValueMap, lut: &[u16]) -> Self;
}

impl Sample for u16 {
    fn get(self) -> f64 {
        f64::from(self)
    }

    fn put(v: f64, _: Clip) -> (u16, bool) {
        let r = v.round();
        if r < 0.0 {
            (0, true)
        } else if r > 65535.0 {
            (65535, true)
        } else {
            (r as u16, false)
        }
    }

    fn mapped(self, _: &ValueMap, lut: &[u16]) -> u16 {
        lut[usize::from(self)]
    }
}

impl Sample for f32 {
    fn get(self) -> f64 {
        f64::from(self)
    }

    fn put(v: f64, clip: Clip) -> (f32, bool) {
        if v > 1.0 {
            (1.0, true)
        } else if clip == Clip::Stored && v < 0.0 {
            (0.0, true)
        } else {
            (v as f32, false)
        }
    }

    fn mapped(self, map: &ValueMap, _: &[u16]) -> f32 {
        map.eval(f64::from(self)) as f32
    }
}

/// Samples an opcode wrote, and how many of them it clipped.
#[derive(Debug, Default, Clone, Copy)]
struct Counts {
    samples: u64,
    clipped: u64,
}

impl Counts {
    fn add(self, o: Counts) -> Counts {
        Counts {
            samples: self.samples + o.samples,
            clipped: self.clipped + o.clipped,
        }
    }

    fn text(self, clip: Clip) -> String {
        let mut s = format!("over {} samples", self.samples);
        if self.clipped > 0 {
            s += &format!(
                ", {} clipped {}",
                self.clipped,
                match clip {
                    Clip::Stored => "to the stored range",
                    Clip::Top => "at 1",
                }
            );
        }
        s
    }
}

/// The view-relative rows (or columns) `lo..hi` at `pitch` reaches in a
/// side of `size`: start, end and step.
fn span(lo: u32, hi: u32, pitch: u32, size: usize) -> (usize, usize, usize) {
    let end = (hi as usize).min(size);
    (lo as usize, end, pitch.max(1) as usize)
}

/// The view-relative columns an area reaches.
fn columns(area: &DngOpcodeArea, view: Area) -> Vec<usize> {
    let (start, end, step) = span(area.left, area.right, area.col_pitch, view.width);
    if start >= end {
        return Vec::new();
    }
    (start..end).step_by(step).collect()
}

/// The planes an area reaches.
fn planes(area: &DngOpcodeArea, spp: usize) -> std::ops::Range<usize> {
    let lo = (area.plane as usize).min(spp);
    lo..(area.plane as usize)
        .saturating_add(area.planes as usize)
        .min(spp)
}

/// `op(row, that buffer row's samples)` for each row `area` reaches (`row`
/// relative to the view), in runs of rows on `threads`; the counts summed.
fn each_row<T: Send + 'static>(
    d: &mut [T],
    f: &Frame,
    area: &DngOpcodeArea,
    threads: usize,
    op: impl Fn(usize, &mut [T]) -> Counts + Sync,
) -> Counts {
    let (start, end, step) = span(area.top, area.bottom, area.row_pitch, f.view.height);
    let stride = f.width * f.spp;
    if start >= end || stride == 0 {
        return Counts::default();
    }
    let view_y = f.view.y;
    par::map_runs_min(
        d,
        stride,
        par::min_rows(f.width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, run| {
            let mut c = Counts::default();
            for (k, row) in run.chunks_mut(stride).enumerate() {
                let Some(rel) = (first + k).checked_sub(view_y) else {
                    continue;
                };
                if rel >= start && rel < end && (rel - start).is_multiple_of(step) {
                    c = c.add(op(rel, row));
                }
            }
            c
        },
    )
    .into_iter()
    .fold(Counts::default(), Counts::add)
}

/// Run one opcode; its report line's detail.
fn apply(
    list: u8,
    params: &DngOpcodeParams,
    data: &mut SampleData<'static>,
    f: &Frame,
    threads: usize,
    view: &mut Area,
) -> Result<String, PixlError> {
    let clip = if list == 1 { Clip::Stored } else { Clip::Top };
    macro_rules! on_samples {
        ($fn:ident($($arg:expr_2021),*)) => {
            match data {
                SampleData::U16(d) => $fn(d.to_mut(), $($arg),*),
                SampleData::F32(d) => $fn(d, $($arg),*),
            }
        };
    }
    Ok(match params {
        DngOpcodeParams::TrimBounds { rect } => {
            let [t, l, b, r] = rect.map(|v| v as usize);
            let (b, r) = (b.min(view.height), r.min(view.width));
            if b <= t || r <= l {
                return Err(err(format!(
                    "OpcodeList{list}'s TrimBounds {rect:?} keeps nothing of its {}×{} image",
                    view.width, view.height
                )));
            }
            *view = Area {
                x: view.x + l,
                y: view.y + t,
                width: r - l,
                height: b - t,
            };
            format!("trimmed to {}×{} at ({l}, {t})", r - l, b - t)
        }
        DngOpcodeParams::MapTable { area, table } => {
            let map = ValueMap::Table(table.clone());
            let c = on_samples!(value_map(f, area, &map, threads));
            format!("a table of {} entries {}", table.len(), c.text(clip))
        }
        DngOpcodeParams::MapPolynomial { area, coefficients } => {
            let map = ValueMap::Polynomial(coefficients.clone());
            let c = on_samples!(value_map(f, area, &map, threads));
            format!(
                "a polynomial of degree {} {}",
                coefficients.len() - 1,
                c.text(clip)
            )
        }
        DngOpcodeParams::GainMap(g) => {
            let c = on_samples!(gain_map(f, g, clip, threads));
            let (lo, hi) = g
                .gains
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            format!(
                "gains {lo:.4}..{hi:.4} from a {} × {} map of {} plane(s) {}",
                g.points_v,
                g.points_h,
                g.map_planes,
                c.text(clip)
            )
        }
        DngOpcodeParams::PerRowOrColumn {
            area,
            per_row,
            scale,
            values,
        } => {
            // The SDK's units: code values in OpcodeList1, 1/65 535 of the
            // range in an integer DNG's OpcodeList2, as stored for floats.
            let unit = if list == 2 && f.integer_source && !scale {
                1.0 / 65535.0
            } else {
                1.0
            };
            let c = on_samples!(per_row_or_column(
                f, area, *per_row, *scale, values, unit, clip, threads
            ));
            let (lo, hi) = values
                .iter()
                .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            format!(
                "{} {lo}..{hi} {}",
                if *scale { "scales" } else { "deltas" },
                c.text(clip)
            )
        }
        DngOpcodeParams::FixBadPixelsConstant {
            constant,
            bayer_phase,
        } => {
            let SampleData::U16(d) = data else {
                return Err(err("FixBadPixelsConstant on floating-point samples"));
            };
            let (patched, kept) = bad_constant(d.to_mut(), f, *constant, *bayer_phase, threads);
            let mut s = format!("{patched} photosites at {constant} patched");
            if kept > 0 {
                s += &format!(", {kept} with no good neighbour kept");
            }
            s
        }
        DngOpcodeParams::FixBadPixelsList {
            bayer_phase,
            points,
            rects,
        } => {
            let b = on_samples!(bad_list(f, *bayer_phase, points, rects, clip, threads))?;
            let mut s = format!(
                "{} points and {} rectangles: {} photosites patched",
                points.len(),
                rects.len(),
                b.patched
            );
            if b.kept > 0 {
                s += &format!(", {} with no good neighbour kept", b.kept);
            }
            if b.outside > 0 {
                s += &format!(", {} outside the image left alone", b.outside);
            }
            s
        }
        _ => return Err(err("an opcode PIXL does not run on the mosaic")),
    })
}

// ── the value maps ───────────────────────────────────────────────────────────

/// A MapTable (7) or MapPolynomial (8).
enum ValueMap {
    Table(Vec<u16>),
    Polynomial(Vec<f64>),
}

impl ValueMap {
    /// The map of a value in `0..=1`, clipped to it (each opcode's result
    /// is clipped to the logical range).
    fn eval(&self, x: f64) -> f64 {
        let y = match self {
            ValueMap::Table(t) => {
                let i = ((x.clamp(0.0, 1.0) * 65535.0).round() as usize).min(t.len() - 1);
                f64::from(t[i]) / 65535.0
            }
            // Horner, coefficients from the constant term up.
            ValueMap::Polynomial(c) => c.iter().rev().fold(0.0, |acc, &k| acc * x + k),
        };
        y.clamp(0.0, 1.0)
    }
}

/// A value map over its area. Integers are read as `v / 65535`, through a
/// table made once per code.
fn value_map<T: Sample + 'static>(
    d: &mut [T],
    f: &Frame,
    area: &DngOpcodeArea,
    map: &ValueMap,
    threads: usize,
) -> Counts {
    let lut: Vec<u16> = if f.float {
        Vec::new()
    } else {
        (0..=65535u32)
            .map(|v| (map.eval(f64::from(v) / 65535.0) * 65535.0).round() as u16)
            .collect()
    };
    let cols = columns(area, f.view);
    let planes = planes(area, f.spp);
    each_row(d, f, area, threads, |_, row| {
        for &c in &cols {
            let at = (f.view.x + c) * f.spp;
            for k in planes.clone() {
                row[at + k] = row[at + k].mapped(map, &lut);
            }
        }
        Counts {
            samples: (cols.len() * planes.len()) as u64,
            clipped: 0,
        }
    })
}

// ── GainMap ──────────────────────────────────────────────────────────────────

/// Where a pixel's centre falls among a map's points along one axis: the
/// two points either side and the fraction between them, the edge points
/// carried past the map (the DNG SDK's `dng_gain_map_interpolator`).
fn map_axis(
    pos: usize,
    size: usize,
    origin: f64,
    spacing: f64,
    points: u32,
) -> (usize, usize, f64) {
    if points <= 1 {
        return (0, 0, 0.0);
    }
    let x = ((pos as f64 + 0.5) / size as f64 - origin) / spacing;
    let last = (points - 1) as usize;
    if x.is_nan() || x <= 0.0 {
        (0, 0, 0.0)
    } else if x >= last as f64 {
        (last, last, 0.0)
    } else {
        let i = x.floor() as usize;
        (i, i + 1, x - i as f64)
    }
}

fn gain_map<T: Sample + 'static>(
    d: &mut [T],
    f: &Frame,
    g: &DngGainMap,
    clip: Clip,
    threads: usize,
) -> Counts {
    let cols = columns(&g.area, f.view);
    let planes = planes(&g.area, f.spp);
    let at_col: Vec<(usize, usize, f64)> = cols
        .iter()
        .map(|&c| map_axis(c, f.view.width, g.origin_h, g.spacing_h, g.points_h))
        .collect();
    let (ph, mp) = (g.points_h as usize, g.map_planes as usize);
    let entry = |v: usize, h: usize, p: usize| f64::from(g.gains[(v * ph + h) * mp + p]);
    each_row(d, f, &g.area, threads, |r, row| {
        let (j0, j1, fr) = map_axis(r, f.view.height, g.origin_v, g.spacing_v, g.points_v);
        let mut n = Counts::default();
        for (&c, &(i0, i1, fc)) in cols.iter().zip(&at_col) {
            let at = (f.view.x + c) * f.spp;
            for k in planes.clone() {
                let p = k.min(mp - 1);
                // Rows first, then columns, as the SDK blends.
                let a = entry(j0, i0, p) * (1.0 - fr) + entry(j1, i0, p) * fr;
                let b = entry(j0, i1, p) * (1.0 - fr) + entry(j1, i1, p) * fr;
                let gain = a * (1.0 - fc) + b * fc;
                let (v, clipped) = T::put(row[at + k].get() * gain, clip);
                row[at + k] = v;
                n.samples += 1;
                n.clipped += u64::from(clipped);
            }
        }
        n
    })
}

// ── DeltaPerRow/Column, ScalePerRow/Column ───────────────────────────────────

#[expect(clippy::too_many_arguments)]
fn per_row_or_column<T: Sample + 'static>(
    d: &mut [T],
    f: &Frame,
    area: &DngOpcodeArea,
    per_row: bool,
    scale: bool,
    values: &[f32],
    unit: f64,
    clip: Clip,
    threads: usize,
) -> Counts {
    let cols = columns(area, f.view);
    let planes = planes(area, f.spp);
    let step_r = area.row_pitch as usize;
    each_row(d, f, area, threads, |r, row| {
        let row_value = per_row.then(|| f64::from(values[(r - area.top as usize) / step_r]));
        let mut n = Counts::default();
        for (j, &c) in cols.iter().enumerate() {
            let value = row_value.unwrap_or_else(|| f64::from(values[j]));
            let at = (f.view.x + c) * f.spp;
            for k in planes.clone() {
                let x = row[at + k].get();
                let y = if scale { x * value } else { x + value * unit };
                let (v, clipped) = T::put(y, clip);
                row[at + k] = v;
                n.samples += 1;
                n.clipped += u64::from(clipped);
            }
        }
        n
    })
}

// ── the bad-pixel opcodes ────────────────────────────────────────────────────

/// Whether the photosite at view-relative `(row, col)` is green, by the
/// BayerPhase: the colour of the image's top-left photosite, 0 red, 1 green
/// on a red row, 2 green on a blue row, 3 blue (the specification's
/// reading; the DNG SDK's `IsGreen` tests the opposite parity).
fn is_green(row: usize, col: usize, phase: u32) -> bool {
    (row + col).is_multiple_of(2) == matches!(phase, 1 | 2)
}

/// A green photosite's nearest same-colour neighbours.
const DIAGONAL: [(isize, isize); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
/// A photosite's same-colour neighbours two away along the rows and columns.
const AXIAL: [(isize, isize); 4] = [(-2, 0), (2, 0), (0, -2), (0, 2)];
/// Two away along the diagonals.
const DIAGONAL_TWO: [(isize, isize); 4] = [(-2, -2), (-2, 2), (2, -2), (2, 2)];

/// The view-relative neighbour of `(r, c)` at `(dr, dc)`, if inside the view.
fn neighbour(r: usize, c: usize, (dr, dc): (isize, isize), view: Area) -> Option<(usize, usize)> {
    let r = r.checked_add_signed(dr)?;
    let c = c.checked_add_signed(dc)?;
    (r < view.height && c < view.width).then_some((r, c))
}

/// FixBadPixelsConstant: the photosites patched, and those left as they
/// were for want of a good neighbour.
fn bad_constant(d: &mut [u16], f: &Frame, constant: u32, phase: u32, threads: usize) -> (u64, u64) {
    let v = f.view;
    let w = f.width;
    let src: &[u16] = d;
    let at = |r: usize, c: usize| (v.y + r) * w + v.x + c;
    let runs = par::map_ranges_min(
        v.height,
        par::min_rows(v.width),
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut fixes = Vec::new();
            let mut kept = 0u64;
            for r in first..first + count {
                for c in 0..v.width {
                    if u32::from(src[at(r, c)]) != constant {
                        continue;
                    }
                    let ring: &[(isize, isize)] = if is_green(r, c, phase) {
                        &DIAGONAL
                    } else {
                        &AXIAL
                    };
                    let (mut total, mut n) = (0u32, 0u32);
                    for &o in ring {
                        if let Some((nr, nc)) = neighbour(r, c, o, v) {
                            let value = src[at(nr, nc)];
                            if u32::from(value) != constant {
                                total += u32::from(value);
                                n += 1;
                            }
                        }
                    }
                    // The DNG SDK's rounded mean; none to take it from, kept.
                    match (total + n / 2).checked_div(n) {
                        Some(mean) => fixes.push((at(r, c), mean as u16)),
                        None => kept += 1,
                    }
                }
            }
            (fixes, kept)
        },
    );
    let (mut patched, mut kept) = (0u64, 0u64);
    for (fixes, k) in runs {
        kept += k;
        patched += fixes.len() as u64;
        for (i, value) in fixes {
            d[i] = value;
        }
    }
    (patched, kept)
}

/// What FixBadPixelsList did.
struct BadList {
    patched: u64,
    kept: u64,
    outside: u64,
}

fn bad_list<T: Sample>(
    d: &mut [T],
    f: &Frame,
    phase: u32,
    points: &[[u32; 2]],
    rects: &[[u32; 4]],
    clip: Clip,
    threads: usize,
) -> Result<BadList, PixlError> {
    let v = f.view;
    let w = f.width;
    let mut outside = 0u64;
    let rects: Vec<[usize; 4]> = rects
        .iter()
        .filter_map(|q| {
            let [t, l, b, r] = q.map(|x| x as usize);
            let (b, r) = (b.min(v.height), r.min(v.width));
            let inside = b > t && r > l;
            if !inside {
                outside += 1;
            }
            inside.then_some([t, l, b, r])
        })
        .collect();
    // Each rectangle's area is walked once, so their sum is held to the
    // image: a list of many whole-frame rectangles would otherwise take
    // hours.
    let area = v.width.saturating_mul(v.height);
    let covered = rects.iter().fold(0usize, |n, q| {
        n.saturating_add((q[2] - q[0]).saturating_mul(q[3] - q[1]))
    });
    if covered > area {
        return Err(err(format!(
            "FixBadPixelsList rectangles of {covered} photosites on an image of {area}"
        )));
    }
    // Each bad photosite once: `POINT`, or one past the first rectangle
    // that holds it.
    const GOOD: u32 = 0;
    const POINT: u32 = u32::MAX;
    let mut owner = vec![GOOD; area];
    for (k, q) in rects.iter().enumerate() {
        for r in q[0]..q[2] {
            for o in &mut owner[r * v.width + q[1]..r * v.width + q[3]] {
                if *o == GOOD {
                    *o = k as u32 + 1;
                }
            }
        }
    }
    let mut pts: Vec<(usize, usize)> = points
        .iter()
        .filter_map(|&[r, c]| {
            let (r, c) = (r as usize, c as usize);
            let inside = r < v.height && c < v.width;
            if !inside {
                outside += 1;
            }
            inside.then_some((r, c))
        })
        .collect();
    pts.sort_unstable();
    pts.dedup();
    // The points outside every rectangle, then the rectangles' photosites.
    pts.retain(|&(r, c)| owner[r * v.width + c] == GOOD);
    for &(r, c) in &pts {
        owner[r * v.width + c] = POINT;
    }
    let bad = |r: usize, c: usize| owner[r * v.width + c] != GOOD;

    let src: &[T] = d;
    let value = |r: usize, c: usize| src[((v.y + r) * w + v.x + c) * f.spp].get();
    // The mean of the good neighbours in the first ring that has any.
    let from_rings = |r: usize, c: usize| -> Option<f64> {
        let rings: &[&[(isize, isize)]] = if is_green(r, c, phase) {
            &[&DIAGONAL, &AXIAL, &DIAGONAL_TWO]
        } else {
            &[&AXIAL, &DIAGONAL_TWO]
        };
        rings.iter().find_map(|ring| {
            let good: Vec<f64> = ring
                .iter()
                .filter_map(|&o| neighbour(r, c, o, v))
                .filter(|&(nr, nc)| !bad(nr, nc))
                .map(|(nr, nc)| value(nr, nc))
                .collect();
            (!good.is_empty()).then(|| good.iter().sum::<f64>() / good.len() as f64)
        })
    };
    // Across a rectangle along one axis: the nearest good photosite of the
    // same colour each side (two apart keeps the colour), weighted by
    // distance. `targets` are `(line, position)` sorted by line; each line
    // is walked once each way, so the work is the image's, whatever the
    // rectangles.
    let along = |targets: &[(usize, usize)], vertical: bool| -> Vec<Option<f64>> {
        let size = if vertical { v.height } else { v.width };
        let at = |line: usize, p: usize| if vertical { (p, line) } else { (line, p) };
        let lines: Vec<&[(usize, usize)]> = targets.chunk_by(|a, b| a.0 == b.0).collect();
        let threads = crate::par::Threads::Scoped(threads as u32);
        par::map_ranges_min(
            lines.len(),
            par::min_rows(size),
            &threads,
            |first, count| {
                let mut out = Vec::new();
                let (mut below, mut above) = (vec![None; size], vec![None; size]);
                for targets in &lines[first..first + count] {
                    let line = targets[0].0;
                    // The nearest good position at or before (after) each one,
                    // two apart.
                    for p in 0..size {
                        let (r, c) = at(line, p);
                        below[p] = if bad(r, c) {
                            p.checked_sub(2).and_then(|q| below[q])
                        } else {
                            Some(p)
                        };
                    }
                    for p in (0..size).rev() {
                        let (r, c) = at(line, p);
                        above[p] = if bad(r, c) {
                            above.get(p + 2).copied().flatten()
                        } else {
                            Some(p)
                        };
                    }
                    out.extend(targets.iter().map(|&(_, p)| {
                        let near = |q: usize| {
                            let (r, c) = at(line, q);
                            (value(r, c), p.abs_diff(q))
                        };
                        match (below[p].map(near), above[p].map(near)) {
                            (Some((a, da)), Some((b, db))) => {
                                Some((a * db as f64 + b * da as f64) / (da + db) as f64)
                            }
                            (Some((a, _)), None) | (None, Some((a, _))) => Some(a),
                            (None, None) => None,
                        }
                    }));
                }
                out
            },
        )
        .into_iter()
        .flatten()
        .collect()
    };

    // What each target takes: `None` where there is nothing good to take.
    let mut taken: Vec<(usize, Option<f64>)> = Vec::with_capacity(pts.len() + covered);
    let index = |r: usize, c: usize| ((v.y + r) * w + v.x + c) * f.spp;
    for run in par::map_ranges(pts.len(), threads, |first, count| {
        pts[first..first + count]
            .iter()
            .map(|&(r, c)| (index(r, c), from_rings(r, c)))
            .collect::<Vec<_>>()
    }) {
        taken.extend(run);
    }
    // Rectangle photosites by the axis their rectangle is crossed first,
    // then, where that line holds nothing good, by the other.
    let mut first_pass: [Vec<(usize, usize)>; 2] = Default::default();
    for (k, q) in rects.iter().enumerate() {
        let vertical = q[2] - q[0] <= q[3] - q[1];
        for r in q[0]..q[2] {
            for c in q[1]..q[3] {
                if owner[r * v.width + c] == k as u32 + 1 {
                    let target = if vertical { (c, r) } else { (r, c) };
                    first_pass[usize::from(vertical)].push(target);
                }
            }
        }
    }
    for (axis, mut targets) in first_pass.into_iter().enumerate() {
        let vertical = axis == 1;
        targets.sort_unstable();
        let mut rest = Vec::new();
        for (&(line, p), x) in targets.iter().zip(along(&targets, vertical)) {
            let (r, c) = if vertical { (p, line) } else { (line, p) };
            match x {
                Some(x) => taken.push((index(r, c), Some(x))),
                None => rest.push((p, line)),
            }
        }
        rest.sort_unstable();
        for (&(line, p), x) in rest.iter().zip(along(&rest, !vertical)) {
            let (r, c) = if vertical { (line, p) } else { (p, line) };
            taken.push((index(r, c), x));
        }
    }
    let (mut patched, mut kept) = (0u64, 0u64);
    for (i, value) in taken {
        match value {
            Some(x) => {
                d[i] = T::put(x, clip).0;
                patched += 1;
            }
            None => kept += 1,
        }
    }
    Ok(BadList {
        patched,
        kept,
        outside,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::borrow::Cow;

    /// One opcode as stored: ID, version 1.3, `flags`, then its parameters.
    fn op(id: u32, flags: u32, params: &[u8]) -> Vec<u8> {
        let mut v = id.to_be_bytes().to_vec();
        v.extend_from_slice(&0x0103_0000u32.to_be_bytes());
        v.extend_from_slice(&flags.to_be_bytes());
        v.extend_from_slice(&(params.len() as u32).to_be_bytes());
        v.extend_from_slice(params);
        v
    }

    fn list(ops: &[Vec<u8>]) -> Vec<u8> {
        let mut v = (ops.len() as u32).to_be_bytes().to_vec();
        for o in ops {
            v.extend_from_slice(o);
        }
        v
    }

    fn be32(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_be_bytes()).collect()
    }

    fn area(a: [u32; 8]) -> Vec<u8> {
        be32(&a)
    }

    fn whole(w: usize, h: usize) -> Area {
        Area {
            x: 0,
            y: 0,
            width: w,
            height: h,
        }
    }

    fn frame(w: usize, view: Area, float: bool, integer_source: bool) -> Frame {
        Frame {
            width: w,
            spp: 1,
            view,
            float,
            integer_source,
        }
    }

    /// Plan and run `bytes` as list `n` (Apply) over `data`.
    fn apply_list(
        n: u8,
        bytes: &[u8],
        data: &mut SampleData<'static>,
        f: Frame,
        threads: usize,
    ) -> (Vec<DngOpcodeLine>, Area) {
        let float = matches!(data, SampleData::F32(_));
        let planned = plan(n, bytes, OpcodeUse::Apply, true, float).unwrap();
        run(n, planned, data, f, threads).unwrap()
    }

    fn f32s(d: &SampleData<'_>) -> Vec<f32> {
        match d {
            SampleData::F32(v) => v.clone(),
            SampleData::U16(v) => v.iter().map(|&x| f32::from(x)).collect(),
        }
    }

    /// A GainMap's parameters: `area`, a `pv × ph` grid of one plane.
    #[allow(clippy::too_many_arguments)]
    fn gain_params(
        a: [u32; 8],
        pv: u32,
        ph: u32,
        spacing: [f64; 2],
        origin: [f64; 2],
        gains: &[f32],
    ) -> Vec<u8> {
        let mut p = area(a);
        p.extend(be32(&[pv, ph]));
        for v in [spacing[0], spacing[1], origin[0], origin[1]] {
            p.extend(v.to_be_bytes());
        }
        p.extend(be32(&[1]));
        for g in gains {
            p.extend(g.to_be_bytes());
        }
        p
    }

    #[test]
    fn bad_pixel_rectangles_past_the_images_area_are_refused() {
        // Point count 0, two rectangles: each the whole 8 x 6 frame.
        let mut p = be32(&[1, 0, 2]);
        p.extend(be32(&[0, 0, 6, 8, 0, 0, 6, 8]));
        let bytes = list(&[op(5, 0, &p)]);
        let planned = plan(1, &bytes, OpcodeUse::Apply, true, false).unwrap();
        let mut data = SampleData::U16(Cow::Owned(vec![100; 48]));
        let f = frame(8, whole(8, 6), false, true);
        assert!(run(1, planned, &mut data, f, 3).is_err());
        // One whole-frame rectangle has nothing good to take: all kept.
        let mut p = be32(&[1, 0, 1]);
        p.extend(be32(&[0, 0, 6, 8]));
        let (lines, _) = apply_list(1, &list(&[op(5, 0, &p)]), &mut data, f, 3);
        assert!(
            lines[0].detail.contains("48 with no good neighbour kept"),
            "{lines:?}"
        );
        assert_eq!(f32s(&data), vec![100.0; 48]);
    }

    #[test]
    fn a_gain_map_is_the_specifications_bilinear_grid() {
        // A 9 × 7 frame; a 3 × 4 map from (0.1, 0.05), a third and a
        // quarter apart; over rows 1.. and columns 2.. at a pitch of 2.
        let (w, h) = (9usize, 7usize);
        let gains: Vec<f32> = (0..12).map(|i| 1.0 + 0.1 * i as f32).collect();
        let (spacing, origin) = ([1.0 / 3.0, 0.25], [0.1, 0.05]);
        let a = [1, 2, 7, 9, 0, 1, 2, 2];
        let bytes = list(&[op(9, 0, &gain_params(a, 3, 4, spacing, origin, &gains))]);
        let input: Vec<f32> = (0..w * h).map(|i| 0.02 * i as f32 - 0.3).collect();
        let mut data = SampleData::F32(input.clone());
        let (lines, _) = apply_list(2, &bytes, &mut data, frame(w, whole(w, h), true, true), 3);
        assert!(lines[0].ran, "{lines:?}");
        // The specification's formula, written out on its own.
        let at = |pos: usize, size: usize, o: f64, s: f64, n: usize| -> f64 {
            (((pos as f64 + 0.5) / size as f64 - o) / s).clamp(0.0, (n - 1) as f64)
        };
        let got = f32s(&data);
        for r in 0..h {
            for c in 0..w {
                let i = r * w + c;
                let reached =
                    r >= 1 && (r - 1).is_multiple_of(2) && c >= 2 && (c - 2).is_multiple_of(2);
                if !reached {
                    assert_eq!(got[i].to_bits(), input[i].to_bits(), "({r}, {c}) untouched");
                    continue;
                }
                let y = at(r, h, origin[0], spacing[0], 3);
                let x = at(c, w, origin[1], spacing[1], 4);
                let (y0, x0) = (y.floor() as usize, x.floor() as usize);
                let (y1, x1) = ((y0 + 1).min(2), (x0 + 1).min(3));
                let g = |v: usize, u: usize| f64::from(gains[v * 4 + u]);
                let (fy, fx) = (y - y0 as f64, x - x0 as f64);
                let gain = (g(y0, x0) * (1.0 - fy) + g(y1, x0) * fy) * (1.0 - fx)
                    + (g(y0, x1) * (1.0 - fy) + g(y1, x1) * fy) * fx;
                // OpcodeList2: clipped at 1 only, negatives kept.
                let want = (f64::from(input[i]) * gain).min(1.0);
                assert!(
                    (f64::from(got[i]) - want).abs() < 1e-6,
                    "({r}, {c}): {} for {want}",
                    got[i]
                );
            }
        }
        assert!(got[w + 2] < 0.0, "a negative is kept: {}", got[w + 2]);
        assert!(got.contains(&1.0), "a result above 1 is clipped at 1");
    }

    #[test]
    fn a_one_point_map_is_one_gain_and_a_plane_past_the_maps_takes_its_last() {
        // Three samples a photosite, a map of one plane over planes 0..3.
        let mut p = area([0, 0, 2, 2, 0, 3, 1, 1]);
        p.extend(be32(&[1, 1]));
        for v in [0.0f64, 0.0, 0.0, 0.0] {
            p.extend(v.to_be_bytes());
        }
        p.extend(be32(&[1]));
        p.extend(1.5f32.to_be_bytes());
        let bytes = list(&[op(9, 0, &p)]);
        let mut data = SampleData::F32(vec![0.25; 12]);
        let f = Frame {
            spp: 3,
            ..frame(2, whole(2, 2), true, true)
        };
        apply_list(2, &bytes, &mut data, f, 1);
        assert_eq!(f32s(&data), vec![0.375; 12]);
    }

    #[test]
    fn deltas_and_scales_per_row_and_column_in_each_lists_units() {
        let (w, h) = (6usize, 4usize);
        let rows = [10.0f32, -20.0]; // rows 0 and 2 (pitch 2)
        let cols = [1.5f32, 2.0, 0.5]; // columns 1, 3, 5
        let mut delta = area([0, 0, 4, 6, 0, 1, 2, 1]);
        delta.extend(be32(&[2]));
        rows.iter().for_each(|v| delta.extend(v.to_be_bytes()));
        let mut scale = area([0, 1, 4, 6, 0, 1, 1, 2]);
        scale.extend(be32(&[3]));
        cols.iter().for_each(|v| scale.extend(v.to_be_bytes()));
        let bytes = list(&[op(10, 0, &delta), op(13, 0, &scale)]);
        let input: Vec<u16> = (0..(w * h) as u16).map(|i| 1000 + 7 * i).collect();

        // OpcodeList1, integers: deltas in code values, rounded once each.
        let mut data = SampleData::U16(Cow::Owned(input.clone()));
        apply_list(1, &bytes, &mut data, frame(w, whole(w, h), false, true), 2);
        let got = f32s(&data);
        for r in 0..h {
            for c in 0..w {
                let mut v = f64::from(input[r * w + c]);
                if r.is_multiple_of(2) {
                    v = (v + f64::from(rows[r / 2])).round();
                }
                if c % 2 == 1 {
                    v = (v * f64::from(cols[c / 2])).round();
                }
                assert_eq!(f64::from(got[r * w + c]), v, "({r}, {c})");
            }
        }

        // OpcodeList2 of an integer DNG: deltas in 1/65 535 of the range.
        let unit: Vec<f32> = input.iter().map(|&v| f32::from(v) / 65535.0).collect();
        let mut data = SampleData::F32(unit.clone());
        apply_list(2, &bytes, &mut data, frame(w, whole(w, h), true, true), 2);
        let got = f32s(&data);
        let r0c0 = f64::from(unit[0]) + 10.0 / 65535.0;
        assert!((f64::from(got[0]) - r0c0).abs() < 1e-7, "{}", got[0]);
        // ... and as stored for a float DNG.
        let mut data = SampleData::F32(vec![0.5; w * h]);
        apply_list(2, &bytes, &mut data, frame(w, whole(w, h), true, false), 2);
        let got = f32s(&data);
        assert_eq!(got[0], 1.0, "0.5 + 10, clipped at 1");
        assert_eq!(got[2 * w], -19.5, "0.5 − 20, kept below 0");
        assert_eq!(got[w + 1], 0.75, "row 1 has no delta; column 1 × 1.5");
    }

    #[test]
    fn each_list_holds_its_results_to_its_range() {
        let a = [0, 0, 1, 4, 0, 1, 1, 1];
        let mut p = area(a);
        p.extend(be32(&[1]));
        p.extend(3.0f32.to_be_bytes());
        let bytes = list(&[op(12, 0, &p)]);
        // List1, integers: rounded, at most 65 535.
        let mut data = SampleData::U16(Cow::Owned(vec![10000, 30000, 0, 21845]));
        apply_list(1, &bytes, &mut data, frame(4, whole(4, 1), false, true), 1);
        assert_eq!(f32s(&data), vec![30000.0, 65535.0, 0.0, 65535.0]);
        // List1, floats: 0..=1; List2: at most 1, negatives kept.
        let mut data = SampleData::F32(vec![-0.1, 0.2, 0.5, 0.25]);
        apply_list(1, &bytes, &mut data, frame(4, whole(4, 1), true, false), 1);
        assert_eq!(f32s(&data), vec![0.0, 0.6, 1.0, 0.75]);
        let mut data = SampleData::F32(vec![-0.1, 0.2, 0.5, 0.25]);
        let (lines, _) = apply_list(2, &bytes, &mut data, frame(4, whole(4, 1), true, false), 1);
        let got = f32s(&data);
        assert!((got[0] + 0.3).abs() < 1e-6 && got[2] == 1.0, "{got:?}");
        assert!(lines[0].detail.contains("1 clipped at 1"), "{lines:?}");
    }

    /// A Bayer mosaic `w × h` of distinct values.
    fn mosaic(w: usize, h: usize) -> Vec<u16> {
        (0..w * h)
            .map(|i| (1000 + (10 * i) % 60000) as u16)
            .collect()
    }

    #[test]
    fn bad_pixels_marked_by_a_constant_take_their_colours_neighbours() {
        let (w, h) = (8usize, 6usize);
        let mut m = mosaic(w, h);
        // Phase 0: red at (0, 0), green where row + column is odd.
        let bad = [(2, 2), (3, 3), (2, 3), (0, 0), (2, 4)];
        for &(r, c) in &bad {
            m[r * w + c] = 0;
        }
        let input = m.clone();
        let bytes = list(&[op(4, 0, &be32(&[0, 0]))]);
        let mut data = SampleData::U16(Cow::Owned(m));
        let (lines, _) = apply_list(1, &bytes, &mut data, frame(w, whole(w, h), false, true), 3);
        let got = f32s(&data);
        let px = |r: usize, c: usize| f64::from(input[r * w + c]);
        let mean = |v: &[f64]| (v.iter().sum::<f64>() / v.len() as f64).round();
        // (2, 2) red: its red neighbours two away; (2, 4) is bad and left
        // out.
        assert_eq!(
            f64::from(got[2 * w + 2]),
            mean(&[px(0, 2), px(4, 2), px(2, 0)])
        );
        // (3, 3) blue: (5, 3), (3, 1), (3, 5), and (1, 3).
        assert_eq!(
            f64::from(got[3 * w + 3]),
            mean(&[px(1, 3), px(5, 3), px(3, 1), px(3, 5)])
        );
        // (2, 3) green: its diagonals.
        assert_eq!(
            f64::from(got[2 * w + 3]),
            mean(&[px(1, 2), px(1, 4), px(3, 2), px(3, 4)])
        );
        // (0, 0) red in the corner: the two inside.
        assert_eq!(f64::from(got[0]), mean(&[px(0, 2), px(2, 0)]));
        assert!(
            lines[0].detail.starts_with("5 photosites at 0 patched"),
            "{lines:?}"
        );
        // Phase 1 (green at the corner) reads (2, 2) as green.
        let mut m = mosaic(w, h);
        m[2 * w + 2] = 0;
        let bytes = list(&[op(4, 0, &be32(&[0, 1]))]);
        let mut data = SampleData::U16(Cow::Owned(m.clone()));
        apply_list(1, &bytes, &mut data, frame(w, whole(w, h), false, true), 1);
        let px = |r: usize, c: usize| f64::from(m[r * w + c]);
        assert_eq!(
            f64::from(f32s(&data)[2 * w + 2]),
            mean(&[px(1, 1), px(1, 3), px(3, 1), px(3, 3)])
        );
    }

    #[test]
    fn listed_bad_points_and_rectangles_are_patched_from_good_photosites() {
        let (w, h) = (12usize, 10usize);
        let m = mosaic(w, h);
        let mut p = be32(&[0, 3, 1]);
        // Points: (4, 4) red; (4, 6) red, beside it; one outside the image.
        p.extend(be32(&[4, 4, 4, 6]));
        p.extend(be32(&[50, 50]));
        // A rectangle: row 7, columns 2..10 (spanning fewer rows than
        // columns: interpolated down each column).
        p.extend(be32(&[7, 2, 8, 10]));
        let bytes = list(&[op(5, 0, &p)]);
        let mut data = SampleData::U16(Cow::Owned(m.clone()));
        let (lines, _) = apply_list(1, &bytes, &mut data, frame(w, whole(w, h), false, true), 2);
        let got = f32s(&data);
        let px = |r: usize, c: usize| f64::from(m[r * w + c]);
        // (4, 4) red: axial two away, (4, 6) left out as bad.
        let want = ((px(2, 4) + px(6, 4) + px(4, 2)) / 3.0).round();
        assert_eq!(f64::from(got[4 * w + 4]), want);
        // A rectangle photosite (7, 5): rows 5 and 9, equally far.
        assert_eq!(
            f64::from(got[7 * w + 5]),
            ((px(5, 5) + px(9, 5)) / 2.0).round()
        );
        assert!(lines[0].detail.contains("1 outside the image"), "{lines:?}");
        assert!(
            lines[0].detail.contains("10 photosites patched"),
            "{lines:?}"
        );
    }

    #[test]
    fn a_trim_narrows_the_image_the_later_opcodes_see() {
        let (w, h) = (6usize, 5usize);
        let mut scale = area([0, 0, 1, 1, 0, 1, 1, 1]);
        scale.extend(be32(&[1]));
        scale.extend(2.0f32.to_be_bytes());
        let bytes = list(&[op(6, 0, &be32(&[1, 2, 4, 5])), op(12, 0, &scale)]);
        let mut data = SampleData::F32(vec![0.25; w * h]);
        let view = Area {
            x: 0,
            y: 0,
            width: w,
            height: h,
        };
        let (lines, after) = apply_list(2, &bytes, &mut data, frame(w, view, true, true), 1);
        assert_eq!(
            after,
            Area {
                x: 2,
                y: 1,
                width: 3,
                height: 3
            }
        );
        let got = f32s(&data);
        assert_eq!(got[w + 2], 0.5, "the trimmed image's (0, 0)");
        assert_eq!(got.iter().filter(|&&v| v == 0.5).count(), 1, "{got:?}");
        assert_eq!(lines[0].detail, "trimmed to 3×3 at (2, 1)");
    }

    fn plan_of(
        n: u8,
        bytes: &[u8],
        usage: OpcodeUse,
        bayer: bool,
    ) -> Result<Vec<Planned>, PixlError> {
        plan(n, bytes, usage, bayer, false)
    }

    fn field_of(e: PixlError) -> String {
        match e {
            PixlError::InvalidRequest { field, .. } => field,
            other => format!("{other:?}"),
        }
    }

    #[test]
    fn the_flags_and_versions_decide_what_runs_and_what_is_refused() {
        let gain = gain_params(
            [0, 0, 1, 1, 0, 1, 1, 1],
            1,
            1,
            [1.0, 1.0],
            [0.0, 0.0],
            &[2.0],
        );
        let warp = {
            let mut p = be32(&[1]);
            for v in [1.0f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5] {
                p.extend(v.to_be_bytes());
            }
            p
        };
        let mut newer = op(9, 0, &gain);
        newer[4..8].copy_from_slice(&0x0108_0000u32.to_be_bytes());
        let mut newer_optional = newer.clone();
        newer_optional[8..12].copy_from_slice(&1u32.to_be_bytes());

        // Skip: everything but the value maps is skipped, refusing nothing.
        let p = plan_of(
            2,
            &list(&[op(1, 0, &warp), newer.clone()]),
            OpcodeUse::Skip,
            true,
        )
        .unwrap();
        assert!(!any_runs(&p));
        assert!(p[0].line.detail.contains("raw.dng_opcodes.list2 is Skip"));

        // Apply: a required opcode PIXL does not run, or one from a later
        // DNG, is refused by the list's field; optional ones are skipped.
        for (bytes, n) in [(list(&[op(1, 0, &warp)]), 2), (list(&[newer]), 1)] {
            let e = plan_of(n, &bytes, OpcodeUse::Apply, true).err().unwrap();
            assert_eq!(field_of(e), format!("raw.dng_opcodes.list{n}"));
        }
        let p = plan_of(
            2,
            &list(&[op(1, 1, &warp), newer_optional]),
            OpcodeUse::Apply,
            true,
        )
        .unwrap();
        assert!(!any_runs(&p));
        assert!(
            p[0].line
                .detail
                .contains("PIXL does not run WarpRectilinear")
        );
        assert!(
            p[1].line.detail.contains("states DNG 1.8.0.0"),
            "{}",
            p[1].line.detail
        );

        // The bad-pixel opcodes need a Bayer frame; FixBadPixelsConstant
        // is not run on linear reference values.
        let constant = op(4, 0, &be32(&[0, 0]));
        let e = plan_of(
            1,
            &list(std::slice::from_ref(&constant)),
            OpcodeUse::Apply,
            false,
        )
        .err()
        .unwrap();
        assert_eq!(field_of(e), "raw.dng_opcodes.list1");
        let e = plan_of(2, &list(&[constant]), OpcodeUse::Apply, true)
            .err()
            .unwrap();
        assert_eq!(field_of(e), "raw.dng_opcodes.list2");
        let p = plan_of(
            1,
            &list(&[op(4, 1, &be32(&[0, 0]))]),
            OpcodeUse::Apply,
            false,
        )
        .unwrap();
        assert!(
            p[0].line.detail.starts_with("skipped: optional"),
            "{}",
            p[0].line.detail
        );

        // Parameters that do not read: a decode error when required, a
        // skip when optional.
        let short = list(&[op(9, 0, &[0; 8])]);
        match plan_of(2, &short, OpcodeUse::Apply, true) {
            Err(PixlError::Decode { detail, .. }) => {
                assert!(detail.contains("GainMap"), "{detail}")
            }
            other => panic!("{:?}", other.map(|p| p.len())),
        }
        let p = plan_of(2, &list(&[op(9, 1, &[0; 8])]), OpcodeUse::Apply, true).unwrap();
        assert!(
            p[0].line.detail.contains("do not read"),
            "{}",
            p[0].line.detail
        );
        // A count that does not match the area's rows.
        let mut delta = area([0, 0, 4, 1, 0, 1, 1, 1]);
        delta.extend(be32(&[3]));
        delta.extend([0u8; 12]);
        assert!(plan_of(1, &list(&[op(10, 0, &delta)]), OpcodeUse::Apply, true).is_err());
    }

    #[test]
    fn the_thread_count_changes_no_sample() {
        let (w, h) = (97usize, 83usize);
        let gains: Vec<f32> = (0..35).map(|i| 1.0 + 0.07 * i as f32).collect();
        let gain = gain_params(
            [1, 0, 83, 97, 0, 1, 2, 2],
            5,
            7,
            [0.25, 1.0 / 6.0],
            [0.0, 0.0],
            &gains,
        );
        let mut delta = area([0, 0, 83, 97, 0, 1, 1, 1]);
        delta.extend(be32(&[97]));
        (0..97).for_each(|i| delta.extend((i as f32 * 3.0 - 100.0).to_be_bytes()));
        let mut bad = mosaic(w, h);
        for i in (0..w * h).step_by(31) {
            bad[i] = 7;
        }
        let bytes = list(&[op(4, 0, &be32(&[7, 2])), op(11, 0, &delta), op(9, 0, &gain)]);
        let run_at = |threads: usize| {
            let mut data = SampleData::U16(Cow::Owned(bad.clone()));
            let (lines, _) = apply_list(
                1,
                &bytes,
                &mut data,
                frame(w, whole(w, h), false, true),
                threads,
            );
            (f32s(&data), lines)
        };
        let one = run_at(1);
        assert_eq!(one, run_at(7));
        assert_eq!(one, run_at(16));
    }

    #[test]
    fn list3s_warps_and_vignetting_read_as_the_file_states_them() {
        let mut warp = be32(&[3]);
        for p in 0..3 {
            for v in [1.0f64 + p as f64 * 0.01, -0.02, 0.003, 0.0, 1e-4, -2e-4] {
                warp.extend(v.to_be_bytes());
            }
        }
        warp.extend(0.5f64.to_be_bytes());
        warp.extend(0.45f64.to_be_bytes());
        let mut vignette = Vec::new();
        for v in [0.3f64, -0.1, 0.02, 0.0, 0.0, 0.5, 0.5] {
            vignette.extend(v.to_be_bytes());
        }
        let d = describe(&list(&[
            op(1, 1, &warp),
            op(3, 0, &vignette),
            op(99, 1, &[1, 2]),
        ]));
        assert_eq!(d.len(), 3);
        assert_eq!(
            (d[0].name.as_str(), d[0].version.as_str(), d[0].optional),
            ("WarpRectilinear", "1.3.0.0", true)
        );
        match &d[0].params {
            Some(DngOpcodeParams::WarpRectilinear { planes, centre }) => {
                assert_eq!(planes.len(), 3);
                assert_eq!(planes[2][0], 1.02);
                assert_eq!(*centre, [0.5, 0.45]);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            d[1].params,
            Some(DngOpcodeParams::FixVignetteRadial {
                k: [0.3, -0.1, 0.02, 0.0, 0.0],
                centre: [0.5, 0.5]
            })
        );
        assert_eq!(d[2].name, "opcode 99");
        assert!(d[2].params.is_none() && d[2].problem.is_some());
    }
}
