//! JPEG 2000 decoding (ITU-T T.800) as a PDF's `JPXDecode` holds it: a JP2
//! file or a bare codestream, 5/3 and 9/7 wavelets, every progression order
//! and changes of it, every code-block style of Part 1, regions of interest and
//! packed packet headers. The high-throughput blocks of Part 15 are refused by
//! name.

use std::ops::Range;

use super::mq::{Context, Mq};

/// The most code-blocks and precincts one image may have.
const MAX_PARTS: usize = 1 << 20;
/// The most components a codestream, or channels a palette's map, may make:
/// each is a plane the size of the picture.
const MAX_CHANNELS: usize = 64;

/// What a picture's colours are, as its JP2 boxes say.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JpxColour {
    /// A bare codestream, or a space these boxes do not name.
    Unstated,
    Srgb,
    Grey,
    /// sRGB as luma and two colour differences.
    Sycc,
    Cmyk,
    Icc(Vec<u8>),
}

/// A decoded picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Jpx {
    pub width: usize,
    pub height: usize,
    /// Colour channels, and then the opacity one when `alpha`.
    pub channels: usize,
    pub alpha: bool,
    /// Interleaved, `0..=65535` over each channel's range.
    pub samples: Vec<u16>,
    /// The most bits a channel states.
    pub bits: u32,
    pub colour: JpxColour,
}

type Res<T> = Result<T, String>;

fn short() -> String {
    "a JPEG 2000 stream that ends early".into()
}

struct Bytes<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Res<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.data.len());
        let end = end.ok_or_else(short)?;
        let out = &self.data[self.at..end];
        self.at = end;
        Ok(out)
    }
    fn uint(&mut self, n: usize) -> Res<u32> {
        Ok(self.take(n)?.iter().fold(0, |v, b| v << 8 | u32::from(*b)))
    }
}

// ── The file ────────────────────────────────────────────────────────────────

struct Palette {
    /// By entry and then column, `0..=65535`.
    values: Vec<Vec<u16>>,
}

/// Decode `data`. `limit` is the most pixels, asked before anything is
/// allocated.
pub fn decode(data: &[u8], limit: &dyn Fn(u64, u64) -> bool) -> Res<Jpx> {
    let mut colour = JpxColour::Unstated;
    let mut palette: Option<Palette> = None;
    let mut map: Vec<(usize, Option<usize>)> = Vec::new();
    let mut opacity: Vec<usize> = Vec::new();
    let mut code: Option<&[u8]> = data.starts_with(&[0xFF, 0x4F]).then_some(data);
    let mut boxes = vec![Bytes { data, at: 0 }];
    while code.is_none() {
        let Some(b) = boxes.last_mut() else {
            break;
        };
        if b.data.len() - b.at < 8 {
            boxes.pop();
            continue;
        }
        let size = b.uint(4)? as usize;
        let kind = b.take(4)?;
        let size = match size {
            0 => b.data.len() - b.at,
            1 => {
                b.uint(4)?;
                (b.uint(4)? as usize).checked_sub(16).ok_or_else(short)?
            }
            n => n.checked_sub(8).ok_or_else(short)?,
        };
        let body = b.take(size.min(b.data.len() - b.at))?;
        let mut b = Bytes { data: body, at: 0 };
        match kind {
            b"jp2h" if boxes.len() < 4 => boxes.push(b),
            b"jp2c" => code = Some(body),
            b"colr" if colour == JpxColour::Unstated => {
                let method = b.uint(1)?;
                b.take(2)?;
                colour = match method {
                    1 => match b.uint(4)? {
                        16 => JpxColour::Srgb,
                        17 => JpxColour::Grey,
                        18 => JpxColour::Sycc,
                        12 => JpxColour::Cmyk,
                        _ => JpxColour::Unstated,
                    },
                    2 | 3 => JpxColour::Icc(body[3..].to_vec()),
                    _ => JpxColour::Unstated,
                };
            }
            b"pclr" => {
                let (entries, columns) = (b.uint(2)? as usize, b.uint(1)? as usize);
                let depths = b.take(columns)?.to_vec();
                let mut values = Vec::with_capacity(entries);
                for _ in 0..entries {
                    let mut row = Vec::with_capacity(columns);
                    for d in &depths {
                        let bits = u32::from(d & 0x7F) + 1;
                        let v = b.uint(bits.div_ceil(8).min(4) as usize)?;
                        row.push(scaled(v as f32, bits.min(31)));
                    }
                    values.push(row);
                }
                palette = Some(Palette { values });
            }
            b"cmap" => {
                while b.at + 4 <= body.len() {
                    let component = b.uint(2)? as usize;
                    let through = b.uint(1)? == 1;
                    let column = b.uint(1)? as usize;
                    if map.len() == MAX_CHANNELS {
                        return Err(format!(
                            "a JPEG 2000 palette mapped to more than {MAX_CHANNELS} channels"
                        ));
                    }
                    map.push((component, through.then_some(column)));
                }
            }
            b"cdef" => {
                for _ in 0..b.uint(2)? {
                    let channel = b.uint(2)? as usize;
                    if matches!(b.uint(2)?, 1 | 2) {
                        opacity.push(channel);
                    }
                    b.uint(2)?;
                }
            }
            _ => {}
        }
    }
    let code = code.ok_or("a JPEG 2000 file with no codestream")?;
    let planes = codestream(code, limit)?;
    let (width, height) = planes.size;
    let mut channels = planes.samples;
    if let Some(p) = &palette {
        if !limit(width as u64 * map.len() as u64, height as u64) {
            return Err("a JPEG 2000 picture past the caller's limits".into());
        }
        let through = |(component, column): &(usize, Option<usize>)| {
            let from = channels.get(*component)?;
            Some(match column {
                None => from.clone(),
                Some(c) => {
                    let most = f32::from(u16::MAX);
                    let top = ((1u64 << planes.bits[*component].min(31)) - 1) as f32;
                    from.iter()
                        .map(|v| {
                            let k = (f32::from(*v) / most * top).round() as usize;
                            let k = k.min(p.values.len().saturating_sub(1));
                            p.values
                                .get(k)
                                .and_then(|r| r.get(*c))
                                .copied()
                                .unwrap_or(0)
                        })
                        .collect()
                }
            })
        };
        let mapped: Option<Vec<Vec<u16>>> = map.iter().map(through).collect();
        channels = mapped
            .filter(|m| !m.is_empty())
            .ok_or("a JPEG 2000 palette whose map does not match its channels")?;
    }
    // Opacity last, and one of it.
    let alpha = opacity.iter().copied().find(|c| *c < channels.len());
    let mut order: Vec<usize> = (0..channels.len())
        .filter(|c| !opacity.contains(c))
        .collect();
    let colours = order.len();
    if colours == 0 {
        return Err("a JPEG 2000 picture with no colour channel".into());
    }
    order.extend(alpha);
    let n = order.len();
    let mut samples = vec![0u16; width * height * n];
    for (k, c) in order.iter().enumerate() {
        for (px, v) in samples.chunks_exact_mut(n).zip(&channels[*c]) {
            px[k] = *v;
        }
    }
    if colour == JpxColour::Sycc && colours == 3 {
        for px in samples.chunks_exact_mut(n) {
            let [y, cb, cr] = [0, 1, 2].map(|c| f32::from(px[c]) / 65535.0);
            let (cb, cr) = (cb - 0.5, cr - 0.5);
            let rgb = [
                y + 1.402 * cr,
                y - 0.344_136 * cb - 0.714_136 * cr,
                y + 1.772 * cb,
            ];
            for (p, v) in px.iter_mut().zip(rgb) {
                *p = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
            }
        }
    }
    Ok(Jpx {
        width,
        height,
        channels: n,
        alpha: alpha.is_some(),
        samples,
        bits: planes.bits.iter().copied().max().unwrap_or(8),
        colour,
    })
}

/// `v` of `bits` bits over `0..=65535`.
fn scaled(v: f32, bits: u32) -> u16 {
    let top = ((1u64 << bits) - 1) as f32;
    ((v / top).clamp(0.0, 1.0) * 65535.0).round() as u16
}

// ── The codestream's headers ────────────────────────────────────────────────

#[derive(Debug, Clone, Copy)]
struct Component {
    bits: u32,
    signed: bool,
    dx: u32,
    dy: u32,
}

/// The code-block styles.
mod style {
    pub const BYPASS: u32 = 1;
    pub const RESET: u32 = 2;
    pub const TERMINATE: u32 = 4;
    pub const CAUSAL: u32 = 8;
    pub const SEGMENTATION: u32 = 32;
}

#[derive(Debug, Clone)]
struct Coding {
    levels: u32,
    /// Code-block sides, as powers of two.
    block: (u32, u32),
    style: u32,
    /// The 5/3 wavelet, which loses nothing.
    reversible: bool,
    /// By resolution, the precinct sides as powers of two.
    precincts: Vec<(u32, u32)>,
}

#[derive(Debug, Clone, Copy)]
struct Order {
    progression: u32,
    layers: u32,
    mix: bool,
}

/// A progression over some of the packets (§A.6.6): the layers below `layers`
/// that no earlier one read, of these resolutions and components.
#[derive(Debug, Clone)]
struct Change {
    progression: u32,
    layers: u32,
    resolutions: Range<u32>,
    components: Range<usize>,
}

#[derive(Debug, Clone)]
struct Steps {
    guard: u32,
    /// Exponent and mantissa by band; one stands for all when derived.
    bands: Vec<(u32, u32)>,
    derived: bool,
}

#[derive(Clone)]
struct Params {
    order: Order,
    /// At least one, in turn.
    changes: Vec<Change>,
    coding: Vec<Coding>,
    steps: Vec<Steps>,
    /// By component, how many bit planes a region of interest lies above the
    /// rest (0: there is none).
    raised: Vec<u32>,
}

/// The parts of the header read so far, a component's own over the rest's.
#[derive(Clone, Default)]
struct Marks {
    order: Option<Order>,
    coding: Option<Coding>,
    own_coding: Vec<Option<Coding>>,
    steps: Option<Steps>,
    own_steps: Vec<Option<Steps>>,
    changes: Vec<Change>,
    raised: Vec<Option<u32>>,
}

fn coding(b: &mut Bytes, own_precincts: bool) -> Res<Coding> {
    let levels = b.uint(1)?;
    let block = (b.uint(1)? + 2, b.uint(1)? + 2);
    let style = b.uint(1)?;
    let reversible = b.uint(1)? == 1;
    if levels > 32 || block.0 > 10 || block.1 > 10 || block.0 + block.1 > 12 {
        return Err("a JPEG 2000 coding style outside the standard".into());
    }
    if style & !63 != 0 {
        return Err("high-throughput JPEG 2000 is not read".into());
    }
    let precincts = (0..=levels)
        .map(|_| {
            Ok(if own_precincts {
                let v = b.uint(1)?;
                (v & 15, v >> 4)
            } else {
                (15, 15)
            })
        })
        .collect::<Res<Vec<_>>>()?;
    Ok(Coding {
        levels,
        block,
        style,
        reversible,
        precincts,
    })
}

fn steps(b: &mut Bytes) -> Res<Steps> {
    let v = b.uint(1)?;
    let mut bands = Vec::new();
    while b.at < b.data.len() && bands.len() < 97 {
        bands.push(if v & 31 == 0 {
            (b.uint(1)? >> 3, 0)
        } else {
            let s = b.uint(2)?;
            (s >> 11, s & 0x7FF)
        });
    }
    if bands.is_empty() {
        return Err(short());
    }
    Ok(Steps {
        guard: v >> 5,
        bands,
        derived: v & 31 == 1,
    })
}

impl Marks {
    /// Take marker `kind` when it is a coding parameter.
    fn read(&mut self, kind: u32, body: &[u8], components: usize) -> Res<()> {
        self.own_coding.resize(components, None);
        self.own_steps.resize(components, None);
        self.raised.resize(components, None);
        let mut b = Bytes { data: body, at: 0 };
        let of = |b: &mut Bytes| b.uint(if components < 257 { 1 } else { 2 });
        let none = || "a JPEG 2000 marker for a component there is not".to_string();
        match kind {
            0xFF52 => {
                let style = b.uint(1)?;
                self.order = Some(Order {
                    progression: b.uint(1)?,
                    layers: b.uint(2)?,
                    mix: b.uint(1)? != 0,
                });
                self.coding = Some(coding(&mut b, style & 1 != 0)?);
            }
            0xFF53 => {
                let c = of(&mut b)? as usize;
                let style = b.uint(1)?;
                *self.own_coding.get_mut(c).ok_or_else(none)? =
                    Some(coding(&mut b, style & 1 != 0)?);
            }
            0xFF5C => self.steps = Some(steps(&mut b)?),
            0xFF5D => {
                let c = of(&mut b)? as usize;
                *self.own_steps.get_mut(c).ok_or_else(none)? = Some(steps(&mut b)?);
            }
            0xFF5E => {
                let c = of(&mut b)? as usize;
                if b.uint(1)? != 0 {
                    return Err("a JPEG 2000 region of interest outside the standard".into());
                }
                *self.raised.get_mut(c).ok_or_else(none)? = Some(b.uint(1)?);
            }
            0xFF5F => {
                while b.at < body.len() {
                    let (r0, c0) = (b.uint(1)?, of(&mut b)? as usize);
                    let (layers, r1, c1) = (b.uint(2)?, b.uint(1)?, of(&mut b)? as usize);
                    self.changes.push(Change {
                        progression: b.uint(1)?,
                        layers,
                        resolutions: r0..r1,
                        // 0 stands for one past the most the field holds.
                        components: c0..if c1 == 0 { components } else { c1 },
                    });
                }
            }
            // Lengths, comments, registrations: nothing the picture needs.
            _ => {}
        }
        Ok(())
    }

    /// This tile's marks over the file's `main`.
    fn over(&self, main: &Marks, components: usize) -> Res<Params> {
        let none = || "a JPEG 2000 header with no coding style or quantisation".to_string();
        let own = |v: &Vec<Option<Coding>>, c: usize| v.get(c).cloned().flatten();
        let own_steps = |v: &Vec<Option<Steps>>, c: usize| v.get(c).cloned().flatten();
        let each = 0..components;
        let order = self.order.or(main.order).ok_or_else(none)?;
        let changes = match (self.changes.as_slice(), main.changes.as_slice()) {
            ([], []) => vec![Change {
                progression: order.progression,
                layers: order.layers,
                resolutions: 0..33,
                components: 0..components,
            }],
            ([], changes) | (changes, _) => changes.to_vec(),
        };
        let raised = |v: &Vec<Option<u32>>, c: usize| v.get(c).copied().flatten();
        Ok(Params {
            order,
            changes,
            raised: each
                .clone()
                .map(|c| {
                    raised(&self.raised, c)
                        .or(raised(&main.raised, c))
                        .unwrap_or(0)
                })
                .collect(),
            coding: each
                .clone()
                .map(|c| {
                    own(&self.own_coding, c)
                        .or_else(|| self.coding.clone())
                        .or_else(|| own(&main.own_coding, c))
                        .or_else(|| main.coding.clone())
                        .ok_or_else(none)
                })
                .collect::<Res<_>>()?,
            steps: each
                .map(|c| {
                    own_steps(&self.own_steps, c)
                        .or_else(|| self.steps.clone())
                        .or_else(|| own_steps(&main.own_steps, c))
                        .or_else(|| main.steps.clone())
                        .ok_or_else(none)
                })
                .collect::<Res<_>>()?,
        })
    }
}

/// Half-open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Area {
    x0: u32,
    y0: u32,
    x1: u32,
    y1: u32,
}

impl Area {
    fn w(&self) -> usize {
        self.x1.saturating_sub(self.x0) as usize
    }
    fn h(&self) -> usize {
        self.y1.saturating_sub(self.y0) as usize
    }
    fn over(&self, dx: u32, dy: u32) -> Area {
        Area {
            x0: self.x0.div_ceil(dx),
            y0: self.y0.div_ceil(dy),
            x1: self.x1.div_ceil(dx),
            y1: self.y1.div_ceil(dy),
        }
    }
    fn meet(&self, o: &Area) -> Area {
        Area {
            x0: self.x0.max(o.x0),
            y0: self.y0.max(o.y0),
            x1: self.x1.min(o.x1),
            y1: self.y1.min(o.y1),
        }
    }
}

/// What the file holds of one tile.
#[derive(Clone, Default)]
struct Tile {
    marks: Marks,
    /// Its packets.
    data: Vec<u8>,
    /// The packets' headers when they are packed apart from them, else empty.
    headers: Vec<u8>,
}

/// Packed packet headers: pieces, each with its number.
#[derive(Default)]
struct Packed {
    pieces: Vec<(u32, Vec<u8>)>,
    /// The pieces so far in order, one after another.
    joined: Vec<u8>,
}

impl Packed {
    fn add(&mut self, body: &[u8]) -> Res<()> {
        let (number, piece) = body.split_first().ok_or_else(short)?;
        self.pieces.push((u32::from(*number), piece.to_vec()));
        Ok(())
    }

    fn joined(&mut self) -> &[u8] {
        self.pieces.sort_by_key(|(number, _)| *number);
        for (_, piece) in self.pieces.drain(..) {
            self.joined.extend(piece);
        }
        &self.joined
    }
}

struct Planes {
    size: (usize, usize),
    /// By component, at the picture's size, `0..=65535`.
    samples: Vec<Vec<u16>>,
    bits: Vec<u32>,
}

fn codestream(data: &[u8], limit: &dyn Fn(u64, u64) -> bool) -> Res<Planes> {
    let mut b = Bytes { data, at: 2 };
    if b.uint(2)? != 0xFF51 {
        return Err("a JPEG 2000 codestream that does not start with its size".into());
    }
    let n = b.uint(2)? as usize;
    let mut s = Bytes {
        data: b.take(n.checked_sub(2).ok_or_else(short)?)?,
        at: 2,
    };
    let [x1, y1, x0, y0, tw, th, tx, ty] = {
        let mut v = [0u32; 8];
        for v in &mut v {
            *v = s.uint(4)?;
        }
        v
    };
    let whole = Area { x0, y0, x1, y1 };
    let count = s.uint(2)? as usize;
    let components = (0..count)
        .map(|_| {
            let v = s.uint(1)?;
            Ok(Component {
                bits: (v & 0x7F) + 1,
                signed: v & 0x80 != 0,
                dx: s.uint(1)?,
                dy: s.uint(1)?,
            })
        })
        .collect::<Res<Vec<_>>>()?;
    let fits = x1 > x0
        && y1 > y0
        && x1 < 1 << 31
        && y1 < 1 << 31
        && tw > 0
        && th > 0
        && tx <= x0
        && ty <= y0
        && u64::from(tx) + u64::from(tw) > u64::from(x0)
        && u64::from(ty) + u64::from(th) > u64::from(y0)
        && (1..=MAX_CHANNELS).contains(&count)
        && components
            .iter()
            .all(|c| c.dx > 0 && c.dy > 0 && c.bits <= 31);
    if !fits {
        return Err("a JPEG 2000 picture of a size outside the standard".into());
    }
    let (w, h) = (whole.w(), whole.h());
    if !limit(w as u64 * count as u64, h as u64) {
        return Err("a JPEG 2000 picture past the caller's limits".into());
    }
    let across = (x1 - tx).div_ceil(tw) as usize;
    let down = (y1 - ty).div_ceil(th) as usize;
    if across.saturating_mul(down) > 65_535 {
        return Err("a JPEG 2000 picture of more than 65535 tiles".into());
    }
    let mut main = Marks::default();
    let mut tiles: Vec<Option<Tile>> = vec![None; across * down];
    let mut packed = Packed::default();
    // Where the next part of a tile starts in them.
    let mut headers_at = 0;
    // A stream cut short keeps the tiles it had.
    while let Ok(kind) = b.uint(2) {
        match kind {
            0xFFD9 => break,
            0xFF90 => {
                let start = b.at - 2;
                b.uint(2)?;
                let tile = b.uint(2)? as usize;
                let length = b.uint(4)? as usize;
                b.uint(2)?;
                let slot = tiles
                    .get_mut(tile)
                    .ok_or("a JPEG 2000 tile outside its picture")?
                    .get_or_insert_with(Default::default);
                // The main header's packet headers come a part of a tile at a
                // time.
                let all = packed.joined();
                if !all.is_empty() {
                    let mut h = Bytes {
                        data: all,
                        at: headers_at,
                    };
                    let n = h.uint(4)? as usize;
                    slot.headers.extend_from_slice(h.take(n)?);
                    headers_at = h.at;
                }
                let mut own = Packed::default();
                loop {
                    let kind = b.uint(2)?;
                    if kind == 0xFF93 {
                        break;
                    }
                    let n = b.uint(2)? as usize;
                    let body = b.take(n.checked_sub(2).ok_or_else(short)?)?;
                    match kind {
                        0xFF61 => own.add(body)?,
                        _ => slot.marks.read(kind, body, count)?,
                    }
                }
                slot.headers.extend_from_slice(own.joined());
                let end = match length {
                    0 => data.len(),
                    n => start.saturating_add(n).clamp(b.at, data.len()),
                };
                let from = b.at;
                slot.data.extend_from_slice(b.take(end - from)?);
            }
            _ => {
                let n = b.uint(2)? as usize;
                let body = b.take(n.checked_sub(2).ok_or_else(short)?)?;
                match kind {
                    0xFF60 => packed.add(body)?,
                    _ => main.read(kind, body, count)?,
                }
            }
        }
    }
    let mut samples = vec![vec![0u16; w * h]; count];
    for (k, tile) in tiles.iter().enumerate() {
        let Some(tile) = tile else { continue };
        let (p, q) = ((k % across) as u32, (k / across) as u32);
        let at = |from: u32, size: u32, k: u32| {
            (u64::from(from) + u64::from(size) * u64::from(k)).min(u64::from(u32::MAX)) as u32
        };
        let area = Area {
            x0: at(tx, tw, p),
            y0: at(ty, th, q),
            x1: at(tx, tw, p + 1),
            y1: at(ty, th, q + 1),
        }
        .meet(&whole);
        let params = tile.marks.over(&main, count)?;
        let planes = tile_planes(area, &components, &params, tile)?;
        for ((c, (own, plane)), out) in components.iter().zip(&planes).zip(&mut samples) {
            for y in area.y0..area.y1 {
                let row = &mut out[(y - y0) as usize * w..][..w];
                for x in area.x0..area.x1 {
                    // A subsampled channel's sample stands for those after it.
                    let u = (x / c.dx).clamp(own.x0, own.x1.max(own.x0 + 1) - 1) - own.x0;
                    let v = (y / c.dy).clamp(own.y0, own.y1.max(own.y0 + 1) - 1) - own.y0;
                    let s = plane
                        .get(v as usize * own.w() + u as usize)
                        .copied()
                        .unwrap_or(0.0);
                    let lift = if c.signed {
                        0.0
                    } else {
                        (1u64 << (c.bits - 1)) as f32
                    };
                    row[(x - x0) as usize] = scaled(s + lift, c.bits);
                }
            }
        }
    }
    Ok(Planes {
        size: (w, h),
        samples,
        bits: components.iter().map(|c| c.bits).collect(),
    })
}

// ── Packets (Annex B) ───────────────────────────────────────────────────────

/// A tag tree: the least value under each node, known a bit at a time.
struct TagTree {
    /// Each level's width and nodes (value, known), leaves first.
    levels: Vec<(usize, Vec<(u32, bool)>)>,
}

impl TagTree {
    fn new(w: usize, h: usize) -> TagTree {
        let (mut w, mut h) = (w, h);
        let mut levels = Vec::new();
        loop {
            levels.push((w, vec![(0, false); w * h]));
            if w * h <= 1 {
                return TagTree { levels };
            }
            (w, h) = (w.div_ceil(2), h.div_ceil(2));
        }
    }

    /// The leaf's value if it is below `limit`, reading what is needed.
    fn below(&mut self, x: usize, y: usize, limit: u32, bits: &mut HeaderBits) -> Res<Option<u32>> {
        let mut least = 0;
        for k in (0..self.levels.len()).rev() {
            let (w, nodes) = &mut self.levels[k];
            let (value, known) = &mut nodes[(y >> k) * *w + (x >> k)];
            *value = (*value).max(least);
            while !*known && *value < limit {
                if bits.bit()? == 1 {
                    *known = true;
                } else {
                    *value += 1;
                }
            }
            least = *value;
            if !*known {
                return Ok(None);
            }
        }
        Ok((least < limit).then_some(least))
    }
}

/// A packet header's bits, a stuffed one after each 0xFF.
struct HeaderBits<'a, 'b> {
    b: &'b mut Bytes<'a>,
    byte: u32,
    left: u32,
}

impl HeaderBits<'_, '_> {
    fn bit(&mut self) -> Res<u32> {
        if self.left == 0 {
            self.left = if self.byte == 0xFF { 7 } else { 8 };
            self.byte = self.b.uint(1)?;
        }
        self.left -= 1;
        Ok(self.byte >> self.left & 1)
    }
    fn bits(&mut self, n: u32) -> Res<u32> {
        (0..n).try_fold(0, |v, _| Ok(v << 1 | self.bit()?))
    }
    fn end(self) -> Res<()> {
        if self.byte == 0xFF {
            self.b.uint(1)?;
        }
        Ok(())
    }
    /// How many passes a block gains.
    fn passes(&mut self) -> Res<u32> {
        if self.bit()? == 0 {
            return Ok(1);
        }
        if self.bit()? == 0 {
            return Ok(2);
        }
        Ok(match self.bits(2)? {
            3 => match self.bits(5)? {
                31 => 37 + self.bits(7)?,
                n => 6 + n,
            },
            n => 3 + n,
        })
    }
}

/// Coding passes that share one run of bytes.
struct Segment {
    passes: u32,
    data: Vec<u8>,
}

struct Block {
    /// In the band's own coordinates.
    area: Area,
    seen: bool,
    zeros: u32,
    length_bits: u32,
    segments: Vec<Segment>,
}

impl Block {
    fn passes(&self) -> u32 {
        self.segments.iter().map(|s| s.passes).sum()
    }
}

/// How many passes the segment that starts at pass `from` may hold.
fn room(style: u32, from: u32) -> u32 {
    if style & style::TERMINATE != 0 {
        1
    } else if style & style::BYPASS != 0 {
        match from {
            0..=9 => 10 - from,
            n if n.is_multiple_of(3) => 1,
            n => 3 - n % 3,
        }
    } else {
        u32::MAX
    }
}

struct PrecinctBand {
    across: usize,
    blocks: Vec<Block>,
    included: TagTree,
    zeros: TagTree,
}

struct Band {
    area: Area,
    /// 0 low both ways, 1 high across, 2 high down, 3 high both.
    kind: usize,
    exponent: u32,
    mantissa: u32,
    precincts: Vec<PrecinctBand>,
}

struct Resolution {
    area: Area,
    bands: Vec<Band>,
    /// Where each precinct starts on the reference grid, by row then column.
    starts: Vec<(u64, u64)>,
}

fn resolutions(
    area: Area,
    c: &Component,
    tile: &Area,
    code: &Coding,
    steps: &Steps,
    parts: &mut usize,
) -> Res<Vec<Resolution>> {
    let mut out = Vec::new();
    for r in 0..=code.levels {
        let down = code.levels - r;
        let half = |v: u32, by: u32, odd: u32| -> u32 {
            // ⌈(v − 2^(by−1)·odd) / 2^by⌉
            if by == 0 {
                return v;
            }
            let v = u64::from(v) + (1u64 << by) - 1;
            (v.saturating_sub(u64::from(odd) << (by - 1)) >> by).min(u64::from(u32::MAX)) as u32
        };
        let shrunk = |by: u32, ox: u32, oy: u32| Area {
            x0: half(area.x0, by, ox),
            y0: half(area.y0, by, oy),
            x1: half(area.x1, by, ox),
            y1: half(area.y1, by, oy),
        };
        let own = shrunk(down, 0, 0);
        let (px, py) = code.precincts[r as usize];
        if r > 0 && (px == 0 || py == 0) {
            return Err("a JPEG 2000 precinct outside the standard".into());
        }
        let grid = |lo: u32, hi: u32, p: u32| {
            let first = lo >> p;
            let last = u64::from(hi).div_ceil(1 << p) as u32;
            if hi > lo { first..last } else { 0..0 }
        };
        let (cols, rows) = (grid(own.x0, own.x1, px), grid(own.y0, own.y1, py));
        let n = cols.len().saturating_mul(rows.len());
        *parts = parts.saturating_add(n);
        if *parts > MAX_PARTS {
            return Err("a JPEG 2000 picture of too many precincts".into());
        }
        let mut starts = Vec::with_capacity(n);
        for v in rows.clone() {
            for u in cols.clone() {
                let on = |k: u32, p: u32, d: u32, least: u32| {
                    ((u64::from(k) << (p + down)) * u64::from(d)).max(u64::from(least))
                };
                starts.push((on(v, py, c.dy, tile.y0), on(u, px, c.dx, tile.x0)));
            }
        }
        let kinds: &[usize] = if r == 0 { &[0] } else { &[1, 2, 3] };
        let mut bands = Vec::new();
        for kind in kinds {
            let nb = if r == 0 { down } else { down + 1 };
            let band = shrunk(nb, (kind & 1) as u32, (kind >> 1) as u32);
            let index = if r == 0 {
                0
            } else {
                3 * (r as usize - 1) + kind
            };
            let (exponent, mantissa) = if steps.derived {
                let (e, m) = steps.bands[0];
                (e.saturating_sub(code.levels - nb), m)
            } else {
                *steps
                    .bands
                    .get(index)
                    .ok_or("a JPEG 2000 band with no quantisation")?
            };
            // Above the lowest resolution a precinct is halved with its band.
            let (bx, by) = if r == 0 { (px, py) } else { (px - 1, py - 1) };
            let (cx, cy) = (code.block.0.min(bx), code.block.1.min(by));
            let mut precincts = Vec::with_capacity(n);
            for v in rows.clone() {
                for u in cols.clone() {
                    let edge = |k: u32, p: u32| (u64::from(k) << p).min(u64::from(u32::MAX)) as u32;
                    let own = Area {
                        x0: edge(u, bx),
                        y0: edge(v, by),
                        x1: edge(u + 1, bx),
                        y1: edge(v + 1, by),
                    }
                    .meet(&band);
                    let (bc, br) = if own.w() * own.h() == 0 {
                        (0..0, 0..0)
                    } else {
                        (grid(own.x0, own.x1, cx), grid(own.y0, own.y1, cy))
                    };
                    *parts = parts.saturating_add(bc.len().saturating_mul(br.len()));
                    if *parts > MAX_PARTS {
                        return Err("a JPEG 2000 picture of too many code-blocks".into());
                    }
                    let mut blocks = Vec::with_capacity(bc.len() * br.len());
                    for j in br.clone() {
                        for i in bc.clone() {
                            blocks.push(Block {
                                area: Area {
                                    x0: edge(i, cx),
                                    y0: edge(j, cy),
                                    x1: edge(i + 1, cx),
                                    y1: edge(j + 1, cy),
                                }
                                .meet(&own),
                                seen: false,
                                zeros: 0,
                                length_bits: 3,
                                segments: Vec::new(),
                            });
                        }
                    }
                    precincts.push(PrecinctBand {
                        across: bc.len(),
                        included: TagTree::new(bc.len(), br.len()),
                        zeros: TagTree::new(bc.len(), br.len()),
                        blocks,
                    });
                }
            }
            bands.push(Band {
                area: band,
                kind: *kind,
                exponent,
                mantissa,
                precincts,
            });
        }
        out.push(Resolution {
            area: own,
            bands,
            starts,
        });
    }
    Ok(out)
}

/// One packet of precinct `p` for `layer`, its header in `packed` when the
/// headers lie apart.
fn packet<'a>(
    b: &mut Bytes<'a>,
    packed: Option<&mut Bytes<'a>>,
    bands: &mut [Band],
    p: usize,
    layer: u32,
    style: u32,
) -> Res<()> {
    if b.data[b.at..].starts_with(&[0xFF, 0x91]) {
        b.take(6)?;
    }
    let header: &mut Bytes<'a> = match packed {
        Some(h) => h,
        None => &mut *b,
    };
    let mut bits = HeaderBits {
        b: &mut *header,
        byte: 0,
        left: 0,
    };
    // By band and block, the bytes each of its segments gains.
    let mut gains: Vec<(usize, usize, usize, usize)> = Vec::new();
    if bits.bit()? == 1 {
        for (k, band) in bands.iter_mut().enumerate() {
            let own = &mut band.precincts[p];
            for i in 0..own.blocks.len() {
                let (x, y) = (i % own.across, i / own.across);
                let block = &mut own.blocks[i];
                let here = if block.seen {
                    bits.bit()? == 1
                } else {
                    own.included.below(x, y, layer + 1, &mut bits)?.is_some()
                };
                if !here {
                    continue;
                }
                if !block.seen {
                    block.seen = true;
                    block.zeros = own
                        .zeros
                        .below(x, y, 75, &mut bits)?
                        .ok_or("a JPEG 2000 block with more empty planes than there are")?;
                }
                let mut passes = bits.passes()?;
                while bits.bit()? == 1 {
                    block.length_bits += 1;
                }
                while passes > 0 {
                    let done = block.passes();
                    let last = block.segments.last().map_or(0, |s| s.passes);
                    let open = block
                        .segments
                        .last()
                        .is_some_and(|s| s.passes < room(style, done - s.passes));
                    if !open {
                        block.segments.push(Segment {
                            passes: 0,
                            data: Vec::new(),
                        });
                    }
                    let (from, had) = if open { (done - last, last) } else { (done, 0) };
                    let n = passes.min(room(style, from) - had);
                    let width = block.length_bits + n.ilog2();
                    if width > 31 {
                        return Err("a JPEG 2000 block longer than a stream".into());
                    }
                    let length = bits.bits(width)? as usize;
                    let at = block.segments.len() - 1;
                    block.segments[at].passes += n;
                    gains.push((k, i, at, length));
                    passes -= n;
                }
            }
        }
    }
    bits.end()?;
    if header.data[header.at..].starts_with(&[0xFF, 0x92]) {
        header.take(2)?;
    }
    for (k, i, at, length) in gains {
        // A stream cut short leaves what it had: the decoder reads ones after.
        let length = length.min(b.data.len() - b.at);
        let own = &mut bands[k].precincts[p].blocks[i].segments[at];
        own.data.extend_from_slice(b.take(length)?);
    }
    Ok(())
}

/// Each component's area in tile `area` and its samples.
fn tile_planes(
    area: Area,
    components: &[Component],
    params: &Params,
    tile: &Tile,
) -> Res<Vec<(Area, Vec<f32>)>> {
    let mut parts = 0;
    let mut all = Vec::with_capacity(components.len());
    for ((c, code), steps) in components.iter().zip(&params.coding).zip(&params.steps) {
        let own = area.over(c.dx, c.dy);
        all.push((own, resolutions(own, c, &area, code, steps, &mut parts)?));
    }
    // Every packet's place: resolution, component, precinct, and where it is.
    let mut packets: Vec<(u32, usize, usize, (u64, u64))> = Vec::new();
    for (c, (_, resolutions)) in all.iter().enumerate() {
        for (r, res) in resolutions.iter().enumerate() {
            for (p, at) in res.starts.iter().enumerate() {
                packets.push((r as u32, c, p, *at));
            }
        }
    }
    let mut b = Bytes {
        data: &tile.data,
        at: 0,
    };
    let mut packed = (!tile.headers.is_empty()).then_some(Bytes {
        data: &tile.headers,
        at: 0,
    });
    // By packet place, how many layers are read.
    let mut layers_read = vec![0u32; packets.len()];
    let mut read = |k: usize, layer: u32| {
        // An earlier progression read it.
        if layers_read[k] != layer {
            return Ok(());
        }
        layers_read[k] += 1;
        let (r, c, p, _) = packets[k];
        let bands = &mut all[c].1[r as usize].bands;
        packet(
            &mut b,
            packed.as_mut(),
            bands,
            p,
            layer,
            params.coding[c].style,
        )
    };
    let mut work = 0usize;
    let mut run = Ok(());
    for change in &params.changes {
        let layers = change.layers.min(params.order.layers);
        work = work
            .saturating_add(packets.len())
            .saturating_add(packets.len().saturating_mul(layers as usize));
        if work > MAX_PARTS * 16 {
            return Err("a JPEG 2000 picture of too many packets".into());
        }
        let mut own: Vec<usize> = (0..packets.len())
            .filter(|k| {
                let (r, c, ..) = &packets[*k];
                change.resolutions.contains(r) && change.components.contains(c)
            })
            .collect();
        match change.progression {
            0 | 1 => own.sort_by_key(|k| (packets[*k].0, packets[*k].1, packets[*k].2)),
            2 => own.sort_by_key(|k| (packets[*k].0, packets[*k].3, packets[*k].1, packets[*k].2)),
            3 => own.sort_by_key(|k| (packets[*k].3, packets[*k].1, packets[*k].0, packets[*k].2)),
            4 => own.sort_by_key(|k| (packets[*k].1, packets[*k].3, packets[*k].0, packets[*k].2)),
            n => return Err(format!("JPEG 2000 progression order {n}")),
        }
        run = match change.progression {
            0 => (0..layers).try_for_each(|l| own.iter().try_for_each(|k| read(*k, l))),
            // Resolution first, then layer.
            1 => own
                .chunk_by(|a, b| packets[*a].0 == packets[*b].0)
                .try_for_each(|r| {
                    (0..layers).try_for_each(|l| r.iter().try_for_each(|k| read(*k, l)))
                }),
            _ => own
                .iter()
                .try_for_each(|k| (0..layers).try_for_each(|l| read(*k, l))),
        };
        if run.is_err() {
            break;
        }
    }
    // A stream cut short is drawn as far as it goes.
    if let Err(why) = run
        && why != short()
    {
        return Err(why);
    }
    let mut out = Vec::with_capacity(all.len());
    for (k, (own, resolutions)) in all.iter().enumerate() {
        let (c, code, steps) = (&components[k], &params.coding[k], &params.steps[k]);
        let raised = params.raised[k];
        out.push((
            *own,
            component_samples(resolutions, c, code, steps, raised)?,
        ));
    }
    if params.order.mix && out.len() >= 3 && out[..3].iter().all(|p| p.1.len() == out[0].1.len()) {
        let reversible = params.coding[0].reversible;
        for i in 0..out[0].1.len() {
            let [y, u, v] = [0, 1, 2].map(|c: usize| out[c].1[i]);
            let rgb = if reversible {
                let g = y - ((u + v) / 4.0).floor();
                [v + g, g, u + g]
            } else {
                [
                    y + 1.402 * v,
                    y - 0.344_136 * u - 0.714_136 * v,
                    y + 1.772 * u,
                ]
            };
            for (c, v) in rgb.into_iter().enumerate() {
                out[c].1[i] = v;
            }
        }
    }
    Ok(out)
}

// ── Coefficients (Annex D) ──────────────────────────────────────────────────

const SIGNS: usize = 9;
const REFINED: usize = 14;
const RUN: usize = 17;
const PLAIN: usize = 18;

fn contexts() -> [Context; 19] {
    let mut cx = [Context::START; 19];
    cx[0] = Context::at(4);
    cx[RUN] = Context::at(3);
    cx[PLAIN] = Context::at(46);
    cx
}

/// A pass's bits: coded, or as they are.
enum Coded<'a> {
    Mq(Mq<'a>),
    Raw {
        data: &'a [u8],
        at: usize,
        left: u32,
        byte: u8,
    },
}

impl Coded<'_> {
    fn bit(&mut self, cx: &mut Context) -> u8 {
        match self {
            Coded::Mq(mq) => mq.bit(cx),
            Coded::Raw {
                data,
                at,
                left,
                byte,
            } => {
                if *left == 0 {
                    *left = if *byte == 0xFF { 7 } else { 8 };
                    *byte = data.get(*at).copied().unwrap_or(0xFF);
                    *at += 1;
                }
                *left -= 1;
                *byte >> *left & 1
            }
        }
    }
}

/// Every coefficient of a `w × h` block, in stripes of four rows.
fn scan(w: usize, h: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..h)
        .step_by(4)
        .flat_map(move |s| (0..w).flat_map(move |x| (s..(s + 4).min(h)).map(move |y| (x, y))))
}

/// A code-block being decoded, a border of nothing round it.
struct Tier1 {
    w: usize,
    h: usize,
    /// Magnitudes, at their full scale.
    size: Vec<u32>,
    /// −1, 0 (not yet significant) or 1.
    sign: Vec<i8>,
    refined: Vec<bool>,
    /// Coded in this bit plane already.
    visited: Vec<bool>,
    kind: usize,
    causal: bool,
}

impl Tier1 {
    fn at(&self, x: usize, y: usize) -> usize {
        (y + 1) * (self.w + 2) + x + 1
    }

    /// The signs across, down and diagonal; the row below a stripe counts as
    /// nothing when `causal`.
    fn around(&self, x: usize, y: usize) -> ([i8; 2], [i8; 2], [i8; 4]) {
        let (i, w) = (self.at(x, y), self.w + 2);
        let s = &self.sign;
        let below = !(self.causal && y % 4 == 3);
        let down = |k: usize| if below { s[k] } else { 0 };
        (
            [s[i - 1], s[i + 1]],
            [s[i - w], down(i + w)],
            [s[i - w - 1], s[i - w + 1], down(i + w - 1), down(i + w + 1)],
        )
    }

    /// The context of a coefficient's significance.
    fn near(&self, x: usize, y: usize) -> usize {
        let (h, v, d) = self.around(x, y);
        let n = |s: &[i8]| s.iter().filter(|s| **s != 0).count();
        let (h, v, d) = (n(&h), n(&v), n(&d));
        let (h, v) = if self.kind == 1 { (v, h) } else { (h, v) };
        if self.kind == 3 {
            return match (d, h + v) {
                (0, n) => n.min(2),
                (1, n) => 3 + n.min(2),
                (2, 0) => 6,
                (2, _) => 7,
                _ => 8,
            };
        }
        match (h, v, d) {
            (2, _, _) => 8,
            (1, 1.., _) => 7,
            (1, 0, 1..) => 6,
            (1, 0, 0) => 5,
            (_, 2, _) => 4,
            (_, 1, _) => 3,
            (_, _, d) => d.min(2),
        }
    }

    /// Coefficient `(x, y)` becomes significant at `plane`; its sign follows.
    fn rise(&mut self, bits: &mut Coded, cx: &mut [Context; 19], x: usize, y: usize, plane: u32) {
        let (h, v, _) = self.around(x, y);
        let (h, v) = ((h[0] + h[1]).signum(), (v[0] + v[1]).signum());
        let (at, flip) = match (h, v) {
            (1, 1) => (4, 0),
            (1, 0) => (3, 0),
            (1, _) => (2, 0),
            (0, 1) => (1, 0),
            (0, 0) => (0, 0),
            (0, _) => (1, 1),
            (_, 1) => (2, 1),
            (_, 0) => (3, 1),
            _ => (4, 1),
        };
        let negative = match bits {
            Coded::Mq(_) => bits.bit(&mut cx[SIGNS + at]) ^ flip,
            Coded::Raw { .. } => bits.bit(&mut cx[SIGNS + at]),
        };
        let i = self.at(x, y);
        self.sign[i] = if negative == 1 { -1 } else { 1 };
        self.size[i] = 1 << plane;
    }

    fn significance(&mut self, bits: &mut Coded, cx: &mut [Context; 19], plane: u32) {
        for (x, y) in scan(self.w, self.h) {
            let (i, near) = (self.at(x, y), self.near(x, y));
            if self.sign[i] == 0 && near > 0 {
                self.visited[i] = true;
                if bits.bit(&mut cx[near]) == 1 {
                    self.rise(bits, cx, x, y, plane);
                }
            }
        }
    }

    fn refinement(&mut self, bits: &mut Coded, cx: &mut [Context; 19], plane: u32) {
        for (x, y) in scan(self.w, self.h) {
            let i = self.at(x, y);
            if self.sign[i] == 0 || self.visited[i] {
                continue;
            }
            let at = if self.refined[i] {
                2
            } else {
                usize::from(self.near(x, y) > 0)
            };
            self.size[i] |= u32::from(bits.bit(&mut cx[REFINED + at])) << plane;
            self.refined[i] = true;
        }
    }

    fn cleanup(&mut self, bits: &mut Coded, cx: &mut [Context; 19], plane: u32) {
        for s in (0..self.h).step_by(4) {
            for x in 0..self.w {
                let end = (s + 4).min(self.h);
                let mut y = s;
                let quiet = end - s == 4
                    && (s..end).all(|y| {
                        let i = self.at(x, y);
                        self.sign[i] == 0 && !self.visited[i] && self.near(x, y) == 0
                    });
                if quiet {
                    if bits.bit(&mut cx[RUN]) == 0 {
                        continue;
                    }
                    let k = bits.bit(&mut cx[PLAIN]) << 1 | bits.bit(&mut cx[PLAIN]);
                    y += usize::from(k);
                    self.rise(bits, cx, x, y, plane);
                    y += 1;
                }
                for y in y..end {
                    let i = self.at(x, y);
                    if self.sign[i] == 0 && !self.visited[i] {
                        let near = self.near(x, y);
                        if bits.bit(&mut cx[near]) == 1 {
                            self.rise(bits, cx, x, y, plane);
                        }
                    }
                }
            }
        }
        self.visited.fill(false);
    }
}

/// `block`'s coefficients, signed, in units of its band's step; `planes` is
/// how many bit planes the band has, and by how many a region of interest lies
/// above them (§H.1).
fn block_values(
    block: &Block,
    kind: usize,
    (planes, raised): (u32, u32),
    style: u32,
    exact: bool,
) -> Res<Vec<f32>> {
    let (w, h) = (block.area.w(), block.area.h());
    let mut out = vec![0f32; w * h];
    let Some(top) = (planes + raised)
        .checked_sub(block.zeros)
        .filter(|n| *n > 0)
    else {
        return Ok(out);
    };
    if top > 31 {
        return Err("a JPEG 2000 block of more than 31 bit planes".into());
    }
    let n = (w + 2) * (h + 2);
    let mut t = Tier1 {
        w,
        h,
        size: vec![0; n],
        sign: vec![0; n],
        refined: vec![false; n],
        visited: vec![false; n],
        kind,
        causal: style & style::CAUSAL != 0,
    };
    let mut cx = contexts();
    // The first pass is the top plane's cleanup.
    let (mut pass, mut last) = (0u32, top);
    'all: for s in &block.segments {
        let raw = style & style::BYPASS != 0 && pass >= 10 && !pass.is_multiple_of(3);
        let mut bits = if raw {
            Coded::Raw {
                data: &s.data,
                at: 0,
                left: 0,
                byte: 0,
            }
        } else {
            Coded::Mq(Mq::new(&s.data))
        };
        for _ in 0..s.passes {
            let Some(plane) = (top - 1).checked_sub(pass.div_ceil(3)) else {
                break 'all;
            };
            match pass % 3 {
                0 => {
                    t.cleanup(&mut bits, &mut cx, plane);
                    if style & style::SEGMENTATION != 0 {
                        for _ in 0..4 {
                            bits.bit(&mut cx[PLAIN]);
                        }
                    }
                }
                1 => t.significance(&mut bits, &mut cx, plane),
                _ => t.refinement(&mut bits, &mut cx, plane),
            }
            last = plane;
            if style & style::RESET != 0 {
                cx = contexts();
            }
            pass += 1;
        }
    }
    // The middle of what the planes not read could hold.
    let middle = |unread: u32| match (exact, unread) {
        (true, 0) => 0.0,
        _ => 0.5 * (1u32 << unread.min(31)) as f32,
    };
    for y in 0..h {
        for x in 0..w {
            let i = t.at(x, y);
            if t.sign[i] != 0 {
                // At or above the band's own planes only the region's are.
                let up = if raised > 0 && u64::from(t.size[i]) >> planes.min(63) != 0 {
                    raised
                } else {
                    0
                };
                let size =
                    t.size[i].checked_shr(up).unwrap_or(0) as f32 + middle(last.saturating_sub(up));
                out[y * w + x] = f32::from(t.sign[i]) * size;
            }
        }
    }
    Ok(out)
}

/// One component of a tile, from its smallest resolution up.
fn component_samples(
    resolutions: &[Resolution],
    c: &Component,
    code: &Coding,
    steps: &Steps,
    raised: u32,
) -> Res<Vec<f32>> {
    let mut low: Vec<f32> = Vec::new();
    for (r, res) in resolutions.iter().enumerate() {
        let (w, h) = (res.area.w(), res.area.h());
        let mut all = vec![0f32; w * h];
        if r > 0 {
            // The resolution below lies on the even places.
            let below = &resolutions[r - 1].area;
            spread(&mut all, &res.area, below, 0, &low);
        }
        for band in &res.bands {
            let gain = [0, 1, 1, 2][band.kind];
            let step = if code.reversible {
                1.0
            } else {
                let e = (c.bits + gain) as i32 - band.exponent as i32;
                2f32.powi(e) * (1.0 + band.mantissa as f32 / 2048.0)
            };
            let planes = (steps.guard + band.exponent).saturating_sub(1);
            let across = band.area.w();
            let mut own = vec![0f32; across * band.area.h()];
            for block in band.precincts.iter().flat_map(|p| &p.blocks) {
                if block.segments.is_empty() {
                    continue;
                }
                let v = block_values(
                    block,
                    band.kind,
                    (planes, raised),
                    code.style,
                    code.reversible,
                )?;
                for (j, row) in v.chunks_exact(block.area.w().max(1)).enumerate() {
                    let at = ((block.area.y0 - band.area.y0) as usize + j) * across
                        + (block.area.x0 - band.area.x0) as usize;
                    for (d, s) in own[at..].iter_mut().zip(row) {
                        *d = s * step;
                    }
                }
            }
            if r == 0 {
                all = own;
            } else {
                spread(&mut all, &res.area, &band.area, band.kind, &own);
            }
        }
        if r > 0 {
            join(&mut all, &res.area, code.reversible);
        }
        low = all;
    }
    Ok(low)
}

/// Lay a band's coefficients on the places of `to` its `kind` has.
fn spread(all: &mut [f32], to: &Area, band: &Area, kind: usize, own: &[f32]) {
    let (w, across) = (to.w(), band.w());
    for (k, v) in own.iter().enumerate() {
        let x = 2 * (band.x0 as usize + k % across) + (kind & 1) - to.x0 as usize;
        let y = 2 * (band.y0 as usize + k / across) + (kind >> 1) - to.y0 as usize;
        all[y * w + x] = *v;
    }
}

// ── Wavelets (Annex F) ──────────────────────────────────────────────────────

fn join(all: &mut [f32], area: &Area, reversible: bool) {
    let (w, h) = (area.w(), area.h());
    let line: fn(&mut [f32], u32) = if reversible { line_5_3 } else { line_9_7 };
    for row in all.chunks_exact_mut(w.max(1)) {
        line(row, area.x0);
    }
    let mut column = vec![0f32; h];
    for x in 0..w {
        for (y, v) in column.iter_mut().enumerate() {
            *v = all[y * w + x];
        }
        line(&mut column, area.y0);
        for (y, v) in column.iter().enumerate() {
            all[y * w + x] = *v;
        }
    }
}

/// Add `f(before, after)` to every value whose place has parity `odd`, the
/// line mirrored at its ends.
fn lift(v: &mut [f32], from: u32, odd: u32, f: impl Fn(f32, f32) -> f32) {
    let n = v.len();
    let first = ((from ^ odd) & 1) as usize;
    for i in (first..n).step_by(2) {
        let before = if i > 0 { i - 1 } else { 1 };
        let after = if i + 1 < n { i + 1 } else { i - 1 };
        v[i] += f(v[before], v[after]);
    }
}

fn line_5_3(v: &mut [f32], from: u32) {
    if v.len() < 2 {
        if from & 1 == 1 {
            v.iter_mut().for_each(|v| *v = (*v / 2.0).floor());
        }
        return;
    }
    lift(v, from, 0, |a, b| -((a + b + 2.0) / 4.0).floor());
    lift(v, from, 1, |a, b| ((a + b) / 2.0).floor());
}

fn line_9_7(v: &mut [f32], from: u32) {
    if v.len() < 2 {
        if from & 1 == 1 {
            v.iter_mut().for_each(|v| *v /= 2.0);
        }
        return;
    }
    const K: f32 = 1.230_174_1;
    for (i, v) in v.iter_mut().enumerate() {
        *v *= if (from as usize + i).is_multiple_of(2) {
            K
        } else {
            1.0 / K
        };
    }
    for (odd, by) in [
        (0, -0.443_506_85),
        (1, -0.882_911_1),
        (0, 0.052_980_12),
        (1, 1.586_134_3),
    ] {
        lift(v, from, odd, |a, b| by * (a + b));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 5/3 wavelet of a ramp has no detail but at its mirrored end, and
    /// comes back whole.
    #[test]
    fn a_ramp_comes_back_through_the_5_3_wavelet() {
        // 0 1 2 3 4 5: the odd places are predicted, but the last one is 1 off.
        let mut v = [0.0, 0.0, 2.0, 0.0, 4.0, 1.0];
        line_5_3(&mut v, 0);
        assert_eq!(v, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    }

    /// Sample `c` at `(x, y)` of the vectors' picture (tests/vectors/pdf).
    fn painted(x: usize, y: usize, c: usize) -> i64 {
        ((11 * x + 7 * y + 85 * c + 9 * ((x * y) % 13)) % 256) as i64
    }

    #[test]
    fn openjpeg_streams_in_every_progression() -> Res<()> {
        macro_rules! stream {
            ($name:literal) => {
                (
                    $name,
                    &include_bytes!(concat!("../../tests/vectors/pdf/", $name, ".j2k"))[..],
                )
            };
        }
        // The 9/7 wavelet rounds: OpenJPEG itself is 2 of 255 off at this rate.
        let rows = [
            (stream!("lrcp"), 0),
            (stream!("rlcp"), 0),
            (stream!("rpcl"), 0),
            (stream!("pcrl"), 0),
            (stream!("cprl"), 0),
            (stream!("tiles"), 0),
            (stream!("lossy"), 3),
        ];
        for ((name, data), tolerance) in rows {
            let got = decode(data, &|_, _| true)?;
            assert_eq!((got.width, got.height, got.channels), (23, 19, 3), "{name}");
            for (k, v) in got.samples.iter().enumerate() {
                let want = painted(k / 3 % 23, k / 3 / 23, k % 3);
                let off = (i64::from(*v) - want * 257).abs();
                assert!(off <= tolerance * 257, "{name} at {k}: {v}, not {want}");
            }
        }
        Ok(())
    }

    /// A JP2 file of the indices 0, 1, 2, 3 under a palette of two columns
    /// mapped to `channels` channels, the columns in turn.
    fn paletted(channels: usize) -> Vec<u8> {
        let boxed = |kind: &[u8], body: &[u8]| {
            let mut out = (body.len() as u32 + 8).to_be_bytes().to_vec();
            out.extend_from_slice(kind);
            out.extend_from_slice(body);
            out
        };
        // Four entries of two 8-bit columns.
        let palette = [0, 4, 2, 7, 7, 10, 200, 20, 150, 30, 100, 40, 50];
        let map: Vec<u8> = (0..channels)
            .flat_map(|k| [0, 0, 1, (k % 2) as u8])
            .collect();
        let header = [boxed(b"pclr", &palette), boxed(b"cmap", &map)].concat();
        let code = include_bytes!("../../tests/vectors/pdf/indices.j2k");
        [boxed(b"jp2h", &header), boxed(b"jp2c", code)].concat()
    }

    #[test]
    fn a_palette_maps_no_more_channels_than_a_codestream_holds() -> Res<()> {
        let got = decode(&paletted(2), &|_, _| true)?;
        let want = [10, 200, 20, 150, 30, 100, 40, 50];
        assert_eq!(got.samples, want.map(|v| v * 257));
        assert!(decode(&paletted(MAX_CHANNELS + 1), &|_, _| true).is_err());
        // The caller's limit is asked for the channels the map makes.
        assert!(decode(&paletted(3), &|w, _| w <= 8).is_err());
        Ok(())
    }
}
