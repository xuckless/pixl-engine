//! Adobe `.cube` colour lookup tables.
//!
//! A `.cube` file holds exactly one table: a 3D cube (`LUT_3D_SIZE n`, n³
//! entries) or a 1D shaper (`LUT_1D_SIZE n`, n entries), every entry three
//! floats. [`parse_cube`] reads one; [`apply_3d`] runs a cube over interleaved
//! RGB with tetrahedral interpolation; [`apply_1d`] runs a shaper per channel
//! with linear interpolation.
//!
//! Nothing here clamps the *table* — entries above 1.0 and below 0.0 are
//! legitimate and are kept as written. What happens to an input coordinate
//! outside the declared domain is the caller's [`OutOfDomain`]: clamped into
//! it, scaled into it, or carried along the edge cell's slope. Every clamp,
//! scale and extension is counted and returned so the caller can report it.

pub use crate::color::grade::OutOfDomain;
use crate::error::PixlError;

/// Smallest table either keyword accepts: one entry cannot be interpolated.
const MIN_SIZE: usize = 2;
/// Largest `LUT_3D_SIZE` accepted. 64³ entries is 786 432 floats — the biggest
/// cube any grading application exports.
const MAX_3D_SIZE: usize = 64;
/// Largest `LUT_1D_SIZE` accepted: a 16-bit shaper.
const MAX_1D_SIZE: usize = 65_536;

/// Which of the two `.cube` table shapes a [`Lut`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LutKind {
    /// `LUT_3D_SIZE size`: a cube of `size³` RGB entries.
    Cube3d { size: usize },
    /// `LUT_1D_SIZE size`: `size` entries, one curve per channel.
    Shaper1d { size: usize },
}

/// A parsed `.cube` table.
#[derive(Debug, Clone, PartialEq)]
pub struct Lut {
    pub kind: LutKind,
    /// Input value that maps to the first entry on each axis.
    pub domain_min: [f32; 3],
    /// Input value that maps to the last entry on each axis.
    pub domain_max: [f32; 3],
    /// 3D: size³ × 3 floats, **red index varies fastest**
    /// (`idx = r + size*g + size*size*b`). 1D: size × 3.
    pub table: Vec<f32>,
    pub title: Option<String>,
}

/// An `InvalidRequest` on `field` whose detail starts with the offending line.
fn at_line(field: &str, line: usize, detail: impl std::fmt::Display) -> PixlError {
    PixlError::invalid(field, format!("line {line}: {detail}"))
}

/// Cut a line at its `#` comment. A `#` inside a double-quoted `TITLE` is part
/// of the title, not a comment.
fn strip_comment(raw: &str) -> &str {
    let mut quoted = false;
    for (i, c) in raw.char_indices() {
        match c {
            '"' => quoted = !quoted,
            '#' if !quoted => return &raw[..i],
            _ => {}
        }
    }
    raw
}

/// Parse `rest` as exactly three finite floats. `context` is the start of the
/// message when it is not: `"expected"` for a data line, `"DOMAIN_MIN expects"`
/// for a keyword's arguments.
fn three_floats(
    rest: &str,
    line: usize,
    context: &str,
    field: &str,
) -> Result<[f32; 3], PixlError> {
    if rest.contains(',') {
        return Err(at_line(
            field,
            line,
            format!(
                "comma decimal separator in \"{rest}\" — European-locale export? \
                 .cube files use \".\" as the decimal point"
            ),
        ));
    }
    let wrong = || {
        at_line(
            field,
            line,
            format!("{context} three floats, found \"{rest}\""),
        )
    };
    let mut out = [0.0f32; 3];
    let mut count = 0usize;
    for word in rest.split_whitespace() {
        let value = match word.parse::<f32>() {
            Ok(v) if v.is_finite() => v,
            _ => return Err(wrong()),
        };
        if count == 3 {
            return Err(wrong());
        }
        out[count] = value;
        count += 1;
    }
    if count != 3 {
        return Err(wrong());
    }
    Ok(out)
}

/// Parse the single integer argument of `LUT_3D_SIZE` / `LUT_1D_SIZE` and
/// check it against the keyword's range.
fn parse_size(
    rest: &str,
    keyword: &str,
    max: usize,
    line: usize,
    field: &str,
) -> Result<usize, PixlError> {
    let value = match rest.parse::<i64>() {
        Ok(v) => v,
        Err(_) => {
            return Err(at_line(
                field,
                line,
                format!("{keyword} expects one integer, found \"{rest}\""),
            ));
        }
    };
    if value < MIN_SIZE as i64 || value > max as i64 {
        return Err(at_line(
            field,
            line,
            format!("{keyword} {value} is outside {MIN_SIZE}..={max}"),
        ));
    }
    Ok(value as usize)
}

/// Parse an Adobe `.cube` file. `field` is the request path used in error
/// messages, e.g. `"grade.ops[2].lut"` — every error is
/// `PixlError::InvalidRequest { field, detail: "line N: …" }`.
///
/// Accepted: `#` comments to end of line, blank lines, `\r\n` line endings, a
/// leading UTF-8 BOM, `TITLE "…"` (quoted or not), exactly one of
/// `LUT_3D_SIZE` (2..=64) / `LUT_1D_SIZE` (2..=65536), optional `DOMAIN_MIN` /
/// `DOMAIN_MAX`, then exactly size³ (or size) lines of three finite floats.
/// Anything else — an unknown keyword, both size keywords, a comma decimal
/// separator, a short or long table, a domain whose minimum is not below its
/// maximum — is refused by name. Table values are stored exactly as written.
pub fn parse_cube(text: &str, field: &str) -> Result<Lut, PixlError> {
    let text = match text.strip_prefix('\u{FEFF}') {
        Some(without_bom) => without_bom,
        None => text,
    };

    let mut title: Option<String> = None;
    let mut size_3d: Option<usize> = None;
    let mut size_1d: Option<usize> = None;
    let mut domain_min: Option<[f32; 3]> = None;
    let mut domain_max: Option<[f32; 3]> = None;
    // The last line that declared either DOMAIN keyword, for the min/max check.
    let mut domain_line = 0usize;
    // Set on the first data line, once the size keyword is known to be settled.
    let mut expected_entries: Option<usize> = None;
    let mut table: Vec<f32> = Vec::new();
    let mut line_count = 0usize;

    for (index, raw) in text.lines().enumerate() {
        let line_no = index + 1;
        line_count = line_no;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        let (keyword, rest) = match line.split_once(char::is_whitespace) {
            Some((k, r)) => (k, r.trim()),
            None => (line, ""),
        };

        // A line that starts with a letter is a keyword; anything else (a
        // digit, a sign, a decimal point — or garbage) is a table entry.
        let is_keyword = keyword
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic());

        if !is_keyword {
            let expected = match expected_entries {
                Some(e) => e,
                None => {
                    let e = match (size_3d, size_1d) {
                        (Some(s), None) => s * s * s,
                        (None, Some(s)) => s,
                        _ => {
                            return Err(at_line(
                                field,
                                line_no,
                                "table data begins before LUT_3D_SIZE or LUT_1D_SIZE was declared",
                            ));
                        }
                    };
                    expected_entries = Some(e);
                    table.reserve_exact(e * 3);
                    e
                }
            };
            if table.len() / 3 >= expected {
                let what = match (size_3d, size_1d) {
                    (Some(s), _) => format!("LUT_3D_SIZE {s} (size cubed)"),
                    (None, Some(s)) => format!("LUT_1D_SIZE {s}"),
                    (None, None) => "the declared size".to_string(),
                };
                return Err(at_line(
                    field,
                    line_no,
                    format!("more than {expected} entries; {what} allows exactly {expected}"),
                ));
            }
            let entry = three_floats(line, line_no, "expected", field)?;
            table.extend_from_slice(&entry);
            continue;
        }

        if expected_entries.is_some() {
            return Err(at_line(
                field,
                line_no,
                format!(
                    "keyword {keyword} after the table data began; every keyword precedes the data"
                ),
            ));
        }

        match keyword {
            "TITLE" => {
                if title.is_some() {
                    return Err(at_line(field, line_no, "TITLE declared twice"));
                }
                if rest.is_empty() {
                    return Err(at_line(field, line_no, "TITLE expects a name"));
                }
                let name = if rest.len() >= 2 && rest.starts_with('"') && rest.ends_with('"') {
                    &rest[1..rest.len() - 1]
                } else {
                    rest
                };
                title = Some(name.to_string());
            }
            "LUT_3D_SIZE" => {
                if size_3d.is_some() {
                    return Err(at_line(field, line_no, "LUT_3D_SIZE declared twice"));
                }
                if let Some(s) = size_1d {
                    return Err(at_line(
                        field,
                        line_no,
                        format!(
                            "LUT_3D_SIZE and LUT_1D_SIZE {s} both declared; a .cube file holds one table"
                        ),
                    ));
                }
                size_3d = Some(parse_size(rest, keyword, MAX_3D_SIZE, line_no, field)?);
            }
            "LUT_1D_SIZE" => {
                if size_1d.is_some() {
                    return Err(at_line(field, line_no, "LUT_1D_SIZE declared twice"));
                }
                if let Some(s) = size_3d {
                    return Err(at_line(
                        field,
                        line_no,
                        format!(
                            "LUT_1D_SIZE and LUT_3D_SIZE {s} both declared; a .cube file holds one table"
                        ),
                    ));
                }
                size_1d = Some(parse_size(rest, keyword, MAX_1D_SIZE, line_no, field)?);
            }
            "DOMAIN_MIN" => {
                if domain_min.is_some() {
                    return Err(at_line(field, line_no, "DOMAIN_MIN declared twice"));
                }
                domain_min = Some(three_floats(rest, line_no, "DOMAIN_MIN expects", field)?);
                domain_line = line_no;
            }
            "DOMAIN_MAX" => {
                if domain_max.is_some() {
                    return Err(at_line(field, line_no, "DOMAIN_MAX declared twice"));
                }
                domain_max = Some(three_floats(rest, line_no, "DOMAIN_MAX expects", field)?);
                domain_line = line_no;
            }
            other => {
                return Err(at_line(
                    field,
                    line_no,
                    format!("unknown keyword \"{other}\""),
                ));
            }
        }
    }

    let (kind, expected, what) = match (size_3d, size_1d) {
        (Some(s), None) => (
            LutKind::Cube3d { size: s },
            s * s * s,
            format!("LUT_3D_SIZE {s} (size cubed)"),
        ),
        (None, Some(s)) => (LutKind::Shaper1d { size: s }, s, format!("LUT_1D_SIZE {s}")),
        (None, None) => {
            return Err(at_line(
                field,
                line_count,
                "no LUT_3D_SIZE or LUT_1D_SIZE keyword; a .cube file must declare one",
            ));
        }
        // Both is refused at the second declaration above.
        (Some(_), Some(_)) => {
            return Err(at_line(
                field,
                line_count,
                "LUT_3D_SIZE and LUT_1D_SIZE both declared; a .cube file holds one table",
            ));
        }
    };

    let found = table.len() / 3;
    if found != expected {
        return Err(at_line(
            field,
            line_count,
            format!("end of file after {found} entries; {what} needs exactly {expected}"),
        ));
    }

    // 0 0 0 / 1 1 1 are the .cube format's documented defaults for an absent
    // DOMAIN_MIN / DOMAIN_MAX (Adobe Cube LUT Specification 1.0, §"Input
    // domain"). This is a fact about the file format, like `apply::fallback_for`
    // is about untagged image formats — not an engine decision.
    let domain_min = domain_min.unwrap_or([0.0, 0.0, 0.0]);
    let domain_max = domain_max.unwrap_or([1.0, 1.0, 1.0]);
    for (axis, name) in ["red", "green", "blue"].iter().enumerate() {
        if domain_min[axis] >= domain_max[axis] {
            return Err(at_line(
                field,
                domain_line,
                format!(
                    "DOMAIN_MIN {} is not below DOMAIN_MAX {} on the {name} axis",
                    domain_min[axis], domain_max[axis]
                ),
            ));
        }
    }

    Ok(Lut {
        kind,
        domain_min,
        domain_max,
        table,
        title,
    })
}

/// Per-axis input mapping: `t = (v - min) * inv_range`.
pub(crate) type Axes = [(f32, f32); 3];

/// The domain of a `Lut` as (min, 1/(max-min)) per axis, refusing a domain
/// that would divide by zero or run backwards. A parsed `Lut` always passes;
/// a hand-built one might not.
pub(crate) fn axes_of(lut: &Lut) -> Result<Axes, PixlError> {
    let mut axes = [(0.0f32, 0.0f32); 3];
    for (axis, name) in ["red", "green", "blue"].iter().enumerate() {
        let (min, max) = (lut.domain_min[axis], lut.domain_max[axis]);
        if !min.is_finite() || !max.is_finite() || min >= max {
            return Err(PixlError::invalid(
                "lut",
                format!("domain_min {min} is not below domain_max {max} on the {name} axis"),
            ));
        }
        // Pass 98 C20: narrower, `1 / (max − min)` is infinite or nearly.
        if max - min < DOMAIN_MIN_RANGE {
            return Err(PixlError::invalid(
                "lut",
                format!(
                    "the domain {min}..{max} on the {name} axis is narrower than {DOMAIN_MIN_RANGE}"
                ),
            ));
        }
        axes[axis] = (min, 1.0 / (max - min));
    }
    Ok(axes)
}

/// What a table did to the inputs outside its domain.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Applied {
    /// Samples clamped into `[domain_min, domain_max]`.
    pub clamped: u64,
    /// Under [`OutOfDomain::ScaleHeadroom`], pixels scaled down into the
    /// domain; under [`OutOfDomain::ExtendSlope`], samples carried past its
    /// edge. Zero under [`OutOfDomain::Clamp`].
    pub beyond: u64,
}

impl std::ops::AddAssign for Applied {
    fn add_assign(&mut self, o: Applied) {
        self.clamped += o.clamped;
        self.beyond += o.beyond;
    }
}

/// The narrowest domain a table may declare, and the least `DOMAIN_MAX`
/// `ScaleHeadroom` divides by (Pass 98 C20, C21).
pub const DOMAIN_MIN_RANGE: f32 = 1e-6;

/// How far past its domain `ExtendSlope` carries an input, in domains
/// (Pass 98 C21): beyond, it is held there, still counted as beyond.
pub(crate) const EXTEND_LIMIT: f32 = 16_384.0;

/// `1 / DOMAIN_MAX` per axis, the scale [`OutOfDomain::ScaleHeadroom`]
/// measures a pixel's excess with: it needs a domain whose top is above 0.
pub(crate) fn headroom_scale(lut: &Lut) -> Result<[f32; 3], PixlError> {
    let mut inv = [0f32; 3];
    for (axis, name) in ["red", "green", "blue"].iter().enumerate() {
        let max = lut.domain_max[axis];
        if !(max.is_finite() && max >= DOMAIN_MIN_RANGE) {
            return Err(PixlError::invalid(
                "out_of_domain",
                format!(
                    "ScaleHeadroom scales a pixel down until it fits under DOMAIN_MAX, and this table's {name} axis stops at {max} — name Clamp or ExtendSlope"
                ),
            ));
        }
        inv[axis] = 1.0 / max;
    }
    Ok(inv)
}

/// The scale [`OutOfDomain::ScaleHeadroom`] divides a pixel by:
/// `m = max(1, max_c v_c / DOMAIN_MAX_c)`.
#[inline]
fn headroom(px: &[f32], inv: &[f32; 3]) -> f32 {
    let mut m = 1.0f32;
    for (v, i) in px.iter().zip(inv) {
        m = m.max(v * i);
    }
    m
}

fn check_amount(amount: f32) -> Result<(), PixlError> {
    if amount.is_finite() && (0.0..=1.0).contains(&amount) {
        Ok(())
    } else {
        Err(PixlError::invalid(
            "amount",
            format!("{amount} is outside 0.0..=1.0; above 1 would extrapolate the LUT"),
        ))
    }
}

/// Where an input value lands on a lattice axis of `size` points: the lower
/// index, the fraction towards the next index, and whether the value had to be
/// clamped into the domain. At the top of the domain the index is `size - 2`
/// with fraction 1.0, so `index + 1` is always a valid lattice point.
#[inline]
fn locate(v: f32, min: f32, inv_range: f32, size: usize) -> (usize, f32, bool) {
    let t = (v - min) * inv_range;
    let (t, clamped) = if t < 0.0 {
        (0.0, true)
    } else if t > 1.0 {
        (1.0, true)
    } else {
        (t, false) // NaN comes through here unchanged and uncounted
    };
    let p = t * (size - 1) as f32;
    let i = p as usize;
    if i >= size - 1 {
        (size - 2, 1.0, clamped)
    } else {
        (i, p - i as f32, clamped)
    }
}

/// As [`locate`], but an input outside the domain keeps its distance: it
/// lands in the edge cell (index `0` below, `size - 2` above) with a fraction
/// below 0 or above 1, and the cell's interpolant carries on along its own
/// slope. The flag says it did. Inside the domain this is [`locate`] exactly.
#[inline]
fn locate_extended(v: f32, min: f32, inv_range: f32, size: usize) -> (usize, f32, bool) {
    let t = ((v - min) * inv_range).clamp(-EXTEND_LIMIT, EXTEND_LIMIT);
    if t < 0.0 {
        (0, t * (size - 1) as f32, true)
    } else if t > 1.0 {
        let p = t * (size - 1) as f32;
        (size - 2, p - (size - 2) as f32, true)
    } else {
        let (i, f, _) = locate(v, min, inv_range, size);
        (i, f, false)
    }
}

/// Apply a 3D LUT in place to interleaved RGB f32 samples (`buf.len() % 3 == 0`)
/// with tetrahedral interpolation. `amount` in 0.0..=1.0 blends:
/// `out = src + amount * (lut(src) - src)`. An input outside the domain is
/// treated as `out_of_domain` says (the rules are on [`OutOfDomain`]); the
/// counts say how many samples were clamped and how many went beyond.
///
/// Tetrahedral rather than trilinear because it keeps the r=g=b diagonal
/// exact: when every fractional is `d` the sum telescopes to
/// `c000 + d·(c111 − c000)`, so a neutral input stays neutral — inside the
/// domain, and along the slope `ExtendSlope` continues past it.
pub fn apply_3d(
    lut: &Lut,
    buf: &mut [f32],
    amount: f32,
    out_of_domain: OutOfDomain,
) -> Result<Applied, PixlError> {
    let size = match lut.kind {
        LutKind::Cube3d { size } => size,
        LutKind::Shaper1d { size } => {
            return Err(PixlError::invalid(
                "lut",
                format!("apply_3d needs a 3D cube; this LUT is a 1D shaper of size {size}"),
            ));
        }
    };
    if size < MIN_SIZE {
        return Err(PixlError::invalid(
            "lut",
            format!("a 3D cube needs size >= {MIN_SIZE}, this one is {size}"),
        ));
    }
    let needed = size * size * size * 3;
    if lut.table.len() != needed {
        return Err(PixlError::invalid(
            "lut",
            format!(
                "table holds {} floats; a cube of size {size} needs exactly {needed}",
                lut.table.len()
            ),
        ));
    }
    if !buf.len().is_multiple_of(3) {
        return Err(PixlError::invalid(
            "buf",
            format!("{} samples is not a whole number of RGB pixels", buf.len()),
        ));
    }
    check_amount(amount)?;
    let axes = axes_of(lut)?;
    let scale = match out_of_domain {
        OutOfDomain::ScaleHeadroom => Some(headroom_scale(lut)?),
        _ => None,
    };
    let extend = out_of_domain == OutOfDomain::ExtendSlope;

    let table = lut.table.as_slice();
    // Offsets (in floats) of the lattice neighbours of a corner.
    let off_r = 3;
    let off_g = 3 * size;
    let off_b = 3 * size * size;
    let off_111 = off_r + off_g + off_b;

    let mut counts = Applied::default();
    for px in buf.as_chunks_mut::<3>().0 {
        // The pixel the table is looked up at, and what its answer is
        // multiplied by: itself and 1, or under ScaleHeadroom the pixel
        // brought under the domain's top and the factor that did it.
        let m = match &scale {
            Some(inv) => headroom(px, inv),
            None => 1.0,
        };
        let at = if m > 1.0 {
            counts.beyond += 1;
            [px[0] / m, px[1] / m, px[2] / m]
        } else {
            [px[0], px[1], px[2]]
        };
        let ((ri, dr, cr), (gi, dg, cg), (bi, db, cb)) = if extend {
            (
                locate_extended(at[0], axes[0].0, axes[0].1, size),
                locate_extended(at[1], axes[1].0, axes[1].1, size),
                locate_extended(at[2], axes[2].0, axes[2].1, size),
            )
        } else {
            (
                locate(at[0], axes[0].0, axes[0].1, size),
                locate(at[1], axes[1].0, axes[1].1, size),
                locate(at[2], axes[2].0, axes[2].1, size),
            )
        };
        let outside = u64::from(cr) + u64::from(cg) + u64::from(cb);
        if extend {
            counts.beyond += outside;
        } else {
            counts.clamped += outside;
        }

        let base = ri * off_r + gi * off_g + bi * off_b;

        // Pick the tetrahedron the point lies in: the path c000 → a → b → c111
        // through the cube, and the weight each leg carries.
        //   out = c000 + w1·(a − c000) + w2·(b − a) + w3·(c111 − b)
        let (a, b, w1, w2, w3) = if dr > dg {
            if dg > db {
                (off_r, off_r + off_g, dr, dg, db)
            } else if dr > db {
                (off_r, off_r + off_b, dr, db, dg)
            } else {
                (off_b, off_r + off_b, db, dr, dg)
            }
        } else if db > dg {
            (off_b, off_g + off_b, db, dg, dr)
        } else if db > dr {
            (off_g, off_g + off_b, dg, db, dr)
        } else {
            (off_g, off_r + off_g, dg, dr, db)
        };

        let c000 = &table[base..base + 3];
        let ca = &table[base + a..base + a + 3];
        let cb = &table[base + b..base + b + 3];
        let c111 = &table[base + off_111..base + off_111 + 3];

        for (ch, sample) in px.iter_mut().enumerate() {
            let mut v = c000[ch]
                + w1 * (ca[ch] - c000[ch])
                + w2 * (cb[ch] - ca[ch])
                + w3 * (c111[ch] - cb[ch]);
            if m > 1.0 {
                v *= m;
            }
            *sample += amount * (v - *sample);
        }
    }
    Ok(counts)
}

/// Apply a 1D shaper per channel in place (linear interpolation between the two
/// nearest entries), with the same `amount` and `out_of_domain` semantics as
/// [`apply_3d`] — `ScaleHeadroom`'s factor is the pixel's, so the channels
/// keep their ratios. `channels` is 1 or 3: for 1 the red column of the table
/// is used for every sample (a shaper on grey pixels).
pub fn apply_1d(
    lut: &Lut,
    buf: &mut [f32],
    channels: u8,
    amount: f32,
    out_of_domain: OutOfDomain,
) -> Result<Applied, PixlError> {
    let size = match lut.kind {
        LutKind::Shaper1d { size } => size,
        LutKind::Cube3d { size } => {
            return Err(PixlError::invalid(
                "lut",
                format!("apply_1d needs a 1D shaper; this LUT is a 3D cube of size {size}"),
            ));
        }
    };
    if size < MIN_SIZE {
        return Err(PixlError::invalid(
            "lut",
            format!("a 1D shaper needs size >= {MIN_SIZE}, this one is {size}"),
        ));
    }
    let needed = size * 3;
    if lut.table.len() != needed {
        return Err(PixlError::invalid(
            "lut",
            format!(
                "table holds {} floats; a shaper of size {size} needs exactly {needed}",
                lut.table.len()
            ),
        ));
    }
    let channels = match channels {
        1 => 1usize,
        3 => 3usize,
        other => {
            return Err(PixlError::invalid(
                "channels",
                format!("apply_1d takes 1 (grey) or 3 (RGB) channels, not {other}"),
            ));
        }
    };
    if !buf.len().is_multiple_of(channels) {
        return Err(PixlError::invalid(
            "buf",
            format!(
                "{} samples is not a whole number of {channels}-channel pixels",
                buf.len()
            ),
        ));
    }
    check_amount(amount)?;
    let axes = axes_of(lut)?;
    let scale = match out_of_domain {
        OutOfDomain::ScaleHeadroom => Some(headroom_scale(lut)?),
        _ => None,
    };
    let extend = out_of_domain == OutOfDomain::ExtendSlope;

    let table = lut.table.as_slice();
    let mut counts = Applied::default();
    for px in buf.chunks_exact_mut(channels) {
        let m = match &scale {
            Some(inv) => headroom(px, inv),
            None => 1.0,
        };
        if m > 1.0 {
            counts.beyond += 1;
        }
        for (ch, sample) in px.iter_mut().enumerate() {
            let at = if m > 1.0 { *sample / m } else { *sample };
            let (i, f, c) = if extend {
                locate_extended(at, axes[ch].0, axes[ch].1, size)
            } else {
                locate(at, axes[ch].0, axes[ch].1, size)
            };
            if extend {
                counts.beyond += u64::from(c);
            } else {
                counts.clamped += u64::from(c);
            }
            let lo = table[i * 3 + ch];
            let hi = table[(i + 1) * 3 + ch];
            let mut v = lo + f * (hi - lo);
            if m > 1.0 {
                v *= m;
            }
            *sample += amount * (v - *sample);
        }
    }
    Ok(counts)
}

/// A human line for reports: `"3D LUT (size 33, tetrahedral)"` /
/// `"1D shaper (size 1024)"`.
pub fn describe(lut: &Lut) -> String {
    match lut.kind {
        LutKind::Cube3d { size } => format!("3D LUT (size {size}, tetrahedral)"),
        LutKind::Shaper1d { size } => format!("1D shaper (size {size})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIELD: &str = "grade.ops[2].lut";

    /// A tiny deterministic generator for test samples in 0..1.
    fn next_unit(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32) / (1u64 << 24) as f32
    }

    fn detail_of(err: PixlError) -> String {
        match err {
            PixlError::InvalidRequest { field, detail } => {
                assert_eq!(field, FIELD);
                detail
            }
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    /// Every sample a working space can hold: in the domain, above it, below
    /// it, on its edges, and NaN.
    fn wide_samples(n: usize, seed: u64) -> Vec<f32> {
        let mut seed = seed;
        let mut v: Vec<f32> = (0..n).map(|_| next_unit(&mut seed) * 4.0 - 1.5).collect();
        for (i, x) in [0.0, 1.0, -0.0, f32::NAN, 1.0000001, 0.9999999, 3.5, -2.0]
            .into_iter()
            .enumerate()
        {
            v[i * 7] = x;
        }
        v
    }

    #[test]
    fn clamp_is_the_lut_as_it_was_bit_for_bit() {
        let cube = gamma_cube(17, 0.45);
        let shaper = parse_cube(
            "LUT_1D_SIZE 4\n0 0 1\n0.2 0.5 0.9\n0.7 0.6 0.2\n1 2 0\n",
            FIELD,
        )
        .unwrap();
        for amount in [1.0, 0.6, 0.0] {
            let src = wide_samples(3 * 4096, 7);
            let (mut now, mut then) = (src.clone(), src.clone());
            let a = apply_3d(&cube, &mut now, amount, OutOfDomain::Clamp).unwrap();
            let b = before_pass_9::apply_3d_before(&cube, &mut then, amount).unwrap();
            assert_eq!(
                a,
                Applied {
                    clamped: b,
                    beyond: 0
                }
            );
            assert!(
                now.iter()
                    .zip(&then)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
            for channels in [1u8, 3] {
                let (mut now, mut then) = (src.clone(), src.clone());
                let a = apply_1d(&shaper, &mut now, channels, amount, OutOfDomain::Clamp).unwrap();
                let b =
                    before_pass_9::apply_1d_before(&shaper, &mut then, channels, amount).unwrap();
                assert_eq!(
                    a,
                    Applied {
                        clamped: b,
                        beyond: 0
                    }
                );
                assert!(
                    now.iter()
                        .zip(&then)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
        }
    }

    #[test]
    fn scale_headroom_keeps_a_highlight_and_is_the_table_at_white() {
        let identity = gamma_cube(9, 1.0);
        // Above white: clamped flat, or scaled and kept.
        let mut flat = [2.0, 1.0, 0.5];
        let a = apply_3d(&identity, &mut flat, 1.0, OutOfDomain::Clamp).unwrap();
        assert_eq!(
            a,
            Applied {
                clamped: 1,
                beyond: 0
            }
        );
        assert_eq!(flat[0], 1.0);
        let mut kept = [2.0, 1.0, 0.5];
        let a = apply_3d(&identity, &mut kept, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        assert_eq!(
            a,
            Applied {
                clamped: 0,
                beyond: 1
            }
        );
        for (got, want) in kept.iter().zip([2.0, 1.0, 0.5]) {
            assert!((got - want).abs() < 1e-6, "{kept:?}");
        }

        // On a curved table it is m × T(v / m), m the largest channel.
        let cube = gamma_cube(33, 0.5);
        let mut px = [3.0, 1.5, 0.3];
        apply_3d(&cube, &mut px, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        let mut at = [1.0, 0.5, 0.1];
        apply_3d(&cube, &mut at, 1.0, OutOfDomain::Clamp).unwrap();
        for (got, t) in px.iter().zip(at) {
            assert!((got - 3.0 * t).abs() < 1e-5, "{px:?} against 3 × {at:?}");
        }

        // At and below white it is the table itself, bit for bit, so the
        // rule is continuous there; just above, it is next to it.
        let src = [1.0, 0.4, 0.2];
        let (mut a, mut b) = (src, src);
        apply_3d(&cube, &mut a, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        apply_3d(&cube, &mut b, 1.0, OutOfDomain::Clamp).unwrap();
        assert_eq!(a, b);
        let mut c = [1.0001, 0.4, 0.2];
        apply_3d(&cube, &mut c, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        assert!(
            c.iter().zip(&a).all(|(x, y)| (x - y).abs() < 1e-3),
            "{c:?} {a:?}"
        );

        // Below the domain is still clamped and counted.
        let mut neg = [-0.5, 0.5, 0.5];
        let r = apply_3d(&identity, &mut neg, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        assert_eq!(
            r,
            Applied {
                clamped: 1,
                beyond: 0
            }
        );
        assert_eq!(neg[0], 0.0);

        // A shaper scales the pixel, not each channel on its own: the ratio
        // between channels of an identity shaper survives.
        let shaper = parse_cube("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n", FIELD).unwrap();
        let mut px = [4.0, 2.0, 1.0];
        let r = apply_1d(&shaper, &mut px, 3, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        assert_eq!(
            r,
            Applied {
                clamped: 0,
                beyond: 1
            }
        );
        assert_eq!(px, [4.0, 2.0, 1.0]);
        let mut grey = [3.0];
        apply_1d(&shaper, &mut grey, 1, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        assert_eq!(grey, [3.0]);

        // The domain's own top, not 1: a table up to 2 scales by v / 2.
        let wide = parse_cube("LUT_1D_SIZE 2\nDOMAIN_MAX 2 2 2\n0 0 0\n2 2 2\n", FIELD).unwrap();
        let mut px = [3.0, 1.0, 0.5];
        let r = apply_1d(&wide, &mut px, 3, 1.0, OutOfDomain::ScaleHeadroom).unwrap();
        assert_eq!(r.beyond, 1);
        assert_eq!(px, [3.0, 1.0, 0.5]);
    }

    #[test]
    fn an_identity_lut_returns_every_sample_unchanged() {
        let lut = gamma_cube(17, 1.0);
        let mut seed = 0x5eed_u64;
        let source: Vec<f32> = (0..3 * 4096).map(|_| next_unit(&mut seed)).collect();
        let mut buf = source.clone();
        let clamped = apply_3d(&lut, &mut buf, 1.0, OutOfDomain::Clamp)
            .unwrap()
            .clamped;
        assert_eq!(clamped, 0);
        for (i, (got, want)) in buf.iter().zip(&source).enumerate() {
            assert!((got - want).abs() < 1e-5, "sample {i}: {got} vs {want}");
        }
    }

    #[test]
    fn a_one_dimensional_shaper_interpolates_each_channel_independently() {
        // Red: identity. Green: doubled. Blue: constant 1.
        let text = "LUT_1D_SIZE 3\n0 0 1\n0.5 1 1\n1 2 1\n";
        let lut = parse_cube(text, FIELD).unwrap();
        assert_eq!(lut.kind, LutKind::Shaper1d { size: 3 });
        assert_eq!(describe(&lut), "1D shaper (size 3)");

        let mut rgb = [0.25, 0.25, 0.25, 1.0, 0.75, 0.0];
        let clamped = apply_1d(&lut, &mut rgb, 3, 1.0, OutOfDomain::Clamp)
            .unwrap()
            .clamped;
        assert_eq!(clamped, 0);
        let want = [0.25, 0.5, 1.0, 1.0, 1.5, 1.0];
        for (got, want) in rgb.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{rgb:?}");
        }

        // Grey uses the red column for every sample, and counts its clamps.
        let mut grey = [0.25, 0.75, 1.5];
        let clamped = apply_1d(&lut, &mut grey, 1, 1.0, OutOfDomain::Clamp)
            .unwrap()
            .clamped;
        assert_eq!(clamped, 1);
        let want = [0.25, 0.75, 1.0];
        for (got, want) in grey.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{grey:?}");
        }

        assert!(apply_1d(&lut, &mut [0.0; 4], 2, 1.0, OutOfDomain::Clamp).is_err());
        assert!(apply_3d(&lut, &mut [0.0; 3], 1.0, OutOfDomain::Clamp).is_err());
        let cube = gamma_cube(2, 1.0);
        assert!(apply_1d(&cube, &mut [0.0; 3], 3, 1.0, OutOfDomain::Clamp).is_err());
    }

    #[test]
    fn windows_line_endings_and_comments_do_not_defeat_the_parser() {
        let text = "\u{FEFF}# Exported from a Windows box\r\n\
                    TITLE \"Look #3\"   # the title keeps its hash\r\n\
                    \r\n\
                    LUT_3D_SIZE 2 # two points\r\n\
                    DOMAIN_MIN 0 0 0\r\n\
                    DOMAIN_MAX 1 1 1\r\n\
                    0 0 0\r\n1 0 0\r\n0 1 0\r\n1 1 0\r\n\
                    # halfway\r\n\
                    0 0 1\r\n1 0 1\r\n0 1 1\r\n1 1 1\r\n";
        let lut = parse_cube(text, FIELD).unwrap();
        assert_eq!(lut.title.as_deref(), Some("Look #3"));
        assert_eq!(
            lut,
            Lut {
                title: lut.title.clone(),
                ..gamma_cube(2, 1.0)
            }
        );

        // An unquoted title is stored as the rest of the line.
        let lut = parse_cube("TITLE plain name\nLUT_1D_SIZE 2\n0 0 0\n1 1 1\n", FIELD).unwrap();
        assert_eq!(lut.title.as_deref(), Some("plain name"));
    }

    #[test]
    fn scale_headroom_needs_a_domain_whose_top_is_above_zero() {
        let below = parse_cube(
            "LUT_1D_SIZE 2\nDOMAIN_MIN -2 -2 -2\nDOMAIN_MAX -1 -1 -1\n0 0 0\n1 1 1\n",
            FIELD,
        )
        .unwrap();
        assert!(headroom_scale(&below).is_err());
        assert!(apply_1d(&below, &mut [0.0; 3], 3, 1.0, OutOfDomain::ScaleHeadroom).is_err());
        apply_1d(&below, &mut [0.0; 3], 3, 1.0, OutOfDomain::Clamp).unwrap();
    }

    #[test]
    fn extend_slope_carries_the_edge_cell_on() {
        // Green doubled by a shaper: past either end it keeps doubling.
        let shaper = parse_cube("LUT_1D_SIZE 3\n0 0 1\n0.5 1 1\n1 2 1\n", FIELD).unwrap();
        let mut px = [1.5, 1.5, 1.5, -0.25, -0.25, -0.25];
        let r = apply_1d(&shaper, &mut px, 3, 1.0, OutOfDomain::ExtendSlope).unwrap();
        assert_eq!(
            r,
            Applied {
                clamped: 0,
                beyond: 6
            }
        );
        let want = [1.5, 3.0, 1.0, -0.25, -0.5, 1.0];
        for (got, w) in px.iter().zip(want) {
            assert!((got - w).abs() < 1e-6, "{px:?}");
        }

        // An affine cube is affine everywhere under the extension.
        let mut table = Vec::new();
        for b in 0..3 {
            for g in 0..3 {
                for r in 0..3 {
                    for v in [r, g, b] {
                        table.push(0.1 + 2.0 * v as f32 / 2.0);
                    }
                }
            }
        }
        let affine = Lut {
            kind: LutKind::Cube3d { size: 3 },
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table,
            title: None,
        };
        let mut px = [1.5, -0.5, 0.25, 2.0, 2.0, 2.0];
        let r = apply_3d(&affine, &mut px, 1.0, OutOfDomain::ExtendSlope).unwrap();
        assert_eq!(
            r,
            Applied {
                clamped: 0,
                beyond: 5
            }
        );
        let want = [3.1, -0.9, 0.6, 4.1, 4.1, 4.1];
        for (got, w) in px.iter().zip(want) {
            assert!((got - w).abs() < 1e-5, "{px:?}");
        }

        // A curved cube keeps a neutral neutral past its edge, and is
        // continuous at it.
        let cube = gamma_cube(17, 0.45);
        let mut px = [1.7, 1.7, 1.7];
        apply_3d(&cube, &mut px, 1.0, OutOfDomain::ExtendSlope).unwrap();
        assert!(px[0] == px[1] && px[1] == px[2] && px[0] > 1.0, "{px:?}");
        let (mut at, mut past) = ([1.0, 0.3, 0.6], [1.000001, 0.3, 0.6]);
        apply_3d(&cube, &mut at, 1.0, OutOfDomain::ExtendSlope).unwrap();
        apply_3d(&cube, &mut past, 1.0, OutOfDomain::ExtendSlope).unwrap();
        assert!(
            at.iter().zip(&past).all(|(a, b)| (a - b).abs() < 1e-4),
            "{at:?} {past:?}"
        );
    }

    /// A cube whose entry (r, g, b) is (f(r), f(g), f(b)) for a gamma curve f:
    /// not the identity, but neutral-preserving.
    fn gamma_cube(size: usize, gamma: f32) -> Lut {
        let n = (size - 1) as f32;
        let mut table = Vec::with_capacity(size * size * size * 3);
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    table.push((r as f32 / n).powf(gamma));
                    table.push((g as f32 / n).powf(gamma));
                    table.push((b as f32 / n).powf(gamma));
                }
            }
        }
        Lut {
            kind: LutKind::Cube3d { size },
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table,
            title: None,
        }
    }

    /// A trilinear reference, written independently of `apply_3d`.
    fn trilinear(lut: &Lut, rgb: [f32; 3]) -> [f32; 3] {
        let size = match lut.kind {
            LutKind::Cube3d { size } => size,
            LutKind::Shaper1d { .. } => panic!("not a cube"),
        };
        let axis = |ch: usize| -> (usize, f32) {
            let t = ((rgb[ch] - lut.domain_min[ch]) / (lut.domain_max[ch] - lut.domain_min[ch]))
                .clamp(0.0, 1.0);
            let p = t * (size - 1) as f32;
            let i = (p as usize).min(size - 2);
            (i, p - i as f32)
        };
        let (ri, fr) = axis(0);
        let (gi, fg) = axis(1);
        let (bi, fb) = axis(2);
        let mut out = [0.0f32; 3];
        for corner in 0..8usize {
            let (x, y, z) = (corner & 1, (corner >> 1) & 1, corner >> 2);
            let w = if x == 1 { fr } else { 1.0 - fr }
                * if y == 1 { fg } else { 1.0 - fg }
                * if z == 1 { fb } else { 1.0 - fb };
            let base = ((ri + x) + size * (gi + y) + size * size * (bi + z)) * 3;
            for (ch, o) in out.iter_mut().enumerate() {
                *o += w * lut.table[base + ch];
            }
        }
        out
    }

    #[test]
    fn a_cube_file_parses_its_size_domain_and_every_entry() {
        let text = "TITLE \"Two point cube\"\n\
                    LUT_3D_SIZE 2\n\
                    DOMAIN_MIN 0 0 0\n\
                    DOMAIN_MAX 2 2 2\n\
                    0 0 0\n\
                    2.5 0 0\n\
                    0 2 0\n\
                    2 2 0\n\
                    0 0 -0.25\n\
                    2 0 2\n\
                    0 2 2\n\
                    2 2 2\n";
        let lut = parse_cube(text, FIELD).unwrap();
        assert_eq!(lut.kind, LutKind::Cube3d { size: 2 });
        assert_eq!(lut.title.as_deref(), Some("Two point cube"));
        assert_eq!(lut.domain_min, [0.0, 0.0, 0.0]);
        assert_eq!(lut.domain_max, [2.0, 2.0, 2.0]);
        assert_eq!(lut.table.len(), 8 * 3);
        // Values above 1 and below 0 are stored exactly, never clamped.
        assert_eq!(lut.table[3], 2.5);
        assert_eq!(lut.table[14], -0.25);
        assert_eq!(&lut.table[21..24], &[2.0, 2.0, 2.0]);
        assert_eq!(describe(&lut), "3D LUT (size 2, tetrahedral)");
    }

    #[test]
    fn the_red_axis_varies_fastest_in_a_cube_file() {
        // Entry k of the file is (k, k, k), so whatever comes back names the
        // index the lookup reached.
        let mut text = String::from("LUT_3D_SIZE 2\n");
        for k in 0..8 {
            text.push_str(&format!("{k} {k} {k}\n"));
        }
        let lut = parse_cube(&text, FIELD).unwrap();
        let mut buf = [
            1.0, 0.0, 0.0, // pure red   → index 1
            0.0, 1.0, 0.0, // pure green → index 2
            0.0, 0.0, 1.0, // pure blue  → index 4
            1.0, 1.0, 0.0, // yellow     → index 3
            1.0, 1.0, 1.0, // white      → index 7
        ];
        let clamped = apply_3d(&lut, &mut buf, 1.0, OutOfDomain::Clamp)
            .unwrap()
            .clamped;
        assert_eq!(clamped, 0);
        let expected = [1.0, 2.0, 4.0, 3.0, 7.0];
        for (px, want) in buf.as_chunks::<3>().0.iter().zip(expected) {
            assert_eq!(px, &[want, want, want], "red must be the fastest index");
        }
    }

    #[test]
    fn a_cube_with_fewer_entries_than_its_size_declares_is_rejected() {
        let mut text = String::from("LUT_3D_SIZE 2\n");
        for _ in 0..7 {
            text.push_str("0.5 0.5 0.5\n");
        }
        let detail = detail_of(parse_cube(&text, FIELD).unwrap_err());
        assert!(detail.starts_with("line 8: "), "{detail}");
        assert!(detail.contains("7 entries"), "{detail}");
        assert!(detail.contains("LUT_3D_SIZE 2"), "{detail}");
        assert!(detail.contains("exactly 8"), "{detail}");

        // One too many is refused on the line it appears, not padded away.
        text.push_str("0.5 0.5 0.5\n0.5 0.5 0.5\n");
        let detail = detail_of(parse_cube(&text, FIELD).unwrap_err());
        assert!(detail.starts_with("line 10: "), "{detail}");
        assert!(detail.contains("more than 8 entries"), "{detail}");
    }

    #[test]
    fn tetrahedral_interpolation_keeps_the_neutral_axis_neutral() {
        let lut = gamma_cube(9, 2.2);
        let mut seed = 7;
        let greys: Vec<f32> = (0..2000).map(|_| next_unit(&mut seed)).collect();
        let mut buf: Vec<f32> = greys.iter().flat_map(|&v| [v, v, v]).collect();
        apply_3d(&lut, &mut buf, 1.0, OutOfDomain::Clamp).unwrap();
        for (px, &v) in buf.as_chunks::<3>().0.iter().zip(&greys) {
            assert!((px[0] - px[1]).abs() < 1e-6, "{v}: {px:?}");
            assert!((px[1] - px[2]).abs() < 1e-6, "{v}: {px:?}");
            // And it is the curve, not a smear towards it.
            assert!((px[0] - v.powf(2.2)).abs() < 2e-2, "{v}: {px:?}");
        }
    }

    #[test]
    fn tetrahedral_and_trilinear_agree_at_the_lattice_points() {
        let size = 4;
        let mut seed = 99;
        let table: Vec<f32> = (0..size * size * size * 3)
            .map(|_| next_unit(&mut seed) * 1.5 - 0.25)
            .collect();
        let lut = Lut {
            kind: LutKind::Cube3d { size },
            domain_min: [0.0; 3],
            domain_max: [1.0; 3],
            table,
            title: None,
        };
        let step = 1.0 / (size - 1) as f32;
        let mut points = Vec::new();
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    points.push([r as f32 * step, g as f32 * step, b as f32 * step]);
                }
            }
        }
        // Edge midpoints: one fractional non-zero, where both schemes are the
        // same linear blend.
        for i in 0..size - 1 {
            let mid = (i as f32 + 0.5) * step;
            points.push([mid, 0.0, step]);
            points.push([step, mid, 1.0]);
            points.push([0.0, 1.0, mid]);
        }
        for p in points {
            let mut buf = p;
            apply_3d(&lut, &mut buf, 1.0, OutOfDomain::Clamp).unwrap();
            let want = trilinear(&lut, p);
            for ch in 0..3 {
                assert!(
                    (buf[ch] - want[ch]).abs() < 1e-6,
                    "{p:?}: {buf:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn a_lut_domain_other_than_zero_to_one_is_honoured_and_clamping_is_counted() {
        // The identity over [-1, 3] on every axis.
        let text = "LUT_3D_SIZE 2\n\
                    DOMAIN_MIN -1 -1 -1\n\
                    DOMAIN_MAX 3 3 3\n\
                    -1 -1 -1\n 3 -1 -1\n -1 3 -1\n 3 3 -1\n\
                    -1 -1 3\n 3 -1 3\n -1 3 3\n 3 3 3\n";
        let lut = parse_cube(text, FIELD).unwrap();
        assert_eq!(lut.domain_min, [-1.0; 3]);
        assert_eq!(lut.domain_max, [3.0; 3]);
        let mut buf = [0.5, 2.0, -1.0, 5.0, -2.0, 1.0];
        let clamped = apply_3d(&lut, &mut buf, 1.0, OutOfDomain::Clamp)
            .unwrap()
            .clamped;
        assert_eq!(clamped, 2, "5.0 and -2.0 are outside the domain");
        let want = [0.5, 2.0, -1.0, 3.0, -1.0, 1.0];
        for (got, want) in buf.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{buf:?}");
        }

        let detail = detail_of(
            parse_cube(
                "LUT_1D_SIZE 2\nDOMAIN_MIN 0 1 0\nDOMAIN_MAX 1 1 1\n0 0 0\n1 1 1\n",
                FIELD,
            )
            .unwrap_err(),
        );
        assert!(
            detail.contains("DOMAIN_MIN 1 is not below DOMAIN_MAX 1 on the green axis"),
            "{detail}"
        );
    }

    #[test]
    fn a_lut_size_beyond_the_ceiling_is_refused_with_the_size_in_the_message() {
        let detail = detail_of(parse_cube("LUT_3D_SIZE 65\n", FIELD).unwrap_err());
        assert_eq!(detail, "line 1: LUT_3D_SIZE 65 is outside 2..=64");
        let detail = detail_of(parse_cube("LUT_1D_SIZE 65537\n", FIELD).unwrap_err());
        assert_eq!(detail, "line 1: LUT_1D_SIZE 65537 is outside 2..=65536");
        let detail = detail_of(parse_cube("\nLUT_3D_SIZE 1\n", FIELD).unwrap_err());
        assert_eq!(detail, "line 2: LUT_3D_SIZE 1 is outside 2..=64");
        let detail = detail_of(parse_cube("LUT_3D_SIZE two\n", FIELD).unwrap_err());
        assert_eq!(
            detail,
            "line 1: LUT_3D_SIZE expects one integer, found \"two\""
        );
    }

    #[test]
    fn amount_blends_linearly_between_source_and_lut_output() {
        // Every entry is (1, 1, 1).
        let mut text = String::from("LUT_3D_SIZE 2\n");
        for _ in 0..8 {
            text.push_str("1 1 1\n");
        }
        let lut = parse_cube(&text, FIELD).unwrap();
        let src = [0.2, 0.4, 0.6];

        let mut buf = src;
        apply_3d(&lut, &mut buf, 0.25, OutOfDomain::Clamp).unwrap();
        for (got, s) in buf.iter().zip(src) {
            let want = s + 0.25 * (1.0 - s);
            assert!((got - want).abs() < 1e-6, "{buf:?}");
        }

        let mut buf = src;
        apply_3d(&lut, &mut buf, 0.0, OutOfDomain::Clamp).unwrap();
        assert_eq!(buf, src);

        let mut buf = src;
        apply_3d(&lut, &mut buf, 1.0, OutOfDomain::Clamp).unwrap();
        for got in buf {
            assert!((got - 1.0).abs() < 1e-6, "{buf:?}");
        }

        assert!(
            apply_3d(&lut, &mut buf, 1.5, OutOfDomain::Clamp).is_err(),
            "above 1 is extrapolation"
        );
        assert!(apply_3d(&lut, &mut buf, -0.1, OutOfDomain::Clamp).is_err());
    }

    #[test]
    fn a_comma_decimal_separator_is_refused_by_name() {
        let text = "LUT_3D_SIZE 2\n0,5 0,5 0,5\n";
        let detail = detail_of(parse_cube(text, FIELD).unwrap_err());
        assert!(
            detail.starts_with("line 2: comma decimal separator"),
            "{detail}"
        );
        assert!(detail.contains("European-locale"), "{detail}");

        let text = "LUT_3D_SIZE 2\nDOMAIN_MAX 1,0 1,0 1,0\n";
        let detail = detail_of(parse_cube(text, FIELD).unwrap_err());
        assert!(
            detail.starts_with("line 2: comma decimal separator"),
            "{detail}"
        );
    }

    #[test]
    fn both_size_keywords_in_one_file_is_a_contradiction() {
        let detail = detail_of(parse_cube("LUT_3D_SIZE 2\nLUT_1D_SIZE 2\n", FIELD).unwrap_err());
        assert!(detail.starts_with("line 2: "), "{detail}");
        assert!(
            detail.contains("LUT_1D_SIZE") && detail.contains("LUT_3D_SIZE"),
            "{detail}"
        );

        let detail = detail_of(parse_cube("LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n", FIELD).unwrap_err());
        assert!(detail.starts_with("line 2: "), "{detail}");
        assert!(
            detail.contains("LUT_1D_SIZE") && detail.contains("LUT_3D_SIZE"),
            "{detail}"
        );

        // And neither is just as wrong.
        let detail = detail_of(parse_cube("TITLE \"x\"\n0 0 0\n", FIELD).unwrap_err());
        assert!(
            detail.contains("before LUT_3D_SIZE or LUT_1D_SIZE"),
            "{detail}"
        );
        let detail = detail_of(parse_cube("TITLE \"x\"\n", FIELD).unwrap_err());
        assert!(detail.contains("no LUT_3D_SIZE or LUT_1D_SIZE"), "{detail}");
    }

    #[test]
    fn a_malformed_data_line_names_the_line_and_what_was_found() {
        let detail = detail_of(parse_cube("LUT_3D_SIZE 2\n0.5 0.5\n", FIELD).unwrap_err());
        assert_eq!(detail, "line 2: expected three floats, found \"0.5 0.5\"");
        let detail = detail_of(parse_cube("LUT_3D_SIZE 2\n0.5 nan 0.5\n", FIELD).unwrap_err());
        assert_eq!(
            detail,
            "line 2: expected three floats, found \"0.5 nan 0.5\""
        );
        let detail = detail_of(parse_cube("LUT_3D_SIZE 2\n0 0 0 0\n", FIELD).unwrap_err());
        assert_eq!(detail, "line 2: expected three floats, found \"0 0 0 0\"");
    }

    #[test]
    fn an_unknown_keyword_is_refused_by_name() {
        let detail =
            detail_of(parse_cube("LUT_3D_SIZE 2\nLUT_IN_VIDEO_RANGE 1\n", FIELD).unwrap_err());
        assert_eq!(detail, "line 2: unknown keyword \"LUT_IN_VIDEO_RANGE\"");
        // Keywords are uppercase in the format; a lowercase one is unknown.
        let detail = detail_of(parse_cube("lut_3d_size 2\n", FIELD).unwrap_err());
        assert_eq!(detail, "line 1: unknown keyword \"lut_3d_size\"");
        // A keyword after the data began is out of place, whatever it is.
        let detail = detail_of(
            parse_cube("LUT_1D_SIZE 2\n0 0 0\nTITLE \"late\"\n1 1 1\n", FIELD).unwrap_err(),
        );
        assert!(
            detail.starts_with("line 3: keyword TITLE after the table data began"),
            "{detail}"
        );
    }

    /// `apply_3d` and `apply_1d` exactly as they were before `out_of_domain`
    /// (Pass 9), kept verbatim as the reference `Clamp` is held to.
    mod before_pass_9 {
        use super::super::*;

        #[inline]
        fn locate_before(v: f32, min: f32, inv_range: f32, size: usize) -> (usize, f32, bool) {
            let t = (v - min) * inv_range;
            let (t, clamped) = if t < 0.0 {
                (0.0, true)
            } else if t > 1.0 {
                (1.0, true)
            } else {
                (t, false) // NaN comes through here unchanged and uncounted
            };
            let p = t * (size - 1) as f32;
            let i = p as usize;
            if i >= size - 1 {
                (size - 2, 1.0, clamped)
            } else {
                (i, p - i as f32, clamped)
            }
        }

        pub(super) fn apply_3d_before(
            lut: &Lut,
            buf: &mut [f32],
            amount: f32,
        ) -> Result<u64, PixlError> {
            let size = match lut.kind {
                LutKind::Cube3d { size } => size,
                LutKind::Shaper1d { size } => {
                    return Err(PixlError::invalid(
                        "lut",
                        format!("apply_3d needs a 3D cube; this LUT is a 1D shaper of size {size}"),
                    ));
                }
            };
            if size < MIN_SIZE {
                return Err(PixlError::invalid(
                    "lut",
                    format!("a 3D cube needs size >= {MIN_SIZE}, this one is {size}"),
                ));
            }
            let needed = size * size * size * 3;
            if lut.table.len() != needed {
                return Err(PixlError::invalid(
                    "lut",
                    format!(
                        "table holds {} floats; a cube of size {size} needs exactly {needed}",
                        lut.table.len()
                    ),
                ));
            }
            if !buf.len().is_multiple_of(3) {
                return Err(PixlError::invalid(
                    "buf",
                    format!("{} samples is not a whole number of RGB pixels", buf.len()),
                ));
            }
            check_amount(amount)?;
            let axes = axes_of(lut)?;

            let table = lut.table.as_slice();
            // Offsets (in floats) of the lattice neighbours of a corner.
            let off_r = 3;
            let off_g = 3 * size;
            let off_b = 3 * size * size;
            let off_111 = off_r + off_g + off_b;

            let mut clamped = 0u64;
            for px in buf.as_chunks_mut::<3>().0 {
                let (ri, dr, cr) = locate_before(px[0], axes[0].0, axes[0].1, size);
                let (gi, dg, cg) = locate_before(px[1], axes[1].0, axes[1].1, size);
                let (bi, db, cb) = locate_before(px[2], axes[2].0, axes[2].1, size);
                clamped += u64::from(cr) + u64::from(cg) + u64::from(cb);

                let base = ri * off_r + gi * off_g + bi * off_b;

                // Pick the tetrahedron the point lies in: the path c000 → a → b → c111
                // through the cube, and the weight each leg carries.
                //   out = c000 + w1·(a − c000) + w2·(b − a) + w3·(c111 − b)
                let (a, b, w1, w2, w3) = if dr > dg {
                    if dg > db {
                        (off_r, off_r + off_g, dr, dg, db)
                    } else if dr > db {
                        (off_r, off_r + off_b, dr, db, dg)
                    } else {
                        (off_b, off_r + off_b, db, dr, dg)
                    }
                } else if db > dg {
                    (off_b, off_g + off_b, db, dg, dr)
                } else if db > dr {
                    (off_g, off_g + off_b, dg, db, dr)
                } else {
                    (off_g, off_r + off_g, dg, dr, db)
                };

                let c000 = &table[base..base + 3];
                let ca = &table[base + a..base + a + 3];
                let cb = &table[base + b..base + b + 3];
                let c111 = &table[base + off_111..base + off_111 + 3];

                for (ch, sample) in px.iter_mut().enumerate() {
                    let v = c000[ch]
                        + w1 * (ca[ch] - c000[ch])
                        + w2 * (cb[ch] - ca[ch])
                        + w3 * (c111[ch] - cb[ch]);
                    *sample += amount * (v - *sample);
                }
            }
            Ok(clamped)
        }

        pub(super) fn apply_1d_before(
            lut: &Lut,
            buf: &mut [f32],
            channels: u8,
            amount: f32,
        ) -> Result<u64, PixlError> {
            let size = match lut.kind {
                LutKind::Shaper1d { size } => size,
                LutKind::Cube3d { size } => {
                    return Err(PixlError::invalid(
                        "lut",
                        format!("apply_1d needs a 1D shaper; this LUT is a 3D cube of size {size}"),
                    ));
                }
            };
            if size < MIN_SIZE {
                return Err(PixlError::invalid(
                    "lut",
                    format!("a 1D shaper needs size >= {MIN_SIZE}, this one is {size}"),
                ));
            }
            let needed = size * 3;
            if lut.table.len() != needed {
                return Err(PixlError::invalid(
                    "lut",
                    format!(
                        "table holds {} floats; a shaper of size {size} needs exactly {needed}",
                        lut.table.len()
                    ),
                ));
            }
            let channels = match channels {
                1 => 1usize,
                3 => 3usize,
                other => {
                    return Err(PixlError::invalid(
                        "channels",
                        format!("apply_1d takes 1 (grey) or 3 (RGB) channels, not {other}"),
                    ));
                }
            };
            if !buf.len().is_multiple_of(channels) {
                return Err(PixlError::invalid(
                    "buf",
                    format!(
                        "{} samples is not a whole number of {channels}-channel pixels",
                        buf.len()
                    ),
                ));
            }
            check_amount(amount)?;
            let axes = axes_of(lut)?;

            let table = lut.table.as_slice();
            let mut clamped = 0u64;
            for px in buf.chunks_exact_mut(channels) {
                for (ch, sample) in px.iter_mut().enumerate() {
                    let (i, f, c) = locate_before(*sample, axes[ch].0, axes[ch].1, size);
                    clamped += u64::from(c);
                    let lo = table[i * 3 + ch];
                    let hi = table[(i + 1) * 3 + ch];
                    let v = lo + f * (hi - lo);
                    *sample += amount * (v - *sample);
                }
            }
            Ok(clamped)
        }
    }
}
