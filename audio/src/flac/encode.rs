//! Writing FLAC. Every block tries each predictor and each way to pair two
//! channels and keeps the shortest; the choices change the size, never a
//! sample.

use super::bits::{BitWriter, crc8, crc16};
use super::{DEPTHS, RATES, SEEKTABLE, STREAMINFO, Signature, Tag, VORBIS_COMMENT, fixed};
use crate::dsp::Noise;
use crate::{AudioError, Pcm, within};

/// What rounding to integers adds first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Dither {
    /// Nothing: a sample that is a whole step of the depth is kept exactly.
    None,
    /// The sum of two uniform values of half a step (triangular), keyed by
    /// `seed`: the error no longer follows the sound.
    Triangular { seed: u32 },
}

/// What becomes of a sample past the depth's range (below −1.0, or rounding
/// above the largest integer, which is one step under 1.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Over {
    /// Refused by `samples[i]`.
    Refuse,
    /// Held at the end of the range, and counted in [`Encoded::clipped`].
    Clip,
}

/// How a FLAC file is written.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FlacEncode {
    /// 8, 12, 16, 20, 24 or 32 bits a sample.
    pub bits: u8,
    pub dither: Dither,
    pub over: Over,
    /// Frames a block, `16..=65535`; 4096 suits 44.1 and 48 kHz.
    pub block: u16,
    /// The longest linear predictor tried, `0..=32`; 0 tries only the fixed
    /// ones, and 12 is as far as most players' subset goes.
    pub order: u8,
    /// Frames between seek points; `None` writes no seek table.
    pub seek_every: Option<u32>,
    /// Who made the file, and its comments, in order.
    pub vendor: String,
    pub tags: Vec<Tag>,
}

/// A file made, and what was done to the samples.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Encoded {
    pub bytes: Vec<u8>,
    /// Samples held at the end of the range.
    pub clipped: u64,
}

/// The precision predictors are written at, bits.
const PRECISION: u32 = 14;
/// The most times a block is halved to fit its Rice parameters.
const PARTS: u32 = 8;

fn check(pcm: &Pcm, e: &FlacEncode) -> Result<(), AudioError> {
    pcm.validate("audio")?;
    within("audio.channels", f64::from(pcm.channels), 1.0..=8.0)?;
    within("audio.rate", f64::from(pcm.rate), 1.0..=1_048_575.0)?;
    if !DEPTHS.iter().any(|(_, b)| *b == e.bits) {
        return Err(AudioError::invalid(
            "bits",
            format!("must be 8, 12, 16, 20, 24 or 32, got {}", e.bits),
        ));
    }
    within("block", f64::from(e.block), 16.0..=65_535.0)?;
    within("order", f64::from(e.order), 0.0..=32.0)?;
    if e.seek_every == Some(0) {
        return Err(AudioError::invalid("seek_every", "must be at least 1"));
    }
    for (i, (name, _)) in e.tags.iter().enumerate() {
        let sound = !name.is_empty()
            && name
                .bytes()
                .all(|b| (0x20..=0x7d).contains(&b) && b != b'=');
        if !sound {
            return Err(AudioError::invalid(
                format!("tags[{i}]"),
                "a name is printable ASCII without =",
            ));
        }
    }
    Ok(())
}

/// `pcm`'s samples as integers of the depth, and how many were held.
fn integers(pcm: &Pcm, e: &FlacEncode) -> Result<(Vec<i32>, u64), AudioError> {
    let full = (1u64 << (e.bits - 1)) as f64;
    let mut noise = match e.dither {
        Dither::None => None,
        Dither::Triangular { seed } => Some(Noise::new(seed)),
    };
    let mut clipped = 0;
    let mut out = Vec::with_capacity(pcm.samples.len());
    for (i, s) in pcm.samples.iter().enumerate() {
        let added = noise.as_mut().map_or(0.0, |n| {
            0.5 * f64::from(n.draw()) + 0.5 * f64::from(n.draw())
        });
        let v = (f64::from(*s) * full + added).round_ties_even();
        let held = v.clamp(-full, full - 1.0);
        if held != v {
            match e.over {
                Over::Refuse => {
                    return Err(AudioError::invalid(
                        format!("samples[{i}]"),
                        format!("{s} is past full scale at {} bits", e.bits),
                    ));
                }
                Over::Clip => clipped += 1,
            }
        }
        out.push(held as i32);
    }
    Ok((out, clipped))
}

/// A metadata block's header and body.
fn metadata(out: &mut Vec<u8>, kind: u8, last: bool, body: &[u8]) -> Result<(), AudioError> {
    let length = u32::try_from(body.len())
        .ok()
        .filter(|n| *n < 1 << 24)
        .ok_or_else(|| AudioError::invalid("tags", "take more than 16 MB"))?;
    out.push(kind | if last { 0x80 } else { 0 });
    out.extend_from_slice(&length.to_be_bytes()[1..]);
    out.extend_from_slice(body);
    Ok(())
}

/// `pcm` as a FLAC file. Refused by the field of `e` that is out of its
/// range, by `audio` for something FLAC cannot hold (over 8 channels), and by
/// `samples[i]` under [`Over::Refuse`].
pub fn encode(pcm: &Pcm, e: &FlacEncode) -> Result<Encoded, AudioError> {
    check(pcm, e)?;
    let (samples, clipped) = integers(pcm, e)?;
    let channels = usize::from(pcm.channels);
    let frames = pcm.frames() as u64;
    if frames >= 1 << 36 {
        return Err(AudioError::invalid(
            "audio.samples",
            "FLAC counts to 2^36 frames",
        ));
    }
    let mut signature = Signature::new(e.bits);
    signature.take(&samples);

    let block = usize::from(e.block);
    let mut audio: Vec<u8> = Vec::new();
    let mut starts: Vec<(u64, u64, u16)> = Vec::new();
    let mut sizes = (u32::MAX, 0u32);
    for (n, run) in samples.chunks(block * channels).enumerate() {
        let start = audio.len();
        write_block(&mut audio, n as u64, run, channels, pcm.rate, e);
        let size = (audio.len() - start) as u32;
        sizes = (sizes.0.min(size), sizes.1.max(size));
        starts.push((
            n as u64 * block as u64,
            start as u64,
            (run.len() / channels) as u16,
        ));
    }

    let mut info = BitWriter::default();
    info.bits(u64::from(e.block), 16);
    info.bits(u64::from(e.block), 16);
    info.bits(u64::from(if starts.is_empty() { 0 } else { sizes.0 }), 24);
    info.bits(u64::from(sizes.1), 24);
    info.bits(u64::from(pcm.rate), 20);
    info.bits(channels as u64 - 1, 3);
    info.bits(u64::from(e.bits) - 1, 5);
    info.bits(frames, 36);
    info.bytes.extend_from_slice(&signature.finish());

    let mut seek = Vec::new();
    if let Some(every) = e.seek_every {
        let mut due = 0;
        for (frame, offset, length) in &starts {
            if *frame >= due {
                seek.extend_from_slice(&frame.to_be_bytes());
                seek.extend_from_slice(&offset.to_be_bytes());
                seek.extend_from_slice(&length.to_be_bytes());
                due = frame + u64::from(every);
            }
        }
    }

    let text = |s: &str| [&(s.len() as u32).to_le_bytes()[..], s.as_bytes()].concat();
    let mut comments = text(&e.vendor);
    comments.extend_from_slice(&(e.tags.len() as u32).to_le_bytes());
    for (name, value) in &e.tags {
        comments.extend(text(&format!("{name}={value}")));
    }

    let mut bytes = b"fLaC".to_vec();
    metadata(&mut bytes, STREAMINFO, false, &info.bytes)?;
    if !seek.is_empty() {
        metadata(&mut bytes, SEEKTABLE, false, &seek)?;
    }
    metadata(&mut bytes, VORBIS_COMMENT, true, &comments)?;
    bytes.append(&mut audio);
    Ok(Encoded { bytes, clipped })
}

/// How a channel of a block is written.
enum Plan {
    Constant,
    Verbatim,
    Fixed {
        order: usize,
        rice: Rice,
    },
    Linear {
        coefficients: Vec<i64>,
        shift: u32,
        rice: Rice,
    },
}

/// Differences and how they are coded.
struct Rice {
    residual: Vec<i64>,
    /// `2^parts` parameters.
    parts: u32,
    parameters: Vec<u32>,
    bits: u64,
}

struct Channel {
    samples: Vec<i64>,
    /// Bits a sample.
    depth: u32,
    plan: Plan,
    /// The size of it all.
    bits: u64,
}

fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

/// The cheapest partition of `residual`, the first `order` samples of the
/// block's `frames` being without one.
fn rice(residual: Vec<i64>, frames: usize, order: usize) -> Rice {
    let mut best: Option<(u64, u32, Vec<u32>)> = None;
    for parts in 0..=PARTS {
        let count = 1usize << parts;
        if !frames.is_multiple_of(count) || frames / count <= order {
            break;
        }
        let size = frames / count;
        let mut bits = 0;
        let mut parameters = Vec::with_capacity(count);
        for part in 0..count {
            let from = (part * size).saturating_sub(order);
            let run = &residual[from..(part + 1) * size - order];
            let sum: u64 = run.iter().map(|v| zigzag(*v)).sum();
            // The best parameter is near the mean's logarithm.
            let near = (sum / run.len() as u64).max(1).ilog2();
            let (cost, k) = (near.saturating_sub(1).min(30)..=(near + 1).min(30))
                .map(|k| {
                    let high: u64 = run.iter().map(|v| zigzag(*v) >> k).sum();
                    (high + run.len() as u64 * u64::from(k + 1), k)
                })
                .min()
                .unwrap_or((u64::MAX / 2, 0));
            bits += cost;
            parameters.push(k);
        }
        let wide = parameters.iter().any(|k| *k > 14);
        let bits = bits + count as u64 * if wide { 5 } else { 4 };
        if best.as_ref().is_none_or(|b| bits < b.0) {
            best = Some((bits, parts, parameters));
        }
    }
    // Only a block no longer than its predictor has no partition, and none is
    // planned.
    let (bits, parts, parameters) = best.unwrap_or((u64::MAX / 2, 0, vec![0]));
    Rice {
        residual,
        parts,
        parameters,
        bits: bits + 6,
    }
}

/// The differences from a prediction, unless one is past what FLAC can hold.
fn differences(s: &[i64], order: usize, said: impl Fn(usize) -> i64) -> Option<Vec<i64>> {
    let limit = i64::from(i32::MAX);
    (order..s.len())
        .map(|i| Some(s[i] - said(i)).filter(|d| d.abs() <= limit))
        .collect()
}

/// Linear predictors of every order up to `most`, by Levinson and Durbin's
/// recursion over the windowed autocorrelation, each with its error.
fn predictors(s: &[i64], most: usize) -> Vec<(Vec<f64>, f64)> {
    let n = s.len() as f64;
    // Tukey's window, half of it flat.
    let windowed: Vec<f64> = s
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let edge = (i as f64 + 0.5).min(n - i as f64 - 0.5) / (n / 4.0);
            let w = if edge >= 1.0 {
                1.0
            } else {
                0.5 - 0.5 * (std::f64::consts::PI * edge).cos()
            };
            w * *v as f64
        })
        .collect();
    let auto: Vec<f64> = (0..=most)
        .map(|lag| {
            windowed
                .iter()
                .zip(windowed.get(lag..).unwrap_or(&[]))
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect();
    let mut out = Vec::with_capacity(most);
    let mut error = auto[0];
    let mut c: Vec<f64> = Vec::new();
    for order in 1..=most {
        if error <= 0.0 {
            break;
        }
        let reach: f64 = c
            .iter()
            .enumerate()
            .map(|(j, a)| a * auto[order - 1 - j])
            .sum();
        let k = (auto[order] - reach) / error;
        let mut next: Vec<f64> = c
            .iter()
            .zip(c.iter().rev())
            .map(|(a, b)| a - k * b)
            .collect();
        next.push(k);
        c = next;
        error *= 1.0 - k * k;
        out.push((c.clone(), error));
    }
    out
}

/// `c` in integers of [`PRECISION`] bits over `2^shift`, each rounding error
/// carried to the next.
fn quantised(c: &[f64]) -> Option<(Vec<i64>, u32)> {
    let largest = c.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if !largest.is_finite() || largest <= 0.0 {
        return None;
    }
    let limit = 1i64 << (PRECISION - 1);
    let shift = (PRECISION as i32 - 2 - largest.log2().floor() as i32).clamp(0, 15) as u32;
    let mut carried = 0.0;
    let out = c
        .iter()
        .map(|v| {
            let exact = v * f64::from(1u32 << shift) + carried;
            let q = (exact.round() as i64).clamp(-limit, limit - 1);
            carried = exact - q as f64;
            q
        })
        .collect();
    Some((out, shift))
}

/// The shortest way to write `samples` of `depth` bits.
fn plan(samples: Vec<i64>, depth: u32, most: usize) -> Channel {
    let n = samples.len();
    let s = &samples[..];
    if s.iter().all(|v| *v == s[0]) {
        return Channel {
            samples,
            depth,
            plan: Plan::Constant,
            bits: 8 + u64::from(depth),
        };
    }
    let mut best = (8 + n as u64 * u64::from(depth), Plan::Verbatim);
    let mut offer = |bits: u64, plan: Plan| {
        if bits < best.0 {
            best = (bits, plan);
        }
    };
    for order in 0..=4usize.min(n - 1) {
        if let Some(d) = differences(s, order, |i| fixed(order, s, i)) {
            let rice = rice(d, n, order);
            let bits = 8 + order as u64 * u64::from(depth) + rice.bits;
            offer(bits, Plan::Fixed { order, rice });
        }
    }
    // The order whose error, as a Laplacian's entropy, promises the least.
    let promised = |order: usize, error: f64| {
        let deviation = (error / n as f64).max(1e-12).sqrt();
        let each = (deviation * std::f64::consts::E * std::f64::consts::SQRT_2)
            .max(1.0)
            .log2();
        each * (n - order) as f64 + order as f64 * f64::from(depth + PRECISION)
    };
    let chosen = predictors(s, most.min(n - 1))
        .into_iter()
        .min_by(|(a, ea), (b, eb)| promised(a.len(), *ea).total_cmp(&promised(b.len(), *eb)));
    if let Some((coefficients, shift)) = chosen.and_then(|(c, _)| quantised(&c)) {
        let order = coefficients.len();
        let said = |i: usize| {
            let sum: i64 = coefficients
                .iter()
                .zip(s[i - order..i].iter().rev())
                .map(|(c, s)| c * s)
                .sum();
            sum >> shift
        };
        if let Some(d) = differences(s, order, said) {
            let rice = rice(d, n, order);
            let bits = 8 + order as u64 * u64::from(depth + PRECISION) + 9 + rice.bits;
            offer(
                bits,
                Plan::Linear {
                    coefficients,
                    shift,
                    rice,
                },
            );
        }
    }
    let (bits, plan) = best;
    Channel {
        samples,
        depth,
        plan,
        bits,
    }
}

fn write_rice(w: &mut BitWriter, rice: &Rice, frames: usize, order: usize) {
    let wide = rice.parameters.iter().any(|k| *k > 14);
    w.bits(u64::from(wide), 2);
    w.bits(u64::from(rice.parts), 4);
    let size = frames >> rice.parts;
    for (part, k) in rice.parameters.iter().enumerate() {
        w.bits(u64::from(*k), if wide { 5 } else { 4 });
        let from = (part * size).saturating_sub(order);
        for v in &rice.residual[from..(part + 1) * size - order] {
            let u = zigzag(*v);
            w.unary(u >> k);
            w.bits(u, *k);
        }
    }
}

fn write_channel(w: &mut BitWriter, c: &Channel) {
    let n = c.samples.len();
    let head = |w: &mut BitWriter, kind: usize| w.bits((kind as u64) << 1, 8);
    match &c.plan {
        Plan::Constant => {
            head(w, 0);
            w.signed(c.samples[0], c.depth);
        }
        Plan::Verbatim => {
            head(w, 1);
            for s in &c.samples {
                w.signed(*s, c.depth);
            }
        }
        Plan::Fixed { order, rice } => {
            head(w, 8 + order);
            for s in &c.samples[..*order] {
                w.signed(*s, c.depth);
            }
            write_rice(w, rice, n, *order);
        }
        Plan::Linear {
            coefficients,
            shift,
            rice,
        } => {
            let order = coefficients.len();
            head(w, 31 + order);
            for s in &c.samples[..order] {
                w.signed(*s, c.depth);
            }
            w.bits(u64::from(PRECISION - 1), 4);
            w.bits(u64::from(*shift), 5);
            for v in coefficients {
                w.signed(*v, PRECISION);
            }
            write_rice(w, rice, n, order);
        }
    }
}

/// Block `number`, `run` interleaved, onto the end of `out`.
fn write_block(
    out: &mut Vec<u8>,
    number: u64,
    run: &[i32],
    channels: usize,
    rate: u32,
    e: &FlacEncode,
) {
    let frames = run.len() / channels;
    let depth = u32::from(e.bits);
    let most = usize::from(e.order);
    let one = |c: usize| -> Vec<i64> {
        run.iter()
            .skip(c)
            .step_by(channels)
            .map(|s| i64::from(*s))
            .collect()
    };
    let (layout, planned) = if channels == 2 {
        let (left, right) = (one(0), one(1));
        let pair = |f: fn(i64, i64) -> i64| -> Vec<i64> {
            left.iter().zip(&right).map(|(l, r)| f(*l, *r)).collect()
        };
        let middle = plan(pair(|l, r| (l + r) >> 1), depth, most);
        let side = plan(pair(|l, r| l - r), depth + 1, most);
        let (left, right) = (plan(left, depth, most), plan(right, depth, most));
        // (size, layout): the first of equals is kept.
        let sizes = [
            (left.bits + right.bits, 1),
            (left.bits + side.bits, 8),
            (side.bits + right.bits, 9),
            (middle.bits + side.bits, 10),
        ];
        let (_, layout) = sizes.iter().copied().min().unwrap_or(sizes[0]);
        let planned = match layout {
            8 => vec![left, side],
            9 => vec![side, right],
            10 => vec![middle, side],
            _ => vec![left, right],
        };
        (layout, planned)
    } else {
        (
            channels as u64 - 1,
            (0..channels).map(|c| plan(one(c), depth, most)).collect(),
        )
    };

    let mut w = BitWriter::default();
    // Every block but the last has the length the file states.
    w.bits(0b1111_1111_1111_1000, 16);
    w.bits(7, 4);
    let rate_code = RATES
        .iter()
        .find(|(_, r)| *r == rate)
        .map_or(0, |(c, _)| *c);
    w.bits(u64::from(rate_code), 4);
    w.bits(layout, 4);
    let depth_code = DEPTHS
        .iter()
        .find(|(_, b)| *b == e.bits)
        .map_or(0, |(c, _)| *c);
    w.bits(u64::from(depth_code), 3);
    w.bits(0, 1);
    write_number(&mut w, number);
    w.bits(frames as u64 - 1, 16);
    let check = crc8(&w.bytes);
    w.bits(u64::from(check), 8);
    for c in &planned {
        write_channel(&mut w, c);
    }
    w.align();
    let check = crc16(&w.bytes);
    w.bits(u64::from(check), 16);
    out.append(&mut w.bytes);
}

/// `v` as UTF-8 writes a character, up to 36 bits.
fn write_number(w: &mut BitWriter, v: u64) {
    if v < 0x80 {
        w.bits(v, 8);
        return;
    }
    // `more` bytes of 6 bits after a first with 6 − more of them.
    let more = (1..=6u32).find(|m| v < 1 << (5 * m + 6)).unwrap_or(6);
    let ones = more + 1;
    let first = (0xffu64 << (8 - ones)) & 0xff;
    w.bits(first | v >> (6 * more), 8);
    for k in (0..more).rev() {
        w.bits(0x80 | (v >> (6 * k)) & 0x3f, 8);
    }
}
