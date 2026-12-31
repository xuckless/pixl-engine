//! Lossless JPEG (ITU-T T.81, process 14: Huffman, predictive), the
//! compression most DNG files use for their raw image. Written from the
//! recommendation:
//!
//! - **The frame** (SOF3): precision `P` (2–16 bits), `Y` lines of `X`
//!   samples, `Nf` components (1–4), each sampled 1 × 1.
//! - **Prediction** (H.1.2.1), per component, from the reconstructed
//!   neighbours `Ra` (left), `Rb` (above) and `Rc` (above left): the scan's
//!   predictor `Ps` (1 `Ra`, 2 `Rb`, 3 `Rc`, 4 `Ra + Rb − Rc`, 5
//!   `Ra + ((Rb − Rc) >> 1)`, 6 `Rb + ((Ra − Rc) >> 1)`, 7 `(Ra + Rb) / 2`)
//!   inside the frame; `Ra` along the first line, `Rb` down the first
//!   column, and `2^(P − Pt − 1)` for the first sample of the frame and of
//!   each restart interval, whose first line is treated as the frame's.
//! - **The difference** is coded as its category `SSSS` (its bit length) by
//!   the component's Huffman table, then `SSSS` extra bits; `SSSS = 16` is
//!   the one difference, 32768, that carries no extra bits (H.1.2.2).
//!   Reconstruction is modulo 2^16, then shifted left by the point
//!   transform `Pt`.
//!
//! The decoder takes one interleaved scan holding every component, with
//! restart intervals of whole lines (what every DNG writer emits); the
//! encoder writes one scan, `P = 16`, one Huffman table built for the data
//! (Annex K.2, limited to 16-bit codes), no restarts.

use crate::error::PixlError;
use crate::request::InputFormat;

fn err(detail: impl std::fmt::Display) -> PixlError {
    PixlError::decode(InputFormat::Raw, format!("lossless JPEG: {detail}"))
}

fn unsupported(detail: impl std::fmt::Display) -> PixlError {
    PixlError::unsupported("raw decode", format!("a lossless JPEG {detail}"))
}

/// A decoded frame: `height` lines of `width` samples of `components`
/// interleaved components, as reconstructed (after the point transform).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Frame {
    pub width: usize,
    pub height: usize,
    pub components: usize,
    pub samples: Vec<u16>,
}

/// A Huffman table for decoding: a 9-bit lookup for the short codes, and
/// T.81's MAXCODE / VALPTR (F.2.2.3) for the rest.
#[derive(Clone)]
struct Table {
    /// `(length, symbol)` for each 9-bit prefix; length 0 means longer.
    fast: Vec<(u8, u8)>,
    maxcode: [i32; 18],
    valptr: [i32; 17],
    mincode: [i32; 17],
    values: Vec<u8>,
}

const FAST_BITS: u32 = 9;

impl Table {
    fn new(bits: &[u8; 16], values: Vec<u8>) -> Result<Table, PixlError> {
        let total: usize = bits.iter().map(|&b| usize::from(b)).sum();
        if total != values.len() || total > 256 {
            return Err(err("a Huffman table whose counts and values disagree"));
        }
        let mut fast = vec![(0u8, 0u8); 1 << FAST_BITS];
        let mut maxcode = [-1i32; 18];
        let mut valptr = [0i32; 17];
        let mut mincode = [0i32; 17];
        let mut code = 0i32;
        let mut k = 0usize;
        for len in 1..=16usize {
            let n = usize::from(bits[len - 1]);
            if n > 0 {
                // Refuse before filling: the fast table is indexed by the
                // code, so an oversubscribed length would slice past its
                // end before the check after the loop could refuse it.
                if code + n as i32 > (1 << len) {
                    return Err(err("a Huffman table with more codes than its lengths hold"));
                }
                valptr[len] = k as i32;
                mincode[len] = code;
                for _ in 0..n {
                    if len as u32 <= FAST_BITS {
                        let shift = FAST_BITS - len as u32;
                        let first = (code as usize) << shift;
                        for e in &mut fast[first..first + (1 << shift)] {
                            *e = (len as u8, values[k]);
                        }
                    }
                    code += 1;
                    k += 1;
                }
                maxcode[len] = code - 1;
            }
            // Codes of each length must fit in it.
            if code > (1 << len) {
                return Err(err("a Huffman table with more codes than its lengths hold"));
            }
            code <<= 1;
        }
        maxcode[17] = i32::MAX;
        Ok(Table {
            fast,
            maxcode,
            valptr,
            mincode,
            values,
        })
    }
}

/// The entropy-coded data: bits, with the 0xFF00 stuffing removed, stopping
/// at a marker (and feeding zeros past it, as T.81 asks of a decoder that
/// runs short).
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    count: u32,
    /// Bits fed past a marker or the end: the data ran short.
    over: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], pos: usize) -> Bits<'a> {
        Bits {
            data,
            pos,
            buf: 0,
            count: 0,
            over: 0,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.count <= 56 {
            let byte = match self.data.get(self.pos) {
                Some(&0xFF) => match self.data.get(self.pos + 1) {
                    Some(0x00) => {
                        self.pos += 2;
                        0xFF
                    }
                    // A marker: stay before it.
                    _ => {
                        self.over += 8;
                        0
                    }
                },
                Some(&b) => {
                    self.pos += 1;
                    b
                }
                None => {
                    self.over += 8;
                    0
                }
            };
            self.buf |= u64::from(byte) << (56 - self.count);
            self.count += 8;
        }
    }

    #[inline]
    fn peek(&mut self, n: u32) -> u32 {
        if self.count < n {
            self.fill();
        }
        (self.buf >> (64 - n)) as u32
    }

    #[inline]
    fn skip(&mut self, n: u32) {
        self.buf <<= n;
        self.count -= n;
    }

    #[inline]
    fn take(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek(n);
        self.skip(n);
        v
    }

    #[inline]
    fn decode(&mut self, t: &Table) -> Result<u8, PixlError> {
        let prefix = self.peek(FAST_BITS) as usize;
        let (len, sym) = t.fast[prefix];
        if len > 0 {
            self.skip(u32::from(len));
            return Ok(sym);
        }
        // F.2.2.3: extend the code a bit at a time past the fast lengths.
        let mut code = self.take(FAST_BITS) as i32;
        let mut len = FAST_BITS as usize;
        while len < 16 && code > t.maxcode[len] {
            code = (code << 1) | self.take(1) as i32;
            len += 1;
        }
        if code > t.maxcode[len] || t.maxcode[len] < 0 {
            return Err(err("a Huffman code the table does not hold"));
        }
        let i = t.valptr[len] + code - t.mincode[len];
        t.values
            .get(i as usize)
            .copied()
            .ok_or_else(|| err("a Huffman code past the table"))
    }

    /// Drop the bits left in the current byte and step over the restart
    /// marker that must follow.
    fn restart(&mut self, expected: u8) -> Result<(), PixlError> {
        // Every symbol of the interval has been read, so what the buffer
        // still holds is the last byte's padding (and zeros fed past the
        // marker, which `fill` never steps over): the marker is next.
        // Fill bytes (0xFF) may stand before it.
        let rest = &self.data[self.pos.min(self.data.len())..];
        let at = rest
            .windows(2)
            .position(|w| w[0] == 0xFF && w[1] != 0x00 && w[1] != 0xFF)
            .ok_or_else(|| err("a restart marker is missing"))?;
        if rest[..at].iter().any(|&b| b != 0xFF) {
            return Err(err("data after the end of a restart interval"));
        }
        let marker = rest[at + 1];
        if marker != 0xD0 + expected {
            return Err(err(format!(
                "restart marker {marker:#04x} where RST{expected} belongs"
            )));
        }
        self.pos += at + 2;
        self.buf = 0;
        self.count = 0;
        self.over = 0;
        Ok(())
    }
}

/// One component of the scan: its Huffman table.
struct ScanComponent {
    table: usize,
}

/// Decode a lossless JPEG of at most `max_samples` samples, the bound held
/// before the frame is allocated.
pub(crate) fn decode(data: &[u8], max_samples: usize) -> Result<Frame, PixlError> {
    if data.get(..2) != Some(&[0xFF, 0xD8]) {
        return Err(err("no SOI marker"));
    }
    let mut pos = 2;
    let mut tables: [Option<Table>; 4] = [None, None, None, None];
    let mut frame: Option<(u8, usize, usize, Vec<u8>)> = None; // P, Y, X, component ids
    let mut restart = 0usize;
    loop {
        // Markers may be preceded by fill bytes.
        while data.get(pos) == Some(&0xFF) && data.get(pos + 1) == Some(&0xFF) {
            pos += 1;
        }
        if data.get(pos) != Some(&0xFF) {
            return Err(err("a marker is missing"));
        }
        let marker = *data
            .get(pos + 1)
            .ok_or_else(|| err("the data ends at a marker"))?;
        pos += 2;
        if marker == 0xD9 {
            return Err(err("the image ends before its scan"));
        }
        let len = usize::from(u16::from_be_bytes([
            *data.get(pos).ok_or_else(|| err("a segment is cut short"))?,
            *data
                .get(pos + 1)
                .ok_or_else(|| err("a segment is cut short"))?,
        ]));
        let body = data
            .get(pos + 2..pos + len)
            .filter(|_| len >= 2)
            .ok_or_else(|| err("a segment runs past the end"))?;
        match marker {
            0xC3 => {
                let [p, y0, y1, x0, x1, nf, rest @ ..] = body else {
                    return Err(err("a short SOF3"));
                };
                let (p, y, x, nf) = (
                    *p,
                    usize::from(u16::from_be_bytes([*y0, *y1])),
                    usize::from(u16::from_be_bytes([*x0, *x1])),
                    usize::from(*nf),
                );
                if !(2..=16).contains(&p) {
                    return Err(err(format!("precision {p}")));
                }
                if !(1..=4).contains(&nf) || rest.len() < 3 * nf {
                    return Err(unsupported(format!("frame with {nf} components")));
                }
                if y == 0 || x == 0 {
                    return Err(unsupported(
                        "frame whose size is stated later (a DNL marker)",
                    ));
                }
                let mut ids = Vec::with_capacity(nf);
                for c in rest[..3 * nf].as_chunks::<3>().0 {
                    if c[1] != 0x11 {
                        return Err(unsupported(format!(
                            "frame with a component sampled {}×{}",
                            c[1] >> 4,
                            c[1] & 15
                        )));
                    }
                    ids.push(c[0]);
                }
                frame = Some((p, y, x, ids));
            }
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                return Err(unsupported(format!(
                    "frame of type SOF{} (only process 14, SOF3, is lossless Huffman)",
                    marker - 0xC0
                )));
            }
            0xC4 => {
                let mut b = body;
                while !b.is_empty() {
                    let (head, rest) = b.split_first().ok_or_else(|| err("a short DHT"))?;
                    let id = usize::from(head & 15);
                    if id > 3 {
                        return Err(err(format!("Huffman table {id}")));
                    }
                    let counts: &[u8; 16] = rest.first_chunk().ok_or_else(|| err("a short DHT"))?;
                    let n: usize = counts.iter().map(|&c| usize::from(c)).sum();
                    let values = rest
                        .get(16..16 + n)
                        .ok_or_else(|| err("a short DHT"))?
                        .to_vec();
                    tables[id] = Some(Table::new(counts, values)?);
                    b = &rest[16 + n..];
                }
            }
            0xDD => {
                let [r0, r1, ..] = body else {
                    return Err(err("a short DRI"));
                };
                restart = usize::from(u16::from_be_bytes([*r0, *r1]));
            }
            0xDA => {
                let (p, y, x, ids) = frame.take().ok_or_else(|| err("a scan before its frame"))?;
                let ns = usize::from(*body.first().ok_or_else(|| err("a short SOS"))?);
                let spec = body.get(1..1 + 2 * ns).ok_or_else(|| err("a short SOS"))?;
                let tail = body
                    .get(1 + 2 * ns..1 + 2 * ns + 3)
                    .ok_or_else(|| err("a short SOS"))?;
                if ns != ids.len() {
                    return Err(unsupported(format!(
                        "scan of {ns} of its frame's {} components (one interleaved scan is read)",
                        ids.len()
                    )));
                }
                let mut comps = Vec::with_capacity(ns);
                for (k, s) in spec.as_chunks::<2>().0.iter().enumerate() {
                    if s[0] != ids[k] {
                        return Err(unsupported("scan whose components are out of frame order"));
                    }
                    let table = usize::from(s[1] >> 4);
                    if table > 3 || tables[table].is_none() {
                        return Err(err(format!(
                            "a scan names Huffman table {table}, never defined"
                        )));
                    }
                    comps.push(ScanComponent { table });
                }
                let predictor = tail[0];
                let pt = tail[2] & 15;
                if !(1..=7).contains(&predictor) {
                    return Err(unsupported(format!("predictor {predictor}")));
                }
                if pt >= p {
                    return Err(err(format!("point transform {pt} at precision {p}")));
                }
                if restart > 0 && !restart.is_multiple_of(x) {
                    return Err(unsupported(format!(
                        "restart interval of {restart} samples on lines of {x} (only whole lines are read)"
                    )));
                }
                let tables: Vec<Table> = comps
                    .iter()
                    .map(|c| {
                        tables[c.table]
                            .clone()
                            .ok_or_else(|| err("a missing table"))
                    })
                    .collect::<Result<_, _>>()?;
                let samples = scan(
                    data,
                    pos + len,
                    Geometry {
                        width: x,
                        height: y,
                        components: ns,
                        precision: p,
                        point_transform: pt,
                        predictor,
                        restart_lines: restart / x,
                    },
                    &tables,
                    max_samples,
                )?;
                return Ok(Frame {
                    width: x,
                    height: y,
                    components: ns,
                    samples,
                });
            }
            _ => {}
        }
        pos += len;
    }
}

#[derive(Clone, Copy)]
struct Geometry {
    width: usize,
    height: usize,
    components: usize,
    precision: u8,
    point_transform: u8,
    predictor: u8,
    restart_lines: usize,
}

/// The prediction for one sample (H.1.2.1), from the reconstructed values.
#[inline]
fn predict(predictor: u8, ra: i32, rb: i32, rc: i32) -> i32 {
    match predictor {
        1 => ra,
        2 => rb,
        3 => rc,
        4 => ra + rb - rc,
        5 => ra + ((rb - rc) >> 1),
        6 => rb + ((ra - rc) >> 1),
        _ => (ra + rb) >> 1,
    }
}

fn scan(
    data: &[u8],
    start: usize,
    g: Geometry,
    tables: &[Table],
    max_samples: usize,
) -> Result<Vec<u16>, PixlError> {
    let (w, h, n) = (g.width, g.height, g.components);
    let total = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(n))
        .filter(|&v| v <= max_samples)
        .ok_or_else(|| {
            err(format!(
                "a {w}×{h}×{n} frame, more than the {max_samples} samples its tile admits"
            ))
        })?;
    // Reconstructed values before the point transform.
    let mut out = vec![0u16; total];
    let mut bits = Bits::new(data, start);
    let initial = 1i32 << (g.precision - g.point_transform - 1);
    let line = w * n;
    let mut interval = 0u8;
    let mut first_line = 0usize; // the first line of the current restart interval
    for row in 0..h {
        if g.restart_lines > 0 && row > 0 && row.is_multiple_of(g.restart_lines) {
            bits.restart(interval)?;
            interval = (interval + 1) & 7;
            first_line = row;
        }
        let (above, here) = out.split_at_mut(row * line);
        let here = &mut here[..line];
        let above = (row > first_line).then(|| &above[(row - 1) * line..]);
        for x in 0..w {
            for (c, table) in tables.iter().enumerate().take(n) {
                let ssss = bits.decode(table)?;
                let diff: i32 = match ssss {
                    0 => 0,
                    16 => 32768,
                    s @ 1..=15 => {
                        let v = bits.take(u32::from(s)) as i32;
                        if v < (1 << (s - 1)) {
                            v - (1 << s) + 1
                        } else {
                            v
                        }
                    }
                    s => return Err(err(format!("difference category {s}"))),
                };
                let i = x * n + c;
                let pred = match (above, x) {
                    (None, 0) => initial,
                    (None, _) => i32::from(here[i - n]),
                    (Some(up), 0) => i32::from(up[i]),
                    (Some(up), _) => predict(
                        g.predictor,
                        i32::from(here[i - n]),
                        i32::from(up[i]),
                        i32::from(up[i - n]),
                    ),
                };
                here[i] = (pred + diff) as u16;
            }
        }
        // Checked at each line, so a frame with no data stops early rather
        // than decoding zeros to its end. Up to 64 bits are read ahead.
        if bits.over > 64 {
            return Err(err("the scan's data ends before its last line"));
        }
    }
    if g.point_transform > 0 {
        for v in &mut out {
            *v <<= g.point_transform;
        }
    }
    Ok(out)
}

// ── encoding ────────────────────────────────────────────────────────────────

/// The category (bit length) of a difference, and its extra bits.
#[inline]
fn category(diff: i32) -> (u8, u32) {
    // Modulo 2^16, into -32768..=32767.
    let d = ((diff + 32768).rem_euclid(65536)) - 32768;
    if d == -32768 {
        return (16, 0);
    }
    let s = (32 - d.unsigned_abs().leading_zeros()) as u8;
    let extra = if d >= 0 { d } else { d + (1 << s) - 1 };
    (s, extra as u32)
}

/// Code lengths for 17 symbols from their frequencies (T.81 Annex K.2,
/// with its reserved symbol so no code is all ones), limited to 16 bits:
/// the BITS counts and the symbols in code order.
fn huffman(freq: &[u64; 17]) -> ([u8; 16], Vec<u8>) {
    const N: usize = 18; // 17 symbols and the reserved one
    let mut f = [0u64; N];
    f[..17].copy_from_slice(freq);
    f[17] = 1;
    let mut size = [0usize; N];
    let mut others = [usize::MAX; N];
    loop {
        // The least frequency, the largest symbol among equals (K.2's tie rule).
        let mut v1 = None;
        for i in 0..N {
            if f[i] > 0 && v1.is_none_or(|j: usize| f[i] <= f[j]) {
                v1 = Some(i);
            }
        }
        let Some(v1) = v1 else { break };
        let mut v2 = None;
        for i in 0..N {
            if i != v1 && f[i] > 0 && v2.is_none_or(|j: usize| f[i] <= f[j]) {
                v2 = Some(i);
            }
        }
        let Some(v2) = v2 else { break };
        f[v1] += f[v2];
        f[v2] = 0;
        let mut k = v1;
        size[k] += 1;
        while others[k] != usize::MAX {
            k = others[k];
            size[k] += 1;
        }
        others[k] = v2;
        let mut k = v2;
        size[k] += 1;
        while others[k] != usize::MAX {
            k = others[k];
            size[k] += 1;
        }
    }
    let mut bits = [0usize; 33];
    for &s in &size {
        if s > 0 {
            bits[s] += 1;
        }
    }
    // K.2's Adjust_BITS: no code longer than 16.
    let mut i = 32;
    while i > 16 {
        while bits[i] > 0 {
            let mut j = i - 2;
            while bits[j] == 0 {
                j -= 1;
            }
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
        i -= 1;
    }
    // Drop the reserved symbol's code, the longest.
    let mut i = 16;
    while bits[i] == 0 {
        i -= 1;
    }
    bits[i] -= 1;
    // The symbols, by code length then value (the reserved one excluded).
    let mut order: Vec<usize> = (0..17).filter(|&s| size[s] > 0).collect();
    order.sort_by_key(|&s| (size[s], s));
    let counts: [u8; 16] = std::array::from_fn(|k| bits[k + 1] as u8);
    (counts, order.into_iter().map(|s| s as u8).collect())
}

/// The code of each symbol, from the BITS counts and the symbols in code
/// order (T.81 Annex C).
fn codes(counts: &[u8; 16], values: &[u8]) -> [(u32, u8); 17] {
    let mut out = [(0u32, 0u8); 17];
    let mut code = 0u32;
    let mut k = 0;
    for len in 1..=16u8 {
        for _ in 0..counts[usize::from(len) - 1] {
            out[usize::from(values[k])] = (code, len);
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
    out
}

struct Writer {
    out: Vec<u8>,
    acc: u64,
    count: u32,
}

impl Writer {
    #[inline]
    fn put(&mut self, value: u32, len: u8) {
        if len == 0 {
            return;
        }
        self.acc = (self.acc << len) | u64::from(value & ((1u32 << len) - 1));
        self.count += u32::from(len);
        while self.count >= 8 {
            self.count -= 8;
            let byte = (self.acc >> self.count) as u8;
            self.out.push(byte);
            if byte == 0xFF {
                self.out.push(0);
            }
        }
    }

    /// Pad the last byte with ones.
    fn finish(&mut self) {
        if self.count > 0 {
            let pad = 8 - self.count as u8;
            self.put((1 << pad) - 1, pad);
        }
    }
}

/// Encode `samples` (`height` lines of `width` samples of `components`
/// interleaved components, 16-bit) with `predictor` (1–7).
pub(crate) fn encode(
    samples: &[u16],
    width: usize,
    height: usize,
    components: usize,
    predictor: u8,
) -> Vec<u8> {
    let n = components;
    let line = width * n;
    let pred_at = |row: usize, i: usize| -> i32 {
        let x = i / n;
        let here = &samples[row * line..(row + 1) * line];
        match (row, x) {
            (0, 0) => 1 << 15,
            (0, _) => i32::from(here[i - n]),
            (_, 0) => i32::from(samples[(row - 1) * line + i]),
            _ => {
                let up = &samples[(row - 1) * line..row * line];
                predict(
                    predictor,
                    i32::from(here[i - n]),
                    i32::from(up[i]),
                    i32::from(up[i - n]),
                )
            }
        }
    };
    let mut freq = [0u64; 17];
    for row in 0..height {
        for i in 0..line {
            let (s, _) = category(i32::from(samples[row * line + i]) - pred_at(row, i));
            freq[usize::from(s)] += 1;
        }
    }
    let (counts, values) = huffman(&freq);
    let table = codes(&counts, &values);

    let mut w = Writer {
        out: Vec::with_capacity(samples.len()),
        acc: 0,
        count: 0,
    };
    w.out.extend_from_slice(&[0xFF, 0xD8]);
    // SOF3: P = 16, Y, X, Nf; each component 1 × 1, no table.
    let mut sof = vec![16];
    sof.extend_from_slice(&(height as u16).to_be_bytes());
    sof.extend_from_slice(&(width as u16).to_be_bytes());
    sof.push(n as u8);
    for c in 0..n {
        sof.extend_from_slice(&[c as u8 + 1, 0x11, 0]);
    }
    segment(&mut w.out, 0xC3, &sof);
    let mut dht = vec![0x00];
    dht.extend_from_slice(&counts);
    dht.extend_from_slice(&values);
    segment(&mut w.out, 0xC4, &dht);
    let mut sos = vec![n as u8];
    for c in 0..n {
        sos.extend_from_slice(&[c as u8 + 1, 0x00]);
    }
    sos.extend_from_slice(&[predictor, 0, 0]);
    segment(&mut w.out, 0xDA, &sos);
    for row in 0..height {
        for i in 0..line {
            let (s, extra) = category(i32::from(samples[row * line + i]) - pred_at(row, i));
            let (code, len) = table[usize::from(s)];
            w.put(code, len);
            if s < 16 {
                w.put(extra, s);
            }
        }
    }
    w.finish();
    w.out.extend_from_slice(&[0xFF, 0xD9]);
    w.out
}

fn segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_oversubscribed_table_is_refused_before_the_fast_fill() {
        // Three 1-bit codes (two fit) and five 2-bit codes (four fit): the
        // counts and values agree, so only the capacity check catches them —
        // and it must run before the fill slices the 512-entry fast table.
        let mut one_bit = [0u8; 16];
        one_bit[0] = 3;
        assert!(Table::new(&one_bit, vec![0, 1, 2]).is_err());
        let mut two_bit = [0u8; 16];
        two_bit[1] = 5;
        assert!(Table::new(&two_bit, vec![0, 1, 2, 3, 4]).is_err());
        let mut fits = [0u8; 16];
        fits[0] = 2;
        assert!(Table::new(&fits, vec![0, 1]).is_ok());
    }

    fn noise(seed: u64, n: usize, bits: u32) -> Vec<u16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as u32 & ((1 << bits) - 1)) as u16
            })
            .collect()
    }

    #[test]
    fn every_predictor_and_component_count_round_trips() {
        for components in 1..=4 {
            for predictor in 1..=7 {
                let (w, h) = (37, 23);
                // Smooth data with noise, as a sensor's.
                let mut v = noise(
                    predictor as u64 * 7 + components as u64,
                    w * h * components,
                    6,
                );
                for (i, s) in v.iter_mut().enumerate() {
                    *s += ((i / components) % w * 300 + (i / components / w) * 200) as u16;
                }
                let encoded = encode(&v, w, h, components, predictor);
                let frame = decode(&encoded, usize::MAX).unwrap();
                assert_eq!(
                    (frame.width, frame.height, frame.components),
                    (w, h, components)
                );
                assert_eq!(
                    frame.samples, v,
                    "predictor {predictor}, {components} components"
                );
            }
        }
    }

    #[test]
    fn steps_of_half_the_range_take_the_sixteen_bit_category() {
        // 0 ↔ 32768 is the difference 32768 = -32768: SSSS 16, no extra bits.
        let v: Vec<u16> = (0..64 * 4)
            .map(|i| if (i / 3) % 2 == 0 { 0 } else { 32768 })
            .chain((0..64).map(|i| if i % 2 == 0 { 65535 } else { 32767 }))
            .collect();
        for predictor in 1..=7 {
            let frame = decode(&encode(&v, 64, 5, 1, predictor), usize::MAX).unwrap();
            assert_eq!(frame.samples, v);
        }
        assert_eq!(category(32768), (16, 0));
        assert_eq!(category(-32768), (16, 0));
        assert_eq!(category(-1), (1, 0));
        assert_eq!(category(1), (1, 1));
    }

    #[test]
    fn noise_of_every_width_round_trips() {
        let v = noise(3, 16 * 9, 16);
        let frame = decode(&encode(&v, 16, 9, 1, 1), usize::MAX).unwrap();
        assert_eq!(frame.samples, v);
    }

    /// The same data written with restart intervals of `lines` lines: the
    /// encoder's stream cut at each interval, each part re-encoded as the
    /// first line of a frame (as a restart makes it), with RSTn between.
    fn with_restarts(v: &[u16], w: usize, h: usize, lines: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut first = true;
        for (k, part) in v.chunks(w * lines).enumerate() {
            let rows = part.len() / w;
            let e = encode(part, w, rows, 1, 1);
            // Header up to and including SOS from the first part, with the
            // frame's full height and a DRI; then each part's entropy data.
            let sos_end = {
                let mut p = 2;
                loop {
                    let len = usize::from(u16::from_be_bytes([e[p + 2], e[p + 3]]));
                    p += 2 + len;
                    if e[p - len - 1] == 0xDA {
                        break p;
                    }
                }
            };
            if first {
                let mut head = e[..sos_end].to_vec();
                // Patch SOF3's height (offset 2 + 2 + 2 + 1 = 7).
                head[7..9].copy_from_slice(&(h as u16).to_be_bytes());
                out.extend_from_slice(&head[..2]);
                out.extend_from_slice(&[0xFF, 0xDD, 0, 4]);
                out.extend_from_slice(&((w * lines) as u16).to_be_bytes());
                out.extend_from_slice(&head[2..]);
                first = false;
            } else {
                out.extend_from_slice(&[0xFF, 0xD0 + ((k - 1) & 7) as u8]);
            }
            out.extend_from_slice(&e[sos_end..e.len() - 2]);
        }
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn restart_intervals_of_whole_lines_reset_the_prediction() {
        let (w, h) = (20, 12);
        let v = noise(11, w * h, 12);
        // One Huffman table per part would differ; use a table every part
        // shares by giving each part the same statistics: repeat one part.
        let part: Vec<u16> = v[..w * 3].to_vec();
        let v: Vec<u16> = part.iter().cycle().take(w * h).copied().collect();
        let stream = with_restarts(&v, w, h, 3);
        assert_eq!(decode(&stream, usize::MAX).unwrap().samples, v);
    }

    #[test]
    fn damaged_streams_are_errors_never_panics() {
        let v = noise(5, 30 * 20 * 2, 14);
        let e = encode(&v, 30, 20, 2, 6);
        for cut in 0..e.len() {
            let _ = decode(&e[..cut], usize::MAX);
        }
        let mut s = 1u64;
        for _ in 0..500 {
            let mut d = e.clone();
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            let at = (s >> 33) as usize % d.len();
            d[at] ^= 1 << ((s >> 20) % 8);
            let _ = decode(&d, usize::MAX);
        }
    }

    #[test]
    fn a_frame_past_the_bound_or_with_no_data_is_refused() {
        let v = noise(7, 40 * 30, 12);
        let e = encode(&v, 40, 30, 1, 1);
        assert!(decode(&e, 40 * 30).is_ok());
        assert!(decode(&e, 40 * 30 - 1).is_err());
        // The header of a 60000 x 2000 frame and no scan data.
        let mut big = e;
        let sos = big.windows(2).position(|w| w == [0xFF, 0xDA]).unwrap();
        big.truncate(sos + 2 + 8);
        big[7..9].copy_from_slice(&2000u16.to_be_bytes());
        big[9..11].copy_from_slice(&60000u16.to_be_bytes());
        assert!(decode(&big, 1 << 30).is_err());
    }

    #[test]
    fn huffman_lengths_never_exceed_sixteen() {
        // Fibonacci frequencies force the longest unlimited codes.
        let mut freq = [0u64; 17];
        let (mut a, mut b) = (1u64, 1u64);
        for f in freq.iter_mut() {
            *f = a;
            (a, b) = (b, a + b);
        }
        let (counts, values) = huffman(&freq);
        assert_eq!(values.len(), 17);
        assert_eq!(counts.iter().map(|&c| usize::from(c)).sum::<usize>(), 17);
        // A complete prefix code with the all-ones code left out.
        let kraft: f64 = counts
            .iter()
            .enumerate()
            .map(|(i, &c)| f64::from(c) / f64::from(1u32 << (i + 1)))
            .sum();
        assert!(kraft < 1.0);
    }
}
