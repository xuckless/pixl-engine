//! The Huffman coding of JBIG2 (ITU-T T.88 Annex B): the fifteen tables the
//! standard prints, the ones a file brings, and the codes of symbol numbers.

/// The bits of a segment, the first the highest of its byte.
pub struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

const SHORT: &str = "a JBIG2 segment ends early";

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, at: 0 }
    }

    pub fn bit(&mut self) -> Result<u32, String> {
        let byte = self.data.get(self.at / 8).ok_or(SHORT)?;
        let bit = byte >> (7 - self.at % 8) & 1;
        self.at += 1;
        Ok(u32::from(bit))
    }

    /// The next `n` bits, at most 32.
    pub fn uint(&mut self, n: u32) -> Result<u32, String> {
        (0..n).try_fold(0u32, |v, _| Ok(v << 1 | self.bit()?))
    }

    /// The next `n` whole bytes, from the next byte on.
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let from = self.at.div_ceil(8);
        let to = from.checked_add(n).filter(|e| *e <= self.data.len());
        let to = to.ok_or(SHORT)?;
        self.at = to * 8;
        Ok(&self.data[from..to])
    }
}

/// Prefix codes by their lengths alone (§B.3): codes of one length count up in
/// the order of what they stand for.
#[derive(Debug, Clone, PartialEq)]
pub struct Codes {
    /// How many codes have each length, up to 32 bits.
    counts: [u64; 33],
    /// What they stand for, the shortest first.
    order: Vec<usize>,
}

impl Codes {
    /// The code of number `i` is `lengths[i]` bits, at most 32; 0 is none.
    pub fn new(lengths: &[u8]) -> Codes {
        let mut counts = [0; 33];
        let mut order: Vec<usize> = (0..lengths.len()).filter(|i| lengths[*i] != 0).collect();
        order.sort_by_key(|i| lengths[*i]);
        for i in &order {
            counts[usize::from(lengths[*i])] += 1;
        }
        Codes { counts, order }
    }

    pub fn next(&self, bits: &mut Bits) -> Result<usize, String> {
        let (mut code, mut first, mut before) = (0u64, 0u64, 0u64);
        for n in self.counts.iter().skip(1) {
            code = code << 1 | u64::from(bits.bit()?);
            first <<= 1;
            if let Some(k) = code.checked_sub(first).filter(|k| k < n) {
                return Ok(self.order[(before + k) as usize]);
            }
            before += n;
            first += n;
        }
        Err("a JBIG2 code that is in no table".into())
    }
}

/// What a code of a table stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Line {
    /// `low` and the next `bits` bits.
    Range { low: i64, bits: u32 },
    /// This less the next 32 bits.
    Below(i64),
    /// The out-of-band mark.
    End,
}

const fn to(low: i64, bits: u32) -> Line {
    Line::Range { low, bits }
}

/// Tables B.1 to B.15: each line's code length and what it stands for.
const STANDARD: [&[(u8, Line)]; 15] = [
    &[
        (1, to(0, 4)),
        (2, to(16, 8)),
        (3, to(272, 16)),
        (3, to(65_808, 32)),
    ],
    &[
        (1, to(0, 0)),
        (2, to(1, 0)),
        (3, to(2, 0)),
        (4, to(3, 3)),
        (5, to(11, 6)),
        (6, to(75, 32)),
        (6, Line::End),
    ],
    &[
        (8, to(-256, 8)),
        (1, to(0, 0)),
        (2, to(1, 0)),
        (3, to(2, 0)),
        (4, to(3, 3)),
        (5, to(11, 6)),
        (8, Line::Below(-257)),
        (7, to(75, 32)),
        (6, Line::End),
    ],
    &[
        (1, to(1, 0)),
        (2, to(2, 0)),
        (3, to(3, 0)),
        (4, to(4, 3)),
        (5, to(12, 6)),
        (5, to(76, 32)),
    ],
    &[
        (7, to(-255, 8)),
        (1, to(1, 0)),
        (2, to(2, 0)),
        (3, to(3, 0)),
        (4, to(4, 3)),
        (5, to(12, 6)),
        (7, Line::Below(-256)),
        (6, to(76, 32)),
    ],
    &[
        (5, to(-2048, 10)),
        (4, to(-1024, 9)),
        (4, to(-512, 8)),
        (4, to(-256, 7)),
        (5, to(-128, 6)),
        (5, to(-64, 5)),
        (4, to(-32, 5)),
        (2, to(0, 7)),
        (3, to(128, 7)),
        (3, to(256, 8)),
        (4, to(512, 9)),
        (4, to(1024, 10)),
        (6, Line::Below(-2049)),
        (6, to(2048, 32)),
    ],
    &[
        (4, to(-1024, 9)),
        (3, to(-512, 8)),
        (4, to(-256, 7)),
        (5, to(-128, 6)),
        (5, to(-64, 5)),
        (4, to(-32, 5)),
        (4, to(0, 5)),
        (5, to(32, 5)),
        (5, to(64, 6)),
        (4, to(128, 7)),
        (3, to(256, 8)),
        (3, to(512, 9)),
        (3, to(1024, 10)),
        (5, Line::Below(-1025)),
        (5, to(2048, 32)),
    ],
    &[
        (8, to(-15, 3)),
        (9, to(-7, 1)),
        (8, to(-5, 1)),
        (9, to(-3, 0)),
        (7, to(-2, 0)),
        (4, to(-1, 0)),
        (2, to(0, 1)),
        (5, to(2, 0)),
        (6, to(3, 0)),
        (3, to(4, 4)),
        (6, to(20, 1)),
        (4, to(22, 4)),
        (4, to(38, 5)),
        (5, to(70, 6)),
        (5, to(134, 7)),
        (6, to(262, 7)),
        (7, to(390, 8)),
        (6, to(646, 10)),
        (9, Line::Below(-16)),
        (9, to(1670, 32)),
        (2, Line::End),
    ],
    &[
        (8, to(-31, 4)),
        (9, to(-15, 2)),
        (8, to(-11, 2)),
        (9, to(-7, 1)),
        (7, to(-5, 1)),
        (4, to(-3, 1)),
        (3, to(-1, 1)),
        (3, to(1, 1)),
        (5, to(3, 1)),
        (6, to(5, 1)),
        (3, to(7, 5)),
        (6, to(39, 2)),
        (4, to(43, 5)),
        (4, to(75, 6)),
        (5, to(139, 7)),
        (5, to(267, 8)),
        (6, to(523, 8)),
        (7, to(779, 9)),
        (6, to(1291, 11)),
        (9, Line::Below(-32)),
        (9, to(3339, 32)),
        (2, Line::End),
    ],
    &[
        (7, to(-21, 4)),
        (8, to(-5, 0)),
        (7, to(-4, 0)),
        (5, to(-3, 0)),
        (2, to(-2, 2)),
        (5, to(2, 0)),
        (6, to(3, 0)),
        (7, to(4, 0)),
        (8, to(5, 0)),
        (2, to(6, 6)),
        (5, to(70, 5)),
        (6, to(102, 5)),
        (6, to(134, 6)),
        (6, to(198, 7)),
        (6, to(326, 8)),
        (6, to(582, 9)),
        (6, to(1094, 10)),
        (7, to(2118, 11)),
        (8, Line::Below(-22)),
        (8, to(4166, 32)),
        (2, Line::End),
    ],
    &[
        (1, to(1, 0)),
        (2, to(2, 1)),
        (4, to(4, 0)),
        (4, to(5, 1)),
        (5, to(7, 1)),
        (5, to(9, 2)),
        (6, to(13, 2)),
        (7, to(17, 2)),
        (7, to(21, 3)),
        (7, to(29, 4)),
        (7, to(45, 5)),
        (7, to(77, 6)),
        (7, to(141, 32)),
    ],
    &[
        (1, to(1, 0)),
        (2, to(2, 0)),
        (3, to(3, 1)),
        (5, to(5, 0)),
        (5, to(6, 1)),
        (6, to(8, 1)),
        (7, to(10, 0)),
        (7, to(11, 1)),
        (7, to(13, 2)),
        (7, to(17, 3)),
        (7, to(25, 4)),
        (8, to(41, 5)),
        (8, to(73, 32)),
    ],
    &[
        (1, to(1, 0)),
        (3, to(2, 0)),
        (4, to(3, 0)),
        (5, to(4, 0)),
        (4, to(5, 1)),
        (3, to(7, 3)),
        (6, to(15, 1)),
        (6, to(17, 2)),
        (6, to(21, 3)),
        (6, to(29, 4)),
        (6, to(45, 5)),
        (7, to(77, 6)),
        (7, to(141, 32)),
    ],
    &[
        (3, to(-2, 0)),
        (3, to(-1, 0)),
        (1, to(0, 0)),
        (3, to(1, 0)),
        (3, to(2, 0)),
    ],
    &[
        (7, to(-24, 4)),
        (6, to(-8, 2)),
        (5, to(-4, 1)),
        (4, to(-2, 0)),
        (3, to(-1, 0)),
        (1, to(0, 0)),
        (3, to(1, 0)),
        (4, to(2, 0)),
        (5, to(3, 1)),
        (6, to(5, 2)),
        (7, to(9, 4)),
        (7, Line::Below(-25)),
        (7, to(25, 32)),
    ],
];

/// A table of integers.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    codes: Codes,
    lines: Vec<Line>,
}

impl Table {
    fn new(lines: impl Iterator<Item = (u8, Line)>) -> Table {
        let (lengths, lines): (Vec<u8>, Vec<Line>) = lines.unzip();
        Table {
            codes: Codes::new(&lengths),
            lines,
        }
    }

    /// Table B.`n`, `n` from 1 to 15.
    pub fn standard(n: usize) -> Table {
        Table::new(STANDARD[n - 1].iter().copied())
    }

    /// The table a segment of type 53 holds (§B.2). A code of over 32 bits is
    /// refused.
    pub fn read(data: &[u8]) -> Result<Table, String> {
        let mut b = Bits::new(data);
        let flags = b.uint(8)?;
        let (length_bits, range_bits) = ((flags >> 1 & 7) + 1, (flags >> 4 & 7) + 1);
        let (low, high) = (i64::from(b.uint(32)? as i32), i64::from(b.uint(32)? as i32));
        let length = |b: &mut Bits| -> Result<u8, String> {
            let n = b.uint(length_bits)? as u8;
            Some(n)
                .filter(|n| *n <= 32)
                .ok_or_else(|| format!("a JBIG2 table code of {n} bits"))
        };
        let (mut at, mut lines) = (low, Vec::new());
        while at < high {
            let own = length(&mut b)?;
            let bits = b.uint(range_bits)?;
            if bits > 32 {
                return Err("a JBIG2 table line of over 32 bits".into());
            }
            lines.push((own, to(at, bits)));
            at += 1i64 << bits;
        }
        lines.push((length(&mut b)?, Line::Below(low - 1)));
        lines.push((length(&mut b)?, to(at, 32)));
        if flags & 1 != 0 {
            lines.push((length(&mut b)?, Line::End));
        }
        Ok(Table::new(lines.into_iter()))
    }

    /// The next integer; `None` is the out-of-band mark.
    pub fn next(&self, bits: &mut Bits) -> Result<Option<i64>, String> {
        Ok(match self.lines[self.codes.next(bits)?] {
            Line::Range { low, bits: n } => Some(low + i64::from(bits.uint(n)?)),
            Line::Below(top) => Some(top - i64::from(bits.uint(32)?)),
            Line::End => None,
        })
    }
}

/// The codes of `n` symbols' numbers, as a text region states them
/// (§7.4.3.1.7): run-length coded lengths, themselves coded.
pub fn symbol_codes(bits: &mut Bits, n: usize) -> Result<Codes, String> {
    let lengths = (0..35)
        .map(|_| bits.uint(4).map(|v| v as u8))
        .collect::<Result<Vec<u8>, String>>()?;
    let runs = Codes::new(&lengths);
    let mut out: Vec<u8> = Vec::new();
    while out.len() < n {
        let (value, times) = match runs.next(bits)? {
            32 => (
                *out.last().ok_or("a JBIG2 code length that repeats none")?,
                bits.uint(2)? + 3,
            ),
            33 => (0, bits.uint(3)? + 3),
            34 => (0, bits.uint(7)? + 11),
            length => (length as u8, 1),
        };
        if out.len() + times as usize > n {
            return Err("JBIG2 code lengths for more symbols than there are".into());
        }
        out.extend(std::iter::repeat_n(value, times as usize));
    }
    bits.bytes(0)?;
    Ok(Codes::new(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every printed table's codes fill the tree exactly, and its ranges meet.
    #[test]
    fn the_printed_tables_are_whole() {
        for (n, lines) in STANDARD.iter().enumerate() {
            let filled: u64 = lines.iter().map(|(len, _)| 1u64 << (32 - len)).sum();
            assert_eq!(filled, 1 << 32, "B.{}", n + 1);
            let mut at = None;
            for (_, line) in *lines {
                if let Line::Range { low, bits } = line {
                    assert!(at.is_none_or(|a| a == *low), "B.{} at {low}", n + 1);
                    at = Some(low + (1 << bits));
                }
            }
        }
    }

    /// B.1: 0 + 4 bits, 10 + 8 bits; B.2's six ones are out of band.
    #[test]
    fn integers_by_hand() -> Result<(), String> {
        let mut b = Bits::new(&[0b0010_1100, 0b0000_0010]);
        let t = Table::standard(1);
        assert_eq!(t.next(&mut b)?, Some(5));
        assert_eq!(t.next(&mut b)?, Some(16 + 1));
        assert_eq!(Table::standard(2).next(&mut Bits::new(&[0xFF]))?, None);
        Ok(())
    }
}
