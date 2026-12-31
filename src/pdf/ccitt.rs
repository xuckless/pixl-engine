//! CCITT fax decoding (ITU-T T.4 and T.6): Group 3 in one and two dimensions
//! and Group 4, as a PDF's `CCITTFaxDecode` and a JBIG2 MMR region hold them.

/// How the coded lines lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// Every line one-dimensional (`K = 0`).
    Group3,
    /// A tag bit after each end-of-line says which kind the next is (`K > 0`).
    Group3Mixed,
    /// Every line two-dimensional (`K < 0`).
    Group4,
}

/// What a fax stream's parameters say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FaxParams {
    pub scheme: Scheme,
    pub columns: usize,
    pub rows: usize,
    /// Each line starts on a byte.
    pub byte_align: bool,
}

/// Runs 0..=63 and then 64, 128 … 1728 of white.
const WHITE: [&str; 91] = [
    "00110101",
    "000111",
    "0111",
    "1000",
    "1011",
    "1100",
    "1110",
    "1111",
    "10011",
    "10100",
    "00111",
    "01000",
    "001000",
    "000011",
    "110100",
    "110101",
    "101010",
    "101011",
    "0100111",
    "0001100",
    "0001000",
    "0010111",
    "0000011",
    "0000100",
    "0101000",
    "0101011",
    "0010011",
    "0100100",
    "0011000",
    "00000010",
    "00000011",
    "00011010",
    "00011011",
    "00010010",
    "00010011",
    "00010100",
    "00010101",
    "00010110",
    "00010111",
    "00101000",
    "00101001",
    "00101010",
    "00101011",
    "00101100",
    "00101101",
    "00000100",
    "00000101",
    "00001010",
    "00001011",
    "01010010",
    "01010011",
    "01010100",
    "01010101",
    "00100100",
    "00100101",
    "01011000",
    "01011001",
    "01011010",
    "01011011",
    "01001010",
    "01001011",
    "00110010",
    "00110011",
    "00110100",
    "11011",
    "10010",
    "010111",
    "0110111",
    "00110110",
    "00110111",
    "01100100",
    "01100101",
    "01101000",
    "01100111",
    "011001100",
    "011001101",
    "011010010",
    "011010011",
    "011010100",
    "011010101",
    "011010110",
    "011010111",
    "011011000",
    "011011001",
    "011011010",
    "011011011",
    "010011000",
    "010011001",
    "010011010",
    "011000",
    "010011011",
];
/// The same of black.
const BLACK: [&str; 91] = [
    "0000110111",
    "010",
    "11",
    "10",
    "011",
    "0011",
    "0010",
    "00011",
    "000101",
    "000100",
    "0000100",
    "0000101",
    "0000111",
    "00000100",
    "00000111",
    "000011000",
    "0000010111",
    "0000011000",
    "0000001000",
    "00001100111",
    "00001101000",
    "00001101100",
    "00000110111",
    "00000101000",
    "00000010111",
    "00000011000",
    "000011001010",
    "000011001011",
    "000011001100",
    "000011001101",
    "000001101000",
    "000001101001",
    "000001101010",
    "000001101011",
    "000011010010",
    "000011010011",
    "000011010100",
    "000011010101",
    "000011010110",
    "000011010111",
    "000001101100",
    "000001101101",
    "000011011010",
    "000011011011",
    "000001010100",
    "000001010101",
    "000001010110",
    "000001010111",
    "000001100100",
    "000001100101",
    "000001010010",
    "000001010011",
    "000000100100",
    "000000110111",
    "000000111000",
    "000000100111",
    "000000101000",
    "000001011000",
    "000001011001",
    "000000101011",
    "000000101100",
    "000001011010",
    "000001100110",
    "000001100111",
    "0000001111",
    "000011001000",
    "000011001001",
    "000001011011",
    "000000110011",
    "000000110100",
    "000000110101",
    "0000001101100",
    "0000001101101",
    "0000001001010",
    "0000001001011",
    "0000001001100",
    "0000001001101",
    "0000001110010",
    "0000001110011",
    "0000001110100",
    "0000001110101",
    "0000001110110",
    "0000001110111",
    "0000001010010",
    "0000001010011",
    "0000001010100",
    "0000001010101",
    "0000001011010",
    "0000001011011",
    "0000001100100",
    "0000001100101",
];
/// Runs 1792, 1856 … 2560 of either.
const LONG: [&str; 13] = [
    "00000001000",
    "00000001100",
    "00000001101",
    "000000010010",
    "000000010011",
    "000000010100",
    "000000010101",
    "000000010110",
    "000000010111",
    "000000011100",
    "000000011101",
    "000000011110",
    "000000011111",
];
/// The two-dimensional modes.
const MODES: [(&str, Mode); 9] = [
    ("1", Mode::Vertical(0)),
    ("011", Mode::Vertical(1)),
    ("010", Mode::Vertical(-1)),
    ("001", Mode::Horizontal),
    ("0001", Mode::Pass),
    ("000011", Mode::Vertical(2)),
    ("000010", Mode::Vertical(-2)),
    ("0000011", Mode::Vertical(3)),
    ("0000010", Mode::Vertical(-3)),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Pass,
    Horizontal,
    Vertical(i64),
}

/// The longest code.
const BITS: usize = 13;

/// By the next 13 bits, what they start with and how long its code is.
type Table<T> = Vec<Option<(T, u8)>>;

fn table<T: Copy>(codes: impl Iterator<Item = (&'static str, T)>) -> Table<T> {
    let mut out = vec![None; 1 << BITS];
    for (code, value) in codes {
        let n = code.len();
        let first = code.bytes().fold(0, |v, b| v << 1 | usize::from(b == b'1')) << (BITS - n);
        for slot in &mut out[first..first + (1 << (BITS - n))] {
            *slot = Some((value, n as u8));
        }
    }
    out
}

fn runs(own: &'static [&'static str; 91]) -> Table<usize> {
    let short = own
        .iter()
        .enumerate()
        .map(|(i, c)| (*c, if i < 64 { i } else { (i - 63) * 64 }));
    let long = LONG.iter().enumerate().map(|(i, c)| (*c, 1792 + i * 64));
    table(short.chain(long))
}

struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    /// The next `n` bits (at most 24), zeros past the end.
    fn peek(&self, n: usize) -> usize {
        let byte = self.at / 8;
        let word = (0..4).fold(0u32, |v, k| {
            v << 8 | u32::from(self.data.get(byte + k).copied().unwrap_or(0))
        });
        (word << (self.at % 8) >> (32 - n)) as usize
    }

    fn over(&self) -> bool {
        self.at >= self.data.len() * 8
    }

    fn code<T: Copy>(&mut self, t: &Table<T>) -> Option<T> {
        let (value, n) = t[self.peek(BITS)]?;
        self.at += usize::from(n);
        Some(value)
    }

    fn run(&mut self, t: &Table<usize>) -> Option<usize> {
        let mut total = 0usize;
        loop {
            let n = self.code(t)?;
            total = total.saturating_add(n);
            if n < 64 {
                return Some(total);
            }
        }
    }
}

/// The changing elements of a decoded line, white to black first.
type Changes = Vec<usize>;

/// Decode `data` into one byte a pixel, 1 where black, and how many bytes were
/// read. A damaged line and everything after it stay white, as far as viewers
/// agree on one.
pub fn decode(data: &[u8], p: &FaxParams) -> (Vec<u8>, usize) {
    let (white, black, modes) = (runs(&WHITE), runs(&BLACK), table(MODES.into_iter()));
    let runs = [&white, &black];
    let mut bits = Bits { data, at: 0 };
    let mut out = vec![0u8; p.columns * p.rows];
    let mut before: Changes = Vec::new();
    for row in out.chunks_exact_mut(p.columns.max(1)) {
        // End-of-line codes, with their fill, and the padding before a line.
        let mut ended = false;
        if p.scheme != Scheme::Group4 {
            loop {
                let zeros = (0..24).take_while(|k| bits.peek(k + 1) == 0).count();
                if zeros < 11 || bits.over() {
                    break;
                }
                bits.at += zeros;
                if zeros < 24 {
                    bits.at += 1;
                    if ended {
                        // Two in a row close the page.
                        return (out, bits.at.div_ceil(8));
                    }
                    ended = true;
                    if p.scheme == Scheme::Group3Mixed {
                        break;
                    }
                }
            }
        }
        if p.byte_align && !ended {
            bits.at = bits.at.next_multiple_of(8);
        }
        if bits.over() {
            break;
        }
        let flat = match p.scheme {
            Scheme::Group3 => true,
            Scheme::Group4 => false,
            Scheme::Group3Mixed => {
                bits.at += 1;
                bits.data.get((bits.at - 1) / 8).copied().unwrap_or(0) >> (7 - (bits.at - 1) % 8)
                    & 1
                    == 1
            }
        };
        let line = if flat {
            one_dimensional(&mut bits, runs, p.columns)
        } else {
            two_dimensional(&mut bits, runs, &modes, &before, p.columns)
        };
        let Some(line) = line else {
            break;
        };
        for pair in line.chunks(2) {
            let end = pair.get(1).copied().unwrap_or(p.columns);
            row[pair[0].min(p.columns)..end.min(p.columns).max(pair[0].min(p.columns))].fill(1);
        }
        before = line;
    }
    if p.scheme == Scheme::Group4 && bits.peek(24) == 0x00_1001 {
        bits.at += 24;
    }
    (out, bits.at.div_ceil(8).min(data.len()))
}

fn one_dimensional(bits: &mut Bits, runs: [&Table<usize>; 2], columns: usize) -> Option<Changes> {
    let (mut at, mut colour, mut line) = (0, 0, Vec::new());
    while at < columns {
        at += bits.run(runs[colour])?;
        line.push(at.min(columns));
        colour ^= 1;
    }
    Some(line)
}

fn two_dimensional(
    bits: &mut Bits,
    runs: [&Table<usize>; 2],
    modes: &Table<Mode>,
    before: &[usize],
    columns: usize,
) -> Option<Changes> {
    let mut line: Changes = Vec::new();
    // −1 is the imaginary white element before the line.
    let (mut a0, mut colour) = (-1i64, 0usize);
    let mut from = 0;
    while a0 < columns as i64 {
        // The first change past a0 on the line above, to the other colour.
        while from > 0 && before.get(from - 1).is_some_and(|b| *b as i64 > a0) {
            from -= 1;
        }
        while from < before.len() && (before[from] as i64 <= a0 || from % 2 != colour) {
            from += 1;
        }
        let b = |k: usize| before.get(from + k).copied().unwrap_or(columns);
        match bits.code(modes)? {
            Mode::Pass => a0 = b(1) as i64,
            Mode::Horizontal => {
                let mut at = a0.max(0) as usize;
                for c in [colour, colour ^ 1] {
                    at = at.saturating_add(bits.run(runs[c])?).min(columns);
                    line.push(at);
                }
                a0 = at as i64;
            }
            Mode::Vertical(by) => {
                let at = (b(0) as i64 + by).clamp(a0.max(0), columns as i64);
                line.push(at as usize);
                a0 = at;
                colour ^= 1;
            }
        }
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two Group 4 lines by hand: black over pixels 2..5 of 8 (horizontal
    /// mode, 2 white and 3 black, then the rest white), and the same again
    /// (three vertical codes).
    #[test]
    fn group_4_lines_written_by_hand() {
        // 001 0111 10 1 | 1 1 1
        let data = [0b0010_1111, 0b0111_1000];
        let (px, _) = decode(
            &data,
            &FaxParams {
                scheme: Scheme::Group4,
                columns: 8,
                rows: 2,
                byte_align: false,
            },
        );
        let line = [0, 0, 1, 1, 1, 0, 0, 0];
        assert_eq!(px, [line, line].concat());
    }

    /// The line above coded in one dimension (2 white, 3 black, 3 white),
    /// after an end-of-line: twice as Group 3, then with a two-dimensional
    /// repeat as mixed.
    #[test]
    fn group_3_lines_written_by_hand() {
        const EOL: &str = "000000000001";
        let flat = "0111101000";
        let rows = [
            (Scheme::Group3, [EOL, flat, EOL, flat].concat()),
            (
                Scheme::Group3Mixed,
                [EOL, "1", flat, EOL, "0", "111"].concat(),
            ),
        ];
        for (scheme, bits) in rows {
            let data: Vec<u8> = bits
                .as_bytes()
                .chunks(8)
                .map(|c| (0..8).fold(0, |v, k| v << 1 | u8::from(c.get(k) == Some(&b'1'))))
                .collect();
            let p = FaxParams {
                scheme,
                columns: 8,
                rows: 2,
                byte_align: false,
            };
            let line = [0, 0, 1, 1, 1, 0, 0, 0];
            assert_eq!(decode(&data, &p).0, [line, line].concat(), "{scheme:?}");
        }
    }
}
