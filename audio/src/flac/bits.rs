//! Bits, most significant first, and the two checksums over them.

use super::format_error;
use crate::AudioError;

const fn crc_table(polynomial: u16, width: u32) -> [u16; 256] {
    let mut table = [0u16; 256];
    let top = 1u16 << (width - 1);
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << (width - 8);
        let mut k = 0;
        while k < 8 {
            c = if c & top != 0 {
                (c << 1) ^ polynomial
            } else {
                c << 1
            };
            k += 1;
        }
        table[i] = if width == 8 { c & 0xff } else { c };
        i += 1;
    }
    table
}

const CRC8: [u16; 256] = crc_table(0x07, 8);
const CRC16: [u16; 256] = crc_table(0x8005, 16);

/// The frame header's checksum.
pub(super) fn crc8(bytes: &[u8]) -> u8 {
    bytes
        .iter()
        .fold(0u16, |c, b| CRC8[usize::from(c as u8 ^ b)]) as u8
}

/// The whole frame's.
pub(super) fn crc16(bytes: &[u8]) -> u16 {
    bytes.iter().fold(0u16, |c, b| {
        (c << 8) ^ CRC16[usize::from((c >> 8) as u8 ^ b)]
    })
}

/// Reads from `bytes`; past their end is an error, never a panic.
pub(super) struct BitReader<'a> {
    bytes: &'a [u8],
    /// Bits read.
    at: usize,
}

impl<'a> BitReader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> BitReader<'a> {
        BitReader { bytes, at: 0 }
    }

    /// Whole bytes read, a started one counted.
    pub(super) fn byte(&self) -> usize {
        self.at.div_ceil(8)
    }

    /// `n` bits, at most 57.
    pub(super) fn bits(&mut self, n: u32) -> Result<u64, AudioError> {
        if n == 0 {
            return Ok(0);
        }
        let first = self.at / 8;
        let skipped = (self.at % 8) as u32;
        let need = (skipped + n).div_ceil(8) as usize;
        let Some(run) = self.bytes.get(first..first + need) else {
            return Err(format_error("the file ends inside a block"));
        };
        let word = run.iter().fold(0u64, |w, b| (w << 8) | u64::from(*b));
        self.at += n as usize;
        let left = need as u32 * 8 - skipped - n;
        Ok((word >> left) & (u64::MAX >> (64 - n)))
    }

    /// `n` bits as two's complement, at most 57.
    pub(super) fn signed(&mut self, n: u32) -> Result<i64, AudioError> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.bits(n)?;
        Ok(((v << (64 - n)) as i64) >> (64 - n))
    }

    /// The zeros before the next one, which is read too.
    pub(super) fn unary(&mut self) -> Result<u64, AudioError> {
        let mut zeros = 0u64;
        loop {
            let Some(b) = self.bytes.get(self.at / 8) else {
                return Err(format_error("the file ends inside a block"));
            };
            let skipped = (self.at % 8) as u32;
            let rest = b << skipped;
            if rest != 0 {
                let n = rest.leading_zeros();
                self.at += n as usize + 1;
                return Ok(zeros + u64::from(n));
            }
            zeros += u64::from(8 - skipped);
            self.at += 8 - skipped as usize;
        }
    }

    pub(super) fn align(&mut self) {
        self.at = self.byte() * 8;
    }
}

#[derive(Default)]
pub(super) struct BitWriter {
    pub(super) bytes: Vec<u8>,
    /// Bits not yet a byte, in the low `held`.
    word: u64,
    held: u32,
}

impl BitWriter {
    /// The low `n` bits of `v`, at most 56.
    pub(super) fn bits(&mut self, v: u64, n: u32) {
        if n == 0 {
            return;
        }
        self.word = (self.word << n) | (v & (u64::MAX >> (64 - n)));
        self.held += n;
        while self.held >= 8 {
            self.held -= 8;
            self.bytes.push((self.word >> self.held) as u8);
        }
    }

    pub(super) fn signed(&mut self, v: i64, n: u32) {
        self.bits(v as u64, n);
    }

    pub(super) fn unary(&mut self, zeros: u64) {
        let mut left = zeros;
        while left >= 32 {
            self.bits(0, 32);
            left -= 32;
        }
        self.bits(1, left as u32 + 1);
    }

    pub(super) fn align(&mut self) {
        if self.held > 0 {
            self.bits(0, 8 - self.held);
        }
    }
}
