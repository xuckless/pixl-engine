//! The MQ arithmetic decoder JBIG2 (T.88 Annex E) and JPEG 2000 (T.800
//! Annex C) share.

/// By state: the estimate, the next state after a likely and an unlikely
/// symbol, and whether the likely symbol flips.
const STATES: [(u32, u8, u8, u8); 47] = [
    (0x5601, 1, 1, 1),
    (0x3401, 2, 6, 0),
    (0x1801, 3, 9, 0),
    (0x0AC1, 4, 12, 0),
    (0x0521, 5, 29, 0),
    (0x0221, 38, 33, 0),
    (0x5601, 7, 6, 1),
    (0x5401, 8, 14, 0),
    (0x4801, 9, 14, 0),
    (0x3801, 10, 14, 0),
    (0x3001, 11, 17, 0),
    (0x2401, 12, 18, 0),
    (0x1C01, 13, 20, 0),
    (0x1601, 29, 21, 0),
    (0x5601, 15, 14, 1),
    (0x5401, 16, 14, 0),
    (0x5101, 17, 15, 0),
    (0x4801, 18, 16, 0),
    (0x3801, 19, 17, 0),
    (0x3401, 20, 18, 0),
    (0x3001, 21, 19, 0),
    (0x2801, 22, 19, 0),
    (0x2401, 23, 20, 0),
    (0x2201, 24, 21, 0),
    (0x1C01, 25, 22, 0),
    (0x1801, 26, 23, 0),
    (0x1601, 27, 24, 0),
    (0x1401, 28, 25, 0),
    (0x1201, 29, 26, 0),
    (0x1101, 30, 27, 0),
    (0x0AC1, 31, 28, 0),
    (0x09C1, 32, 29, 0),
    (0x08A1, 33, 30, 0),
    (0x0521, 34, 31, 0),
    (0x0441, 35, 32, 0),
    (0x02A1, 36, 33, 0),
    (0x0221, 37, 34, 0),
    (0x0141, 38, 35, 0),
    (0x0111, 39, 36, 0),
    (0x0085, 40, 37, 0),
    (0x0049, 41, 38, 0),
    (0x0025, 42, 39, 0),
    (0x0015, 43, 40, 0),
    (0x0009, 44, 41, 0),
    (0x0005, 45, 42, 0),
    (0x0001, 45, 43, 0),
    (0x5601, 46, 46, 0),
];

/// One context: its state and its likely symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Context {
    state: u8,
    likely: u8,
}

impl Context {
    pub const START: Context = Context::at(0);

    /// A context starting in `state`, below 47.
    pub const fn at(state: u8) -> Context {
        Context { state, likely: 0 }
    }
}

/// A decoder over `data`; past its end it reads ones, as the standards say.
#[derive(Debug, Clone)]
pub struct Mq<'a> {
    data: &'a [u8],
    at: usize,
    a: u32,
    c: u32,
    left: u32,
}

impl<'a> Mq<'a> {
    pub fn new(data: &'a [u8]) -> Mq<'a> {
        let mut mq = Mq {
            data,
            at: 0,
            a: 0x8000,
            c: 0,
            left: 0,
        };
        mq.c = mq.byte(0) << 16;
        mq.fill();
        mq.c <<= 7;
        mq.left -= 7;
        mq
    }

    fn byte(&self, k: usize) -> u32 {
        self.data.get(self.at + k).map_or(0xFF, |b| u32::from(*b))
    }

    fn fill(&mut self) {
        if self.byte(0) == 0xFF {
            let next = self.byte(1);
            if next > 0x8F {
                self.c += 0xFF00;
                self.left = 8;
            } else {
                self.at += 1;
                self.c += next << 9;
                self.left = 7;
            }
        } else {
            self.at += 1;
            self.c += self.byte(0) << 8;
            self.left = 8;
        }
    }

    pub fn bit(&mut self, cx: &mut Context) -> u8 {
        let (qe, next, fall, flip) = STATES[usize::from(cx.state)];
        self.a -= qe;
        let under = (self.c >> 16) < qe;
        if !under {
            self.c -= qe << 16;
            if self.a & 0x8000 != 0 {
                return cx.likely;
            }
        }
        // The smaller part is the unlikely symbol's, whichever side it is on.
        let likely = (self.a < qe) == under;
        if under {
            self.a = qe;
        }
        let d = if likely {
            cx.state = next;
            cx.likely
        } else {
            let d = 1 - cx.likely;
            cx.likely ^= flip;
            cx.state = fall;
            d
        };
        while self.a & 0x8000 == 0 {
            if self.left == 0 {
                self.fill();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.left -= 1;
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ITU-T T.88 Annex H.2: 30 coded bytes make 256 decisions in one context.
    #[test]
    fn the_standards_test_sequence() {
        const CODED: [u8; 30] = [
            0x84, 0xC7, 0x3B, 0xFC, 0xE1, 0xA1, 0x43, 0x04, 0x02, 0x20, 0x00, 0x00, 0x41, 0x0D,
            0xBB, 0x86, 0xF4, 0x31, 0x7F, 0xFF, 0x88, 0xFF, 0x37, 0x47, 0x1A, 0xDB, 0x6A, 0xDF,
            0xFF, 0xAC,
        ];
        const PLAIN: [u8; 32] = [
            0x00, 0x02, 0x00, 0x51, 0x00, 0x00, 0x00, 0xC0, 0x03, 0x52, 0x87, 0x2A, 0xAA, 0xAA,
            0xAA, 0xAA, 0x82, 0xC0, 0x20, 0x00, 0xFC, 0xD7, 0x9E, 0xF6, 0xBF, 0x7F, 0xED, 0x90,
            0x4F, 0x46, 0xA3, 0xBF,
        ];
        let (mut mq, mut cx) = (Mq::new(&CODED), Context::START);
        let got: [u8; 32] =
            std::array::from_fn(|_| (0..8).fold(0, |v, _| v << 1 | mq.bit(&mut cx)));
        assert_eq!(got, PLAIN);
    }
}
