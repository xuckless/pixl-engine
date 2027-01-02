//! RC4 and AES (FIPS 197), as PDF's security handler needs them: small and
//! written here, for files whose password the caller states. Table look-ups
//! are not constant in time.

/// `data` under RC4 with `key` (1 to 256 bytes): the same call opens and seals.
pub fn rc4(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut s: [u8; 256] = std::array::from_fn(|i| i as u8);
    let mut j = 0u8;
    for i in 0..256 {
        j = j.wrapping_add(s[i]).wrapping_add(key[i % key.len()]);
        s.swap(i, usize::from(j));
    }
    let (mut i, mut j) = (0u8, 0u8);
    data.iter()
        .map(|&b| {
            i = i.wrapping_add(1);
            j = j.wrapping_add(s[usize::from(i)]);
            s.swap(usize::from(i), usize::from(j));
            b ^ s[usize::from(s[usize::from(i)].wrapping_add(s[usize::from(j)]))]
        })
        .collect()
}

/// The product in GF(2^8) modulo `x^8 + x^4 + x^3 + x + 1`.
const fn times(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0;
    while b != 0 {
        if b & 1 != 0 {
            p ^= a;
        }
        a = (a << 1) ^ if a & 0x80 != 0 { 0x1b } else { 0 };
        b >>= 1;
    }
    p
}

/// `x * n` for every `n` below 16.
const TIMES: [[u8; 256]; 16] = {
    let mut t = [[0; 256]; 16];
    let mut n = 0;
    while n < 16 {
        let mut x = 0;
        while x < 256 {
            t[n][x] = times(x as u8, n as u8);
            x += 1;
        }
        n += 1;
    }
    t
};

/// The S-box and its inverse, from their definition (FIPS 197 §5.1.1): the
/// inverse in the field (0 for 0), then the affine map.
const BOXES: [[u8; 256]; 2] = {
    // 3 generates the field's non-zero elements.
    let mut power = [0u8; 255];
    let mut log = [0usize; 256];
    let mut v = 1u8;
    let mut i = 0;
    while i < 255 {
        power[i] = v;
        log[v as usize] = i;
        v = times(v, 3);
        i += 1;
    }
    let mut boxes = [[0u8; 256]; 2];
    let mut x = 0;
    while x < 256 {
        let b = if x == 0 {
            0
        } else {
            power[(255 - log[x]) % 255]
        };
        let s = b
            ^ b.rotate_left(1)
            ^ b.rotate_left(2)
            ^ b.rotate_left(3)
            ^ b.rotate_left(4)
            ^ 0x63;
        boxes[0][x] = s;
        boxes[1][s as usize] = x as u8;
        x += 1;
    }
    boxes
};

/// MixColumns' first row, and its inverse's.
const MIX: [u8; 4] = [2, 3, 1, 1];
const UNMIX: [u8; 4] = [14, 11, 13, 9];

fn add(s: &mut [u8; 16], k: &[u8; 16]) {
    s.iter_mut().zip(k).for_each(|(a, b)| *a ^= b);
}

/// SubBytes and ShiftRows (`turn` 1, the S-box), or their inverses (`turn` 3,
/// its inverse): the two commute.
fn substitute(s: &[u8; 16], table: &[u8; 256], turn: usize) -> [u8; 16] {
    // Byte `i` is row `i % 4` of column `i / 4`.
    std::array::from_fn(|i| {
        let (row, column) = (i % 4, i / 4);
        table[usize::from(s[row + 4 * ((column + turn * row) % 4)])]
    })
}

/// MixColumns with the circulant matrix whose first row is `row`.
fn mix(s: &[u8; 16], row: [u8; 4]) -> [u8; 16] {
    std::array::from_fn(|i| {
        let (r, column) = (i % 4, i / 4);
        (0..4).fold(0, |a, k| {
            a ^ TIMES[usize::from(row[(k + 4 - r) % 4])][usize::from(s[4 * column + k])]
        })
    })
}

/// AES with its round keys expanded.
pub struct Aes(Vec<[u8; 16]>);

impl Aes {
    /// A key of 16 bytes (AES-128) or 32 (AES-256).
    pub fn new(key: &[u8]) -> Aes {
        let nk = key.len() / 4;
        let mut words: Vec<[u8; 4]> = key.as_chunks::<4>().0.to_vec();
        let mut round = 1u8;
        for i in nk..4 * (nk + 7) {
            let mut w = words[i - 1];
            if i % nk == 0 {
                w.rotate_left(1);
                w = w.map(|b| BOXES[0][usize::from(b)]);
                w[0] ^= round;
                round = times(round, 2);
            } else if nk > 6 && i % nk == 4 {
                w = w.map(|b| BOXES[0][usize::from(b)]);
            }
            let before = words[i - nk];
            words.push(std::array::from_fn(|k| w[k] ^ before[k]));
        }
        Aes(words
            .as_chunks::<4>()
            .0
            .iter()
            .map(|four| std::array::from_fn(|i| four[i / 4][i % 4]))
            .collect())
    }

    fn seal_block(&self, mut s: [u8; 16]) -> [u8; 16] {
        let last = self.0.len() - 1;
        add(&mut s, &self.0[0]);
        for key in &self.0[1..last] {
            s = mix(&substitute(&s, &BOXES[0], 1), MIX);
            add(&mut s, key);
        }
        s = substitute(&s, &BOXES[0], 1);
        add(&mut s, &self.0[last]);
        s
    }

    fn open_block(&self, mut s: [u8; 16]) -> [u8; 16] {
        let last = self.0.len() - 1;
        add(&mut s, &self.0[last]);
        for key in self.0[1..last].iter().rev() {
            s = substitute(&s, &BOXES[1], 3);
            add(&mut s, key);
            s = mix(&s, UNMIX);
        }
        s = substitute(&s, &BOXES[1], 3);
        add(&mut s, &self.0[0]);
        s
    }

    /// CBC with no padding: the whole blocks of `data`.
    pub fn seal(&self, iv: [u8; 16], data: &[u8]) -> Vec<u8> {
        let mut chain = iv;
        let mut out = Vec::with_capacity(data.len());
        for block in data.as_chunks::<16>().0 {
            let mut s = *block;
            add(&mut s, &chain);
            chain = self.seal_block(s);
            out.extend_from_slice(&chain);
        }
        out
    }

    /// The inverse of [`Aes::seal`].
    pub fn open(&self, iv: [u8; 16], data: &[u8]) -> Vec<u8> {
        let mut chain = iv;
        let mut out = Vec::with_capacity(data.len());
        for block in data.as_chunks::<16>().0 {
            let mut s = self.open_block(*block);
            add(&mut s, &chain);
            chain = *block;
            out.extend_from_slice(&s);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn rc4_gives_its_published_vectors() {
        for (key, plain, sealed) in [
            ("Key", "Plaintext", "bbf316e8d940af0ad3"),
            ("Wiki", "pedia", "1021bf0420"),
            ("Secret", "Attack at dawn", "45a01f645fc35b383552544b9bf5"),
        ] {
            assert_eq!(rc4(key.as_bytes(), plain.as_bytes()), hex(sealed), "{key}");
        }
    }

    /// FIPS 197 appendices B, C.1 and C.3.
    #[test]
    fn aes_blocks_are_the_standard_ones() {
        let counting = "000102030405060708090a0b0c0d0e0f";
        for (key, plain, sealed) in [
            (
                "2b7e151628aed2a6abf7158809cf4f3c",
                "3243f6a8885a308d313198a2e0370734",
                "3925841d02dc09fbdc118597196a0b32",
            ),
            (
                counting,
                "00112233445566778899aabbccddeeff",
                "69c4e0d86a7b0430d8cdb78070b4c55a",
            ),
            (
                "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
                "00112233445566778899aabbccddeeff",
                "8ea2b7ca516745bfeafc49904b496089",
            ),
        ] {
            let aes = Aes::new(&hex(key));
            let (plain, sealed) = (hex(plain), hex(sealed));
            assert_eq!(aes.seal([0; 16], &plain), sealed, "{key}");
            assert_eq!(aes.open([0; 16], &sealed), plain, "{key}");
        }
    }

    /// NIST SP 800-38A F.2.1, its first two blocks.
    #[test]
    fn aes_chains_its_blocks() {
        let aes = Aes::new(&hex("2b7e151628aed2a6abf7158809cf4f3c"));
        let iv = std::array::from_fn(|i| i as u8);
        let plain = hex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51");
        let sealed = hex("7649abac8119b246cee98e9b12e9197d5086cb9b507219ee95db113a917678b2");
        assert_eq!(aes.seal(iv, &plain), sealed);
        assert_eq!(aes.open(iv, &sealed), plain);
    }
}
