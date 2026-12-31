//! Stream filters (ISO 32000-1 §7.4): Flate, LZW, ASCII85, ASCIIHex and
//! RunLength, with the PNG and TIFF predictors. Image filters (DCT, JPX,
//! CCITT, JBIG2) are not decoded here: they are returned to the caller as the
//! stage the data stopped at. Output is capped before it is allocated.

use std::io::Read;

use super::object::{Dict, Object};
use crate::error::PixlError;

/// The most bytes one decoded stream may make.
pub const MAX_DECODED: usize = 256 * 1024 * 1024;

/// A filter this module does not decode (an image codec or an unknown name).
#[derive(Debug, Clone, PartialEq)]
pub struct StoppedAt {
    /// The filter's canonical name (`DCTDecode`, `JPXDecode`, …).
    pub filter: String,
    pub params: Dict,
}

/// What decoding a filter chain made.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    pub data: Vec<u8>,
    /// Set when the chain reached a filter this module does not decode; `data`
    /// is what that filter must read.
    pub stopped_at: Option<StoppedAt>,
}

fn bad(msg: impl Into<String>) -> PixlError {
    PixlError::invalid("source", format!("PDF stream: {}", msg.into()))
}

/// The canonical filter name (abbreviations of inline images included).
fn canonical(name: &str) -> &str {
    match name {
        "Fl" => "FlateDecode",
        "LZW" => "LZWDecode",
        "A85" => "ASCII85Decode",
        "AHx" => "ASCIIHexDecode",
        "RL" => "RunLengthDecode",
        "DCT" => "DCTDecode",
        "CCF" => "CCITTFaxDecode",
        other => other,
    }
}

/// Run `filters` (name, parameters) over `raw`.
pub fn decode(raw: &[u8], filters: &[(String, Dict)]) -> Result<Decoded, PixlError> {
    let mut data = raw.to_vec();
    for (i, (name, params)) in filters.iter().enumerate() {
        let name = canonical(name);
        data = match name {
            "FlateDecode" => predict(inflate(&data)?, params)?,
            "LZWDecode" => {
                let early = params.get("EarlyChange").and_then(Object::int).unwrap_or(1) != 0;
                predict(lzw(&data, early)?, params)?
            }
            "ASCII85Decode" => ascii85(&data)?,
            "ASCIIHexDecode" => ascii_hex(&data),
            "RunLengthDecode" => run_length(&data)?,
            "Crypt" => data,
            _ => {
                let _ = i;
                return Ok(Decoded {
                    data,
                    stopped_at: Some(StoppedAt {
                        filter: name.to_string(),
                        params: params.clone(),
                    }),
                });
            }
        };
    }
    Ok(Decoded {
        data,
        stopped_at: None,
    })
}

fn inflate(data: &[u8]) -> Result<Vec<u8>, PixlError> {
    let mut out = Vec::new();
    let mut d = flate2::read::ZlibDecoder::new(data).take(MAX_DECODED as u64 + 1);
    // A truncated or checksum-damaged stream keeps what was read (viewers do).
    let _ = d.read_to_end(&mut out);
    if out.len() > MAX_DECODED {
        return Err(bad(format!("decodes to more than {MAX_DECODED} bytes")));
    }
    if out.is_empty() && !data.is_empty() {
        // Some writers omit the zlib header: try raw deflate.
        let mut d = flate2::read::DeflateDecoder::new(data).take(MAX_DECODED as u64 + 1);
        let _ = d.read_to_end(&mut out);
        if out.len() > MAX_DECODED {
            return Err(bad(format!("decodes to more than {MAX_DECODED} bytes")));
        }
        if out.is_empty() {
            return Err(bad("FlateDecode data is not a deflate stream"));
        }
    }
    Ok(out)
}

fn lzw(data: &[u8], early: bool) -> Result<Vec<u8>, PixlError> {
    let mut dec = if early {
        weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
    } else {
        weezl::decode::Decoder::new(weezl::BitOrder::Msb, 8)
    };
    let mut out = Vec::new();
    let mut input = data;
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let r = dec.decode_bytes(input, &mut buf);
        out.extend_from_slice(&buf[..r.consumed_out]);
        if out.len() > MAX_DECODED {
            return Err(bad(format!("decodes to more than {MAX_DECODED} bytes")));
        }
        input = &input[r.consumed_in..];
        match r.status {
            Ok(weezl::LzwStatus::Ok) => {
                if r.consumed_in == 0 && r.consumed_out == 0 {
                    break;
                }
            }
            Ok(weezl::LzwStatus::NoProgress) | Ok(weezl::LzwStatus::Done) | Err(_) => break,
        }
    }
    Ok(out)
}

pub(super) fn ascii_hex(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut hi: Option<u8> = None;
    for &b in data {
        let v = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            b'>' => break,
            _ => continue,
        };
        match hi.take() {
            Some(h) => out.push(h << 4 | v),
            None => hi = Some(v),
        }
    }
    if let Some(h) = hi {
        out.push(h << 4);
    }
    out
}

fn ascii85(data: &[u8]) -> Result<Vec<u8>, PixlError> {
    let mut out = Vec::new();
    let mut group = [0u32; 5];
    let mut n = 0usize;
    let flush = |group: &[u32; 5], n: usize, out: &mut Vec<u8>| {
        let mut v: u64 = 0;
        for (i, g) in group.iter().enumerate() {
            let d = if i < n { u64::from(*g) } else { 84 };
            v = v * 85 + d;
        }
        let bytes = (v as u32).to_be_bytes();
        out.extend_from_slice(&bytes[..n - 1]);
    };
    let mut iter = data.iter().copied().peekable();
    if iter.peek() == Some(&b'<') {
        // An optional `<~` prefix.
        let mut probe = data.iter();
        if probe.next() == Some(&b'<') && probe.next() == Some(&b'~') {
            iter.next();
            iter.next();
        }
    }
    for b in iter {
        match b {
            b'~' => break,
            b'z' if n == 0 => out.extend_from_slice(&[0, 0, 0, 0]),
            b'!'..=b'u' => {
                group[n] = u32::from(b - b'!');
                n += 1;
                if n == 5 {
                    flush(&group, 5, &mut out);
                    n = 0;
                }
            }
            b if super::object::is_space(b) => {}
            _ => return Err(bad("ASCII85Decode has a byte outside its alphabet")),
        }
        if out.len() > MAX_DECODED {
            return Err(bad("decodes to more than the cap"));
        }
    }
    if n > 1 {
        flush(&group, n, &mut out);
    }
    Ok(out)
}

fn run_length(data: &[u8]) -> Result<Vec<u8>, PixlError> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let l = data[i];
        i += 1;
        match l {
            128 => break,
            0..=127 => {
                let n = usize::from(l) + 1;
                let end = (i + n).min(data.len());
                out.extend_from_slice(&data[i..end]);
                i = end;
            }
            _ => {
                let n = 257 - usize::from(l);
                if let Some(&b) = data.get(i) {
                    out.extend(std::iter::repeat_n(b, n));
                }
                i += 1;
            }
        }
        if out.len() > MAX_DECODED {
            return Err(bad("decodes to more than the cap"));
        }
    }
    Ok(out)
}

/// Undo the PNG (10..=15) or TIFF (2) predictor named in `params`.
fn predict(data: Vec<u8>, params: &Dict) -> Result<Vec<u8>, PixlError> {
    let predictor = params.get("Predictor").and_then(Object::int).unwrap_or(1);
    if predictor <= 1 {
        return Ok(data);
    }
    let get = |k: &str, d: i64| params.get(k).and_then(Object::int).unwrap_or(d);
    let (colors, bpc, columns) = (
        get("Colors", 1),
        get("BitsPerComponent", 8),
        get("Columns", 1),
    );
    if !(1..=32).contains(&colors)
        || ![1, 2, 4, 8, 16].contains(&bpc)
        || !(1..=1 << 24).contains(&columns)
    {
        return Err(bad(
            "a predictor states Colors, BitsPerComponent or Columns outside what is read",
        ));
    }
    let bits_per_pixel = (colors * bpc) as usize;
    let bpp = bits_per_pixel.div_ceil(8);
    let row = (columns as usize * bits_per_pixel).div_ceil(8);
    match predictor {
        2 => {
            if bpc != 8 {
                return Err(bad("the TIFF predictor is read for 8-bit components only"));
            }
            let mut out = data;
            for line in out.chunks_mut(row) {
                for i in bpp..line.len() {
                    line[i] = line[i].wrapping_add(line[i - bpp]);
                }
            }
            Ok(out)
        }
        10..=15 => {
            let stride = row + 1;
            let rows = data.len().div_ceil(stride);
            // The stated row, not the data, sizes these buffers.
            if rows.max(1).saturating_mul(row) > MAX_DECODED {
                return Err(bad(format!(
                    "a predictor's Columns, Colors and BitsPerComponent make more than {MAX_DECODED} bytes"
                )));
            }
            let mut out = vec![0u8; rows * row];
            let mut prev = vec![0u8; row];
            let mut cur = vec![0u8; row];
            for (r, chunk) in data.chunks(stride).enumerate() {
                let (tag, body) = chunk
                    .split_first()
                    .ok_or_else(|| bad("an empty predictor row"))?;
                cur.iter_mut().for_each(|b| *b = 0);
                let n = body.len().min(row);
                cur[..n].copy_from_slice(&body[..n]);
                for i in 0..row {
                    let a = if i >= bpp { cur[i - bpp] } else { 0 };
                    let b = prev[i];
                    let c = if i >= bpp { prev[i - bpp] } else { 0 };
                    cur[i] = cur[i].wrapping_add(match tag {
                        0 => 0,
                        1 => a,
                        2 => b,
                        3 => ((u16::from(a) + u16::from(b)) / 2) as u8,
                        4 => paeth(a, b, c),
                        _ => return Err(bad(format!("a PNG predictor row states filter {tag}"))),
                    });
                }
                out[r * row..(r + 1) * row].copy_from_slice(&cur);
                std::mem::swap(&mut prev, &mut cur);
            }
            Ok(out)
        }
        other => Err(bad(format!("predictor {other} is not read"))),
    }
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (i16::from(a), i16::from(b), i16::from(c));
    let p = ia + ib - ic;
    let (pa, pb, pc) = ((p - ia).abs(), (p - ib).abs(), (p - ic).abs());
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn predictor(predictor: i64, columns: i64, colors: i64, bits: i64) -> Dict {
        let pairs = [
            ("Predictor", predictor),
            ("Columns", columns),
            ("Colors", colors),
            ("BitsPerComponent", bits),
        ];
        Dict(
            pairs
                .into_iter()
                .map(|(k, v)| (k.to_string(), Object::Int(v)))
                .collect(),
        )
    }

    /// The LZW example is ISO 32000-1 §7.4.4.2's.
    #[test]
    fn each_filter_on_a_known_string() -> Result<(), PixlError> {
        let rows: [(&str, &[u8], &[u8]); 4] = [
            (
                "LZWDecode",
                &[0x80, 0x0B, 0x60, 0x50, 0x22, 0x0C, 0x0C, 0x85, 0x01],
                b"-----A---B",
            ),
            ("ASCII85Decode", b"<~9jqo^z~>", b"Man \0\0\0\0"),
            ("ASCIIHexDecode", b"48 656c 6C6F>", b"Hello"),
            (
                "RunLengthDecode",
                &[2, b'a', b'b', b'c', 254, b'z', 128],
                b"abczzz",
            ),
        ];
        for (name, input, want) in rows {
            let got = decode(input, &[(name.to_string(), Dict::default())])?;
            assert_eq!(got.data, want, "{name}");
        }
        Ok(())
    }

    #[test]
    fn each_predictor_by_hand() -> Result<(), PixlError> {
        // PNG's None, Sub, Up, Average and Paeth, a row each.
        let rows = vec![
            0, 10, 20, 30, 1, 5, 5, 5, 2, 1, 1, 1, 3, 4, 4, 4, 4, 2, 2, 2,
        ];
        assert_eq!(
            predict(rows, &predictor(12, 3, 1, 8))?,
            [10, 20, 30, 5, 10, 15, 6, 11, 16, 7, 13, 18, 9, 15, 20]
        );
        assert_eq!(
            predict(vec![10, 5, 5], &predictor(2, 3, 1, 8))?,
            [10, 15, 20]
        );
        // A row of 1 GiB for one byte of data.
        assert!(predict(vec![0], &predictor(12, 1 << 24, 32, 16)).is_err());
        Ok(())
    }
}
