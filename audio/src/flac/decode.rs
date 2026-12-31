//! Reading FLAC. The bytes are not trusted: every length is checked against
//! what is there, every block against its checksums, and nothing is allocated
//! for more samples than the caller allows.

use std::ops::Range;

use super::bits::{BitReader, crc8, crc16};
use super::{
    DEPTHS, RATES, SEEKTABLE, STREAMINFO, SeekPoint, Signature, StreamInfo, Tag, VORBIS_COMMENT,
    fixed, format_error,
};
use crate::{AudioError, Pcm};

/// The most blocks one seek may find a sound header for and then refuse. Each
/// costs up to a whole block's decoding; a stream's own bytes make one about
/// never, and a file made of them would take minutes.
const MAX_SEEK_FAILURES: u32 = 16;

/// A FLAC file open for reading, at a frame.
pub struct Reader<'a> {
    bytes: &'a [u8],
    info: StreamInfo,
    tags: Vec<Tag>,
    seek_points: Vec<SeekPoint>,
    /// Where the first block starts.
    first: usize,
    /// Where the next block starts, and the frame that block starts with.
    next: usize,
    /// The block read last, and the part of it not handed out.
    block: Block,
    left: Range<usize>,
}

/// One block, decoded.
#[derive(Default)]
struct Block {
    /// The frame it starts with.
    start: u64,
    /// Channel after channel.
    channels: Vec<Vec<i64>>,
    /// Bytes it takes in the file.
    length: usize,
}

impl Block {
    fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }
}

/// Little-endian, from a Vorbis comment.
fn le32(b: &[u8], at: &mut usize) -> Result<usize, AudioError> {
    let run = b
        .get(*at..)
        .and_then(<[u8]>::first_chunk)
        .ok_or_else(|| format_error("the comments end early"))?;
    *at += 4;
    Ok(u32::from_le_bytes(*run) as usize)
}

fn text(b: &[u8], at: &mut usize) -> Result<String, AudioError> {
    let n = le32(b, at)?;
    let run = at
        .checked_add(n)
        .and_then(|end| b.get(*at..end))
        .ok_or_else(|| format_error("a comment runs past its block"))?;
    *at += n;
    String::from_utf8(run.to_vec()).map_err(|_| format_error("a comment is not UTF-8"))
}

fn read_tags(b: &[u8]) -> Result<Vec<Tag>, AudioError> {
    let mut at = 0;
    text(b, &mut at)?;
    let count = le32(b, &mut at)?;
    let mut tags = Vec::new();
    for _ in 0..count {
        let line = text(b, &mut at)?;
        let (name, value) = line
            .split_once('=')
            .ok_or_else(|| format_error("a comment has no name"))?;
        tags.push((name.to_string(), value.to_string()));
    }
    Ok(tags)
}

fn read_info(b: &[u8]) -> Result<StreamInfo, AudioError> {
    if b.len() != 34 {
        return Err(format_error("the stream information is not 34 bytes"));
    }
    let mut r = BitReader::new(b);
    let (min_block, max_block) = (r.bits(16)? as u16, r.bits(16)? as u16);
    r.bits(48)?;
    let rate = r.bits(20)? as u32;
    let channels = r.bits(3)? as u8 + 1;
    let bits = r.bits(5)? as u8 + 1;
    let frames = r.bits(36)?;
    let mut md5 = [0u8; 16];
    md5.copy_from_slice(&b[18..34]);
    if rate == 0 {
        return Err(format_error("the rate is 0"));
    }
    if bits < 4 {
        return Err(format_error(format!(
            "{bits} bits a sample; FLAC holds 4 to 32"
        )));
    }
    if min_block < 16 || max_block < min_block {
        return Err(format_error(format!(
            "blocks of {min_block} to {max_block} frames"
        )));
    }
    Ok(StreamInfo {
        min_block,
        max_block,
        rate,
        channels,
        bits,
        frames: (frames > 0).then_some(frames),
        md5,
    })
}

impl<'a> Reader<'a> {
    /// Read the file's metadata; the first frame is next. No sample is
    /// decoded.
    pub fn new(bytes: &'a [u8]) -> Result<Reader<'a>, AudioError> {
        if !bytes.starts_with(b"fLaC") {
            return Err(format_error("it does not start with fLaC"));
        }
        let mut at = 4;
        let (mut info, mut tags, mut seek_points) = (None, Vec::new(), Vec::new());
        loop {
            let head: &[u8; 4] = bytes
                .get(at..)
                .and_then(<[u8]>::first_chunk)
                .ok_or_else(|| format_error("the metadata ends early"))?;
            let length = u32::from_be_bytes([0, head[1], head[2], head[3]]) as usize;
            let body = bytes
                .get(at + 4..at + 4 + length)
                .ok_or_else(|| format_error("a metadata block runs past the file"))?;
            let kind = head[0] & 0x7f;
            if (at == 4) != (kind == STREAMINFO) {
                return Err(format_error(
                    "the stream information must come first, and once",
                ));
            }
            match kind {
                STREAMINFO => info = Some(read_info(body)?),
                VORBIS_COMMENT => tags = read_tags(body)?,
                SEEKTABLE => {
                    seek_points = body
                        .as_chunks::<18>()
                        .0
                        .iter()
                        .map(|p| {
                            let (words, _) = p.as_chunks::<8>();
                            SeekPoint {
                                frame: u64::from_be_bytes(words[0]),
                                offset: u64::from_be_bytes(words[1]),
                            }
                        })
                        // All ones is a place kept free.
                        .filter(|p| p.frame != u64::MAX)
                        .collect();
                }
                127 => return Err(format_error("a metadata block of the forbidden kind 127")),
                // Pictures, cue sheets, padding and what applications keep:
                // not sound.
                _ => {}
            }
            at += 4 + length;
            if head[0] & 0x80 != 0 {
                break;
            }
        }
        let info = info.ok_or_else(|| format_error("there is no stream information"))?;
        Ok(Reader {
            bytes,
            info,
            tags,
            seek_points,
            first: at,
            next: at,
            block: Block::default(),
            left: 0..0,
        })
    }

    pub fn info(&self) -> &StreamInfo {
        &self.info
    }

    pub fn tags(&self) -> &[Tag] {
        &self.tags
    }

    /// Make `frame` the next one read. By the file's seek table where it has
    /// one, else by halving the file. Past the last frame is refused by
    /// `frame`.
    pub fn seek(&mut self, frame: u64) -> Result<(), AudioError> {
        let past = || AudioError::invalid("frame", format!("the file ends before frame {frame}"));
        if self.info.frames.is_some_and(|n| frame >= n) {
            return Err(past());
        }
        // Blocks at bytes low.. start at or before the frame.
        let mut low = self
            .seek_points
            .iter()
            .filter(|p| p.frame <= frame)
            .filter_map(|p| usize::try_from(p.offset).ok()?.checked_add(self.first))
            .filter(|at| *at < self.bytes.len())
            .max()
            .unwrap_or(self.first);
        // A table that lies is not used.
        if !self
            .decode_block(low, &mut false)
            .is_ok_and(|b| b.start <= frame)
        {
            low = self.first;
        }
        let mut high = self.bytes.len();
        let mut failures = 0;
        // Once the failures are spent, the blocks are read in turn from `low`.
        while high - low > 1 << 16 && failures < MAX_SEEK_FAILURES {
            let middle = low + (high - low) / 2;
            match self.find_block(middle, high, &mut failures) {
                Some((at, block)) if block.start <= frame && at > low => low = at,
                Some(_) | None => high = middle,
            }
        }
        self.next = low;
        loop {
            if self.next >= self.bytes.len() {
                return Err(past());
            }
            self.advance()?;
            let end = self.block.start + self.block.frames() as u64;
            if frame < end {
                let from = frame
                    .checked_sub(self.block.start)
                    .ok_or_else(|| format_error("the blocks are out of order"))?;
                self.left = from as usize..self.block.frames();
                return Ok(());
            }
        }
    }

    /// The first whole block that starts in `from..to`; `None` also once
    /// `failures` is spent.
    fn find_block(&self, from: usize, to: usize, failures: &mut u32) -> Option<(usize, Block)> {
        for at in from..to {
            if self.bytes[at] != 0xff || self.bytes.get(at + 1).is_none_or(|b| b & 0xfe != 0xf8) {
                continue;
            }
            let mut headed = false;
            match self.decode_block(at, &mut headed) {
                Ok(block) => return Some((at, block)),
                Err(_) => *failures += u32::from(headed),
            }
            if *failures >= MAX_SEEK_FAILURES {
                break;
            }
        }
        None
    }

    /// Read the next block.
    fn advance(&mut self) -> Result<(), AudioError> {
        self.block = self.decode_block(self.next, &mut false)?;
        self.next += self.block.length;
        self.left = 0..self.block.frames();
        Ok(())
    }

    /// The next frames' samples, interleaved: at most `frames` of them, and
    /// fewer only at the end of the file.
    pub fn read(&mut self, frames: usize) -> Result<Vec<i32>, AudioError> {
        let mut out = Vec::new();
        let mut wanted = frames;
        while wanted > 0 {
            if self.left.is_empty() {
                let done = self.block.start + self.block.frames() as u64;
                let ended = match self.info.frames {
                    Some(n) => done >= n,
                    None => self.next >= self.bytes.len(),
                };
                if ended {
                    break;
                }
                self.advance()?;
                continue;
            }
            let take = self.left.len().min(wanted);
            for i in self.left.start..self.left.start + take {
                // In range: decode_block holds every sample to its depth.
                out.extend(self.block.channels.iter().map(|c| c[i] as i32));
            }
            self.left.start += take;
            wanted -= take;
        }
        Ok(out)
    }

    /// The block at byte `at`, held to both its checksums. `headed` is set
    /// once its header holds, which is before anything is allocated.
    fn decode_block(&self, at: usize, headed: &mut bool) -> Result<Block, AudioError> {
        let bytes = self
            .bytes
            .get(at..)
            .ok_or_else(|| format_error("a block starts past the file"))?;
        let mut r = BitReader::new(bytes);
        if r.bits(15)? != 0b111_1111_1111_1100 {
            return Err(format_error(format!("no block starts at byte {at}")));
        }
        let variable = r.bits(1)? == 1;
        let (size_code, rate_code) = (r.bits(4)? as u32, r.bits(4)? as u32);
        let layout = r.bits(4)? as u32;
        let depth_code = r.bits(3)? as u32;
        if r.bits(1)? != 0 {
            return Err(format_error("a reserved bit is set"));
        }
        let number = coded_number(&mut r)?;
        let frames = match size_code {
            0 => return Err(format_error("a reserved block size")),
            1 => 192,
            2..=5 => 144 << size_code,
            6 => r.bits(8)? as usize + 1,
            7 => r.bits(16)? as usize + 1,
            _ => 1 << size_code,
        };
        let rate = match rate_code {
            0 => self.info.rate,
            12 => r.bits(8)? as u32 * 1000,
            13 => r.bits(16)? as u32,
            14 => r.bits(16)? as u32 * 10,
            code => RATES
                .iter()
                .find(|(c, _)| *c == code)
                .map(|(_, rate)| *rate)
                .ok_or_else(|| format_error("a forbidden rate"))?,
        };
        let bits = match depth_code {
            0 => self.info.bits,
            code => DEPTHS
                .iter()
                .find(|(c, _)| *c == code)
                .map(|(_, bits)| *bits)
                .ok_or_else(|| format_error("a reserved depth"))?,
        };
        let count = match layout {
            0..=7 => layout as usize + 1,
            8..=10 => 2,
            _ => return Err(format_error("a reserved channel layout")),
        };
        let header = r.byte();
        if r.bits(8)? != u64::from(crc8(&bytes[..header])) {
            return Err(format_error(format!(
                "the block at byte {at} has a bad header"
            )));
        }
        if (rate, bits, count)
            != (
                self.info.rate,
                self.info.bits,
                usize::from(self.info.channels),
            )
        {
            return Err(format_error(
                "a block's rate, depth or channels are not the file's",
            ));
        }
        if frames > usize::from(self.info.max_block) {
            return Err(format_error("a block is longer than the file says any is"));
        }
        *headed = true;
        let mut channels = Vec::with_capacity(count);
        for c in 0..count {
            // The channel that holds a difference has one bit more.
            let side = matches!((layout, c), (8, 1) | (9, 0) | (10, 1));
            channels.push(subframe(&mut r, frames, u32::from(bits) + u32::from(side))?);
        }
        r.align();
        let body = r.byte();
        if r.bits(16)? != u64::from(crc16(&bytes[..body])) {
            return Err(format_error(format!("the block at byte {at} is damaged")));
        }
        if let [a, b] = &mut channels[..] {
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = match layout {
                    8 => (*a, *a - *b),
                    9 => (*a + *b, *b),
                    10 => {
                        let middle = (*a << 1) | (*b & 1);
                        ((middle + *b) >> 1, (middle - *b) >> 1)
                    }
                    _ => (*a, *b),
                };
            }
        }
        let limit = 1i64 << (bits - 1);
        if channels
            .iter()
            .flatten()
            .any(|s| !(-limit..limit).contains(s))
        {
            return Err(format_error("a sample is past the depth"));
        }
        let start = if variable {
            number
        } else {
            number * u64::from(self.info.max_block)
        };
        Ok(Block {
            start,
            channels,
            length: body + 2,
        })
    }
}

/// A block's number, written as UTF-8 writes a character but up to 36 bits.
fn coded_number(r: &mut BitReader) -> Result<u64, AudioError> {
    let first = r.bits(8)? as u8;
    let ones = first.leading_ones();
    let more = match ones {
        0 => return Ok(u64::from(first)),
        2..=7 => ones - 1,
        _ => return Err(format_error("a block's number is not one")),
    };
    let mut v = u64::from(first) & (0x7f >> ones);
    for _ in 0..more {
        let b = r.bits(8)?;
        if b & 0xc0 != 0x80 {
            return Err(format_error("a block's number is not one"));
        }
        v = v << 6 | (b & 0x3f);
    }
    Ok(v)
}

/// One channel of a block: `frames` samples of `bits`.
fn subframe(r: &mut BitReader, frames: usize, bits: u32) -> Result<Vec<i64>, AudioError> {
    if r.bits(1)? != 0 {
        return Err(format_error("a channel does not start with 0"));
    }
    let kind = r.bits(6)? as usize;
    let wasted = if r.bits(1)? == 1 { r.unary()? + 1 } else { 0 };
    let bits = u32::try_from(wasted)
        .ok()
        .and_then(|w| bits.checked_sub(w))
        .filter(|b| *b > 0)
        .ok_or_else(|| format_error("a channel wastes every bit"))?;
    let mut s: Vec<i64>;
    match kind {
        0 => s = vec![r.signed(bits)?; frames],
        1 => {
            s = Vec::with_capacity(frames);
            for _ in 0..frames {
                s.push(r.signed(bits)?);
            }
        }
        8..=12 | 32..=63 => {
            let order = if kind < 32 { kind - 8 } else { kind - 31 };
            if order > frames {
                return Err(format_error("a predictor is longer than its block"));
            }
            s = Vec::with_capacity(frames);
            for _ in 0..order {
                s.push(r.signed(bits)?);
            }
            let mut coefficients = [0i64; 32];
            let mut shift = 0;
            if kind >= 32 {
                let precision = r.bits(4)? as u32 + 1;
                if precision == 16 {
                    return Err(format_error("a forbidden coefficient size"));
                }
                shift = r.signed(5)?;
                if shift < 0 {
                    return Err(format_error("a predictor shifts the wrong way"));
                }
                for c in &mut coefficients[..order] {
                    *c = r.signed(precision)?;
                }
            }
            residual(
                r,
                frames,
                order,
                |s, difference| {
                    let i = s.len();
                    let said = if kind < 32 {
                        fixed(order, s, i)
                    } else {
                        let sum: i64 = coefficients[..order]
                            .iter()
                            .zip(s[i - order..].iter().rev())
                            .map(|(c, s)| c * s)
                            .sum();
                        sum >> shift
                    };
                    s.push(said + difference);
                    // Kept to the depth, no product above can overflow.
                    let limit = 1i64 << (bits - 1);
                    if (-limit..limit).contains(&s[i]) {
                        Ok(())
                    } else {
                        Err(format_error("a sample is past the depth"))
                    }
                },
                &mut s,
            )?;
        }
        _ => return Err(format_error("a reserved kind of channel")),
    }
    if wasted > 0 {
        s.iter_mut().for_each(|v| *v <<= wasted);
    }
    Ok(s)
}

/// The differences from the prediction, each given to `next` with the samples
/// before it.
fn residual(
    r: &mut BitReader,
    frames: usize,
    order: usize,
    next: impl Fn(&mut Vec<i64>, i64) -> Result<(), AudioError>,
    s: &mut Vec<i64>,
) -> Result<(), AudioError> {
    let parameter_bits = match r.bits(2)? {
        0 => 4,
        1 => 5,
        _ => return Err(format_error("a reserved coding")),
    };
    let parts = 1usize << r.bits(4)?;
    if !frames.is_multiple_of(parts) || frames / parts < order {
        return Err(format_error("a block does not divide into its parts"));
    }
    for part in 0..parts {
        let count = frames / parts - if part == 0 { order } else { 0 };
        let k = r.bits(parameter_bits)? as u32;
        if k == (1 << parameter_bits) - 1 {
            let raw = r.bits(5)? as u32;
            for _ in 0..count {
                let v = r.signed(raw)?;
                next(s, v)?;
            }
        } else {
            for _ in 0..count {
                let high = r.unary()?;
                let v = (high << k) | r.bits(k)?;
                if high >= 1 << 32 {
                    return Err(format_error("a difference is past 32 bits"));
                }
                next(s, (v >> 1) as i64 ^ -((v & 1) as i64))?;
            }
        }
    }
    Ok(())
}

/// A whole file, or a part of one.
#[derive(Debug, Clone, PartialEq)]
pub struct Decoded {
    pub info: StreamInfo,
    pub tags: Vec<Tag>,
    /// 1.0 is full scale.
    pub pcm: Pcm,
}

/// Decode frames `range` of `bytes` (`None`: every one). More samples than
/// `max_samples` are refused by `max_samples`, before they are made. The
/// whole file is held to its MD5 where it states one; a range cannot be, and
/// one that ends past the sound is refused by `range`.
pub fn decode(
    bytes: &[u8],
    range: Option<Range<u64>>,
    max_samples: u64,
) -> Result<Decoded, AudioError> {
    let mut reader = Reader::new(bytes)?;
    let channels = u64::from(reader.info.channels);
    let most = max_samples / channels;
    let wanted = match &range {
        Some(range) if range.end <= range.start => {
            return Err(AudioError::invalid("range", "must rise"));
        }
        Some(range) => range.end - range.start,
        None => reader.info.frames.unwrap_or(u64::MAX),
    };
    if wanted != u64::MAX && wanted > most {
        return Err(AudioError::invalid(
            "max_samples",
            format!("{wanted} frames of {channels} channels are more"),
        ));
    }
    if let Some(range) = &range {
        reader.seek(range.start)?;
    }
    let scale = 1.0 / (1u64 << (reader.info.bits - 1)) as f32;
    let mut signature = Signature::new(reader.info.bits);
    let mut samples: Vec<f32> = Vec::new();
    let mut held = 0u64;
    while held < wanted {
        let run = reader.read((wanted - held).min(1 << 14) as usize)?;
        if run.is_empty() {
            break;
        }
        held += run.len() as u64 / channels;
        if held > most {
            return Err(AudioError::invalid(
                "max_samples",
                "the file holds more than it",
            ));
        }
        signature.take(&run);
        samples.extend(run.iter().map(|s| *s as f32 * scale));
    }
    if range.is_some() && held < wanted {
        return Err(AudioError::invalid(
            "range",
            format!("ends {} frames past the sound", wanted - held),
        ));
    }
    if range.is_none() {
        let stated = reader.info.md5;
        if reader.info.frames.is_some_and(|n| n != held) {
            return Err(format_error("the file ends before its last frame"));
        }
        if stated != [0; 16] && stated != signature.finish() {
            return Err(format_error(
                "the samples are not the ones its MD5 was taken of",
            ));
        }
    }
    Ok(Decoded {
        pcm: Pcm {
            rate: reader.info.rate,
            channels: u16::from(reader.info.channels),
            samples,
        },
        info: reader.info,
        tags: reader.tags,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mono 16-bit stream of 4096-frame blocks, `count` of them with a
    /// sound header and a wrong CRC-16.
    fn hostile(count: usize) -> Vec<u8> {
        let mut file = b"fLaC\x80\x00\x00\x22\x10\x00\x10\x00".to_vec();
        file.extend([0; 6]);
        file.extend([0x0a, 0xc4, 0x40, 0xf0, 0, 0, 0, 0]);
        file.extend([0; 16]);
        let mut block = vec![0xff, 0xf8, 0xc0, 0x08, 0x00];
        block.push(crc8(&block));
        // A constant channel of 0.
        block.extend([0, 0, 0]);
        let wrong = crc16(&block) ^ 1;
        block.extend(wrong.to_be_bytes());
        for _ in 0..count {
            file.extend(&block);
        }
        file
    }

    #[test]
    fn a_seek_gives_up_on_blocks_that_only_look_like_one() {
        let file = hostile(100);
        let reader = Reader::new(&file).unwrap();
        let mut failures = 0;
        assert!(
            reader
                .find_block(reader.first, file.len(), &mut failures)
                .is_none()
        );
        assert_eq!(failures, MAX_SEEK_FAILURES);
    }
}
