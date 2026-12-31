//! FLAC against the specification's own example and against itself: what goes
//! in comes out, whatever the choices, and damage is refused.

use pixl_audio::flac::{Dither, FlacEncode, Over, Reader, decode, encode};
use pixl_audio::{AudioError, Pcm};

/// RFC 9639, appendix D.1: one frame of 16-bit stereo, both channels written
/// verbatim with wasted bits.
const EXAMPLE: [u8; 57] = [
    0x66, 0x4c, 0x61, 0x43, 0x80, 0x00, 0x00, 0x22, 0x10, 0x00, 0x10, 0x00, 0x00, 0x00, 0x0f, 0x00,
    0x00, 0x0f, 0x0a, 0xc4, 0x42, 0xf0, 0x00, 0x00, 0x00, 0x01, 0x3e, 0x84, 0xb4, 0x18, 0x07, 0xdc,
    0x69, 0x03, 0x07, 0x58, 0x6a, 0x3d, 0xad, 0x1a, 0x2e, 0x0f, 0xff, 0xf8, 0x69, 0x18, 0x00, 0x00,
    0xbf, 0x03, 0x58, 0xfd, 0x03, 0x12, 0x8b, 0xaa, 0x9a,
];

fn settings() -> FlacEncode {
    FlacEncode {
        bits: 16,
        dither: Dither::None,
        over: Over::Refuse,
        block: 1024,
        order: 12,
        seek_every: None,
        vendor: "PIXL".into(),
        tags: vec![("TITLE".into(), "naïve = yes".into())],
    }
}

/// Whole steps of `bits`: a chirp, a run of silence and a run of noise.
fn sound(channels: u16, bits: u8, frames: usize) -> Pcm {
    let full = (1u64 << (bits - 1)) as f64;
    let mut noise = 1u32;
    let mut samples = Vec::new();
    for i in 0..frames {
        for c in 0..channels {
            noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let t = i as f64;
            let v = match i * 3 / frames {
                0 => 0.7 * (t * t * 1e-5 + f64::from(c) * 0.3).sin(),
                1 => 0.0,
                _ => f64::from(noise >> 8) / f64::from(1u32 << 24) - 0.5,
            };
            samples.push(((v * full).round() / full) as f32);
        }
    }
    Pcm {
        rate: 44_100,
        channels,
        samples,
    }
}

#[test]
fn the_specifications_example_decodes() {
    let d = decode(&EXAMPLE, None, 2).unwrap();
    assert_eq!((d.info.rate, d.info.channels, d.info.bits), (44_100, 2, 16));
    assert_eq!(d.pcm.samples, [25_588.0 / 32_768.0, 10_416.0 / 32_768.0]);
}

#[test]
fn what_is_encoded_decodes_to_the_same_samples() {
    let cases = [
        ("mono", 1, 16, 5000, 1024, 12),
        ("stereo", 2, 16, 5000, 1024, 12),
        ("fixed predictors", 2, 16, 3000, 512, 0),
        ("24 bits", 2, 24, 5000, 4096, 8),
        ("8 bits", 1, 8, 777, 192, 4),
        ("eight channels", 8, 20, 900, 256, 2),
        ("a block the length of its predictor", 1, 16, 33, 32, 32),
        ("one frame", 2, 12, 1, 16, 12),
        ("nothing", 2, 16, 0, 16, 0),
    ];
    for (name, channels, bits, frames, block, order) in cases {
        let pcm = sound(channels, bits, frames);
        let e = FlacEncode {
            bits,
            block,
            order,
            seek_every: Some(1000),
            ..settings()
        };
        let made = encode(&pcm, &e).unwrap();
        assert_eq!(made.clipped, 0, "{name}");
        let d = decode(&made.bytes, None, 1 << 20).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(d.pcm == pcm, "{name}: other samples");
        assert_eq!(d.tags, e.tags, "{name}");
    }
}

#[test]
fn a_range_is_the_whole_cut() {
    let pcm = sound(2, 16, 40_000);
    for seek_every in [None, Some(5000)] {
        let e = FlacEncode {
            seek_every,
            ..settings()
        };
        let bytes = encode(&pcm, &e).unwrap().bytes;
        for range in [0..1u64, 1023..1025, 30_000..39_999, 39_999..40_000] {
            let d = decode(&bytes, Some(range.clone()), 1 << 20).unwrap();
            let cut = &pcm.samples[range.start as usize * 2..range.end as usize * 2];
            assert!(
                d.pcm.samples == cut,
                "{range:?}, seek points {seek_every:?}"
            );
        }
        let past = Reader::new(&bytes).unwrap().seek(40_000);
        assert!(matches!(past, Err(AudioError::Invalid { field, .. }) if field == "frame"));
    }
}

#[test]
fn full_scale_is_refused_or_held_as_stated() {
    let pcm = Pcm {
        rate: 48_000,
        channels: 1,
        samples: vec![0.0, 1.0, -1.0, -1.5],
    };
    let refused = encode(&pcm, &settings());
    assert!(matches!(refused, Err(AudioError::Invalid { field, .. }) if field == "samples[1]"));
    let e = FlacEncode {
        over: Over::Clip,
        ..settings()
    };
    let made = encode(&pcm, &e).unwrap();
    assert_eq!(made.clipped, 2);
    let d = decode(&made.bytes, None, 4).unwrap();
    assert_eq!(d.pcm.samples, [0.0, 32_767.0 / 32_768.0, -1.0, -1.0]);
}

#[test]
fn damage_and_limits_are_refused() {
    let bytes = encode(&sound(2, 16, 3000), &settings()).unwrap().bytes;
    for at in [bytes.len() / 2, bytes.len() - 1] {
        let mut damaged = bytes.clone();
        damaged[at] ^= 0x10;
        assert!(
            matches!(
                decode(&damaged, None, 1 << 20),
                Err(AudioError::Format { .. })
            ),
            "byte {at}"
        );
    }
    let cut = decode(&bytes[..bytes.len() - 10], None, 1 << 20);
    assert!(matches!(cut, Err(AudioError::Format { .. })));
    let large = decode(&bytes, None, 5999);
    assert!(matches!(large, Err(AudioError::Invalid { field, .. }) if field == "max_samples"));
}

/// The frame checksums, a bit at a time.
fn crc(bytes: &[u8], polynomial: u32, width: u32) -> u32 {
    let mut c = 0u32;
    for b in bytes {
        c ^= u32::from(*b) << (width - 8);
        for _ in 0..8 {
            c <<= 1;
            if c & (1 << width) != 0 {
                c ^= (1 << width) | polynomial;
            }
        }
    }
    c
}

/// Bits, most significant first.
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    held: u32,
}

impl Bits {
    fn put(&mut self, v: i64, n: u32) -> &mut Bits {
        for k in (0..n).rev() {
            if self.held.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let bit = ((v >> k) & 1) as u8;
            let last = self.bytes.len() - 1;
            self.bytes[last] |= bit << (7 - self.held % 8);
            self.held += 1;
        }
        self
    }
}

/// A block of 16 frames of 16-bit stereo at 44.1 kHz, its size and rate
/// written in its header, with `channels` after it and both checksums.
fn block(variable: bool, number: u8, layout: i64, channels: impl Fn(&mut Bits)) -> Vec<u8> {
    let mut head = Bits::default();
    head.put(0b111_1111_1111_1100, 15)
        .put(i64::from(variable), 1);
    head.put(6, 4).put(13, 4).put(layout, 4).put(4, 3).put(0, 1);
    head.put(i64::from(number), 8).put(15, 8).put(44_100, 16);
    let check = crc(&head.bytes, 0x07, 8);
    head.put(i64::from(check), 8);
    channels(&mut head);
    let mut bytes = head.bytes;
    let check = crc(&bytes, 0x8005, 16) as u16;
    bytes.extend(check.to_be_bytes());
    bytes
}

/// A stream of unknown length holding `blocks`, after `table` if any.
fn stream(table: Option<(u64, u64)>, blocks: &[Vec<u8>]) -> Vec<u8> {
    let mut file = Bits::default();
    for b in b"fLaC" {
        file.put(i64::from(*b), 8);
    }
    file.put(i64::from(table.is_none()), 1)
        .put(0, 7)
        .put(34, 24);
    file.put(16, 16).put(4096, 16).put(0, 48);
    file.put(44_100, 20).put(1, 3).put(15, 5).put(0, 36);
    file.put(0, 64).put(0, 64);
    if let Some((frame, offset)) = table {
        file.put(1, 1).put(3, 7).put(18, 24);
        file.put(frame as i64, 64)
            .put(offset as i64, 64)
            .put(16, 16);
    }
    let mut bytes = file.bytes;
    bytes.extend(blocks.concat());
    bytes
}

/// A constant channel.
fn constant(b: &mut Bits, v: i64, bits: u32) {
    b.put(0, 8).put(v, bits);
}

/// What the crate's own encoder never writes: a variable block size, wasted
/// bits, an escaped partition, 5-bit Rice parameters, a size and a rate in
/// the header, a side and right layout, no stated length and a seek table
/// that lies.
#[test]
fn what_other_encoders_write_decodes() {
    let right: Vec<i64> = (-4..4).chain(0..8).collect();
    let first = block(true, 0, 9, |b| {
        // The side, 17 bits, 2 of them wasted: a constant 25, which is 100.
        b.put(0, 1).put(0, 6).put(1, 1).put(0b01, 2).put(25, 15);
        // The right: the order 0 predictor, two parts of 8.
        b.put(0, 1).put(8, 6).put(0, 1).put(1, 2).put(1, 4);
        // Escaped, 10 bits each.
        b.put(31, 5).put(10, 5);
        for v in &right[..8] {
            b.put(*v, 10);
        }
        // Rice with k = 2 of the folded difference.
        b.put(2, 5);
        for v in &right[8..] {
            let folded = 2 * v;
            b.put(1, (folded >> 2) as u32 + 1).put(folded & 3, 2);
        }
    });
    let second = block(true, 16, 1, |b| {
        constant(b, 7, 16);
        constant(b, -7, 16);
    });
    let samples: Vec<f32> = right
        .iter()
        .flat_map(|r| [100 + r, *r])
        .chain([[7, -7]; 16].concat())
        .map(|v| v as f32 / 32_768.0)
        .collect();
    let lying = (0, first.len() as u64);
    for table in [None, Some(lying)] {
        let file = stream(table, &[first.clone(), second.clone()]);
        let d = decode(&file, None, 64).unwrap();
        assert_eq!((d.info.frames, d.info.rate), (None, 44_100));
        assert_eq!(d.pcm.samples, samples, "table {table:?}");
        let cut = decode(&file, Some(5..7), 64).unwrap();
        assert_eq!(cut.pcm.samples, samples[10..14], "table {table:?}");
    }
}

#[test]
fn a_hostile_block_is_refused_for_what_is_wrong() {
    let mut short = block(false, 0, 1, |b| {
        // The fixed predictor of order 4, in the 16 frames the header states
        // cut to 2 below.
        b.put(0, 1).put(12, 6).put(0, 1);
    });
    // The size byte is after the four of the header and the number; the
    // header's checksum is the ninth.
    short[5] = 1;
    let check = crc(&short[..8], 0x07, 8) as u8;
    short[8] = check;
    let past = block(false, 0, 1, |b| {
        // Order 1 from the last value, then one up.
        b.put(0, 1).put(9, 6).put(0, 1).put(32_767, 16);
        b.put(0, 2).put(0, 4).put(1, 4);
        for _ in 0..15 {
            b.put(1, 2).put(0, 1);
        }
    });
    let mut truncated = b"fLaC\x80\x00\x00\x22".to_vec();
    truncated.extend([0; 10]);
    let cases = [
        (stream(None, &[short]), "predictor is longer"),
        (stream(None, &[past]), "past the depth"),
        (truncated, "metadata"),
    ];
    for (file, wrong) in cases {
        match decode(&file, None, 64) {
            Err(AudioError::Format { detail, .. }) => {
                assert!(detail.contains(wrong), "{wrong}: {detail}")
            }
            other => panic!("{wrong}: {other:?}"),
        }
    }
}
