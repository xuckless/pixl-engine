//! Sound as decoders and encoders hold it, little-endian: in and out of an
//! [`AudioValue`]'s floats, where 1.0 is full scale (`2^(bits − 1)`).

use serde::{Deserialize, Serialize};

use crate::color::dither::noise;
use crate::error::PixlError;
use crate::graph::AudioValue;
use crate::request::Dither;
use crate::time::Time;

/// How one sample is stored. 24 bits in the high part of 32 are `I32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PcmSample {
    /// Signed 16-bit integers.
    I16,
    /// Three bytes.
    I24,
    /// Signed 32-bit integers.
    I32,
    /// 32-bit floats, full scale ±1.
    F32,
    /// 64-bit floats, full scale ±1.
    F64,
}

impl PcmSample {
    fn bytes(self) -> usize {
        match self {
            PcmSample::I16 => 2,
            PcmSample::I24 => 3,
            PcmSample::I32 | PcmSample::F32 => 4,
            PcmSample::F64 => 8,
        }
    }

    /// Full scale of an integer sample.
    fn scale(self) -> Option<f64> {
        match self {
            PcmSample::I16 => Some(32_768.0),
            PcmSample::I24 => Some(8_388_608.0),
            PcmSample::I32 => Some(2_147_483_648.0),
            PcmSample::F32 | PcmSample::F64 => None,
        }
    }
}

/// How the channels share the memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PcmOrder {
    /// A frame's channels together.
    Interleaved,
    /// Every sample of the first channel, then of the second.
    Planar,
}

/// What the bytes hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PcmFormat {
    /// How each sample is stored.
    pub sample: PcmSample,
    /// How the channels share the memory.
    pub order: PcmOrder,
}

impl PcmFormat {
    /// Where channel `c` of frame `i` is, in samples.
    fn at(self, i: usize, c: usize, frames: usize, channels: usize) -> usize {
        match self.order {
            PcmOrder::Interleaved => i * channels + c,
            PcmOrder::Planar => c * frames + i,
        }
    }

    /// `bytes` as a sound whose first frame is at `start`. A decoder's priming
    /// samples are the caller's to leave out, or to place before 0.
    pub fn read(
        self,
        bytes: &[u8],
        rate: u32,
        channels: u16,
        start: Time,
    ) -> Result<AudioValue, PixlError> {
        for (name, n) in [("rate", rate), ("channels", u32::from(channels))] {
            if n == 0 {
                return Err(PixlError::invalid(name, "must be at least 1"));
            }
        }
        start.validate("start")?;
        let (size, ch) = (self.sample.bytes(), usize::from(channels));
        if !bytes.len().is_multiple_of(size * ch) {
            return Err(PixlError::invalid(
                "samples",
                format!(
                    "{} bytes are not a whole number of {ch}-channel frames of {size}-byte samples",
                    bytes.len()
                ),
            ));
        }
        let frames = bytes.len() / (size * ch);
        let mut samples = Vec::with_capacity(frames * ch);
        for i in 0..frames {
            for c in 0..ch {
                let at = self.at(i, c, frames, ch) * size;
                let b = &bytes[at..at + size];
                let v = match self.sample {
                    PcmSample::I16 => f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0,
                    PcmSample::I24 => {
                        (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0
                    }
                    PcmSample::I32 => {
                        (f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]])) / 2_147_483_648.0)
                            as f32
                    }
                    PcmSample::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    PcmSample::F64 => {
                        f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
                    }
                };
                if !v.is_finite() {
                    return Err(PixlError::invalid(
                        "samples",
                        format!("frame {i}, channel {c} is not a finite number"),
                    ));
                }
                samples.push(v);
            }
        }
        Ok(AudioValue {
            samples,
            rate,
            channels,
            start,
        })
    }

    /// `sound` in this format, dithered (integers only) and rounded once; what
    /// passes full scale is held to it.
    pub fn write(self, sound: &AudioValue, dither: Dither) -> Result<Vec<u8>, PixlError> {
        if self.sample.scale().is_none() && dither != Dither::None {
            return Err(PixlError::invalid(
                "dither",
                "a float sample rounds nothing — state Dither::None",
            ));
        }
        let (size, ch) = (self.sample.bytes(), usize::from(sound.channels));
        let frames = sound.samples.len() / ch.max(1);
        let mut out = vec![0u8; frames * ch * size];
        for (n, &v) in sound.samples.iter().take(frames * ch).enumerate() {
            let at = self.at(n / ch, n % ch, frames, ch) * size;
            let to = &mut out[at..at + size];
            match self.sample.scale() {
                Some(scale) => {
                    let code = (f64::from(v) * scale + f64::from(noise(dither, n)))
                        .round()
                        .clamp(-scale, scale - 1.0) as i32;
                    to.copy_from_slice(&code.to_le_bytes()[..size]);
                }
                None if size == 4 => to.copy_from_slice(&v.to_le_bytes()),
                None => to.copy_from_slice(&f64::from(v).to_le_bytes()),
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: Time = Time {
        ticks: 0,
        timescale: 1,
    };

    /// Codes at both ends and about zero, as each format's bytes.
    #[test]
    fn every_format_reads_its_codes_and_writes_them_back() {
        let f = |v: &[f64]| v.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        let d = |v: &[f64]| v.iter().flat_map(|v| v.to_le_bytes()).collect();
        let values = [-1.0, 0.5, 0.0, -0.25];
        let rows: [(PcmSample, Vec<u8>); 5] = [
            (PcmSample::I16, vec![0, 0x80, 0, 0x40, 0, 0, 0, 0xE0]),
            (
                PcmSample::I24,
                vec![0, 0, 0x80, 0, 0, 0x40, 0, 0, 0, 0, 0, 0xE0],
            ),
            (
                PcmSample::I32,
                vec![0, 0, 0, 0x80, 0, 0, 0, 0x40, 0, 0, 0, 0, 0, 0, 0, 0xE0],
            ),
            (PcmSample::F32, f(&values)),
            (PcmSample::F64, d(&values)),
        ];
        for (sample, bytes) in rows {
            for (order, want) in [
                (PcmOrder::Interleaved, [-1.0, 0.5, 0.0, -0.25]),
                (PcmOrder::Planar, [-1.0, 0.0, 0.5, -0.25]),
            ] {
                let format = PcmFormat { sample, order };
                let sound = format.read(&bytes, 48_000, 2, START).unwrap();
                assert_eq!(sound.samples, want, "{format:?}");
                assert_eq!(
                    format.write(&sound, Dither::None).unwrap(),
                    bytes,
                    "{format:?}"
                );
            }
        }
    }

    #[test]
    fn full_scale_holds_and_a_wrong_length_is_refused() {
        let format = PcmFormat {
            sample: PcmSample::I16,
            order: PcmOrder::Interleaved,
        };
        let loud = AudioValue {
            samples: vec![2.0, -2.0],
            rate: 1,
            channels: 1,
            start: START,
        };
        assert_eq!(
            format.write(&loud, Dither::None).unwrap(),
            [0xFF, 0x7F, 0, 0x80]
        );
        for (bytes, rate, channels, field) in [
            (3, 1, 1, "samples"),
            (4, 0, 1, "rate"),
            (4, 1, 0, "channels"),
        ] {
            let refused = format.read(&vec![0; bytes], rate, channels, START);
            assert!(
                matches!(&refused, Err(PixlError::InvalidRequest { field: f, .. }) if f == field),
                "{field}"
            );
        }
    }
}
