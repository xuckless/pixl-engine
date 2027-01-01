//! Plates as a graph value: named 8-bit ink planes at one rectangle, what
//! `CmykSeparations` makes, `PlateTrap` rewrites and `EncodePlates` writes.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::Rect;

/// The press's process inks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ProcessInk {
    /// The cyan process ink.
    Cyan,
    /// The magenta process ink.
    Magenta,
    /// The yellow process ink.
    Yellow,
    /// The black (key) process ink.
    Black,
}

/// The neutral density of each process ink at full coverage: the standard
/// SWOP-era figures a trapping rule starts from (Y 0.16, M 0.40, C 0.61,
/// K 1.70). Darker inks have the higher number.
const PROCESS_DENSITY: [(ProcessInk, f32); 4] = [
    (ProcessInk::Cyan, 0.61),
    (ProcessInk::Magenta, 0.40),
    (ProcessInk::Yellow, 0.16),
    (ProcessInk::Black, 1.70),
];

/// The most neutral density any ink is taken to have.
const MAX_DENSITY: f32 = 2.0;

impl ProcessInk {
    /// The ink's neutral density at full coverage.
    pub fn density(self) -> f32 {
        PROCESS_DENSITY
            .iter()
            .find(|(i, _)| *i == self)
            .map_or(0.0, |(_, d)| *d)
    }
    /// The plate's letter: `C`, `M`, `Y` or `K`.
    pub fn name(self) -> &'static str {
        match self {
            ProcessInk::Cyan => "C",
            ProcessInk::Magenta => "M",
            ProcessInk::Yellow => "Y",
            ProcessInk::Black => "K",
        }
    }
}

/// What a spot ink looks like when it is not itself available: the colour the
/// caller states for it. **No spot colour library ships**: every definition is
/// the caller's.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum SpotAlternate {
    /// Process inks, each `0..=1`.
    Cmyk([f32; 4]),
    /// CIE L*a*b* (D50) at full coverage: `L` in `0..=100`, `a` and `b` finite.
    Lab {
        /// L*, `0..=100`.
        l: f32,
        /// a*, finite.
        a: f32,
        /// b*, finite.
        b: f32,
    },
}

/// A spot ink as the caller defines it: a name and its alternate colour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpotColour {
    /// Non-empty; unique among a node's spots and not `C`, `M`, `Y`, `K`.
    pub name: String,
    /// What the ink looks like.
    pub alternate: SpotAlternate,
}

impl SpotColour {
    /// Refused by `field` when the alternate is out of range.
    pub fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.name.trim().is_empty() || ["C", "M", "Y", "K"].contains(&self.name.as_str()) {
            return Err(PixlError::invalid(
                &format!("{field}.name"),
                "must be non-empty and not C, M, Y or K (those are the process plates)",
            ));
        }
        match self.alternate {
            SpotAlternate::Cmyk(c) if c.iter().all(|v| (0.0..=1.0).contains(v)) => Ok(()),
            SpotAlternate::Lab { l, a, b }
                if (0.0..=100.0).contains(&l) && a.is_finite() && b.is_finite() =>
            {
                Ok(())
            }
            _ => Err(PixlError::invalid(
                &format!("{field}.alternate"),
                "CMYK inks must lie in 0..=1; Lab needs L in 0..=100 and finite a, b",
            )),
        }
    }

    /// The neutral density of the spot at full coverage: from `L*` as
    /// `-log10(Y)` (`Y = ((L+16)/116)^3`, linear below L 8), or from CMYK as
    /// the inks' densities weighted by their amounts; at most 2.0.
    pub fn density(&self) -> f32 {
        let d = match self.alternate {
            SpotAlternate::Lab { l, .. } => {
                let y = if l > 8.0 {
                    ((l + 16.0) / 116.0).powi(3)
                } else {
                    l / 903.3
                };
                -y.max(1.0e-4).log10()
            }
            SpotAlternate::Cmyk(c) => PROCESS_DENSITY
                .iter()
                .zip([c[0], c[1], c[2], c[3]])
                .map(|((_, nd), amount)| nd * amount)
                .sum(),
        };
        d.clamp(0.0, MAX_DENSITY)
    }
}

/// What a plate is.
#[derive(Debug, Clone, PartialEq)]
pub enum PlateInk {
    /// One of C, M, Y, K.
    Process(ProcessInk),
    /// A caller-defined spot ink.
    Spot(SpotColour),
}

impl PlateInk {
    /// The process letter or the spot's name.
    pub fn name(&self) -> &str {
        match self {
            PlateInk::Process(p) => p.name(),
            PlateInk::Spot(s) => &s.name,
        }
    }
    /// Neutral density at full coverage, used to order trapping.
    pub fn density(&self) -> f32 {
        match self {
            PlateInk::Process(p) => p.density(),
            PlateInk::Spot(s) => s.density(),
        }
    }
}

/// One plate: `0` no ink, `255` full ink, row-major over the value's rect.
#[derive(Debug, Clone, PartialEq)]
pub struct Plate {
    /// The ink this plate carries.
    pub ink: PlateInk,
    /// One byte a pixel of the value's rectangle.
    pub samples: Vec<u8>,
}

/// Plates at one rectangle, C M Y K first, then the spots in order.
#[derive(Debug, Clone, PartialEq)]
pub struct PlatesValue {
    /// The rectangle every plate covers, in pixels.
    pub rect: Rect,
    /// The plates, in print order.
    pub plates: Vec<Plate>,
}

impl PlatesValue {
    /// The `PXPL` bytes: `b"PXPL"`, `width`, `height` and the plate count as
    /// little-endian `u32`, then each plate's samples.
    pub fn encode(&self) -> Vec<u8> {
        let n = self.rect.pixels();
        let mut out = Vec::with_capacity(16 + self.plates.len() * n);
        out.extend_from_slice(b"PXPL");
        for v in [self.rect.width, self.rect.height, self.plates.len() as u32] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for p in &self.plates {
            out.extend_from_slice(&p.samples);
        }
        out
    }
}

/// `Value::Plates`' payload type.
pub type Plates = Arc<PlatesValue>;
