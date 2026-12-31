//! `Glitch`: per-row slice glitch. Row y glitches when hash(seed, y) <
//! `amount`; it shifts horizontally by up to ±width/8 (wrapped around the
//! picture) and splits R and B by `round(amount · width / 16)` around the
//! shifted sample. Amount 0 is a wire. Because the shift wraps, a row reads
//! the picture's whole row: reach is the output's rows at full width.
use serde::{Deserialize, Serialize};

use super::{FrameEffect, Painter, Rgba, at_least, frame_effect};
use crate::error::PixlError;
use crate::expr::{hash64, mix, unit};
use crate::graph::{EvalCx, Rect};

/// The glitch's parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Glitch {
    /// Share of rows that glitch, and the colour split's size, 0..=1.
    pub amount: f32,
    /// Keys which rows glitch and by how much.
    pub seed: u32,
}

impl Glitch {
    /// The colour split, and per row of `out` its shift (`None`: a clean
    /// row).
    pub(crate) fn rows(&self, out: Rect, frame: Rect) -> (i64, Vec<Option<i64>>) {
        let w = i64::from(frame.width);
        let split = (f64::from(self.amount) * w as f64 / 16.0).round() as i64;
        let seed = u64::from(self.seed);
        let shifts = (0..i64::from(out.height))
            .map(|r| {
                let y = (out.y + r - frame.y) as u64;
                (unit(mix(&[seed, y])) < f64::from(self.amount)).then(|| {
                    let u =
                        (hash64(mix(&[seed, 0x676c_6974, y])) >> 11) as f64 / (1u64 << 53) as f64;
                    ((u - 0.5) * 2.0 * w as f64 / 8.0).round() as i64
                })
            })
            .collect();
        (split, shifts)
    }
}

impl FrameEffect for Glitch {
    fn check(&self) -> Result<(), PixlError> {
        at_least(self.amount, 0.0, "amount")?;
        if self.amount > 1.0 {
            return Err(PixlError::invalid("amount", "must be at most 1"));
        }
        Ok(())
    }
    fn is_identity(&self) -> bool {
        self.amount == 0.0
    }
    fn time_varying(&self) -> bool {
        false
    }
    fn reach(&self, out: Rect, frame: Rect) -> Rect {
        Rect::span(frame.x, out.y, frame.right(), out.bottom())
    }
    fn painter<'a>(
        &'a self,
        cx: &EvalCx,
        src: &'a Rgba,
        frame: Rect,
    ) -> Result<Painter<'a>, PixlError> {
        let Some(out) = cx.rect else {
            return Err(PixlError::invariant(&cx.field, "no rectangle to make"));
        };
        let w = i64::from(frame.width);
        let (split, shifts) = self.rows(out, frame);
        Ok(Box::new(move |x, y| {
            let shift = shifts[(y - out.y) as usize];
            let at = |dx: i64| frame.x + (x - frame.x - shift.unwrap_or(0) + dx).rem_euclid(w);
            match shift {
                Some(_) if split != 0 => [
                    src.at(at(-split), y)[0],
                    src.at(at(0), y)[1],
                    src.at(at(split), y)[2],
                    src.at(at(0), y)[3],
                ],
                Some(_) | None => src.at(at(0), y),
            }
        }))
    }
}

frame_effect!(Glitch);
