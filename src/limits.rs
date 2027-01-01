//! The caller's size cap (Pass 58).
//!
//! Nothing else bounds a decode: a forged header (a PNG claiming
//! 100 000 × 100 000) would ask for tens of GB, and the OS would kill the
//! host process instead of PIXL returning an error. [`Limits`] is the
//! caller's statement of the largest picture a request may decode or make,
//! so the engine still decides nothing: every decoder checks the size its
//! header states **before it allocates a pixel buffer**, and every other
//! picture a request reads or makes (a mask raster, an overlay, a resize
//! target, a model's grid) is checked where its size is first known. A
//! refusal names the field that brought the picture in and the size found.
//!
//! One file a request reads is not capped, by decision: a `.cube` LUT. It
//! is not a picture, and its parser already bounds it (`LUT_3D_SIZE` at
//! most 64, 64³ entries; `LUT_1D_SIZE` at most 65 536, `lut::MAX_3D_SIZE`
//! and `MAX_1D_SIZE`), refusing a larger one by line before it allocates
//! the table.

use crate::error::PixlError;

/// The largest picture a request may decode or make.
///
/// A picture passes when `width × height ≤ max_pixels` and both sides are
/// `≤ max_side`; exactly at either bound passes. Both must be at least 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Limits {
    /// The most pixels (`width × height`) allowed, at least 1.
    pub max_pixels: u64,
    /// The longest side allowed, in pixels, at least 1.
    pub max_side: u32,
}

impl Limits {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.max_pixels == 0 {
            return Err(PixlError::invalid(
                &format!("{field}.max_pixels"),
                "must be at least 1",
            ));
        }
        if self.max_side == 0 {
            return Err(PixlError::invalid(
                &format!("{field}.max_side"),
                "must be at least 1",
            ));
        }
        Ok(())
    }
}

/// A request's cap and the field a refusal names, handed to whatever reads
/// or makes a picture. `Cap::NONE` checks nothing.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Cap<'a> {
    limits: Option<&'a Limits>,
    field: &'a str,
}

impl<'a> Cap<'a> {
    pub(crate) const NONE: Cap<'static> = Cap {
        limits: None,
        field: "",
    };

    pub(crate) fn new(limits: Option<&'a Limits>, field: &'a str) -> Self {
        Cap { limits, field }
    }

    /// The same cap, naming another field.
    pub(crate) fn at(self, field: &'a str) -> Self {
        Cap { field, ..self }
    }

    /// Refuse a `width × height` picture the cap does not admit. Sides are
    /// `u64` so a header's arithmetic never wraps before it is checked.
    pub(crate) fn check(self, width: u64, height: u64) -> Result<(), PixlError> {
        let Some(l) = self.limits else {
            return Ok(());
        };
        let pixels = width.saturating_mul(height);
        if width > u64::from(l.max_side) || height > u64::from(l.max_side) || pixels > l.max_pixels
        {
            return Err(PixlError::TooLarge {
                field: self.field.to_string(),
                pixels,
                limit: l.max_pixels,
                side: width.max(height),
                max_side: l.max_side,
            });
        }
        Ok(())
    }

    /// Refuse `count` pictures of `width × height`, held at once, when
    /// together they pass `max_pixels`.
    pub(crate) fn check_together(
        self,
        width: u64,
        height: u64,
        count: u64,
    ) -> Result<(), PixlError> {
        let pixels = width.saturating_mul(height).saturating_mul(count);
        self.check_held(pixels, width, height)
    }

    /// Refuse `pixels` held at once (pictures of differing sizes, the
    /// largest or latest `width × height`) when they pass `max_pixels`.
    pub(crate) fn check_held(self, pixels: u64, width: u64, height: u64) -> Result<(), PixlError> {
        let Some(l) = self.limits else {
            return Ok(());
        };
        if pixels > l.max_pixels {
            return Err(PixlError::TooLarge {
                field: self.field.to_string(),
                pixels,
                limit: l.max_pixels,
                side: width.max(height),
                max_side: l.max_side,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const L: Limits = Limits {
        max_pixels: 12,
        max_side: 4,
    };

    #[test]
    fn exactly_at_each_bound_passes_and_one_past_it_does_not() {
        let cap = Cap::new(Some(&L), "source");
        assert!(cap.check(4, 3).is_ok()); // 12 pixels, side 4
        assert!(cap.check(3, 4).is_ok());
        assert!(cap.check(5, 1).is_err()); // a side past 4
        assert!(cap.check(4, 4).is_err()); // 16 pixels
        let err = cap.check(1, 5).unwrap_err();
        assert_eq!(
            err,
            PixlError::TooLarge {
                field: "source".into(),
                pixels: 5,
                limit: 12,
                side: 5,
                max_side: 4,
            }
        );
    }

    #[test]
    fn no_cap_admits_anything_and_a_header_cannot_wrap_the_product() {
        assert!(Cap::NONE.check(u64::MAX, u64::MAX).is_ok());
        let wide = Limits {
            max_pixels: u64::MAX - 1,
            max_side: u32::MAX,
        };
        assert!(
            Cap::new(Some(&wide), "source")
                .check(u64::from(u32::MAX), u64::from(u32::MAX))
                .is_ok()
        );
        assert!(
            Cap::new(Some(&L), "source")
                .check(u64::MAX, u64::MAX)
                .is_err()
        );
    }
}
