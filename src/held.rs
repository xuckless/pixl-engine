//! Held measurements (Pass 116e): what a grade's op measured from the picture
//! it was shown, kept by the caller and carried by a later request.
//!
//! Two ops measure today: Dehaze (the atmospheric light) and Denoise (the
//! noise it estimates, per plane). This is the grade executor's own record of
//! them, and of a mask's whole-frame refine (EdgeSnap, BilateralSolver,
//! Matting; E62): no request carries it and no report returns it. A host
//! holds a measurement in the graph, by pinning the measuring node's value
//! or a `PlaneRefine`'s with `graph::cache::RenderCache::pin`; with it pinned
//! a region render is the full render, cut (item 19).

use std::fmt;
use std::hash::Hasher;

use crate::color::denoise::Curves;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;

/// What a run measured, by the measuring op's field path. See the module's
/// documentation.
pub struct HeldMeasurements {
    pub(crate) entries: Vec<HeldEntry>,
}

/// One op's measurement: where it is in the grade, the frame it was
/// measured on, and the value.
#[derive(Debug, Clone)]
pub(crate) struct HeldEntry {
    /// The op's field path (`grade.layers[0].stages[1].ops[2]`, a masked
    /// group's `….ops[2].ops[0]`, the SDR look's `sdr.grade.…`).
    pub path: String,
    /// The frame it measured, whole: `(width, height)`.
    pub frame: (u32, u32),
    pub value: Held,
}

#[derive(Debug, Clone)]
pub(crate) enum Held {
    /// The atmospheric light, measured with a patch of `radius_px`.
    Dehaze { radius_px: usize, light: [f32; 3] },
    /// The noise per plane, measured over `levels` wavelet levels.
    Denoise { levels: usize, curves: Box<Curves> },
    /// A mask's refined plane (E62): what a whole-frame refine left, after
    /// the feather and before the contrast and the shift. `plane` is the
    /// frame's plane over `bounds`, its non-zero box, row by row; outside
    /// it every sample is exactly 0 (`None`: the refine selected nothing).
    /// `key` is [`digest`] of everything the plane depends on but the
    /// picture and the frame size ([`crate::color::mask_run::refine_key`]);
    /// `rasters` a digest of the decoded raster planes it was made from (0
    /// when none), so a raster file rewritten under the same path is
    /// another mask.
    Refine {
        key: u64,
        rasters: u64,
        bounds: Option<MaskBounds>,
        plane: Box<[f32]>,
    },
}

impl Held {
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Held::Dehaze { .. } => "Dehaze",
            Held::Denoise { .. } => "Denoise",
            Held::Refine { .. } => "Refine",
        }
    }
}

/// A digest of `value`'s `Debug` form: the same value gives the same digest
/// for the life of the process (a held object is never serialised), and two
/// values that print differently almost never share one.
pub(crate) fn digest(value: &impl fmt::Debug) -> u64 {
    struct Digest(std::collections::hash_map::DefaultHasher);
    impl fmt::Write for Digest {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            self.0.write(s.as_bytes());
            Ok(())
        }
    }
    let mut d = Digest(std::collections::hash_map::DefaultHasher::new());
    // Writing into a hasher cannot fail; a `Debug` that errs leaves the
    // digest of what it wrote, which is still the same value's digest.
    let _ = fmt::write(&mut d, format_args!("{value:?}"));
    d.0.finish()
}

impl HeldMeasurements {
    /// The planes held, for the render cache; the other measurements are a
    /// few numbers each.
    pub(crate) fn bytes(&self) -> usize {
        self.entries
            .iter()
            .map(|e| match &e.value {
                Held::Refine { plane, .. } => std::mem::size_of_val(&plane[..]),
                Held::Dehaze { .. } | Held::Denoise { .. } => std::mem::size_of::<HeldEntry>(),
            })
            .sum()
    }

    #[cfg(test)]
    pub(crate) fn new(mut entries: Vec<HeldEntry>) -> Self {
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        HeldMeasurements { entries }
    }

    /// The field paths it holds a measurement for, in order.
    pub fn fields(&self) -> Vec<String> {
        self.entries.iter().map(|e| e.path.clone()).collect()
    }

    /// Whether it holds a refined plane at `path` (E62): the refine there
    /// then reads nothing past what its contrast and shift reach.
    pub(crate) fn holds_refine(&self, path: &str) -> bool {
        self.entries
            .iter()
            .any(|e| e.path == path && matches!(e.value, Held::Refine { .. }))
    }

    /// The entry at `path`, if there is one, whatever its kind.
    pub(crate) fn at(&self, path: &str) -> Option<&HeldEntry> {
        self.entries.iter().find(|e| e.path == path)
    }

    /// The entry for `path`, of `kind`, measured on a `frame`; refused by
    /// `held` and the path when there is none, or it was made for another
    /// op or another frame.
    pub(crate) fn take(
        &self,
        path: &str,
        kind: &str,
        frame: (u32, u32),
    ) -> Result<&Held, PixlError> {
        let Some(e) = self.entries.iter().find(|e| e.path == path) else {
            return Err(refused(
                path,
                format!("holds no measurement for this {kind}; render without held to measure it"),
            ));
        };
        if e.value.kind() != kind {
            return Err(refused(
                path,
                format!(
                    "holds a {}'s measurement, and the op there is a {kind}; render without held to measure again",
                    e.value.kind()
                ),
            ));
        }
        if e.frame != frame {
            return Err(refused(
                path,
                format!(
                    "was measured on a {} × {} frame, and this one is {} × {}; render without held to measure again",
                    e.frame.0, e.frame.1, frame.0, frame.1
                ),
            ));
        }
        Ok(&e.value)
    }
}

/// A refusal by `held` at an op's path.
pub(crate) fn refused(path: &str, why: impl Into<String>) -> PixlError {
    PixlError::invalid("held", format!("{path} {}", why.into()))
}

impl fmt::Debug for HeldMeasurements {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeldMeasurements")
            .field("fields", &self.fields())
            .finish()
    }
}

/// The same object: a held measurement is the caller's, compared by
/// identity, as a `GpuFrame` is.
impl PartialEq for HeldMeasurements {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}
