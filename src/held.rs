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
use std::sync::{Arc, Mutex};

use crate::color::denoise::{Curves, Tiling};
use crate::color::grade_run::HeldRun;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::graph::{NodeKey, RenderCache};

/// What one render of a grade node has of the measurements its ops take of
/// the whole input. The plan looks for them before it asks for the input, and
/// what it finds is carried here to the run, whatever the cache drops in
/// between.
pub(crate) struct Measured {
    /// Each measuring op's path, as its executor asks for it, and the key a
    /// render cache keeps its measurement under.
    pub keys: Vec<(String, NodeKey)>,
    /// Every one of them as the cache kept it, and how far the grade then
    /// reads past a pixel; `None` unless none is missing.
    pub given: Option<(HeldMeasurements, usize)>,
    /// What this run measures.
    pub made: Arc<Mutex<Vec<HeldEntry>>>,
}

impl Measured {
    /// What the run's ops apply in place of measuring.
    pub(crate) fn held(&self) -> Option<&HeldMeasurements> {
        self.given.as_ref().map(|(held, _)| held)
    }

    /// A CPU run's record for a node that may have `of`.
    pub(crate) fn run(of: Option<&Measured>) -> HeldRun<'_> {
        HeldRun {
            given: of.and_then(Measured::held),
            made: Vec::new(),
            hold_refines: false,
        }
    }

    /// `made`, by that run.
    pub(crate) fn add(of: Option<&Measured>, made: Vec<HeldEntry>) {
        if let Some(m) = of {
            m.made
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(made);
        }
    }

    /// What was measured, into `cache`.
    pub(crate) fn keep(&self, cache: &RenderCache) {
        let made = std::mem::take(&mut *self.made.lock().unwrap_or_else(|e| e.into_inner()));
        for entry in made {
            let Some((_, key)) = self.keys.iter().find(|(path, _)| *path == entry.path) else {
                continue;
            };
            let bytes = match &entry.value {
                // At most: three planes' indices of the flat tiles and their
                // few numbers.
                Held::Denoise { .. } => {
                    let (w, h) = (entry.frame.0 as usize, entry.frame.1 as usize);
                    3 * (8 * Tiling::of(w, h).count + 1024)
                }
                Held::Dehaze { .. } => std::mem::size_of::<HeldEntry>(),
                Held::Refine { plane, .. } => std::mem::size_of_val(&plane[..]),
            };
            cache.put_state(*key, Arc::new(entry.value), bytes);
        }
    }
}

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
