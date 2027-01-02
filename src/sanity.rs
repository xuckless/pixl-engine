//! The checks of the pixels between stages (Pass 98).
//!
//! After every stage of the float pass that ran, after every op of a grade,
//! and right before every rounding to integer, PIXL looks at the buffer
//! once (Pass 98's S1: 1.5–1.9% of a 24 MP convert with a six-op grade,
//! against a 3% budget set before it was measured). Every sample must be
//! finite, every alpha in `0..=1`, and every buffer `width × height ×
//! channels` long. A failure refuses the request with
//! [`PixlError::Invariant`], naming the stage, the grade's op by its field,
//! and the first bad sample's pixel and channel. Nothing is written.
//!
//! One check is one read-only pass over the samples on `par`: each run is
//! folded whole, with no early leaving (the largest of the bits without
//! their sign, or the two compares of `0..=1`), which vectorises. Only on a
//! hit is the run searched for its first bad sample, and the runs are taken
//! in order, so the sample named is the same at any thread count. A check
//! never changes a sample.
//!
//! Each check that ran is a [`CheckReport`] in `ConvertReport::checks`, with
//! its cost in microseconds.

use crate::error::PixlError;
use crate::par::{self, Threads};
use crate::request::CheckReport;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// An `f32`'s exponent bits: all set means NaN or ±∞.
const EXPONENT: u32 = 0x7f80_0000;

/// An `f32`'s bits without its sign.
const MAGNITUDE: u32 = 0x7fff_ffff;

/// What a sample has to be.
#[derive(Clone, Copy)]
enum Rule {
    /// A number.
    Finite,
    /// In `0..=1`.
    Unit,
}

impl Rule {
    #[inline]
    fn bad(self, v: f32) -> bool {
        match self {
            Rule::Finite => v.to_bits() & EXPONENT == EXPONENT,
            Rule::Unit => !(0.0..=1.0).contains(&v),
        }
    }

    /// Whether any sample of `run` is bad, with no early leaving.
    #[inline]
    fn any<S: Copy>(self, run: &[S], value: impl Fn(S) -> f32) -> bool {
        match self {
            // Without its sign, a number's bits lie below the exponent's and
            // those of NaN and ±∞ do not.
            Rule::Finite => {
                run.iter()
                    .fold(0, |most: u32, &s| most.max(value(s).to_bits() & MAGNITUDE))
                    >= EXPONENT
            }
            // Both compares are false for NaN.
            Rule::Unit => {
                run.iter().fold(1, |held: u32, &s| {
                    let v = value(s);
                    held & u32::from(v >= 0.0) & u32::from(v <= 1.0)
                }) == 0
            }
        }
    }
}

/// What the pieces of a fused walk saw after one op: how long looking took,
/// and the first sample that is not a number (its index in the buffer and its
/// value) with how many there are.
#[derive(Clone)]
pub(crate) struct Pieces {
    took: Duration,
    bad: Option<(usize, f32, u64)>,
}

impl Pieces {
    /// Nothing looked at yet.
    pub(crate) const NONE: Pieces = Pieces {
        took: Duration::ZERO,
        bad: None,
    };

    /// With what another thread's pieces saw of the same op. The threads
    /// looked side by side, so the longest look is the time it took.
    pub(crate) fn join(&mut self, other: Pieces) {
        self.took = self.took.max(other.took);
        self.bad = match (self.bad, other.bad) {
            (Some(a), Some(b)) => {
                let first = if a.0 <= b.0 { a } else { b };
                Some((first.0, first.1, a.2 + b.2))
            }
            (a, b) => a.or(b),
        };
    }
}

/// The checks one conversion runs, and what they cost.
pub(crate) struct Checks {
    list: Mutex<Vec<CheckReport>>,
    /// `false` for a conversion's helpers that have no report (a test, the
    /// white-balance probe): nothing is checked.
    on: bool,
}

/// No checks: for the calls that run a grade outside a conversion.
pub(crate) static OFF: Checks = Checks {
    list: Mutex::new(Vec::new()),
    on: false,
};

impl Checks {
    pub(crate) fn new() -> Self {
        Checks {
            list: Mutex::new(Vec::new()),
            on: true,
        }
    }

    /// After the grade op at `field` (`grade.layers[0].stages[1].ops[2]`,
    /// a masked group's own `….ops[2].ops[0]`). The buffer may be a masked
    /// group's crop, whose pixels are then named by their index in it.
    pub(crate) fn after_op(
        &self,
        field: &str,
        colour: &[f32],
        ch: usize,
        size: (u32, u32),
        threads: &Threads,
    ) -> Result<(), PixlError> {
        // The stated size is the expected shape, never redefined to fit
        // the buffer: a wrong-length buffer (a crop returning the wrong
        // shape) is exactly what this check exists to refuse, and
        // inventing a (len/ch, 1) shape let it pass with fabricated
        // coordinates.
        self.pixels("grade", Some(field), colour, ch, None, size, threads)
    }

    /// Look at `piece`, which starts at sample `first` of its buffer, adding
    /// what is there to `seen`; `true` when it holds a sample that is not a
    /// number. For a walk that runs several ops over one chunk at a time and
    /// says what it saw to [`Self::walked`] afterwards.
    pub(crate) fn piece(&self, piece: &[f32], first: usize, seen: &mut Pieces) -> bool {
        if !self.on {
            return false;
        }
        let started = Instant::now();
        let bad = first_bad(piece, &Threads::Scoped(1), |v| v, Rule::Finite);
        seen.join(Pieces {
            took: seen.took + started.elapsed(),
            bad: bad.map(|(i, n)| (first + i, piece[i], n)),
        });
        bad.is_some()
    }

    /// [`Self::after_op`] from what the pieces of the buffer (`samples` long)
    /// saw: the same refusal, and the same report.
    pub(crate) fn walked(
        &self,
        field: &str,
        samples: usize,
        ch: usize,
        size: (u32, u32),
        seen: Pieces,
    ) -> Result<(), PixlError> {
        if !self.on {
            return Ok(());
        }
        verdict("grade", Some(field), samples, ch, size, seen.bad)?;
        self.record("grade", Some(field), samples, seen.took);
        Ok(())
    }

    /// A GPU node's check (the graph's executor), run on the device after
    /// the node: `samples` it read, `op` none. A failure is raised when the
    /// counters are read (before a readback, and at the render's end).
    pub(crate) fn device(&self, stage: &str, samples: usize, started: Instant) {
        if self.on {
            self.record(stage, None, samples, started.elapsed());
        }
    }

    /// Every check that ran, in order, taken out.
    pub(crate) fn take(&self) -> Vec<CheckReport> {
        match self.list.lock() {
            Ok(mut l) => std::mem::take(&mut *l),
            Err(e) => std::mem::take(&mut *e.into_inner()),
        }
    }

    /// Keep the report of a check made by the caller itself (the graph's
    /// folded composites, which look as they lay).
    pub(crate) fn record(&self, stage: &str, op: Option<&str>, samples: usize, took: Duration) {
        let report = CheckReport {
            stage: stage.to_string(),
            op: op.map(str::to_string),
            samples: samples as u64,
            check_us: took.as_micros() as u64,
        };
        match self.list.lock() {
            Ok(mut l) => l.push(report),
            Err(e) => e.into_inner().push(report),
        }
    }

    /// The colour samples `colour` (`ch` interleaved, `width` pixels a
    /// row) and the alpha `alpha` (one per pixel), after `stage`.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn pixels(
        &self,
        stage: &str,
        op: Option<&str>,
        colour: &[f32],
        ch: usize,
        alpha: Option<&[f32]>,
        (width, height): (u32, u32),
        threads: &Threads,
    ) -> Result<(), PixlError> {
        if !self.on {
            return Ok(());
        }
        let started = Instant::now();
        let pixels = width as usize * height as usize;
        let at = |op: Option<&str>| op.map_or(String::new(), |o| format!("{o}: "));
        // A wrong length is refused before any sample is named.
        let bad = (colour.len() == pixels * ch)
            .then(|| first_bad(colour, threads, |v| v, Rule::Finite))
            .flatten()
            .map(|(i, n)| (i, colour[i], n));
        verdict(stage, op, colour.len(), ch, (width, height), bad)?;
        let mut samples = colour.len();
        if let Some(a) = alpha {
            if a.len() != pixels {
                return Err(PixlError::invariant(
                    stage,
                    format!(
                        "{}the alpha holds {} samples, where {width} × {height} is {pixels}",
                        at(op),
                        a.len()
                    ),
                ));
            }
            if let Some((i, n)) = first_bad(a, threads, |v| v, Rule::Unit) {
                return Err(PixlError::invariant(
                    stage,
                    format!(
                        "{}alpha {} at pixel ({}, {}); {n} alpha sample(s) outside 0..=1",
                        at(op),
                        a[i],
                        i % width.max(1) as usize,
                        i / width.max(1) as usize
                    ),
                ));
            }
            samples += a.len();
        }
        self.record(stage, op, samples, started.elapsed());
        Ok(())
    }

    /// The gain map PIXL made: its metadata held to the rule every map PIXL
    /// reads is held to.
    pub(crate) fn gain_map(&self, made: &crate::gainmap::write::Made) -> Result<(), PixlError> {
        if !self.on {
            return Ok(());
        }
        let started = Instant::now();
        made.metadata
            .check()
            .map_err(|e| PixlError::invariant("gain map", format!("the map made: {e}")))?;
        self.record("gain map", None, made.samples.len(), started.elapsed());
        Ok(())
    }
}

/// The refusal of a colour buffer of `samples` samples: a length that is not
/// `width × height × ch`, or `bad`, its first sample that is not a number
/// (index, value) and how many there are.
fn verdict(
    stage: &str,
    op: Option<&str>,
    samples: usize,
    ch: usize,
    (width, height): (u32, u32),
    bad: Option<(usize, f32, u64)>,
) -> Result<(), PixlError> {
    let pixels = width as usize * height as usize;
    let at = op.map_or(String::new(), |o| format!("{o}: "));
    if samples != pixels * ch {
        return Err(PixlError::invariant(
            stage,
            format!(
                "{at}the buffer holds {samples} samples, where {width} × {height} × {ch} is {}",
                pixels * ch
            ),
        ));
    }
    match bad {
        None => Ok(()),
        Some((i, v, n)) => Err(PixlError::invariant(
            stage,
            format!(
                "{at}{} at pixel ({}, {}) channel {}; {n} sample(s) not finite",
                kind(v),
                (i / ch) % width.max(1) as usize,
                (i / ch) / width.max(1) as usize,
                i % ch
            ),
        )),
    }
}

/// A float file's samples (native-endian `f32` bytes, `ch` interleaved,
/// `width` pixels a row) as decoded: every one a number, or the file is
/// refused naming its first bad sample (Pass 98). PIXL does not zero or
/// clamp them for the caller: that would be a decision the file did not
/// make.
pub(crate) fn file_f32(
    format: crate::request::InputFormat,
    data: &[u8],
    ch: usize,
    width: u32,
    threads: usize,
) -> Result<(), PixlError> {
    let samples = data.as_chunks::<4>().0;
    let threads = Threads::Scoped(threads as u32);
    match first_bad(samples, &threads, f32::from_ne_bytes, Rule::Finite) {
        None => Ok(()),
        Some((i, n)) => {
            let what = kind(f32::from_ne_bytes(samples[i]));
            Err(file_refusal(format, what, i, ch, width, n))
        }
    }
}

/// The refusal for a file's first non-finite sample `i`.
pub(crate) fn file_refusal(
    format: crate::request::InputFormat,
    what: &str,
    i: usize,
    ch: usize,
    width: u32,
    n: u64,
) -> PixlError {
    let (ch, w) = (ch.max(1), width.max(1) as usize);
    PixlError::decode(
        format,
        format!(
            "the sample at pixel ({}, {}) channel {} is {what}, and {n} sample(s) in all are not numbers — PIXL reads a float file's samples as they stand and will not guess what they should be",
            (i / ch) % w,
            (i / ch) / w,
            i % ch
        ),
    )
}

/// `NaN`, `+∞` or `−∞`.
fn kind(v: f32) -> &'static str {
    if v.is_nan() {
        "NaN"
    } else if v > 0.0 {
        "+∞"
    } else {
        "−∞"
    }
}

/// The first of `samples` (each read by `value`) that `rule` refuses, and how
/// many it refuses; `None` when none does. Each run is first folded whole
/// (which vectorises), and only a run that holds one is searched and counted.
fn first_bad<S: Copy + Sync>(
    samples: &[S],
    threads: &Threads,
    value: impl Fn(S) -> f32 + Sync,
    rule: Rule,
) -> Option<(usize, u64)> {
    let found = par::map_ranges_min(
        samples.len(),
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, n| {
            let run = &samples[first..][..n];
            if !rule.any(run, &value) {
                return None;
            }
            let bad = |s: &S| rule.bad(value(*s));
            let at = first + run.iter().position(bad)?;
            Some((at, run.iter().filter(|s| bad(s)).count() as u64))
        },
    );
    let mut first = None;
    let mut total = 0u64;
    for (i, n) in found.into_iter().flatten() {
        first.get_or_insert(i);
        total += n;
    }
    first.map(|i| (i, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_finite_buffer_passes_and_is_recorded() {
        let c = Checks::new();
        c.pixels(
            "grade",
            None,
            &[0.0, -0.0, 1e-40, 4.0, 1e30, -1.0],
            3,
            None,
            (2, 1),
            &Threads::Scoped(4),
        )
        .unwrap();
        let l = c.take();
        assert_eq!(l.len(), 1);
        assert_eq!((l[0].stage.as_str(), l[0].samples), ("grade", 6));
    }

    #[test]
    fn the_first_bad_sample_is_named_at_any_thread_count() {
        let mut buf = vec![0.5f32; 3 * 300 * 200];
        let at = 3 * (150 * 300 + 7) + 2;
        buf[at] = f32::NAN;
        buf[at + 3000] = f32::INFINITY;
        for threads in [1, 3, 7] {
            let e = Checks::new()
                .pixels(
                    "lens",
                    None,
                    &buf,
                    3,
                    None,
                    (300, 200),
                    &Threads::Scoped(threads as u32),
                )
                .unwrap_err();
            assert_eq!(
                e,
                PixlError::invariant(
                    "lens",
                    "NaN at pixel (7, 150) channel 2; 2 sample(s) not finite"
                )
            );
        }
    }

    #[test]
    fn alpha_outside_its_range_and_a_wrong_length_are_refused() {
        let c = Checks::new();
        let e = c
            .pixels(
                "overlays",
                None,
                &[0.0; 6],
                3,
                Some(&[1.0, 1.0 + 1e-6]),
                (2, 1),
                &Threads::Scoped(1),
            )
            .unwrap_err();
        assert!(matches!(e, PixlError::Invariant { .. }), "{e}");
        let e = c
            .pixels(
                "framing",
                None,
                &[0.0; 5],
                3,
                None,
                (2, 1),
                &Threads::Scoped(1),
            )
            .unwrap_err();
        assert!(e.to_string().contains("holds 5 samples"), "{e}");
        // Through after_op too: the stated (2, 1) shape is expected, not
        // redefined to (4, 1) to fit a 12-sample buffer.
        let e = c
            .after_op(
                "grade.layers[0].stages[0].ops[0]",
                &[0.0; 12],
                3,
                (2, 1),
                &Threads::Scoped(1),
            )
            .unwrap_err();
        assert!(e.to_string().contains("holds 12 samples"), "{e}");
        assert!(
            c.after_op(
                "grade.layers[0].stages[0].ops[0]",
                &[0.0; 6],
                3,
                (2, 1),
                &Threads::Scoped(1)
            )
            .is_ok()
        );
    }

    #[test]
    fn a_bad_sample_at_any_place_is_found() {
        let one = Threads::Scoped(1);
        let small = -f32::from_bits(1);
        let cases = [
            (
                Rule::Finite,
                [0.0, -0.0, f32::MAX, -f32::MAX, small],
                [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
            ),
            (
                Rule::Unit,
                [0.0, -0.0, 1.0, 0.5, f32::from_bits(1)],
                [f32::NAN, small, 1.0 + f32::EPSILON, f32::INFINITY],
            ),
        ];
        for (rule, good, bad) in cases {
            for len in [1, 7, 63, 64, 65, 200] {
                let mut run: Vec<f32> = (0..len).map(|i| good[i % good.len()]).collect();
                assert_eq!(first_bad(&run, &one, |v| v, rule), None, "{len}");
                for at in 0..len {
                    for v in bad {
                        let held = std::mem::replace(&mut run[at], v);
                        assert_eq!(
                            first_bad(&run, &one, |v| v, rule),
                            Some((at, 1)),
                            "{len} {v}"
                        );
                        run[at] = held;
                    }
                }
            }
            // Several, over several runs, as floats and as a file's bytes.
            let mut run = vec![good[3]; 5 * par::MIN_UNITS_PER_RUN + 7];
            for (at, v) in [(4097, bad[0]), (4098, bad[1]), (12_345, bad[2])] {
                run[at] = v;
            }
            let bytes: Vec<[u8; 4]> = run.iter().map(|v| v.to_ne_bytes()).collect();
            for threads in [1, 3, 8] {
                let threads = Threads::Scoped(threads);
                assert_eq!(first_bad(&run, &threads, |v| v, rule), Some((4097, 3)));
                assert_eq!(
                    first_bad(&bytes, &threads, f32::from_ne_bytes, rule),
                    Some((4097, 3))
                );
            }
        }
    }

    #[test]
    fn off_checks_nothing() {
        OFF.pixels(
            "grade",
            None,
            &[f32::NAN],
            1,
            None,
            (1, 1),
            &Threads::Scoped(1),
        )
        .unwrap();
    }
}
