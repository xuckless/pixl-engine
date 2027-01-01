//! Deep pictures (F4): a pixel keeps every fragment seen through it with its
//! depth, so pictures made apart interleave in depth, where flat ones can only
//! lie over each other.
//!
//! `SceneDeep` draws a scene (a simulation's too) into one, `DeepFromImage`
//! gives a flat picture a depth, `DeepMerge` interleaves, `DeepHoldout` cuts
//! one out by another, `DeepLayer` gives one a blend, an opacity and a mask,
//! `DeepShutter` blurs one along its motion, `DeepFlatten` composites.
//!
//! The fragments are kept for each coverage sample of a pixel, not for the
//! pixel: two edges through one pixel are then combined where each really is,
//! and a flattened scene is `SceneRender`'s picture bit for bit. A fragment is
//! a point in depth; a volume is as many as it has slices.

pub mod deep_flatten;
pub mod deep_from_image;
pub mod deep_holdout;
pub mod deep_layer;
pub mod deep_merge;
pub mod deep_shutter;
pub mod scene_deep;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::scene::raster::SamplePattern;
use crate::cancel::Cancel;
use crate::color::grade::Blend;
use crate::error::PixlError;
use crate::graph::{Inputs, Rect, Value};
use crate::par;

/// The most fragments one picture may hold.
const MAX_FRAGMENTS: u64 = 1 << 28;
/// The most coverage samples one picture may have, empty ones too: each holds
/// a count and a start, 2 GiB of each at this many.
const MAX_SAMPLES: u64 = 1 << 29;

/// One surface seen by one coverage sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeepFragment {
    /// Along the camera's −Z, in world units.
    pub depth: f32,
    /// Linear PixlRGB, straight.
    pub rgb: [f32; 3],
    /// `0..=1`.
    pub alpha: f32,
    /// How it meets what is behind it: its place in [`DeepValue::blends`].
    pub blend: u16,
}

/// Every coverage sample's fragments, nearest first, samples in a pixel's
/// order and pixels in rows.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepSamples {
    /// Sample `k`'s fragments are `fragments[starts[k]..starts[k + 1]]`.
    pub starts: Vec<u32>,
    /// Every sample's fragments, one after another.
    pub fragments: Vec<DeepFragment>,
}

impl DeepSamples {
    /// Refuse a picture of `rect` with more samples than one may have,
    /// before anything is made for them.
    pub(crate) fn holds(rect: Rect, per_pixel: usize, field: &str) -> Result<(), PixlError> {
        let samples =
            (u64::from(rect.width) * u64::from(rect.height)).saturating_mul(per_pixel as u64);
        if samples > MAX_SAMPLES {
            return Err(PixlError::invalid(
                field,
                format!("{samples} coverage samples, more than {MAX_SAMPLES}"),
            ));
        }
        Ok(())
    }

    /// Add `more` fragments to the picture's running `total`, refused past
    /// [`MAX_FRAGMENTS`]: whether it is depends on the whole, not on which
    /// thread gets there.
    pub(crate) fn gather(total: &AtomicU64, more: usize, field: &str) -> Result<(), PixlError> {
        let more = more as u64;
        if total.fetch_add(more, Ordering::Relaxed) + more > MAX_FRAGMENTS {
            return Err(PixlError::invalid(
                field,
                format!("more than {MAX_FRAGMENTS} fragments"),
            ));
        }
        Ok(())
    }

    /// Where `counts[k]` fragments at sample `k` lie; `fragments` is the
    /// caller's to fill. The counts have passed [`Self::gather`].
    pub(crate) fn of_counts(counts: &[u32]) -> DeepSamples {
        let mut starts = Vec::with_capacity(counts.len() + 1);
        let mut at = 0;
        starts.push(at);
        for c in counts {
            at += c;
            starts.push(at);
        }
        DeepSamples {
            starts,
            fragments: Vec::new(),
        }
    }

    fn at(&self, k: usize) -> &[DeepFragment] {
        &self.fragments[self.starts[k] as usize..self.starts[k + 1] as usize]
    }
}

/// A deep picture on `rect`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeepValue {
    /// The canvas pixels the picture covers.
    pub rect: Rect,
    /// Where a pixel's coverage samples sit.
    pub pattern: SamplePattern,
    /// The blends its fragments name; the first is always `Normal`.
    pub blends: Vec<Blend>,
    /// Each pixel's coverage samples and their fragments.
    pub samples: DeepSamples,
}

impl DeepValue {
    /// Coverage samples a pixel.
    pub(crate) fn per_pixel(&self) -> usize {
        self.pattern.offsets().len()
    }

    /// The fragments of sample `s` of pixel `(x, y)`; none past the picture.
    pub(crate) fn seen(&self, per_pixel: usize, (x, y): (i64, i64), s: usize) -> &[DeepFragment] {
        let r = self.rect;
        if !(r.x..r.right()).contains(&x) || !(r.y..r.bottom()).contains(&y) {
            return &[];
        }
        let pixel = (y - r.y) as usize * r.width as usize + (x - r.x) as usize;
        self.samples.at(pixel * per_pixel + s)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.samples.starts.len() * std::mem::size_of::<u32>()
            + self.samples.fragments.len() * std::mem::size_of::<DeepFragment>()
    }
}

/// The deep pictures on `port`, all sampled by one pattern; another is
/// refused by `field`.
fn deeps<'a>(
    inputs: &Inputs<'a>,
    port: usize,
    field: &str,
) -> Result<Vec<&'a Arc<DeepValue>>, PixlError> {
    let all: Vec<_> = inputs
        .many(port)
        .filter_map(|v| match v {
            Value::Deep(d) => Some(d),
            _ => None,
        })
        .collect();
    same_pattern(&all, field)?;
    Ok(all)
}

fn same_pattern(all: &[&Arc<DeepValue>], field: &str) -> Result<(), PixlError> {
    match all.array_windows().find(|[a, b]| a.pattern != b.pattern) {
        Some([a, b]) => Err(PixlError::invalid(
            field,
            format!(
                "deep pictures sampled by {:?} and {:?}: make them with one pattern",
                a.pattern, b.pattern
            ),
        )),
        None => Ok(()),
    }
}

/// Fragments whose shares of the flat picture are stated, turned into ones
/// that composite to those shares: `shares` nearest first, together at most 1.
fn from_shares(shares: impl Iterator<Item = (DeepFragment, f32)>, out: &mut Vec<DeepFragment>) {
    // What the fragments so far leave open.
    let mut left = 1.0f32;
    for (f, share) in shares {
        if share <= 0.0 || left <= 0.0 {
            continue;
        }
        out.push(DeepFragment {
            alpha: (share / left).min(1.0),
            ..f
        });
        left -= share;
    }
}

/// A deep picture on `rect` made sample by sample: `f(pixel, sample, out)`
/// pushes a sample's fragments, nearest first.
fn build(
    rect: Rect,
    pattern: SamplePattern,
    blends: Vec<Blend>,
    threads: &par::Threads,
    cancel: Cancel,
    field: &str,
    f: impl Fn((i64, i64), usize, &mut Vec<DeepFragment>) + Sync,
) -> Result<Value, PixlError> {
    let per_pixel = pattern.offsets().len();
    let width = rect.width as usize;
    DeepSamples::holds(rect, per_pixel, field)?;
    let total = AtomicU64::new(0);
    let rows = par::map_ranges_min(rect.height as usize, 4, threads, |first, count| {
        let mut fragments = Vec::new();
        let mut counts = Vec::with_capacity(count * width * per_pixel);
        for row in first..first + count {
            cancel.check(field)?;
            let held = fragments.len();
            for x in 0..width {
                let pixel = (rect.x + x as i64, rect.y + row as i64);
                for s in 0..per_pixel {
                    let before = fragments.len();
                    f(pixel, s, &mut fragments);
                    counts.push((fragments.len() - before) as u32);
                }
            }
            DeepSamples::gather(&total, fragments.len() - held, field)?;
        }
        Ok::<_, PixlError>((fragments, counts))
    });
    let rows = rows.into_iter().collect::<Result<Vec<_>, _>>()?;
    let counts: Vec<u32> = rows.iter().flat_map(|(_, c)| c.iter().copied()).collect();
    let mut samples = DeepSamples::of_counts(&counts);
    samples
        .fragments
        .reserve_exact(rows.iter().map(|(f, _)| f.len()).sum());
    for (fragments, _) in rows {
        samples.fragments.extend(fragments);
    }
    Ok(Value::Deep(Arc::new(DeepValue {
        rect,
        pattern,
        blends,
        samples,
    })))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2^32 samples are refused before any is made.
    #[test]
    fn a_picture_of_too_many_samples_is_refused_by_field() {
        let made = build(
            Rect::new(0, 0, 1 << 16, 1 << 16),
            SamplePattern::Centre,
            vec![Blend::NORMAL],
            &par::Threads::Scoped(1),
            Cancel::NONE,
            "deep",
            |_, _, _| {},
        );
        assert!(matches!(
            made,
            Err(PixlError::InvalidRequest { field, .. }) if field == "deep"
        ));
    }

    #[test]
    fn fragments_are_refused_past_the_limit_whoever_gathers_them() {
        let total = AtomicU64::new(0);
        assert!(DeepSamples::gather(&total, MAX_FRAGMENTS as usize, "deep").is_ok());
        assert!(DeepSamples::gather(&total, 1, "deep").is_err());
    }
}
