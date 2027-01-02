//! Exact time: [`Rational`] fractions, CMTime-like [`Time`], [`FrameRate`]
//! and SMPTE timecode. Moved here from `video.rs` so the graph
//! (`crate::graph`) and the port share one clock; `video.rs` re-exports it.
//!
//! Conventions (stated, chosen once):
//!
//! - [`Rational`] is normalised: `den > 0`, reduced by the gcd, zero is
//!   `0/1`. Equality and order are by value.
//! - [`Time`] is `ticks / timescale` seconds, `timescale > 0` (validated
//!   at the request, not in the constructors). Order is by value across
//!   timescales.
//! - [`Time::frame_index`] rounds to the nearest frame, ties away from zero.
//! - Drop-frame timecode applies only at 30000/1001 and 60000/1001, and is
//!   written with `;` before the frames.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::error::PixlError;

// ── Rational ───────────────────────────────────────────────────────────────

pub(crate) fn gcd128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

pub(crate) fn clamp_i64(v: i128) -> i64 {
    v.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// An exact fraction, normalised on construction: `den > 0`, reduced by
/// the greatest common divisor, zero is `0/1`. The fields are public (as
/// the schema states them), so a hand-built literal can still be
/// unnormalised; timeline validation refuses that by field.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Rational {
    /// Numerator.
    pub num: i64,
    /// Denominator, above 0 once normalised.
    pub den: i64,
}

impl Rational {
    /// `num/den`, reduced; `None` exactly when `den == 0`.
    pub fn new(num: i64, den: i64) -> Option<Rational> {
        if den == 0 {
            return None;
        }
        Some(Self::reduced(i128::from(num), i128::from(den)))
    }

    /// A fraction that is already reduced with `den > 0`, in a constant.
    pub(crate) const fn raw(num: i64, den: i64) -> Rational {
        Rational { num, den }
    }

    pub(crate) fn reduced(num: i128, den: i128) -> Rational {
        if num == 0 {
            return Rational { num: 0, den: 1 };
        }
        let g = gcd128(num, den).max(1);
        let (mut n, mut d) = (num / g, den / g);
        if d < 0 {
            n = -n;
            d = -d;
        }
        Rational {
            num: clamp_i64(n),
            den: clamp_i64(d),
        }
    }

    /// The fraction as a float, rounded to `f64`.
    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// `self` as a fraction, for the i128 arithmetic below.
    pub(crate) fn wide(self) -> (i128, i128) {
        (i128::from(self.num), i128::from(self.den))
    }

    pub(crate) fn is_normalised(self) -> bool {
        self.den > 0
            && if self.num == 0 {
                self.den == 1
            } else {
                gcd128(i128::from(self.num), i128::from(self.den)) == 1
            }
    }

    pub(crate) fn validate(self, field: &str) -> Result<(), PixlError> {
        if self.den <= 0 {
            return Err(PixlError::invalid(
                field,
                format!("denominator must be > 0, got {}/{}", self.num, self.den),
            ));
        }
        if !self.is_normalised() {
            return Err(PixlError::invalid(
                field,
                format!(
                    "{}/{} is not reduced — state it reduced",
                    self.num, self.den
                ),
            ));
        }
        Ok(())
    }
}

impl PartialEq for Rational {
    /// By value, so an unnormalised literal still compares equal to its
    /// reduction (validation is what refuses it, not comparison).
    fn eq(&self, other: &Rational) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Rational {}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Rational) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Rational) -> Ordering {
        let (a, b) = self.wide();
        let (c, d) = other.wide();
        (a * d).cmp(&(c * b))
    }
}

impl Add for Rational {
    type Output = Rational;
    fn add(self, rhs: Rational) -> Rational {
        let (a, b) = self.wide();
        let (c, d) = rhs.wide();
        Rational::reduced(a * d + c * b, b * d)
    }
}

impl Sub for Rational {
    type Output = Rational;
    fn sub(self, rhs: Rational) -> Rational {
        self + (-rhs)
    }
}

impl Neg for Rational {
    type Output = Rational;
    fn neg(self) -> Rational {
        Rational {
            num: self.num.saturating_neg(),
            den: self.den,
        }
    }
}

impl Mul for Rational {
    type Output = Rational;
    fn mul(self, rhs: Rational) -> Rational {
        let (a, b) = self.wide();
        let (c, d) = rhs.wide();
        Rational::reduced(a * c, b * d)
    }
}

impl Div for Rational {
    type Output = Rational;
    /// Dividing by zero is a caller bug, as in integer arithmetic: it
    /// yields `0/1` rather than a panic in a library path — and timeline
    /// validation refuses a zero speed or rate before any division runs.
    fn div(self, rhs: Rational) -> Rational {
        if rhs.num == 0 {
            return Rational::raw(0, 1);
        }
        self * Rational::reduced(i128::from(rhs.den), i128::from(rhs.num))
    }
}

// ── Time ───────────────────────────────────────────────────────────────────

/// A moment (or span) in time: `ticks / timescale` seconds, CMTime-like.
/// `timescale` must be `> 0` — stated here, validated at the timeline
/// (and by every constructor that can refuse). Negative ticks are times
/// before zero; a timeline refuses them for clip starts.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Time {
    /// Ticks, negative before zero.
    pub ticks: i64,
    /// Ticks per second, above 0.
    pub timescale: u32,
}

impl Time {
    /// `ticks/timescale` seconds; `None` exactly when `timescale == 0`.
    pub fn new(ticks: i64, timescale: u32) -> Option<Time> {
        if timescale == 0 {
            None
        } else {
            Some(Time { ticks, timescale })
        }
    }

    /// Time zero, at a timescale of 1.
    pub const ZERO: Time = Time {
        ticks: 0,
        timescale: 1,
    };

    /// The time `r` seconds. Exact whenever the reduced denominator fits
    /// a `u32` (every real timescale); past that the ticks are rounded to
    /// a `u32::MAX` timescale, which no media clock reaches.
    pub fn seconds(r: Rational) -> Time {
        // `r` may be an unnormalised literal; reduce first.
        let r = Rational::reduced(i128::from(r.num), i128::from(r.den));
        if r.den > 0
            && let Ok(den) = u32::try_from(r.den)
        {
            return Time {
                ticks: r.num,
                timescale: den.max(1),
            };
        }
        let ts = i128::from(u32::MAX);
        let ticks = (i128::from(r.num) * ts) / i128::from(r.den.max(1));
        Time {
            ticks: clamp_i64(ticks),
            timescale: u32::MAX,
        }
    }

    /// Whole and fractional seconds as a [`Time`] at a microsecond
    /// timescale, rounded to the nearest tick (ties away from zero).
    pub fn from_seconds_f64(s: f64) -> Time {
        let ticks = (s * 1_000_000.0).round_ties_even() as i64;
        Time {
            ticks,
            timescale: 1_000_000,
        }
    }

    /// Seconds as a reduced fraction.
    pub fn to_rational(self) -> Rational {
        Rational::reduced(i128::from(self.ticks), i128::from(self.timescale.max(1)))
    }

    /// The time in seconds; a zero timescale is read as 1.
    pub fn to_f64(self) -> f64 {
        self.ticks as f64 / f64::from(self.timescale.max(1))
    }

    /// The nearest frame index at `rate`, ties away from zero (stated in
    /// the module docs): `round(t · fps)` computed exactly.
    pub fn frame_index(self, rate: FrameRate) -> i64 {
        let t = self.to_rational();
        let v = t * rate.fps;
        let (n, d) = v.wide();
        if n >= 0 {
            clamp_i64((2 * n + d) / (2 * d))
        } else {
            -clamp_i64((2 * (-n) + d) / (2 * d))
        }
    }

    pub(crate) fn validate(self, field: &str) -> Result<(), PixlError> {
        if self.timescale == 0 {
            return Err(PixlError::invalid(
                field,
                format!(
                    "timescale must be greater than 0, got 0 (ticks {})",
                    self.ticks
                ),
            ));
        }
        Ok(())
    }

    /// `cand`'s value clipped into `[lo, hi]` — freeze-at clamping.
    pub(crate) fn clamped(self, lo: Time, hi: Time) -> Time {
        if self < lo {
            lo
        } else if self > hi {
            hi
        } else {
            self
        }
    }
}

impl PartialEq for Time {
    fn eq(&self, other: &Time) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Time {}

/// Equal times hash alike: by the reduced fraction, as [`Ord`] compares them.
impl Hash for Time {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let r = self.to_rational();
        (r.num, r.den).hash(state);
    }
}

impl PartialOrd for Time {
    fn partial_cmp(&self, other: &Time) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Time {
    fn cmp(&self, other: &Time) -> Ordering {
        (i128::from(self.ticks) * i128::from(other.timescale.max(1)))
            .cmp(&(i128::from(other.ticks) * i128::from(self.timescale.max(1))))
    }
}

impl Add for Time {
    type Output = Time;
    fn add(self, rhs: Time) -> Time {
        Time::seconds(self.to_rational() + rhs.to_rational())
    }
}

impl Sub for Time {
    type Output = Time;
    fn sub(self, rhs: Time) -> Time {
        Time::seconds(self.to_rational() - rhs.to_rational())
    }
}

/// `t` scaled by an exact ratio (a clip's speed), reduced back to a
/// [`Time`].
pub(crate) fn scaled(t: Time, by: Rational) -> Time {
    Time::seconds(t.to_rational() * by)
}

// ── Speed ──────────────────────────────────────────────────────────────────

/// How fast a source is read: source seconds per second of the output. 1 is
/// normal, 2 twice as fast, 0 a freeze, negative backwards.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Speed {
    /// One speed throughout.
    Constant(Rational),
    /// By a line from key to key, held before the first and after the last;
    /// at least one, their times strictly rising.
    Ramp(Vec<SpeedKey>),
}

/// One key of a `Speed::Ramp`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpeedKey {
    /// Where on the clip's timeline this speed applies.
    pub at: Time,
    /// Source seconds per output second.
    pub speed: Rational,
}

impl Speed {
    /// Normal speed, unchanging.
    pub(crate) const ONE: Speed = Speed::Constant(Rational::raw(1, 1));

    /// The keys, a constant speed being one key at 0.
    fn keys(&self) -> std::borrow::Cow<'_, [SpeedKey]> {
        match self {
            Speed::Constant(speed) => vec![SpeedKey {
                at: Time::ZERO,
                speed: *speed,
            }]
            .into(),
            Speed::Ramp(keys) => keys.as_slice().into(),
        }
    }

    /// Every number well formed and the keys rising; refusals name `field`.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let keys = match self {
            Speed::Constant(v) => return v.validate(&format!("{field}.Constant")),
            Speed::Ramp(keys) => keys,
        };
        if keys.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.Ramp"),
                "needs at least one key",
            ));
        }
        for (i, k) in keys.iter().enumerate() {
            k.at.validate(&format!("{field}.Ramp[{i}].at"))?;
            k.speed.validate(&format!("{field}.Ramp[{i}].speed"))?;
            if i > 0 && k.at <= keys[i - 1].at {
                return Err(PixlError::invalid(
                    &format!("{field}.Ramp[{i}].at"),
                    "key times must be strictly increasing",
                ));
            }
        }
        Ok(())
    }

    /// [`Speed::validate`], and above 0 all along: a clip that plays forward.
    pub(crate) fn validate_forward(&self, field: &str) -> Result<(), PixlError> {
        self.validate(field)?;
        match self.keys().iter().find(|k| k.speed.num <= 0) {
            Some(k) => Err(PixlError::invalid(
                field,
                format!("speed must be greater than 0, got {}", k.speed.to_f64()),
            )),
            None => Ok(()),
        }
    }

    /// The speed at `t`.
    pub fn at(&self, t: Time) -> Rational {
        let keys = self.keys();
        let next = keys.partition_point(|k| k.at <= t);
        match (next.checked_sub(1).map(|i| keys[i]), keys.get(next)) {
            (Some(a), Some(b)) => {
                let part = (t - a.at).to_rational() / (b.at - a.at).to_rational();
                a.speed + (b.speed - a.speed) * part
            }
            (Some(k), None) => k.speed,
            (None, k) => k.map_or(Rational::raw(0, 1), |k| k.speed),
        }
    }

    /// The source time read from the first key to `t` (negative before it).
    fn since_first(&self, t: Time) -> Rational {
        let keys = self.keys();
        let half = Rational::raw(1, 2);
        let mut sum = Rational::raw(0, 1);
        let Some(mut last) = keys.first().copied() else {
            return sum;
        };
        for k in keys.iter().skip(1) {
            if t <= last.at {
                break;
            }
            let whole = (k.at - last.at).to_rational();
            let part = (t.min(k.at) - last.at).to_rational();
            let reached = last.speed + (k.speed - last.speed) * part / whole;
            sum = sum + part * (last.speed + reached) * half;
            last = *k;
        }
        // Before the first key, or past the last one.
        if t < keys[0].at || t > last.at {
            sum = sum + (t - last.at).to_rational() * last.speed;
        }
        sum
    }

    /// The source time read from 0 to `t`: the speed's integral, exact while
    /// its fractions fit 64 bits (any media clock's do).
    pub fn passed(&self, t: Time) -> Time {
        match self {
            Speed::Constant(v) => scaled(t, *v),
            Speed::Ramp(_) => Time::seconds(self.since_first(t) - self.since_first(Time::ZERO)),
        }
    }

    /// This speed `by` later: what it was at `t` it is at `t + by`.
    pub(crate) fn later(&self, by: Time) -> Speed {
        match self {
            Speed::Constant(v) => Speed::Constant(*v),
            Speed::Ramp(keys) => Speed::Ramp(
                keys.iter()
                    .map(|k| SpeedKey {
                        at: k.at + by,
                        speed: k.speed,
                    })
                    .collect(),
            ),
        }
    }

    /// This speed backwards in the source.
    pub(crate) fn reversed(&self) -> Speed {
        match self {
            Speed::Constant(v) => Speed::Constant(-*v),
            Speed::Ramp(keys) => Speed::Ramp(
                keys.iter()
                    .map(|k| SpeedKey {
                        at: k.at,
                        speed: -k.speed,
                    })
                    .collect(),
            ),
        }
    }

    /// The same for the audio runtime, which counts in `f64`.
    pub(crate) fn for_sound(&self) -> pixl_audio::Speed {
        match self {
            Speed::Constant(v) => pixl_audio::Speed::Constant(v.to_f64()),
            Speed::Ramp(keys) => pixl_audio::Speed::Ramp(
                keys.iter()
                    .map(|k| pixl_audio::SpeedPoint {
                        at: k.at.to_f64(),
                        speed: k.speed.to_f64(),
                    })
                    .collect(),
            ),
        }
    }
}

// ── FrameRate and timecode ─────────────────────────────────────────────────

/// A frame rate, exactly: frames per second as a [`Rational`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FrameRate {
    /// Frames per second.
    pub fps: Rational,
}

impl FrameRate {
    /// `num / den` frames per second, reduced; `None` when `den == 0` or
    /// the rate is not above 0.
    pub fn new(num: i64, den: i64) -> Option<FrameRate> {
        let fps = Rational::new(num, den)?;
        (fps.num > 0).then_some(FrameRate { fps })
    }

    /// A rate that is already reduced and above 0, for the constants.
    const fn raw(num: i64, den: i64) -> FrameRate {
        FrameRate {
            fps: Rational::raw(num, den),
        }
    }

    /// 24 frames per second.
    pub const FPS_24: FrameRate = FrameRate::raw(24, 1);
    /// 25 frames per second.
    pub const FPS_25: FrameRate = FrameRate::raw(25, 1);
    /// 30 frames per second.
    pub const FPS_30: FrameRate = FrameRate::raw(30, 1);
    /// 60 frames per second.
    pub const FPS_60: FrameRate = FrameRate::raw(60, 1);
    /// 29.97: `30000/1001`, the drop-frame rate.
    pub const FPS_30000_1001: FrameRate = FrameRate::raw(30000, 1001);
    /// 59.94: `60000/1001`, the drop-frame rate.
    pub const FPS_5994: FrameRate = FrameRate::raw(60000, 1001);

    /// The nominal (labelled) rate: the fps rounded to an integer —
    /// 30 for 29.97, 60 for 59.94, itself for whole rates.
    pub(crate) fn nominal(self) -> i64 {
        let (n, d) = self.fps.wide();
        if d <= 0 {
            return 0;
        }
        clamp_i64((2 * n + d) / (2 * d))
    }

    /// `(nominal, dropped_numbers_per_minute)` when drop-frame
    /// numbering applies at this rate, else `None`. Drop applies only
    /// to the two `…/1001` rates, where the nominal exceeds the true
    /// rate by exactly the dropped count per minute.
    pub(crate) fn drop_frame(self) -> Option<(i64, i64)> {
        if self.fps == Rational::raw(30000, 1001) {
            Some((30, 2))
        } else if self.fps == Rational::raw(60000, 1001) {
            Some((60, 4))
        } else {
            None
        }
    }

    /// Whether timecode at this rate drops frame numbers (29.97 and 59.94
    /// only).
    pub fn is_drop_frame_rate(self) -> bool {
        self.drop_frame().is_some()
    }
}

/// The drop-frame label `(hours, minutes, seconds, frames)` of real
/// frame `f` at (`nominal`, `drop`): every minute but every tenth
/// starts at frame number `drop`.
fn df_label(f: i64, nominal: i64, drop: i64) -> (i64, i64, i64, i64) {
    let per_min = nominal * 60;
    let real_min = per_min - drop;
    let block = 9 * real_min + per_min; // ten minutes of real frames
    let tens = f / block;
    let rem = f % block;
    let (minute_in_block, label_in_minute) = if rem < per_min {
        (0, rem)
    } else {
        let m = 1 + (rem - per_min) / real_min;
        let offset = per_min + (m - 1) * real_min;
        (m, drop + (rem - offset))
    };
    let minutes = tens * 10 + minute_in_block;
    (
        minutes / 60,
        minutes % 60,
        label_in_minute / nominal,
        label_in_minute % nominal,
    )
}

/// `t` as `HH:MM:SS:FF` at `rate` — the frame is
/// [`Time::frame_index`]'s (nearest, ties away from zero), then numbered
/// drop-frame when `drop` and the rate is one of the two drop rates
/// (see the module docs), which is written `HH:MM:SS;FF`. A negative time is
/// prefixed `-` and numbered by its magnitude.
pub fn timecode(t: Time, rate: FrameRate, drop: bool) -> String {
    let f = t.frame_index(rate);
    let (sign, f) = if f < 0 {
        ("-", f.checked_neg().unwrap_or(i64::MAX))
    } else {
        ("", f)
    };
    let ((h, m, s, ff), mark) = match (drop, rate.drop_frame()) {
        (true, Some((nominal, dropped))) => (df_label(f, nominal, dropped), ';'),
        (true, None) | (false, _) => {
            let nominal = rate.nominal().max(1);
            let total_s = f / nominal;
            let label = (
                total_s / 3600,
                (total_s / 60) % 60,
                total_s % 60,
                f % nominal,
            );
            (label, ':')
        }
    };
    format!("{sign}{h:02}:{m:02}:{s:02}{mark}{ff:02}")
}

/// The time of the frame `text` labels at `rate`: [`timecode`] read back.
/// `HH:MM:SS:FF` counts every number; `HH:MM:SS;FF` is drop-frame (SMPTE
/// 12M), at 30000/1001 and 60000/1001 only. Hours take 2 to 9 digits, minutes
/// and seconds 2, frames 2 to 4; a leading `-` is a time before zero.
/// Refused by `rate.fps` unless it is a reduced rate above 0, and by `text`
/// when it is not so written, a number is past its range, `;` stands at
/// another rate, or the label is one drop-frame skips (the first 2, or 4, of
/// every minute but each tenth).
pub fn read_timecode(text: &str, rate: FrameRate) -> Result<Time, PixlError> {
    rate.fps.validate("rate.fps")?;
    if rate.fps.num <= 0 {
        return Err(PixlError::invalid("rate.fps", "must be above 0"));
    }
    let refused = |why: &str| PixlError::invalid("text", format!("{text:?} {why}"));
    let written = || refused("is not HH:MM:SS:FF or HH:MM:SS;FF");
    let (negative, rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let mark = rest.rfind([':', ';']).ok_or_else(written)?;
    let (clock, frames) = (&rest[..mark], &rest[mark + 1..]);
    let parts: Vec<&str> = clock.split(':').chain([frames]).collect();
    let [h, m, s, ff] = parts[..] else {
        return Err(written());
    };
    let number = |digits: &str, most: usize| {
        if (2..=most).contains(&digits.len()) && digits.bytes().all(|b| b.is_ascii_digit()) {
            digits.parse::<i128>().map_err(|_| written())
        } else {
            Err(written())
        }
    };
    let (h, m, s, ff) = (number(h, 9)?, number(m, 2)?, number(s, 2)?, number(ff, 4)?);
    let nominal = i128::from(rate.nominal().max(1));
    if m > 59 || s > 59 || ff >= nominal {
        return Err(refused("has a number past its range"));
    }
    let minutes = h * 60 + m;
    let mut count = (minutes * 60 + s) * nominal + ff;
    if rest[mark..].starts_with(';') {
        let Some((_, dropped)) = rate.drop_frame() else {
            return Err(refused("is drop-frame, which only 29.97 and 59.94 are"));
        };
        let dropped = i128::from(dropped);
        if s == 0 && ff < dropped && m % 10 != 0 {
            return Err(refused("is a label drop-frame skips"));
        }
        count -= dropped * (minutes - minutes / 10);
    }
    let (num, den) = rate.fps.wide();
    let signed = if negative { -count } else { count };
    Ok(Time::seconds(Rational::reduced(signed * den, num)))
}
