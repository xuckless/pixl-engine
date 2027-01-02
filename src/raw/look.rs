//! The PIXL look (Pass 70): DNG chapter 6's table engine, and PIXL's own
//! colour science built on it.
//!
//! **The table engine.** A ProfileHueSatMap and a ProfileLookTable are the
//! same thing to apply ([`HueSatMap`]): a table indexed by HSV, 2.5-D (hue
//! and saturation) or 3-D (and value), each entry a hue shift in degrees,
//! a saturation scale and a value scale, looked up trilinearly with the hue
//! wrapping, in DNG's own working space, linear ProPhoto RGB with D50
//! white. A ProfileToneCurve ([`ToneCurve`]) is DNG's RGB tone: the largest
//! and smallest channels through the curve, the middle one placed to keep
//! the hue. The spec's order is the HueSatMap, then the LookTable, then the
//! tone curve.
//!
//! **PIXL colour v1** (`data/look/pixl-v1.json`): "natural plus" (
//! round 6): accurate colour, a gentle contrast curve and a little warmth
//! in skin. It applies to the linear master, unclamped, as DNG applies a
//! HueSatMap on linear values, so it reaches HDR and SDR outputs alike: the
//! table on any source the request names it for, the tone curve on a RAW's
//! scene frame only (round 1). The curve is PIXL's own, not DNG's: DNG's
//! ends at white, and the master holds light above it. **v1 is proposed
//! until it is approved on renders.**
//!
//! **PIXL colour v2** (`data/look/pixl-v2.json`, Pass 84): v1 with the
//! two-sided tone curve ([`ToneShape::TwoSided`], option "(b)"), so
//! white and everything above it keep their light; v1 lifted white by 0.23
//! stop. v1's file is unchanged. **v2 is proposed too, until the look
//! as a whole is approved.**

use crate::color::pixlrgb;
use crate::error::PixlError;
use std::sync::OnceLock;

type Mat3 = [[f64; 3]; 3];

fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

fn apply(m: &Mat3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

/// Linear ProPhoto (ROMM) RGB → XYZ, D50 (ISO 22028-2).
const PROPHOTO_TO_XYZ_D50: Mat3 = [
    [0.797_674_9, 0.135_191_7, 0.031_353_4],
    [0.288_040_2, 0.711_874_1, 0.000_085_7],
    [0.0, 0.0, 0.825_210_0],
];

/// Bradford, D65 → D50, as DNG's own adaptation.
const BRADFORD_D65_TO_D50: Mat3 = [
    [1.047_811_2, 0.022_886_6, -0.050_127_0],
    [0.029_542_4, 0.990_484_4, -0.017_049_1],
    [-0.009_234_5, 0.015_043_6, 0.752_131_6],
];

/// Linear PixlRGB (the master) → linear ProPhoto D50, and back.
pub(crate) fn working_to_prophoto() -> (Mat3, Mat3) {
    let to = mul(
        &crate::color::hdr::invert(&PROPHOTO_TO_XYZ_D50),
        &mul(&BRADFORD_D65_TO_D50, &pixlrgb::rgb_to_xyz()),
    );
    (to, crate::color::hdr::invert(&to))
}

// ── The table engine ───────────────────────────────────────────────────────

/// A ProfileHueSatMap or ProfileLookTable (DNG 1.7.1 §6): `hue × sat × val`
/// entries, as DNG stores them: value slowest, then hue, then saturation
/// fastest (the DNG SDK's `dng_hue_sat_map`: `v · hues · sats + h · sats +
/// s`).
/// Hue covers `[0, 360)` and wraps; saturation runs from 0 to 1 over its
/// divisions (both ends included); value likewise, or one division (2.5-D).
#[derive(Debug, Clone, PartialEq)]
pub struct HueSatMap {
    pub hue_divisions: usize,
    pub sat_divisions: usize,
    pub val_divisions: usize,
    /// `(hue shift in degrees, saturation scale, value scale)` per entry.
    pub entries: Vec<[f32; 3]>,
}

impl HueSatMap {
    fn entry(&self, h: usize, s: usize, v: usize) -> [f32; 3] {
        let h = h % self.hue_divisions;
        self.entries[(v * self.hue_divisions + h) * self.sat_divisions + s]
    }

    /// The table's shape, DNG's way: at least one hue and one value
    /// division, at least two saturation divisions (0 and 1), and one
    /// finite entry for each.
    pub fn check(&self) -> Result<(), PixlError> {
        if self.hue_divisions == 0 || self.sat_divisions < 2 || self.val_divisions == 0 {
            return Err(PixlError::color(
                "look",
                format!(
                    "a hue/saturation table needs at least 1 hue, 2 saturation and 1 value divisions, got {} × {} × {}",
                    self.hue_divisions, self.sat_divisions, self.val_divisions
                ),
            ));
        }
        let n = self
            .hue_divisions
            .checked_mul(self.sat_divisions)
            .and_then(|n| n.checked_mul(self.val_divisions));
        if n != Some(self.entries.len()) {
            return Err(PixlError::color(
                "look",
                format!(
                    "a {} × {} × {} table holds {} entries, not {}",
                    self.hue_divisions,
                    self.sat_divisions,
                    self.val_divisions,
                    n.map_or("more than fit".to_string(), |n| n.to_string()),
                    self.entries.len()
                ),
            ));
        }
        if self.entries.iter().flatten().any(|x| !x.is_finite()) {
            return Err(PixlError::color(
                "look",
                "a hue/saturation table entry is not finite",
            ));
        }
        Ok(())
    }

    /// The entry at HSV (`h` in degrees, `s` and `v` in 0..=1), trilinear.
    fn lookup(&self, h: f64, s: f64, v: f64) -> [f64; 3] {
        let hf = h.rem_euclid(360.0) / 360.0 * self.hue_divisions as f64;
        let h0 = hf.floor() as usize;
        let ht = hf - h0 as f64;
        let axis = |x: f64, n: usize| -> (usize, usize, f64) {
            if n <= 1 {
                return (0, 0, 0.0);
            }
            let f = x.clamp(0.0, 1.0) * (n - 1) as f64;
            let i = (f.floor() as usize).min(n - 2);
            (i, i + 1, f - i as f64)
        };
        let (s0, s1, st) = axis(s, self.sat_divisions);
        let (v0, v1, vt) = axis(v, self.val_divisions);
        let mut out = [0.0; 3];
        for (hi, hw) in [(h0, 1.0 - ht), (h0 + 1, ht)] {
            for (si, sw) in [(s0, 1.0 - st), (s1, st)] {
                for (vi, vw) in [(v0, 1.0 - vt), (v1, vt)] {
                    let w = hw * sw * vw;
                    if w == 0.0 {
                        continue;
                    }
                    let e = self.entry(hi, si, vi);
                    for k in 0..3 {
                        out[k] += w * f64::from(e[k]);
                    }
                }
            }
        }
        out
    }

    /// One linear ProPhoto colour through the table, DNG's way: to HSV, the
    /// entry added to the hue and multiplying the saturation (at most 1)
    /// and the value, back to RGB. The value is the largest channel, so it
    /// may exceed 1; the table is indexed at most 1.
    ///
    /// DNG's HSV takes a channel below 0 as 0. The master is unclamped, so
    /// a colour outside ProPhoto (or shadow noise below black) keeps its
    /// negatives: the table is applied to its clamped part `c⁺` and only
    /// the change, `T(c⁺) − c⁺`, is added to the colour as it was (Pass
    /// 86). A colour with no negative channel is DNG's result exactly, and
    /// an identity entry leaves any colour's bits.
    fn apply(&self, rgb: [f64; 3]) -> [f64; 3] {
        let clamped = rgb.map(|c| c.max(0.0));
        let (h, s, v) = rgb_to_hsv(clamped);
        if v <= 0.0 {
            return rgb;
        }
        let [dh, ss, vs] = self.lookup(h, s, v.min(1.0));
        if dh == 0.0 && ss == 1.0 && vs == 1.0 {
            return rgb;
        }
        let looked = hsv_to_rgb(h + dh, (s * ss).clamp(0.0, 1.0), v * vs);
        if clamped == rgb {
            return looked;
        }
        [0, 1, 2].map(|k| rgb[k] + (looked[k] - clamped[k]))
    }
}

impl HueSatMap {
    /// Every entry the identity (no hue shift, both scales 1): a table
    /// that changes nothing, which is then not run at all.
    pub(crate) fn is_identity(&self) -> bool {
        self.entries.iter().all(|e| *e == [0.0, 1.0, 1.0])
    }

    /// [`HueSatMap::apply`] with the table's value axis in a stated
    /// encoding (a DCP's ProfileHueSatMapEncoding or
    /// ProfileLookTableEncoding, DNG 1.4): `srgb` indexes the value by its
    /// sRGB encoding `e = srgb(v)` and scales the encoded value, `v' =
    /// srgb⁻¹(e × value scale)`; linear is `apply`'s arithmetic. `None`
    /// where the entry at the colour is the identity (the colour is then
    /// left as it was, to the bit). A colour with a negative channel keeps
    /// it, as `apply` does (Pass 86).
    pub(crate) fn apply_encoded(&self, rgb: [f64; 3], srgb: bool) -> Option<[f64; 3]> {
        let clamped = rgb.map(|c| c.max(0.0));
        let (h, s, v) = rgb_to_hsv(clamped);
        if v <= 0.0 {
            return None;
        }
        let e = if srgb { srgb_encode(v) } else { v };
        let [dh, ss, vs] = self.lookup(h, s, e.min(1.0));
        if dh == 0.0 && ss == 1.0 && vs == 1.0 {
            return None;
        }
        let v2 = if srgb { srgb_decode(e * vs) } else { v * vs };
        let looked = hsv_to_rgb(h + dh, (s * ss).clamp(0.0, 1.0), v2);
        if clamped == rgb {
            return Some(looked);
        }
        Some([0, 1, 2].map(|k| rgb[k] + (looked[k] - clamped[k])))
    }
}

/// The sRGB transfer curve, extended past 1 by its own formula.
pub(crate) fn srgb_encode(v: f64) -> f64 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// The curve [`srgb_encode`] undone.
pub(crate) fn srgb_decode(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// HSV with hue in degrees; channels below 0 are taken as 0, as DNG does.
fn rgb_to_hsv(c: [f64; 3]) -> (f64, f64, f64) {
    let [r, g, b] = c.map(|x| x.max(0.0));
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    if max <= 0.0 || d <= 0.0 {
        return (0.0, 0.0, max);
    }
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h * 60.0, d / max, max)
}

fn hsv_to_rgb(h: f64, s: f64, v: f64) -> [f64; 3] {
    let h = h.rem_euclid(360.0) / 60.0;
    let i = h.floor();
    let f = h - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match i as u32 {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// A ProfileToneCurve: points `(x, y)` in 0..=1, `x` rising, applied as
/// DNG's RGB tone (the largest and smallest channels through the curve, the
/// middle one placed between them as it was), linear between points.
#[derive(Debug, Clone, PartialEq)]
pub struct ToneCurve {
    pub points: Vec<[f32; 2]>,
}

impl ToneCurve {
    fn eval(&self, x: f64) -> f64 {
        let p = &self.points;
        let x = x.clamp(0.0, 1.0);
        for w in p.windows(2) {
            let (a, b) = (w[0].map(f64::from), w[1].map(f64::from));
            if x <= b[0] {
                let t = if b[0] > a[0] {
                    (x - a[0]) / (b[0] - a[0])
                } else {
                    0.0
                };
                return a[1] + t * (b[1] - a[1]);
            }
        }
        p.last().map_or(x, |l| f64::from(l[1]))
    }

    /// DNG's RefBaselineRGBTone on one colour (each channel 0..=1).
    pub fn apply_rgb(&self, c: [f64; 3]) -> [f64; 3] {
        let mut idx = [0usize, 1, 2];
        idx.sort_by(|&a, &b| c[b].total_cmp(&c[a]));
        let (hi, mid, lo) = (c[idx[0]], c[idx[1]], c[idx[2]]);
        let (h2, l2) = (self.eval(hi), self.eval(lo));
        let m2 = if hi > lo {
            l2 + (h2 - l2) * (mid - lo) / (hi - lo)
        } else {
            h2
        };
        let mut out = [0.0; 3];
        out[idx[0]] = h2;
        out[idx[1]] = m2;
        out[idx[2]] = l2;
        out
    }
}

// ── A camera profile's tables (E21, 0.21.0) ────────────────────────────────

/// A DCP's tables as a RAW's Scene develop runs them: the ProfileHueSatMap
/// (already weighted at the white's temperature) and then the
/// ProfileLookTable, each in its own value encoding, in linear ProPhoto
/// D50 reached from linear PixlRGB. Pointwise.
#[derive(Debug, Clone)]
pub(crate) struct ProfileTables {
    hue_sat: Option<(HueSatMap, bool)>,
    look: Option<(HueSatMap, bool)>,
    to_prophoto: Mat3,
    from_prophoto: Mat3,
}

impl ProfileTables {
    /// The tables that change something (an all-identity table is
    /// dropped); `None` when neither does.
    pub(crate) fn new(
        hue_sat: Option<(HueSatMap, bool)>,
        look: Option<(HueSatMap, bool)>,
    ) -> Option<ProfileTables> {
        let hue_sat = hue_sat.filter(|(t, _)| !t.is_identity());
        let look = look.filter(|(t, _)| !t.is_identity());
        if hue_sat.is_none() && look.is_none() {
            return None;
        }
        let (to_prophoto, from_prophoto) = working_to_prophoto();
        Some(ProfileTables {
            hue_sat,
            look,
            to_prophoto,
            from_prophoto,
        })
    }

    /// The tables in the order they run, each with whether its value axis is
    /// sRGB-encoded.
    pub(crate) fn tables(&self) -> impl Iterator<Item = &(HueSatMap, bool)> {
        [&self.hue_sat, &self.look].into_iter().flatten()
    }

    /// Linear PixlRGB → linear ProPhoto D50, and back.
    pub(crate) fn matrices(&self) -> ([[f32; 3]; 3], [[f32; 3]; 3]) {
        let narrow = |m: &Mat3| m.map(|r| r.map(|v| v as f32));
        (narrow(&self.to_prophoto), narrow(&self.from_prophoto))
    }

    /// One linear PixlRGB colour through the tables. A colour no entry
    /// changes, or one whose result is not finite, comes back as it was,
    /// to the bit.
    pub(crate) fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut p = apply(&self.to_prophoto, rgb.map(f64::from));
        let mut changed = false;
        for (t, srgb) in self.tables() {
            if let Some(q) = t.apply_encoded(p, *srgb) {
                p = q;
                changed = true;
            }
        }
        if !changed {
            return rgb;
        }
        let out = apply(&self.from_prophoto, p).map(|c| c as f32);
        if out.iter().all(|c| c.is_finite()) {
            out
        } else {
            rgb
        }
    }
}

/// A DCP's ProfileToneCurve on the master (E21, 0.21.0): DNG's RGB tone
/// ([`ToneCurve::apply_rgb`]) in linear ProPhoto D50, on the colour's
/// channels clamped to `0..=1`, and only its change added to the colour as
/// it was — Pass 86's rule for a negative channel, extended above white, so
/// light past white keeps what the curve does not move:
///
/// ```text
/// c⁺ = clamp(c, 0, 1)      c' = c + (T(c⁺) − c⁺)
/// ```
///
/// A grey frame takes the curve on its one value the same way. A curve
/// that is the identity on `0..=1` (every point on `y = x`, from (0, 0) to
/// (1, 1)) is not run.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProfileTone {
    pub curve: ToneCurve,
    to_prophoto: Mat3,
    from_prophoto: Mat3,
}

impl ProfileTone {
    /// The curve, or `None` when it is the identity.
    pub(crate) fn new(points: &[[f32; 2]]) -> Option<ProfileTone> {
        let identity = points.first() == Some(&[0.0, 0.0])
            && points.last() == Some(&[1.0, 1.0])
            && points.iter().all(|p| p[0] == p[1]);
        if identity {
            return None;
        }
        let (to_prophoto, from_prophoto) = working_to_prophoto();
        Some(ProfileTone {
            curve: ToneCurve {
                points: points.to_vec(),
            },
            to_prophoto,
            from_prophoto,
        })
    }

    fn colour(&self, rgb: [f64; 3]) -> Option<[f64; 3]> {
        let p = apply(&self.to_prophoto, rgb);
        let c = p.map(|v| v.clamp(0.0, 1.0));
        let t = self.curve.apply_rgb(c);
        if t == c {
            return None;
        }
        let q = [0, 1, 2].map(|k| p[k] + (t[k] - c[k]));
        Some(apply(&self.from_prophoto, q))
    }

    /// The master (linear PixlRGB, `ch` 1 or 3) through the curve, in
    /// place. Pointwise, so a region is the full render cut and any thread
    /// count the same. Returns the pixels it changed.
    pub(crate) fn apply(&self, buf: &mut [f32], ch: usize, threads: usize) -> u64 {
        crate::par::map_runs(buf, ch, threads, |_, run| {
            let mut changed = 0u64;
            for px in run.chunks_exact_mut(ch) {
                let out = if ch == 3 {
                    match self.colour([px[0], px[1], px[2]].map(f64::from)) {
                        Some(v) => v.map(|c| c as f32),
                        None => continue,
                    }
                } else {
                    let v = f64::from(px[0]);
                    let c = v.clamp(0.0, 1.0);
                    let t = self.curve.eval(c);
                    if t == c {
                        continue;
                    }
                    [(v + (t - c)) as f32; 3]
                };
                if out[..ch] != px[..] && out.iter().all(|c| c.is_finite()) {
                    px.copy_from_slice(&out[..ch]);
                    changed += 1;
                }
            }
            changed
        })
        .into_iter()
        .sum()
    }
}

// ── PIXL's look ────────────────────────────────────────────────────────────

/// The look a master render applies (Pass 70), named by the caller and
/// never defaulted. The name says RAW, as decided; it
/// applies to any source the request names it for, its tone curve to a
/// RAW's scene frame only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum RawLook {
    /// No look: the colorimetric rendering, as before Pass 70.
    Colorimetric,
    /// PIXL's colour science at a version; any change to it is a new
    /// version, so a recipe reproduces. Version 1 is "natural plus"; version
    /// 2 is version 1 with a tone curve that keeps white.
    Pixl {
        /// The look's version, 1 or 2; any other is refused by `colour.look`.
        version: u32,
    },
}

/// The versions PIXL holds.
pub const LOOK_VERSIONS: &[u32] = &[1, 2];

/// The look's contrast curve, on luminance in the master (`1.0` = white),
/// unbounded: in stops about the pivot, `x = log2(Y / pivot)`,
///
/// ```text
/// x' = x + contrast · width · tanh(x / width)
/// Y' = pivot · 2^x'
/// ```
///
/// every channel scaled by `Y'/Y`, so the hue and chromaticity are kept.
/// Slope `1 + contrast` at the pivot, 1 far from it on both sides: no clip,
/// no ceiling, and light above white stays above it. Monotone for any
/// `contrast > −1`. That is [`ToneShape::Lift`] (v1), which lifts white by
/// `contrast · width · tanh(x_w / width)` (0.227 stop in v1).
///
/// [`ToneShape::TwoSided`] (v2, Pass 84: "(b)
/// Two-sided") keeps white: the same curve below the pivot, and above it,
/// with `x_w = log2(1 / pivot)` and `t = x / x_w`,
///
/// ```text
/// x' = x + contrast · x_w · t (1 − t)²      0 < x < x_w
/// x' = x                                     x ≥ x_w (white and above)
/// ```
///
/// slope `1 + contrast` at the pivot as below it, slope 1 and no offset at
/// white; monotone for `contrast < 3` (the bump's slope is at least
/// `−contrast/3`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookTone {
    pub shape: ToneShape,
    pub contrast: f64,
    pub pivot: f64,
    pub width_stops: f64,
}

/// The look's tone curve's shape ([`LookTone`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToneShape {
    /// v1: contrast about the pivot, everything above it lifted.
    Lift,
    /// v2: below the pivot as v1; above it back to the identity at white.
    TwoSided,
}

impl LookTone {
    fn gain(&self, y: f64) -> f64 {
        if y.is_nan() || y <= 0.0 {
            return 1.0;
        }
        let x = (y / self.pivot).log2();
        let (c, w) = (self.contrast, self.width_stops);
        let x1 = match self.shape {
            ToneShape::Lift => x + c * w * (x / w).tanh(),
            ToneShape::TwoSided => {
                if y >= 1.0 {
                    return 1.0;
                }
                if x <= 0.0 {
                    x + c * w * (x / w).tanh()
                } else {
                    let xw = (1.0 / self.pivot).log2();
                    let t = x / xw;
                    x + c * xw * t * (1.0 - t) * (1.0 - t)
                }
            }
        };
        self.pivot * x1.exp2() / y
    }
}

/// A region of the look's table: a hue band (in DNG's HSV hue, degrees)
/// with a raised-cosine falloff over `hue_width` either side, and a
/// saturation window `sat_lo..sat_hi` with a smoothstep over a tenth at
/// each end.
#[derive(Debug, Clone, PartialEq)]
struct Region {
    hue: f64,
    hue_width: f64,
    sat_lo: f64,
    sat_hi: f64,
    hue_shift: f64,
    sat_scale: f64,
    val_scale: f64,
}

/// A version of the look, as built from its controls file.
#[derive(Debug, Clone)]
pub struct Look {
    pub version: u32,
    pub tone: LookTone,
    pub table: HueSatMap,
    to_prophoto: Mat3,
    from_prophoto: Mat3,
}

fn num(v: &serde_json::Value, key: &str) -> Result<f64, PixlError> {
    v.get(key)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| PixlError::color("look", format!("the look's file has no number `{key}`")))
}

impl Look {
    /// The table from the controls: per entry, the global saturation scale
    /// times every region's, weighted.
    fn build(json: &[u8]) -> Result<Look, PixlError> {
        let v: serde_json::Value = serde_json::from_slice(json)
            .map_err(|e| PixlError::color("look", format!("the look's file: {e}")))?;
        let tone = v
            .get("tone")
            .ok_or_else(|| PixlError::color("look", "the look's file has no tone"))?;
        let shape = match tone.get("shape").and_then(|s| s.as_str()) {
            None | Some("lift") => ToneShape::Lift,
            Some("two_sided") => ToneShape::TwoSided,
            Some(other) => {
                return Err(PixlError::color(
                    "look",
                    format!("the look's file names a tone shape `{other}`"),
                ));
            }
        };
        let tone = LookTone {
            shape,
            contrast: num(tone, "contrast")?,
            pivot: num(tone, "pivot")?,
            width_stops: num(tone, "width_stops")?,
        };
        // Monotone only inside these: `contrast > −1` (both shapes), and
        // below 3 for the two-sided bump; a pivot inside (0, 1) puts white
        // above it.
        let monotone = match tone.shape {
            ToneShape::Lift => tone.contrast > -1.0,
            ToneShape::TwoSided => tone.contrast > -1.0 && tone.contrast < 3.0,
        };
        if !(monotone
            && tone.pivot > 0.0
            && tone.pivot < 1.0
            && tone.width_stops > 0.0
            && tone.width_stops.is_finite())
        {
            return Err(PixlError::color(
                "look",
                format!(
                    "the look's tone curve is not monotone or has no pivot below white: {tone:?}"
                ),
            ));
        }
        let t = v
            .get("table")
            .ok_or_else(|| PixlError::color("look", "the look's file has no table"))?;
        let divisions = |key: &str| -> Result<usize, PixlError> {
            let n = num(t, key)?;
            if n.fract() != 0.0 || !(1.0..=4096.0).contains(&n) {
                return Err(PixlError::color(
                    "look",
                    format!("the look's `{key}` must be a whole number from 1 to 4096, got {n}"),
                ));
            }
            Ok(n as usize)
        };
        let (hd, sd) = (divisions("hue_divisions")?, divisions("sat_divisions")?);
        let global = num(t, "saturation")?;
        let mut regions = Vec::new();
        for r in t
            .get("regions")
            .and_then(|r| r.as_array())
            .into_iter()
            .flatten()
        {
            regions.push(Region {
                hue: num(r, "hue")?,
                hue_width: num(r, "hue_width")?,
                sat_lo: num(r, "sat_lo")?,
                sat_hi: num(r, "sat_hi")?,
                hue_shift: num(r, "hue_shift")?,
                sat_scale: num(r, "sat_scale")?,
                val_scale: num(r, "val_scale")?,
            });
        }
        let smooth = |e0: f64, e1: f64, x: f64| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let mut entries = Vec::with_capacity(hd * sd);
        for hi in 0..hd {
            let h = hi as f64 * 360.0 / hd as f64;
            for si in 0..sd {
                let s = si as f64 / (sd - 1).max(1) as f64;
                // Grey keeps its saturation (0) whatever the scale; the
                // global lift fades in over the first tenth.
                let mut e = [0.0f64, 1.0 + (global - 1.0) * smooth(0.0, 0.1, s), 1.0];
                for r in &regions {
                    let d = ((h - r.hue + 180.0).rem_euclid(360.0) - 180.0).abs();
                    let wh = if d < r.hue_width {
                        0.5 + 0.5 * (std::f64::consts::PI * d / r.hue_width).cos()
                    } else {
                        0.0
                    };
                    let ws = smooth(r.sat_lo - 0.1, r.sat_lo, s)
                        * (1.0 - smooth(r.sat_hi, r.sat_hi + 0.1, s));
                    let w = wh * ws;
                    e[0] += w * r.hue_shift;
                    e[1] *= 1.0 + w * (r.sat_scale - 1.0);
                    e[2] *= 1.0 + w * (r.val_scale - 1.0);
                }
                entries.push(e.map(|x| x as f32));
            }
        }
        let (to_prophoto, from_prophoto) = working_to_prophoto();
        Ok(Look {
            version: num(&v, "version")? as u32,
            tone,
            table: {
                let table = HueSatMap {
                    hue_divisions: hd,
                    sat_divisions: sd,
                    val_divisions: 1,
                    entries,
                };
                table.check()?;
                table
            },
            to_prophoto,
            from_prophoto,
        })
    }

    /// The look at `version`, or a refusal naming `colour.look`.
    pub fn version(version: u32) -> Result<&'static Look, PixlError> {
        static V1: OnceLock<Result<Look, String>> = OnceLock::new();
        static V2: OnceLock<Result<Look, String>> = OnceLock::new();
        let (cell, json): (_, &[u8]) = match version {
            1 => (&V1, include_bytes!("../../data/look/pixl-v1.json")),
            2 => (&V2, include_bytes!("../../data/look/pixl-v2.json")),
            v => {
                return Err(PixlError::invalid(
                    "colour.look",
                    format!("PIXL's look has versions {LOOK_VERSIONS:?}, not {v}"),
                ));
            }
        };
        cell.get_or_init(|| {
            Look::build(json)
                .map_err(|e| e.to_string())
                .and_then(|look| {
                    if look.version == version {
                        Ok(look)
                    } else {
                        Err(format!(
                            "the file for look v{version} says it is v{}",
                            look.version
                        ))
                    }
                })
        })
        .as_ref()
        .map_err(|e| PixlError::color("look", e.clone()))
    }

    /// A master buffer (linear PixlRGB, `1.0` = white, three channels)
    /// through the look, in place: the table, then (`tone`, a RAW's scene
    /// frame) the contrast curve. Pointwise, so a region is the full render
    /// cut and any thread count the same. Returns the pixels it changed.
    pub(crate) fn apply(&self, buf: &mut [f32], ch: usize, tone: bool, threads: usize) -> u64 {
        let luma = pixlrgb::luma().map(f64::from);
        crate::par::map_runs(buf, ch, threads, |_, run| {
            let mut changed = 0u64;
            for px in run.chunks_exact_mut(ch) {
                let mut v = if ch == 3 {
                    let w = [px[0], px[1], px[2]].map(f64::from);
                    let p = apply(&self.to_prophoto, w);
                    apply(&self.from_prophoto, self.table.apply(p))
                } else {
                    [f64::from(px[0]); 3]
                };
                if tone {
                    let y = if ch == 3 {
                        luma[0] * v[0] + luma[1] * v[1] + luma[2] * v[2]
                    } else {
                        v[0]
                    };
                    let g = self.tone.gain(y);
                    v = v.map(|c| c * g);
                }
                let out = v.map(|c| c as f32);
                if out[..ch] != px[..] && out.iter().all(|c| c.is_finite()) {
                    px.copy_from_slice(&out[..ch]);
                    changed += 1;
                }
            }
            changed
        })
        .into_iter()
        .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 6 × 3 × 2 table, different at every node, stored as DNG stores it
    /// (value slowest, saturation fastest): node (h, s, v) holds
    /// `(x, 2x, −x)`, `x = h + 10s + 100v`. Trilinear interpolation of that
    /// is `x` at the fractional indices, except across the hue wrap, where
    /// it runs from node 5 to node 0.
    #[test]
    fn a_table_interpolates_as_dng_says() {
        let entries = (0..2)
            .flat_map(|v| (0..6).flat_map(move |h| (0..3).map(move |s| (h, s, v))))
            .map(|(h, s, v)| {
                let x = (h + 10 * s + 100 * v) as f32;
                [x, 2.0 * x, -x]
            })
            .collect();
        let map = HueSatMap {
            hue_divisions: 6,
            sat_divisions: 3,
            val_divisions: 2,
            entries,
        };
        map.check().unwrap();
        for ((h, s, v), x) in [
            ((120.0, 0.5, 1.0), 112.0),
            ((150.0, 0.25, 0.5), 57.5),
            ((330.0, 0.0, 0.0), 2.5),
            ((-30.0, 1.0, 1.0), 122.5),
            ((360.0, 0.0, 0.0), 0.0),
        ] {
            let got = map.lookup(h, s, v);
            for (g, w) in got.iter().zip([x, 2.0 * x, -x]) {
                assert!((g - w).abs() < 1e-9, "({h}, {s}, {v}): {got:?} vs {x}");
            }
        }
    }

    /// RefBaselineRGBTone by hand on the curve (0,0) (0.5,0.8) (1,1): the
    /// largest and smallest channels go through it, the middle one keeps
    /// its share of the way between them.
    #[test]
    fn the_rgb_tone_keeps_the_middle_channels_proportion() {
        let curve = ToneCurve {
            points: vec![[0.0, 0.0], [0.5, 0.8], [1.0, 1.0]],
        };
        for (c, want) in [
            ([1.0, 0.5, 0.0], [1.0, 0.5, 0.0]),
            ([0.5, 0.75, 0.25], [0.65, 0.9, 0.4]),
            ([0.5, 0.25, 0.5], [0.8, 0.4, 0.8]),
            ([0.25, 0.25, 0.25], [0.4, 0.4, 0.4]),
        ] {
            let got = curve.apply_rgb(c);
            for (g, w) in got.iter().zip(want) {
                // The curve's points are f32.
                assert!((g - w).abs() < 1e-7, "{c:?}: {got:?} vs {want:?}");
            }
        }
    }

    /// Two calibrations' tables are weighted by inverse temperature (A at
    /// 2850 K, D65 at 6500 K), whatever order the file gives them in.
    #[test]
    fn two_hue_sat_maps_are_weighted_by_inverse_temperature() {
        use crate::raw::dcp::{DcpProfile, HueSatTable, TableEncoding};
        use crate::request::{CameraProfile, ProfileIlluminant, ProfileLight};
        let light = |light| ProfileIlluminant {
            light,
            color_matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            camera_calibration: None,
            forward_matrix: None,
        };
        let table = |shift: f32| HueSatTable {
            hue_divisions: 1,
            sat_divisions: 2,
            val_divisions: 1,
            entries: vec![[shift, 1.0, 1.0]; 2],
        };
        let dcp = DcpProfile {
            name: None,
            unique_camera_model: None,
            calibration_signature: None,
            copyright: None,
            camera: CameraProfile {
                illuminants: vec![light(ProfileLight::D65), light(ProfileLight::A)],
                analog_balance: None,
            },
            hue_sat_maps: vec![table(30.0), table(-10.0)],
            hue_sat_map_encoding: TableEncoding::Linear,
            look_table: None,
            look_table_encoding: TableEncoding::Linear,
            tone_curve: None,
            baseline_exposure_offset: 0.0,
        };
        let (tables, _) = crate::raw::profile::dcp_tables(&dcp, 4000.0).unwrap();
        let a = (1.0 / 4000.0 - 1.0 / 6500.0) / (1.0 / 2850.0 - 1.0 / 6500.0);
        let want = a * -10.0 + (1.0 - a) * 30.0;
        let got = f64::from(tables.hue_sat.unwrap().0.entries[0][0]);
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }

    /// v2's curve keeps white and everything above it (Pass 84), matches
    /// v1 below the pivot, and rises monotonically; v1 still lifts white.
    #[test]
    fn v2s_tone_curve_keeps_white() {
        let v1 = Look::version(1).unwrap().tone;
        let v2 = Look::version(2).unwrap().tone;
        assert_eq!(v2.shape, ToneShape::TwoSided);
        assert_eq!(v1.shape, ToneShape::Lift);
        for y in [1.0, 1.0001, 2.0, 4.0, 50.0] {
            assert_eq!(v2.gain(y), 1.0, "{y}");
        }
        assert!(
            ((v1.gain(1.0)).log2() - 0.2268).abs() < 1e-3,
            "{}",
            v1.gain(1.0)
        );
        for y in [0.001, 0.01, 0.05, 0.12, 0.18] {
            assert_eq!(v2.gain(y), v1.gain(y), "{y}");
        }
        let mut last = 0.0;
        for i in 1..=4000 {
            let y = 1e-4 * 1.0025f64.powi(i);
            let out = y * v2.gain(y);
            assert!(out > last, "{y}");
            last = out;
        }
        // Just under white it is all but the identity.
        assert!((v2.gain(0.999) - 1.0).abs() < 1e-6, "{}", v2.gain(0.999));
    }

    /// A 3-D table laid out as the DNG SDK lays it out: value slowest,
    /// then hue, then saturation. Only the top value slice shifts hue, so a
    /// lookup at value 1 must see it and one at value 0 must not.
    #[test]
    fn a_3d_table_is_read_in_dngs_order() {
        let (hd, sd, vd) = (4, 2, 2);
        let mut entries = Vec::new();
        for v in 0..vd {
            for _h in 0..hd {
                for _s in 0..sd {
                    entries.push([if v == 1 { 10.0 } else { 0.0 }, 1.0, 1.0]);
                }
            }
        }
        let t = HueSatMap {
            hue_divisions: hd,
            sat_divisions: sd,
            val_divisions: vd,
            entries,
        };
        t.check().unwrap();
        assert_eq!(t.lookup(45.0, 0.5, 1.0)[0], 10.0);
        assert_eq!(t.lookup(45.0, 0.5, 0.0)[0], 0.0);
        assert_eq!(t.lookup(45.0, 0.5, 0.5)[0], 5.0);
    }

    #[test]
    fn a_table_of_no_divisions_or_the_wrong_size_is_refused() {
        let bad = |hd, sd, vd, n| HueSatMap {
            hue_divisions: hd,
            sat_divisions: sd,
            val_divisions: vd,
            entries: vec![[0.0, 1.0, 1.0]; n],
        };
        assert!(bad(0, 2, 1, 0).check().is_err());
        assert!(bad(4, 1, 1, 4).check().is_err());
        assert!(bad(4, 2, 0, 0).check().is_err());
        assert!(bad(4, 2, 1, 7).check().is_err());
        assert!(bad(4, 2, 1, 8).check().is_ok());
        let zero = br#"{"version":1,"name":"x","tone":{"contrast":0,"pivot":0.18,"width_stops":2},
            "table":{"hue_divisions":0,"sat_divisions":2,"saturation":1,"regions":[]}}"#;
        assert!(Look::build(zero).is_err());
        let half = br#"{"version":1,"name":"x","tone":{"contrast":0,"pivot":0.18,"width_stops":2},
            "table":{"hue_divisions":4.5,"sat_divisions":2,"saturation":1,"regions":[]}}"#;
        assert!(Look::build(half).is_err());
    }

    /// A DCP's tables (E21): an identity table is not run, so the colour's
    /// bits stay; an sRGB-encoded table scales the encoded value; a table
    /// that changes a colour moves it.
    #[test]
    fn a_profiles_tables_keep_identity_and_scale_in_their_encoding() {
        let flat = |entry: [f32; 3], vd: usize| HueSatMap {
            hue_divisions: 6,
            sat_divisions: 2,
            val_divisions: vd,
            entries: vec![entry; 12 * vd],
        };
        assert!(ProfileTables::new(Some((flat([0.0, 1.0, 1.0], 1), false)), None).is_none());
        let t = ProfileTables::new(
            Some((flat([0.0, 1.0, 1.0], 1), false)),
            Some((flat([0.0, 1.0, 1.0], 2), true)),
        );
        assert!(t.is_none());
        // A colour no entry changes keeps its bits, a zero channel included.
        let shift = ProfileTables::new(Some((flat([0.0, 1.0, 1.0], 1), false)), None);
        assert!(shift.is_none());
        let up = ProfileTables::new(Some((flat([0.0, 1.0, 1.21], 1), false)), None).unwrap();
        let c = [0.2f32, 0.1, 0.05];
        let out = up.apply(c);
        for k in 0..3 {
            assert!((out[k] / c[k] - 1.21).abs() < 1e-4, "{out:?}");
        }
        // sRGB: the encoded value is scaled.
        let enc = flat([0.0, 1.0, 1.21], 1);
        let p = [0.2, 0.1, 0.05];
        let got = enc.apply_encoded(p, true).unwrap();
        let want = srgb_decode(srgb_encode(0.2) * f64::from(1.21f32));
        assert!((got[0] - want).abs() < 1e-12, "{got:?} {want}");
        assert!(enc.apply_encoded([0.0; 3], true).is_none());
    }

    /// A DCP's tone curve: the identity on 0..1 is not run; a curve moves
    /// a midtone and leaves the light above white where the curve leaves
    /// white.
    #[test]
    fn a_profiles_tone_curve_moves_only_what_it_shapes() {
        assert!(ProfileTone::new(&[[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]).is_none());
        let tone = ProfileTone::new(&[[0.0, 0.0], [0.25, 0.4], [1.0, 1.0]]).unwrap();
        let mut buf = vec![0.18f32, 0.18, 0.18, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0];
        let changed = tone.apply(&mut buf, 3, 2);
        assert_eq!(changed, 1, "{buf:?}");
        assert!(buf[0] > 0.18 && buf[1] > 0.18, "{buf:?}");
        assert_eq!(&buf[3..9], &[3.0, 3.0, 3.0, 0.0, 0.0, 0.0]);
        let mut grey = vec![0.18f32, 2.0];
        assert_eq!(tone.apply(&mut grey, 1, 1), 1);
        assert!(grey[0] > 0.18);
        assert_eq!(grey[1], 2.0);
    }

    /// A colour with a channel below 0 keeps it: an identity table leaves
    /// it bit for bit, and a table that changes it adds only its change.
    #[test]
    fn the_table_keeps_a_negative_channel() {
        let flat = |entry: [f32; 3]| HueSatMap {
            hue_divisions: 6,
            sat_divisions: 2,
            val_divisions: 1,
            entries: vec![entry; 12],
        };
        let c = [0.2, 0.1, -0.01];
        assert_eq!(flat([0.0, 1.0, 1.0]).apply(c), c);
        let out = flat([0.0, 1.0, 1.1]).apply(c);
        assert!(out[2] < 0.0, "{out:?}");
        let plus = flat([0.0, 1.0, 1.1]).apply([0.2, 0.1, 0.0]);
        for k in 0..3 {
            assert!((out[k] - (c[k] + plus[k] - [0.2, 0.1, 0.0][k])).abs() < 1e-15);
        }
        // No negative channel: DNG's own result.
        let p = [0.3, 0.2, 0.1];
        let (h, s, v) = rgb_to_hsv(p);
        assert_eq!(
            flat([0.0, 1.0, 1.1]).apply(p),
            hsv_to_rgb(h, s, v * f64::from(1.1f32))
        );
    }
}
