//! HDR arithmetic: the PQ and HLG transfer functions, the tone-mapping
//! operators a caller can name, and gamut compression into an SDR target.
//!
//! Everything here works on `f32` samples. Two units are used and named
//! consistently: **nits** (cd/m², absolute, what a PQ signal encodes) and
//! **normalised** linear light, where 1.0 is the target display's peak.
//!
//! Nothing in this module chooses anything. The operator, both peak luminances
//! and the gamut strategy arrive from the request; the maths here is only ever
//! as good as those inputs, which is why the engine refuses to invent them.

use crate::color::{ColourSpaceRef, GamutMap, ToneMapMode, ToneMapOperator, pixlrgb};
use crate::error::PixlError;

// ── PQ (SMPTE ST 2084) ─────────────────────────────────────────────────────

const PQ_M1: f32 = 2610.0 / 16384.0;
const PQ_M2: f32 = 2523.0 / 4096.0 * 128.0;
const PQ_C1: f32 = 3424.0 / 4096.0;
const PQ_C2: f32 = 2413.0 / 4096.0 * 32.0;
const PQ_C3: f32 = 2392.0 / 4096.0 * 32.0;
/// The luminance a PQ signal of 1.0 encodes.
pub const PQ_PEAK_NITS: f32 = 10_000.0;

/// PQ EOTF: a non-linear signal in `0..=1` to absolute luminance in nits.
/// Computed in `f64` and rounded once to the `f32` sample: in `f32` the
/// inverse's outer power (`PQ_M2` ≈ 79) amplifies a `powf` ulp into whole
/// 16-bit codes on the round trip, so a PQ file read back as it stands
/// would not come back byte-exact.
pub fn pq_eotf(e: f32) -> f32 {
    pq_eotf_f64(e as f64) as f32
}

/// Inverse PQ EOTF: nits to a signal in `0..=1`, in `f64` as [`pq_eotf`].
pub fn pq_inverse_eotf(nits: f32) -> f32 {
    pq_inverse_eotf_f64(nits as f64) as f32
}

/// [`pq_eotf`] in `f64`, for the HDR limit: its knee sits on a double root of
/// the Hermite's slope, where `f32` wiggles would show as non-monotone steps.
fn pq_eotf_f64(e: f64) -> f64 {
    let (m1, m2) = (PQ_M1 as f64, PQ_M2 as f64);
    let (c1, c2, c3) = (PQ_C1 as f64, PQ_C2 as f64, PQ_C3 as f64);
    let p = e.clamp(0.0, 1.0).powf(1.0 / m2);
    let den = c2 - c3 * p;
    if den <= 0.0 {
        return PQ_PEAK_NITS as f64;
    }
    PQ_PEAK_NITS as f64 * ((p - c1).max(0.0) / den).powf(1.0 / m1)
}

/// [`pq_inverse_eotf`] in `f64`.
fn pq_inverse_eotf_f64(nits: f64) -> f64 {
    let (m1, m2) = (PQ_M1 as f64, PQ_M2 as f64);
    let (c1, c2, c3) = (PQ_C1 as f64, PQ_C2 as f64, PQ_C3 as f64);
    let y = (nits / PQ_PEAK_NITS as f64).clamp(0.0, 1.0).powf(m1);
    ((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
}

// ── HLG (ARIB STD-B67 / BT.2100) ───────────────────────────────────────────

/// BT.2100's a, b = 1 − 4a, and c = ½ − a·ln(4a), in `f64`. c is computed,
/// not its printed 0.55991073: with the computed c both pieces meet at the
/// join, in value and in slope (proofs/pixlrgb `Joins.lean`). The `f32`
/// constants this replaced stepped the OETF down 1.5e-8 at 1/12.
const HLG_A: f64 = 0.178_832_77;
const HLG_B: f64 = 1.0 - 4.0 * HLG_A;

fn hlg_c() -> f64 {
    0.5 - HLG_A * (4.0 * HLG_A).ln()
}

/// Inverse HLG OETF: a signal in `0..=1` to scene-linear light in `0..=1`.
/// Computed in `f64` and rounded once to the `f32` sample, as [`pq_eotf`]:
/// the exponential segment's `f32` rounding is whole 16-bit codes on the
/// round trip through a container that states the signal exactly.
pub fn hlg_inverse_oetf(e: f32) -> f32 {
    hlg_inverse_oetf_f64(e as f64) as f32
}

fn hlg_inverse_oetf_f64(e: f64) -> f64 {
    let (a, b, c) = (HLG_A, HLG_B, hlg_c());
    let e = e.clamp(0.0, 1.0);
    if e <= 0.5 {
        e * e / 3.0
    } else {
        (((e - c) / a).exp() + b) / 12.0
    }
}

/// HLG OETF: scene-linear light in `0..=1` to a signal in `0..=1`, in `f64`
/// as [`hlg_inverse_oetf`].
pub fn hlg_oetf(scene: f32) -> f32 {
    hlg_oetf_f64(scene as f64) as f32
}

fn hlg_oetf_f64(scene: f64) -> f64 {
    let (a, b, c) = (HLG_A, HLG_B, hlg_c());
    let scene = scene.clamp(0.0, 1.0);
    if scene <= 1.0 / 12.0 {
        (3.0 * scene).sqrt()
    } else {
        a * (12.0 * scene - b).ln() + c
    }
}

/// The HLG system gamma for a display of `peak_nits` (BT.2100, extended below
/// 400 nits by the BT.2390 formula), held at [`HLG_GAMMA_MIN`] below about
/// 21.5 nits (Pass 98): the formula reaches 0 at 2.2 nits, and its OOTF
/// divides by a gain of `ys^(γ−1)` that is then infinite.
pub fn hlg_system_gamma(peak_nits: f32) -> f32 {
    (1.2 + 0.42 * (peak_nits / 1000.0).log10()).max(HLG_GAMMA_MIN)
}

/// The least HLG system gamma PIXL uses (Pass 98): the formula's value at
/// about 21.5 nits. Above that peak nothing changes.
pub const HLG_GAMMA_MIN: f32 = 0.5;

/// BT.2100 luminance weights for Rec.2020 primaries, used by the HLG OOTF.
pub(crate) const REC2020_LUMA: [f32; 3] = [0.2627, 0.6780, 0.0593];

/// HLG OOTF: scene-linear RGB to display-linear nits for a `peak_nits` display.
fn hlg_ootf(rgb: &mut [f32], peak_nits: f32) {
    let gamma = hlg_system_gamma(peak_nits);
    let ys = REC2020_LUMA[0] * rgb[0] + REC2020_LUMA[1] * rgb[1] + REC2020_LUMA[2] * rgb[2];
    // The gain's power in `f64`, as the transfers: `f32`'s `powf` here moved
    // whole 16-bit codes on an HLG round trip.
    let gain = if ys > 0.0 {
        f64::from(peak_nits) * f64::from(ys).powf(f64::from(gamma) - 1.0)
    } else {
        0.0
    };
    for c in rgb {
        *c = (f64::from(*c) * gain) as f32;
    }
}

/// Inverse HLG OOTF: display-linear nits back to scene-linear RGB.
fn hlg_inverse_ootf(rgb: &mut [f32], peak_nits: f32) {
    let gamma = hlg_system_gamma(peak_nits);
    let yd = REC2020_LUMA[0] * rgb[0] + REC2020_LUMA[1] * rgb[1] + REC2020_LUMA[2] * rgb[2];
    // Below the least normal f32 the gain underflows to 0 and c/0 is
    // infinite (Pass 98 C16): black, as at 0.
    if yd.is_nan() || yd < f32::MIN_POSITIVE {
        for c in rgb {
            *c = 0.0;
        }
        return;
    }
    let ys = (f64::from(yd) / f64::from(peak_nits)).powf(1.0 / f64::from(gamma));
    let gain = f64::from(peak_nits) * ys.powf(f64::from(gamma) - 1.0);
    for c in rgb {
        *c = (f64::from(*c) / gain) as f32;
    }
}

// ── Signal ↔ nits ───────────────────────────────────────────────────────────

/// Decode a PQ or HLG signal (normalised `0..=1`, `channels` = 1 or 3
/// interleaved) into absolute nits, in place. For HLG, `peak_nits` is the
/// nominal display peak the OOTF is evaluated for.
pub fn signal_to_nits(
    buf: &mut [f32],
    channels: u8,
    transfer: u8,
    peak_nits: f32,
) -> Result<(), PixlError> {
    match transfer {
        16 => {
            for v in buf.iter_mut() {
                *v = pq_eotf(*v);
            }
        }
        18 => {
            for v in buf.iter_mut() {
                *v = hlg_inverse_oetf(*v);
            }
            match channels {
                3 => {
                    for px in buf.as_chunks_mut::<3>().0 {
                        hlg_ootf(px, peak_nits);
                    }
                }
                _ => {
                    let gamma = f64::from(hlg_system_gamma(peak_nits));
                    for v in buf.iter_mut() {
                        *v = (f64::from(peak_nits) * f64::from(*v).powf(gamma)) as f32;
                    }
                }
            }
        }
        other => {
            return Err(PixlError::color(
                "tone map",
                format!("transfer characteristic {other} is not PQ (16) or HLG (18)"),
            ));
        }
    }
    Ok(())
}

/// The inverse of [`signal_to_nits`]: absolute nits to a PQ or HLG signal.
/// Used to *produce* HDR test material, so the decode side can be checked
/// against something known.
pub fn nits_to_signal(
    buf: &mut [f32],
    channels: u8,
    transfer: u8,
    peak_nits: f32,
) -> Result<(), PixlError> {
    match transfer {
        16 => {
            for v in buf.iter_mut() {
                *v = pq_inverse_eotf(*v);
            }
        }
        18 => {
            match channels {
                3 => {
                    for px in buf.as_chunks_mut::<3>().0 {
                        hlg_inverse_ootf(px, peak_nits);
                    }
                }
                _ => {
                    let gamma = f64::from(hlg_system_gamma(peak_nits));
                    for v in buf.iter_mut() {
                        *v = (f64::from((*v).max(0.0)) / f64::from(peak_nits)).powf(1.0 / gamma)
                            as f32;
                    }
                }
            }
            for v in buf.iter_mut() {
                *v = hlg_oetf(*v);
            }
        }
        other => {
            return Err(PixlError::color(
                "encode hdr",
                format!("transfer characteristic {other} is not PQ (16) or HLG (18)"),
            ));
        }
    }
    Ok(())
}

// ── Primaries ───────────────────────────────────────────────────────────────

pub(crate) type Mat3 = [[f64; 3]; 3];
const D65: [f64; 2] = [0.3127, 0.3290];

/// Chromaticities for the H.273 primaries this module converts between.
pub(crate) fn primaries_of_code(code: u8) -> Option<[[f64; 2]; 3]> {
    Some(match code {
        1 => [[0.640, 0.330], [0.300, 0.600], [0.150, 0.060]],
        9 => [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
        12 => [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
        _ => return None,
    })
}

/// Chromaticities of a named target space, where it has RGB primaries.
pub(crate) fn primaries_of_space(space: &ColourSpaceRef) -> Option<[[f64; 2]; 3]> {
    match space {
        ColourSpaceRef::Srgb | ColourSpaceRef::LinearSrgb | ColourSpaceRef::Rec709 => {
            primaries_of_code(1)
        }
        ColourSpaceRef::DisplayP3 | ColourSpaceRef::LinearDisplayP3 => primaries_of_code(12),
        ColourSpaceRef::Rec2020 | ColourSpaceRef::Rec2100Pq | ColourSpaceRef::Rec2100Hlg => {
            primaries_of_code(9)
        }
        ColourSpaceRef::AdobeRgb => Some([[0.640, 0.330], [0.210, 0.710], [0.150, 0.060]]),
        ColourSpaceRef::PixlRgb | ColourSpaceRef::LinearPixlRgb => {
            Some(crate::color::pixlrgb::PRIMARIES_XY)
        }
        // A log space's primaries are stated with its own white (ACEScct's
        // is not D65), and nothing that reads chromaticities here (gamut
        // compression, a tone map's target, a blend's tone scale) takes a
        // grading-only space; its luminance is `luma_weights`'.
        ColourSpaceRef::GenericGray22
        | ColourSpaceRef::Icc(_)
        | ColourSpaceRef::AcesCct
        | ColourSpaceRef::DavinciIntermediate
        | ColourSpaceRef::PixlLog
        | ColourSpaceRef::Camera(_) => None,
    }
}

/// Refuse source primaries this module cannot express in Rec.2020.
pub fn check_source_primaries(code: u8) -> Result<(), PixlError> {
    if primaries_of_code(code).is_some() {
        Ok(())
    } else {
        Err(PixlError::color(
            "tone map",
            format!("colour primaries {code} are not BT.709 (1), BT.2020 (9) or Display P3 (12)"),
        ))
    }
}

pub(crate) fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

pub(crate) fn invert(m: &Mat3) -> Mat3 {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = 1.0 / det;
    [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ]
}

/// RGB → XYZ for the given chromaticities and a D65 white, by the usual
/// construction: scale the primaries' XYZ so that RGB (1,1,1) lands on white.
pub(crate) fn rgb_to_xyz(p: [[f64; 2]; 3]) -> Mat3 {
    let col = |xy: [f64; 2]| [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]];
    let (r, g, b) = (col(p[0]), col(p[1]), col(p[2]));
    let w = col(D65);
    let m = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
    let inv = invert(&m);
    let s: Vec<f64> = (0..3)
        .map(|i| (0..3).map(|j| inv[i][j] * w[j]).sum())
        .collect();
    [
        [r[0] * s[0], g[0] * s[1], b[0] * s[2]],
        [r[1] * s[0], g[1] * s[1], b[1] * s[2]],
        [r[2] * s[0], g[2] * s[1], b[2] * s[2]],
    ]
}

pub(crate) fn apply_matrix(buf: &mut [f32], m: &Mat3) {
    for px in buf.as_chunks_mut::<3>().0 {
        let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
        px[0] = (m[0][0] * r + m[0][1] * g + m[0][2] * b) as f32;
        px[1] = (m[1][0] * r + m[1][1] * g + m[1][2] * b) as f32;
        px[2] = (m[2][0] * r + m[2][1] * g + m[2][2] * b) as f32;
    }
}

/// Move linear RGB from H.273 primaries `code` into Rec.2020, in place
/// (the tests' reference move).
#[cfg(test)]
pub(crate) fn to_rec2020(buf: &mut [f32], code: u8) -> Result<(), PixlError> {
    if code == 9 {
        return Ok(());
    }
    check_source_primaries(code)?;
    let from = rgb_to_xyz(primaries_of_code(code).unwrap_or_default());
    let to = invert(&rgb_to_xyz(primaries_of_code(9).unwrap_or_default()));
    apply_matrix(buf, &mul(&to, &from));
    Ok(())
}

/// Move linear RGB from H.273 primaries `code` into the working space
/// (linear PixlRGB), in place: how a decoded PQ/HLG signal enters it.
pub(crate) fn to_working(buf: &mut [f32], code: u8) -> Result<(), PixlError> {
    check_source_primaries(code)?;
    let Some(p) = primaries_of_code(code) else {
        return Ok(());
    };
    apply_matrix(buf, &pixlrgb::from_primaries(p));
    Ok(())
}

/// Move linear working-space RGB into the primaries of `space`, in place.
/// The values may leave `0..=1` — that is what gamut compression is for.
pub(crate) fn working_to(buf: &mut [f32], space: &ColourSpaceRef) -> Result<(), PixlError> {
    let Some(target) = primaries_of_space(space) else {
        return Err(PixlError::color(
            "gamut map",
            format!("{} has no RGB primaries to map into", space.name()),
        ));
    };
    apply_matrix(buf, &pixlrgb::into_primaries(target));
    Ok(())
}

/// The luminance weights (the Y row of RGB → XYZ) for `space`'s primaries.
pub fn luma_weights(space: &ColourSpaceRef) -> Option<[f32; 3]> {
    if let Some(curve) = crate::color::log::LogCurve::of(space) {
        return Some(curve.luma());
    }
    let m = rgb_to_xyz(primaries_of_space(space)?);
    Some([m[1][0] as f32, m[1][1] as f32, m[1][2] as f32])
}

// ── Tone mapping ────────────────────────────────────────────────────────────

/// The Uncharted 2 filmic curve.
fn hable(x: f32) -> f32 {
    const A: f32 = 0.15;
    const B: f32 = 0.50;
    const C: f32 = 0.10;
    const D: f32 = 0.20;
    const E: f32 = 0.02;
    const F: f32 = 0.30;
    ((x * (A * x + C * B) + D * E) / (x * (A * x + B) + D * F)) - E / F
}

/// BT.2390 EETF on a PQ-encoded sample, mapping the source range
/// `0..=src_max` onto `0..=tgt_max` with a Hermite knee. Both bounds are PQ
/// signal values; black is taken as 0 nits on both sides, which removes the
/// standard's toe term.
fn bt2390(e: f32, src_max: f32, tgt_max: f32) -> f32 {
    let e1 = e / src_max;
    let max_t = tgt_max / src_max;
    let ks = 1.5 * max_t - 0.5;
    let e2 = if e1 < ks || ks >= 1.0 {
        e1
    } else {
        let t = (e1 - ks) / (1.0 - ks);
        let (t2, t3) = (t * t, t * t * t);
        (2.0 * t3 - 3.0 * t2 + 1.0) * ks
            + (t3 - 2.0 * t2 + t) * (1.0 - ks)
            + (-2.0 * t3 + 3.0 * t2) * max_t
    };
    e2 * src_max
}

/// One operator's curve, resolved against its peaks: absolute nits in,
/// linear light relative to the target's white out, in `0..=1`.
pub(crate) struct Curve {
    operator: ToneMapOperator,
    pub(crate) target: f32,
    /// Reinhard's white², in target-relative units.
    pub(crate) w2: f32,
    /// Hable's curve at the source peak.
    pub(crate) norm: f32,
    /// BT.2390's source and target peaks as PQ signals.
    pub(crate) src_max: f32,
    pub(crate) tgt_max: f32,
}

impl Curve {
    pub(crate) fn new(
        operator: ToneMapOperator,
        source_peak_nits: f32,
        target_peak_nits: f32,
    ) -> Curve {
        let target = target_peak_nits.max(f32::MIN_POSITIVE);
        // In target-relative units, the source peak sits here.
        let white = (source_peak_nits / target).max(1.0);
        Curve {
            operator,
            target,
            w2: white * white,
            norm: hable(white),
            src_max: pq_inverse_eotf(source_peak_nits.max(target)),
            tgt_max: pq_inverse_eotf(target),
        }
    }

    #[inline]
    fn at(&self, v: f32) -> f32 {
        let target = self.target;
        match self.operator {
            ToneMapOperator::Clip => (v / target).clamp(0.0, 1.0),
            ToneMapOperator::Reinhard => {
                let x = (v / target).max(0.0);
                (x * (1.0 + x / self.w2) / (1.0 + x)).min(1.0)
            }
            ToneMapOperator::Hable => {
                let x = (v / target).max(0.0);
                (hable(x) / self.norm).clamp(0.0, 1.0)
            }
            ToneMapOperator::Bt2390 => {
                let e = pq_inverse_eotf(v.max(0.0));
                (pq_eotf(bt2390(e, self.src_max, self.tgt_max)) / target).clamp(0.0, 1.0)
            }
        }
    }

    /// One pixel through the curve by a single factor, `curve(s) / s` for
    /// its summary `s` (its brightest channel or its luminance); one with
    /// nothing above zero is scaled as `Clip` would scale it.
    #[inline]
    fn scale(&self, px: &mut [f32], s: f32) {
        let k = if s > 0.0 {
            self.at(s) / s
        } else {
            1.0 / self.target
        };
        for c in px.iter_mut() {
            *c *= k;
        }
    }
}

/// Bring absolute nits (`channels` 1 or 3, linear Rec.2020) down to
/// normalised linear light for a display whose white is `target_peak_nits`,
/// with the named operator applied as `mode` says. `PerChannel` is each
/// sample through the curve, clamped to `0..=1`, as every classic curve
/// does; `MaxRgb` and `Luminance` scale a pixel by one factor and leave what
/// falls outside `0..=1` to the gamut step that follows. A one-channel
/// buffer is per sample whatever the mode.
pub fn tone_map(
    buf: &mut [f32],
    channels: u8,
    operator: ToneMapOperator,
    mode: ToneMapMode,
    source_peak_nits: f32,
    target_peak_nits: f32,
) {
    let curve = Curve::new(operator, source_peak_nits, target_peak_nits);
    match mode {
        _ if channels != 3 => {
            for v in buf.iter_mut() {
                *v = curve.at(*v);
            }
        }
        ToneMapMode::PerChannel => {
            for v in buf.iter_mut() {
                *v = curve.at(*v);
            }
        }
        ToneMapMode::MaxRgb => {
            for px in buf.as_chunks_mut::<3>().0 {
                let m = px[0].max(px[1]).max(px[2]);
                curve.scale(px, m);
            }
        }
        ToneMapMode::Luminance => {
            let w = luma_weights(&ColourSpaceRef::Rec2020).unwrap_or(REC2020_LUMA);
            for px in buf.as_chunks_mut::<3>().0 {
                let y = w[0] * px[0] + w[1] * px[1] + w[2] * px[2];
                curve.scale(px, y);
            }
        }
    }
}

// ── Expansion (SDR → HDR) ───────────────────────────────────────────────────

/// BT.2446-1 § 4.2 Table 4: the luma expansion exponent for `Y'' = 255 Y'`.
fn bt2446a_exponent(y2: f32) -> f32 {
    const T: f32 = 70.0;
    if y2 <= T {
        1.8712e-5 * y2 * y2 - 2.7334e-3 * y2 + 1.3141
    } else {
        2.8305e-6 * y2 * y2 - 7.4622e-4 * y2 + 1.2528
    }
}

/// BT.2446-1 Method A on one pixel: linear Rec.2020 with SDR white at 1.0 in
/// (a reference 100 cd/m² display), absolute nits out. The report's `L_max`
/// is 1000 cd/m²; SDR white lands there.
fn bt2446a_pixel(px: &mut [f32; 3]) {
    const L_MAX: f32 = 1000.0;
    // BT.2020 Table 4 non-constant luminance Y'C'bC'r on the gamma-2.4
    // (BT.1886) encoded signal.
    let enc = |v: f32| v.clamp(0.0, 1.0).powf(1.0 / 2.4);
    let (r, g, b) = (enc(px[0]), enc(px[1]), enc(px[2]));
    let y = 0.2627 * r + 0.6780 * g + 0.0593 * b;
    let cb = (b - y) / 1.8814;
    let cr = (r - y) / 1.4746;

    let y2 = 255.0 * y;
    let y_hdr = if y2 > 0.0 {
        y2.powf(bt2446a_exponent(y2))
    } else {
        0.0
    };
    let sc = if y > 0.0 { 1.075 * y_hdr / y } else { 1.0 };
    let (cb, cr) = (cb * sc, cr * sc);

    let dec = |v: f32| (v.clamp(0.0, L_MAX) / L_MAX).powf(2.4) * L_MAX;
    px[0] = dec(y_hdr + 1.4746 * cr);
    px[1] = dec(y_hdr - 0.16455 * cb - 0.57135 * cr);
    px[2] = dec(y_hdr + 1.8814 * cb);
}

/// Take linear Rec.2020 with SDR white at 1.0 to absolute nits by BT.2446
/// Method A, in place. `channels` is 1 or 3.
pub(crate) fn bt2446a(buf: &mut [f32], channels: u8) {
    if channels == 3 {
        buf.as_chunks_mut::<3>()
            .0
            .iter_mut()
            .for_each(bt2446a_pixel);
    } else {
        // One channel: the luma path alone, chroma being zero.
        for v in buf.iter_mut() {
            let mut px = [*v, *v, *v];
            bt2446a_pixel(&mut px);
            *v = px[1];
        }
    }
}

// ── The HDR limit ───────────────────────────────────────────────────────────

/// The largest knee a roll-off from `source_max_nits` down to `peak_nits` can
/// have and stay monotone, in nits: BT.2390's own, `KS = 1.5·M − 0.5` in the
/// PQ domain normalised by the source maximum. Zero or less when no knee
/// works (the peak is too far below the source maximum).
pub(crate) fn largest_rolloff_knee(peak_nits: f32, source_max_nits: f32) -> f32 {
    let s = pq_inverse_eotf_f64(source_max_nits as f64);
    let m = pq_inverse_eotf_f64(peak_nits as f64) / s;
    let ks = 1.5 * m - 0.5;
    if ks <= 0.0 {
        return 0.0;
    }
    pq_eotf_f64(ks * s) as f32
}

/// An [`HdrLimit`](crate::color::HdrLimit) resolved against its peak: the
/// numbers the roll-off needs, worked out once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Limit {
    named: crate::color::HdrLimit,
    peak: f32,
    rolloff: Option<Rolloff>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Rolloff {
    knee: f32,
    source_max: f32,
    /// `PQ⁻¹(source_max)`, and the knee and peak in units of it.
    s: f64,
    ks: f64,
    m: f64,
}

impl Limit {
    pub(crate) fn new(limit: crate::color::HdrLimit, peak_nits: f32) -> Self {
        let rolloff = match limit {
            crate::color::HdrLimit::Clip => None,
            crate::color::HdrLimit::Rolloff {
                knee_nits,
                source_max_nits,
            } => {
                let s = pq_inverse_eotf_f64(source_max_nits as f64);
                Some(Rolloff {
                    knee: knee_nits,
                    source_max: source_max_nits,
                    s,
                    ks: pq_inverse_eotf_f64(knee_nits as f64) / s,
                    m: pq_inverse_eotf_f64(peak_nits as f64) / s,
                })
            }
        };
        Limit {
            named: limit,
            peak: peak_nits,
            rolloff,
        }
    }

    /// A clip at `peak_nits`: what every HDR egress did before limits were
    /// named, and what a tone map into an HDR space still does.
    pub(crate) fn clip(peak_nits: f32) -> Self {
        Limit::new(crate::color::HdrLimit::Clip, peak_nits)
    }

    pub(crate) fn peak(&self) -> f32 {
        self.peak
    }

    /// The limit as the request named it.
    pub(crate) fn named(&self) -> crate::color::HdrLimit {
        self.named
    }

    /// One sample in nits through the limit, and whether the limit changed
    /// it (a value above the peak for a clip, above the knee for a roll-off;
    /// a negative clamped to black does not count). `Clip` is exactly the
    /// `clamp(0, peak)` the egress has always done.
    #[inline]
    pub(crate) fn apply(&self, v: f32) -> (f32, bool) {
        match &self.rolloff {
            None => (v.clamp(0.0, self.peak), v > self.peak),
            Some(r) => {
                if v <= r.knee {
                    (v.max(0.0), false)
                } else if v >= r.source_max {
                    (self.peak, true)
                } else {
                    let e = pq_inverse_eotf_f64(v as f64) / r.s;
                    let t = (e - r.ks) / (1.0 - r.ks);
                    let (t2, t3) = (t * t, t * t * t);
                    let e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * r.ks
                        + (t3 - 2.0 * t2 + t) * (1.0 - r.ks)
                        + (-2.0 * t3 + 3.0 * t2) * r.m;
                    ((pq_eotf_f64(e2 * r.s) as f32).min(self.peak), true)
                }
            }
        }
    }

    /// The limit as the GPU's `limit_apply` reads it (`master.wgsl`): a
    /// roll-off flag, the peak, then the roll-off's knee, source maximum,
    /// `s`, `ks` and `m` (0 for a clip).
    pub(crate) fn words(&self) -> [f32; 7] {
        match &self.rolloff {
            None => [0.0, self.peak, 0.0, 0.0, 0.0, 0.0, 0.0],
            Some(r) => [
                1.0,
                self.peak,
                r.knee,
                r.source_max,
                r.s as f32,
                r.ks as f32,
                r.m as f32,
            ],
        }
    }

    /// Every sample of `buf` (nits) through the limit, in place; returns how
    /// many it changed.
    pub(crate) fn apply_all(&self, buf: &mut [f32]) -> u64 {
        let mut limited = 0;
        for v in buf.iter_mut() {
            let (out, hit) = self.apply(*v);
            *v = out;
            limited += u64::from(hit);
        }
        limited
    }
}

/// The headroom plane of a buffer in nits (`channels` 1 or 3, Rec.2020): per
/// pixel `clamp(log2(Y / white) / stops, 0, 1)`, with `Y` the luminance
/// (`luma_weights(Rec2020)`, or the one channel of a grey buffer). 0 at and
/// below white, 1 at `stops` stops above it and beyond.
pub(crate) fn headroom_plane(nits: &[f32], channels: u8, white_nits: f32, stops: f32) -> Vec<f32> {
    let weights = luma_weights(&ColourSpaceRef::Rec2020).unwrap_or(REC2020_LUMA);
    let ch = channels.max(1) as usize;
    nits.chunks_exact(ch)
        .map(|px| {
            let y = if ch == 3 {
                weights[0] * px[0] + weights[1] * px[1] + weights[2] * px[2]
            } else {
                px[0]
            };
            // Guarded before the logarithm: `log2` of 0 is −∞ and of a
            // negative NaN, and `clamp` would pass a NaN straight through.
            if y > white_nits {
                ((y / white_nits).log2() / stops).min(1.0)
            } else {
                0.0
            }
        })
        .collect()
}

/// MaxCLL and MaxFALL of a buffer in nits (`channels` 1 or 3): the brightest
/// channel of any pixel, and the mean over pixels of each pixel's brightest
/// channel — the two numbers a `clli` box states, measured rather than copied.
pub fn light_level(buf: &[f32], channels: u8) -> (f32, f32) {
    light_level_in(buf, channels, None)
}

/// [`light_level`] of `buf` moved by `m` (three channels), without moving
/// it: each pixel is moved exactly as [`apply_matrix`] would move it, so the
/// answer is the moved buffer's, bit for bit. A light level belongs to the
/// primaries an output states, which need not be the buffer's.
pub(crate) fn light_level_in(buf: &[f32], channels: u8, m: Option<&Mat3>) -> (f32, f32) {
    let ch = channels.max(1) as usize;
    let mut max_cll = 0f32;
    let mut sum = 0f64;
    let mut count = 0u64;
    for px in buf.chunks_exact(ch) {
        let moved;
        let px = match m {
            Some(m) if ch == 3 => {
                let (r, g, b) = (px[0] as f64, px[1] as f64, px[2] as f64);
                moved = [
                    (m[0][0] * r + m[0][1] * g + m[0][2] * b) as f32,
                    (m[1][0] * r + m[1][1] * g + m[1][2] * b) as f32,
                    (m[2][0] * r + m[2][1] * g + m[2][2] * b) as f32,
                ];
                &moved[..]
            }
            _ => px,
        };
        let m = px.iter().fold(0f32, |a, &v| a.max(v));
        max_cll = max_cll.max(m);
        sum += m as f64;
        count += 1;
    }
    let max_fall = if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    };
    (max_cll, max_fall)
}

// ── Gamut ───────────────────────────────────────────────────────────────────

/// Pull out-of-gamut colours back inside `0..=1` without changing their
/// luminance or hue: each pixel's chroma (its distance from its own luminance)
/// is scaled down along a soft knee that starts at 80% of the way to the gamut
/// boundary and approaches the boundary asymptotically. In-gamut colours below
/// the knee are untouched; nothing is flattened to the boundary the way a clip
/// would. Values that are still marginally outside after the knee are clipped.
pub fn compress_gamut(buf: &mut [f32], luma: [f32; 3], gamut: GamutMap) {
    const KNEE: f32 = 0.8;
    for px in buf.as_chunks_mut::<3>().0 {
        if gamut == GamutMap::Compress {
            let y = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
            if y > 0.0 && y < 1.0 {
                // How far along the chroma axis the gamut boundary sits, as a
                // fraction of this pixel's chroma; > 1 means out of gamut.
                let mut r = 0f32;
                for c in px.iter() {
                    let d = c - y;
                    let bound = if d > 0.0 { 1.0 - y } else { y };
                    if bound > 0.0 {
                        r = r.max(d.abs() / bound);
                    }
                }
                if r > KNEE {
                    let r_out = KNEE + (1.0 - KNEE) * (1.0 - (-(r - KNEE) / (1.0 - KNEE)).exp());
                    let scale = r_out / r;
                    for c in px.iter_mut() {
                        *c = y + (*c - y) * scale;
                    }
                }
            }
        }
        for c in px.iter_mut() {
            *c = c.clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
/// Move linear Rec.2020 RGB into the primaries of `space`, in place. The values
/// may leave `0..=1` — that is what gamut compression is for.
pub fn rec2020_to(buf: &mut [f32], space: &ColourSpaceRef) -> Result<(), PixlError> {
    let Some(target) = primaries_of_space(space) else {
        return Err(PixlError::color(
            "gamut map",
            format!("{} has no RGB primaries to map into", space.name()),
        ));
    };
    let from = rgb_to_xyz(primaries_of_code(9).unwrap_or_default());
    let to = invert(&rgb_to_xyz(target));
    apply_matrix(buf, &mul(&to, &from));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tone_map` before it took a mode, verbatim: what `PerChannel` (and a
    /// one-channel buffer under any mode) must stay, bit for bit.
    fn tone_map_as_it_was(
        buf: &mut [f32],
        operator: ToneMapOperator,
        source_peak_nits: f32,
        target_peak_nits: f32,
    ) {
        let target = target_peak_nits.max(f32::MIN_POSITIVE);
        // In target-relative units, the source peak sits here.
        let white = (source_peak_nits / target).max(1.0);

        match operator {
            ToneMapOperator::Clip => {
                for v in buf.iter_mut() {
                    *v = (*v / target).clamp(0.0, 1.0);
                }
            }
            ToneMapOperator::Reinhard => {
                let w2 = white * white;
                for v in buf.iter_mut() {
                    let x = (*v / target).max(0.0);
                    *v = (x * (1.0 + x / w2) / (1.0 + x)).min(1.0);
                }
            }
            ToneMapOperator::Hable => {
                let norm = hable(white);
                for v in buf.iter_mut() {
                    let x = (*v / target).max(0.0);
                    *v = (hable(x) / norm).clamp(0.0, 1.0);
                }
            }
            ToneMapOperator::Bt2390 => {
                let src_max = pq_inverse_eotf(source_peak_nits.max(target));
                let tgt_max = pq_inverse_eotf(target);
                for v in buf.iter_mut() {
                    let e = pq_inverse_eotf(v.max(0.0));
                    *v = (pq_eotf(bt2390(e, src_max, tgt_max)) / target).clamp(0.0, 1.0);
                }
            }
        }
    }

    const OPERATORS: [ToneMapOperator; 4] = [
        ToneMapOperator::Bt2390,
        ToneMapOperator::Hable,
        ToneMapOperator::Reinhard,
        ToneMapOperator::Clip,
    ];

    #[test]
    fn per_channel_is_the_tone_map_as_it_was_bit_for_bit() {
        // Nits from below black to past the peak, a dense ramp and the
        // awkward values.
        let mut nits: Vec<f32> = (0..30_000).map(|i| (i as f32 * 0.37).powf(1.3)).collect();
        nits.extend([
            -5.0,
            -0.0,
            0.0,
            1e-30,
            f32::MIN_POSITIVE,
            0.5,
            203.0,
            1000.0,
            1e5,
        ]);
        nits.truncate(nits.len() / 3 * 3);
        for op in OPERATORS {
            for (src, tgt) in [
                (1000.0, 203.0),
                (4000.0, 100.0),
                (203.0, 203.0),
                (100.0, 203.0),
            ] {
                let mut want = nits.clone();
                tone_map_as_it_was(&mut want, op, src, tgt);
                let mut got = nits.clone();
                tone_map(&mut got, 3, op, ToneMapMode::PerChannel, src, tgt);
                assert!(
                    want.iter()
                        .zip(&got)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{op:?} {src} → {tgt}"
                );
                // One channel has one sample: every mode is per sample.
                for mode in [ToneMapMode::MaxRgb, ToneMapMode::Luminance] {
                    let mut grey = nits.clone();
                    tone_map(&mut grey, 1, op, mode, src, tgt);
                    assert!(
                        want.iter()
                            .zip(&grey)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }

    #[test]
    fn max_rgb_and_luminance_keep_the_colour_and_roll_off_its_summary() {
        let w = luma_weights(&ColourSpaceRef::Rec2020).unwrap();
        let y = |p: &[f32]| w[0] * p[0] + w[1] * p[1] + w[2] * p[2];
        // A flame orange from shadow to well past the peak, a neutral and black.
        let px: Vec<f32> = [5.0f32, 80.0, 203.0, 600.0, 2000.0, 9000.0]
            .iter()
            .flat_map(|&l| [l, 0.45 * l, 0.08 * l])
            .chain([400.0, 400.0, 400.0, 0.0, 0.0, 0.0])
            .collect();
        for op in OPERATORS {
            let curve = |v: f32| {
                let mut b = [v];
                tone_map_as_it_was(&mut b, op, 1000.0, 203.0);
                b[0]
            };
            for mode in [ToneMapMode::MaxRgb, ToneMapMode::Luminance] {
                let mut got = px.clone();
                tone_map(&mut got, 3, op, mode, 1000.0, 203.0);
                for (o, i) in got.as_chunks::<3>().0.iter().zip(px.as_chunks::<3>().0) {
                    let m = i[0].max(i[1]).max(i[2]);
                    if m == 0.0 {
                        assert_eq!(o, &[0.0, 0.0, 0.0]);
                        continue;
                    }
                    // One factor for the pixel: the channels keep their ratios.
                    for c in 0..3 {
                        assert!((o[c] * m - i[c] * o[0].max(o[1]).max(o[2])).abs() < 1e-5 * m);
                    }
                    let (summary, done) = match mode {
                        ToneMapMode::MaxRgb => (m, o[0].max(o[1]).max(o[2])),
                        _ => (y(i), y(o)),
                    };
                    let want = curve(summary);
                    assert!(
                        (done - want).abs() < 2e-6 * want.max(1.0),
                        "{op:?} {mode:?} {i:?}: {done} {want}"
                    );
                }
                // MaxRgb never passes the target's white; Luminance can, in a
                // channel, for the gamut step to settle.
                if mode == ToneMapMode::MaxRgb {
                    assert!(got.iter().all(|&v| v <= 1.0 + 1e-6), "{op:?}: {got:?}");
                }
            }
        }
    }

    #[test]
    fn pq_hits_its_anchor_points_and_inverts() {
        assert!((pq_eotf(0.0)).abs() < 1e-3);
        assert!((pq_eotf(1.0) - 10_000.0).abs() < 1.0);
        // The well-known reference values: PQ 0.508 ≈ 100 nits, 0.751 ≈ 1000 nits.
        assert!((pq_eotf(0.508) - 100.0).abs() < 1.5, "{}", pq_eotf(0.508));
        assert!(
            (pq_eotf(0.7518) - 1000.0).abs() < 5.0,
            "{}",
            pq_eotf(0.7518)
        );
        for nits in [0.5f32, 10.0, 203.0, 1000.0, 4000.0] {
            let back = pq_eotf(pq_inverse_eotf(nits));
            assert!((back - nits).abs() / nits < 1e-3, "{nits} → {back}");
        }
    }

    #[test]
    fn hlg_inverts_and_the_ootf_reaches_the_display_peak() {
        for e in [0.1f32, 0.5, 0.75, 1.0] {
            let back = hlg_oetf(hlg_inverse_oetf(e));
            assert!((back - e).abs() < 1e-4, "{e} → {back}");
        }
        assert!(
            (hlg_inverse_oetf(1.0) - 1.0).abs() < 1e-4,
            "signal 1.0 is scene white"
        );
        let mut white = [1.0f32, 1.0, 1.0];
        hlg_ootf(&mut white, 1000.0);
        assert!(
            (white[1] - 1000.0).abs() < 1.0,
            "scene white displays at the peak: {white:?}"
        );
        let mut px = [0.2f32, 0.5, 0.1];
        let original = px;
        hlg_ootf(&mut px, 1000.0);
        hlg_inverse_ootf(&mut px, 1000.0);
        for (a, b) in px.iter().zip(original) {
            assert!((a - b).abs() < 1e-4, "{px:?} vs {original:?}");
        }
        assert!((hlg_system_gamma(1000.0) - 1.2).abs() < 1e-6);
    }

    /// BT.2408's reference levels: HLG 75 % is graphics white, 203 cd/m² on a
    /// 1000 cd/m² display, 38 % is 18 % grey's 26, PQ 0.5807 is 203. A
    /// saturated pixel is BT.2100's OOTF, α·Ys^(γ−1)·E.
    #[test]
    fn hlg_and_pq_signals_decode_to_bt2408s_reference_levels() {
        for (signal, nits) in [(0.75f32, 203.0f32), (0.38, 26.0)] {
            let mut grey = vec![signal; 3];
            signal_to_nits(&mut grey, 3, 18, 1000.0).unwrap();
            assert!((grey[0] - nits).abs() < 0.5, "{signal} → {}", grey[0]);
        }
        assert!((pq_eotf(0.5807) - 203.0).abs() < 0.5);

        let signal = [0.75f64, 0.38, 0.1];
        let (a, b, c) = (0.17883277f64, 0.28466892, 0.55991073);
        let scene = signal.map(|e| {
            if e <= 0.5 {
                e * e / 3.0
            } else {
                (((e - c) / a).exp() + b) / 12.0
            }
        });
        let ys = 0.2627 * scene[0] + 0.6780 * scene[1] + 0.0593 * scene[2];
        let mut got = signal.map(|v| v as f32);
        signal_to_nits(&mut got, 3, 18, 1000.0).unwrap();
        for (got, e) in got.iter().zip(scene) {
            let want = 1000.0 * ys.powf(0.2) * e;
            assert!((f64::from(*got) - want).abs() < 0.01, "{got} vs {want}");
        }
    }

    /// Each curve against its own formula, computed in `f64`: BT.2390's
    /// EETF, extended Reinhard and Uncharted 2's filmic curve.
    #[test]
    fn the_tone_curves_follow_their_formulas_inside_the_range() {
        let pq = |nits: f64| {
            let y = (nits / 10_000.0).powf(2610.0 / 16384.0);
            ((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y)).powf(78.84375)
        };
        let unpq = |e: f64| {
            let p = e.powf(1.0 / 78.84375);
            10_000.0
                * ((p - 0.8359375).max(0.0) / (18.8515625 - 18.6875 * p)).powf(16384.0 / 2610.0)
        };
        let bt2390 = |nits: f64| {
            let (e, max) = (pq(nits) / pq(1000.0), pq(203.0) / pq(1000.0));
            let ks = 1.5 * max - 0.5;
            let p = if e < ks {
                e
            } else {
                let t = (e - ks) / (1.0 - ks);
                (2.0 * t.powi(3) - 3.0 * t * t + 1.0) * ks
                    + (t.powi(3) - 2.0 * t * t + t) * (1.0 - ks)
                    + (-2.0 * t.powi(3) + 3.0 * t * t) * max
            };
            unpq(p * pq(1000.0)) / 203.0
        };
        let w = 1000.0 / 203.0;
        let reinhard = |nits: f64| {
            let x = nits / 203.0;
            x * (1.0 + x / (w * w)) / (1.0 + x)
        };
        let filmic =
            |x: f64| (x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.5) + 0.06) - 0.02 / 0.3;
        let hable = |nits: f64| filmic(nits / 203.0) / filmic(w);
        let cases: [(ToneMapOperator, &dyn Fn(f64) -> f64); 3] = [
            (ToneMapOperator::Bt2390, &bt2390),
            (ToneMapOperator::Reinhard, &reinhard),
            (ToneMapOperator::Hable, &hable),
        ];
        for (op, formula) in cases {
            for nits in [50.0f32, 203.0, 600.0] {
                let mut v = [nits];
                tone_map(&mut v, 1, op, ToneMapMode::PerChannel, 1000.0, 203.0);
                let want = formula(f64::from(nits));
                assert!(
                    (f64::from(v[0]) - want).abs() < 1e-5,
                    "{op:?} {nits}: {} vs {want}",
                    v[0]
                );
            }
        }
    }

    #[test]
    fn rec2020_and_bt709_agree_on_white_and_disagree_on_red() {
        let mut white = vec![1.0f32, 1.0, 1.0];
        to_rec2020(&mut white, 1).unwrap();
        for c in &white {
            assert!(
                (c - 1.0).abs() < 1e-3,
                "D65 white must stay white: {white:?}"
            );
        }
        let mut red = vec![1.0f32, 0.0, 0.0];
        to_rec2020(&mut red, 1).unwrap();
        assert!(
            red[0] < 0.7 && red[1] > 0.0,
            "BT.709 red is inside Rec.2020: {red:?}"
        );
        let mut back = red.clone();
        rec2020_to(&mut back, &ColourSpaceRef::Srgb).unwrap();
        assert!(
            (back[0] - 1.0).abs() < 1e-3 && back[1].abs() < 1e-3,
            "round trip: {back:?}"
        );
        assert!(check_source_primaries(5).is_err());
    }

    #[test]
    fn every_operator_maps_black_to_black_and_the_peak_to_at_most_white() {
        for op in [
            ToneMapOperator::Bt2390,
            ToneMapOperator::Hable,
            ToneMapOperator::Reinhard,
            ToneMapOperator::Clip,
        ] {
            let mut v = vec![0.0f32, 50.0, 203.0, 1000.0, 4000.0];
            tone_map(&mut v, 1, op, ToneMapMode::PerChannel, 1000.0, 203.0);
            assert!(v[0].abs() < 1e-6, "{op:?}: black → {}", v[0]);
            assert!(v[4] <= 1.0 + 1e-6, "{op:?}: above-peak → {}", v[4]);
            assert!(
                v.windows(2).all(|w| w[0] <= w[1] + 1e-6),
                "{op:?} is not monotonic: {v:?}"
            );
            // 1000 nits into a 203-nit display must be compressed, not clipped
            // flat: the target white (203 nits) has to land below 1.0 to leave
            // room for the highlights above it. Only Clip flattens them.
            if op != ToneMapOperator::Clip {
                assert!(
                    v[2] < 1.0,
                    "{op:?} clipped everything above the target white: {v:?}"
                );
                assert!(v[1] > 0.0 && v[1] < v[2]);
            }
            // BT.2390 by definition lands the source peak exactly on the target peak.
            if op == ToneMapOperator::Bt2390 {
                assert!((v[3] - 1.0).abs() < 2e-3, "{v:?}");
            }
        }
    }

    #[test]
    fn clip_and_bt2390_are_the_identity_when_the_source_fits_the_target() {
        let mut v = vec![0.0f32, 20.3, 101.5, 203.0];
        tone_map(
            &mut v,
            1,
            ToneMapOperator::Clip,
            ToneMapMode::PerChannel,
            203.0,
            203.0,
        );
        assert!((v[1] - 0.1).abs() < 1e-4 && (v[3] - 1.0).abs() < 1e-4);
        let mut v = vec![0.0f32, 20.3, 101.5, 203.0];
        tone_map(
            &mut v,
            1,
            ToneMapOperator::Bt2390,
            ToneMapMode::PerChannel,
            203.0,
            203.0,
        );
        assert!(
            (v[1] - 0.1).abs() < 2e-3 && (v[3] - 1.0).abs() < 2e-3,
            "{v:?}"
        );
    }

    #[test]
    fn gamut_compression_keeps_luminance_and_brings_colours_inside() {
        let luma = luma_weights(&ColourSpaceRef::Srgb).unwrap();
        let mut px = vec![1.3f32, 0.2, -0.1];
        let y_before = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
        compress_gamut(&mut px, luma, GamutMap::Compress);
        let y_after = luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2];
        assert!(px.iter().all(|c| (0.0..=1.0).contains(c)), "{px:?}");
        assert!(
            (y_before - y_after).abs() < 0.02,
            "luminance moved {y_before} → {y_after}"
        );
        assert!(
            px[0] > px[1] && px[1] > px[2],
            "hue order must survive: {px:?}"
        );

        // Well inside the gamut nothing changes at all.
        let mut inside = vec![0.4f32, 0.3, 0.35];
        let before = inside.clone();
        compress_gamut(&mut inside, luma, GamutMap::Compress);
        assert_eq!(inside, before);

        // Clip is just a clip.
        let mut clipped = vec![1.3f32, 0.2, -0.1];
        compress_gamut(&mut clipped, luma, GamutMap::Clip);
        assert_eq!(clipped, vec![1.0, 0.2, 0.0]);
    }

    #[test]
    fn bt2446a_places_sdr_white_at_1000_nits_and_black_at_black() {
        let mut white = [1.0f32, 1.0, 1.0];
        bt2446a_pixel(&mut white);
        for v in white {
            assert!((v - 1000.0).abs() < 1.0, "white → {v}");
        }
        let mut black = [0.0f32, 0.0, 0.0];
        bt2446a_pixel(&mut black);
        assert!(black.iter().all(|&v| v.abs() < 1e-3));
        // Mid grey: Y' = 0.5^(1/2.4) ≈ 0.749, Y'' ≈ 191, E ≈ 1.2135, Y'_HDR ≈
        // 586 in the gamma domain, decoded through 2.4 → ≈ 278 cd/m².
        let mut grey = [0.5f32, 0.5, 0.5];
        bt2446a_pixel(&mut grey);
        assert!((grey[0] - grey[1]).abs() < 1e-2 && (grey[1] - grey[2]).abs() < 1e-2);
        assert!(grey[1] > 270.0 && grey[1] < 290.0, "mid grey → {}", grey[1]);
        // Monotone in luminance.
        let mut last = 0.0;
        for i in 0..=100 {
            let mut px = [i as f32 / 100.0; 3];
            bt2446a_pixel(&mut px);
            assert!(px[1] >= last - 1e-3, "not monotone at {i}");
            last = px[1];
        }
        // A saturated colour keeps its hue ordering and gets brighter.
        let mut red = [0.8f32, 0.2, 0.1];
        bt2446a_pixel(&mut red);
        assert!(
            red[0] > red[1] && red[1] > red[2] && red[0] > 300.0,
            "{red:?}"
        );
    }

    #[test]
    fn a_clip_holds_the_peak_and_counts_it() {
        let mut buf: Vec<f32> = [1.0f32, 1.0, 1.0, 0.5, 0.25, 0.0, 2.0, 2.0, 2.0]
            .iter()
            .map(|v| v * 203.0)
            .collect();
        assert_eq!(Limit::clip(1000.0).apply_all(&mut buf), 0);
        assert_eq!(&buf[..3], &[203.0, 203.0, 203.0]);
        assert!((buf[3] - 101.5).abs() < 1e-3);
        assert_eq!(&buf[6..], &[406.0, 406.0, 406.0]);
        let (cll, fall) = light_level(&buf, 3);
        assert_eq!(cll, 406.0);
        assert!((fall - (203.0 + 101.5 + 406.0) / 3.0).abs() < 1e-3);
        // The ceiling clips.
        let mut hot = vec![2030.0f32, 2030.0, 2030.0];
        let limited = Limit::clip(1000.0).apply_all(&mut hot);
        assert_eq!(hot, vec![1000.0, 1000.0, 1000.0]);
        assert_eq!(limited, 3);
    }

    #[test]
    fn the_rolloff_is_continuous_monotone_and_reaches_exactly_the_peak() {
        use crate::color::HdrLimit;
        for (peak, source_max) in [(1000.0f32, 4000.0f32), (1000.0, 10_000.0), (600.0, 1000.0)] {
            let largest = largest_rolloff_knee(peak, source_max);
            assert!(
                largest > 0.0 && largest < peak,
                "{peak} {source_max}: {largest}"
            );
            for knee in [largest, largest * 0.5, 50.0f32.min(largest)] {
                let limit = HdrLimit::Rolloff {
                    knee_nits: knee,
                    source_max_nits: source_max,
                };
                limit.check("hdr.limit", peak).unwrap();
                let l = Limit::new(limit, peak);
                let mut last = 0f32;
                for i in 0..=200_000 {
                    let v = i as f32 * 0.1;
                    let (out, hit) = l.apply(v);
                    assert!(
                        out >= last,
                        "not monotone at {v}: {last} → {out} (knee {knee})"
                    );
                    assert!(out <= peak);
                    if v <= knee {
                        assert_eq!(out.to_bits(), v.to_bits(), "{v} below the knee moved");
                        assert!(!hit);
                    } else {
                        assert!(hit);
                    }
                    if v >= source_max {
                        assert_eq!(out, peak);
                    }
                    last = out;
                }
                // Continuous at the knee: just past it is just past it.
                let above = l.apply(knee * (1.0 + 1e-6)).0;
                assert!((above - knee).abs() < 1e-4 * knee, "{knee} → {above}");
                // Continuous at the source maximum.
                let below = l.apply(source_max * (1.0 - 1e-6)).0;
                assert!((peak - below).abs() < 1e-3 * peak, "{source_max} → {below}");
            }
            // One step past BT.2390's own knee overshoots, and is refused.
            let too_high = HdrLimit::Rolloff {
                knee_nits: largest * 1.01,
                source_max_nits: source_max,
            };
            assert!(too_high.check("hdr.limit", peak).is_err());
        }
        // Clip is the clamp it has always been.
        let clip = Limit::new(HdrLimit::Clip, 1000.0);
        for v in [-3.0f32, 0.0, 0.5, 999.9, 1000.0, 1000.1, 1e6] {
            assert_eq!(clip.apply(v).0.to_bits(), v.clamp(0.0, 1000.0).to_bits());
        }
    }

    #[test]
    fn the_headroom_plane_counts_stops_above_white() {
        // Grey Y = white, one stop, two stops, four stops above it; and black.
        let nits = [
            203.0f32, 203.0, 203.0, 406.0, 406.0, 406.0, 812.0, 812.0, 812.0, 3248.0, 3248.0,
            3248.0, 0.0, 0.0, 0.0,
        ];
        let plane = headroom_plane(&nits, 3, 203.0, 2.0);
        let want = [0.0f32, 0.5, 1.0, 1.0, 0.0];
        for (p, w) in plane.iter().zip(want) {
            assert!((p - w).abs() < 1e-5, "{plane:?}");
        }
        assert_eq!(
            headroom_plane(&[406.0, 100.0], 1, 203.0, 1.0),
            vec![1.0, 0.0]
        );
    }

    #[test]
    fn signals_round_trip_through_nits() {
        for transfer in [16u8, 18] {
            let mut v = vec![
                0.05f32, 0.3, 0.6, 0.9, 0.1, 0.2, 0.3, 0.7, 0.7, 0.7, 0.0, 0.0,
            ];
            let original = v.clone();
            signal_to_nits(&mut v, 3, transfer, 1000.0).unwrap();
            nits_to_signal(&mut v, 3, transfer, 1000.0).unwrap();
            for (a, b) in v.iter().zip(&original) {
                assert!(
                    (a - b).abs() < 2e-3,
                    "transfer {transfer}: {original:?} → {v:?}"
                );
            }
        }
        assert!(
            signal_to_nits(&mut [0.5], 1, 13, 100.0).is_err(),
            "sRGB is not HDR"
        );
    }
}
