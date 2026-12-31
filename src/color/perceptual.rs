//! A perceptual HSL (Pass 82): Lightroom's eight hue bands, in ICtCp
//! (ITU-R BT.2100), the same hue rule as the master's display tone map and
//! its gamut compression. Each band is centred where its named hue falls as
//! the eye sees it, and each slider is scaled so the same number is the same
//! visible change in every band. The maths is on [`PerceptualHsl`]; the
//! calibration is the table below, with how it was measured.

use crate::color::grade::BandAdjust;
use crate::color::{hdr, master, pixlrgb};

/// The luminance ICtCp is evaluated at for the stage's `1.0`: the master's
/// white, BT.2408's 203 cd/m², in every stage (SDR or HDR, master or not),
/// so a band's colours sit where the calibration measured them.
pub const WHITE_NITS: f64 = master::WHITE_NITS as f64;

/// The band centres, ICtCp hue in degrees (`atan2(Cp, Ct)`), in the order
/// red, orange, yellow, green, aqua, blue, purple, magenta: where
/// Lightroom's eight named hues (HSV hues 0°, 30°, 60°, 120°, 180°, 240°,
/// 275° and 315° in sRGB, at saturation 0.75 and value 0.85) fall in ICtCp.
/// Rising from red once unwrapped (purple and magenta past 360°).
/// **Provisional: the centres are chosen by eye.**
pub const CENTRES_DEG: [f64; 8] = [102.7, 143.8, 171.1, 191.0, 265.9, 335.0, 364.2, 398.2];

/// Each band's saturation slider scale: what makes a step of the slider the
/// same ΔE2000 in every band. Measured on 27 reference colours a band (its
/// named hue ±8°, HSV saturation 0.4/0.6/0.8, value 0.6/0.8/0.95, in sRGB):
/// the scale at which `+0.3` moves them, on average, by the median band's
/// ΔE2000 at scale 1 (4.19). Unscaled, ICtCp's +0.3 ranges 3.88 (aqua) to
/// 6.87 (blue), a spread of 1.8×; `HslBands` in sRGB 2.26 to 7.88 (3.5×),
/// and in linear PixlRGB 5.13 to 32.2 (6.3×). It scales a positive
/// slider only: a negative one is used as it stands, so −1 takes every band
/// to grey.
/// **Provisional: the scale is chosen by eye.**
pub const SATURATION_SCALE: [f64; 8] = [1.087, 1.013, 0.988, 0.952, 1.089, 0.610, 0.719, 1.019];

/// Each band's luminance slider scale, measured as [`SATURATION_SCALE`]
/// with the median band's ΔE2000 at scale 1 (4.55) for `+0.3` (0.3 stop).
pub const LUMINANCE_SCALE: [f64; 8] = [1.040, 0.982, 0.971, 0.970, 0.974, 1.175, 1.079, 1.018];

/// The chroma at which a band acts in full: ICtCp's chroma of a colour of
/// HSV saturation 0.25 at value 0.8 in sRGB, averaged over hue. Below it
/// the effect fades to 0 at grey by a smoothstep, as `HslBands` fades by
/// HSV saturation.
pub const CHROMA_FULL: f64 = 0.0574;

/// An ICtCp band op as the device runs it (`spatial.wgsl`'s `ictcp_bands`):
/// the chroma's weight is a line to the first number (`linear`) or a
/// smoothstep, nothing moves at or below the second; then the moves to the
/// light LMS takes (1.0 = the working white in cd/m²) and back, to ICtCp and
/// back, each band's hue in degrees, saturation and stops, and the centres.
pub(crate) struct DeviceBands {
    pub linear: bool,
    pub numbers: [f32; 70],
}

impl DeviceBands {
    fn new(
        linear: bool,
        [full, neutral]: [f64; 2],
        [to_2020, from_2020, lms, lms_inv, ipt, ipt_inv]: [&hdr::Mat3; 6],
        bands: [[f64; 3]; 8],
    ) -> DeviceBands {
        let scaled = |m: hdr::Mat3, by: f64| m.map(|row| row.map(|x| x * by));
        let moves = [
            scaled(hdr::mul(lms, to_2020), WHITE_NITS),
            scaled(hdr::mul(from_2020, lms_inv), 1.0 / WHITE_NITS),
            *ipt,
            *ipt_inv,
        ];
        let mut numbers = [0.0; 70];
        let all = [full, neutral]
            .into_iter()
            .chain(moves.as_flattened().as_flattened().iter().copied())
            .chain(bands.as_flattened().iter().copied())
            .chain(CENTRES_DEG);
        for (n, v) in numbers.iter_mut().zip(all) {
            *n = v as f32;
        }
        DeviceBands { linear, numbers }
    }
}

/// The op, planned: the adjustments scaled by the calibration, and the
/// moves into and out of ICtCp.
#[derive(Debug, Clone)]
pub struct Planned {
    /// Per band: hue in degrees, saturation and luminance, scaled.
    bands: [[f64; 3]; 8],
    to_2020: hdr::Mat3,
    from_2020: hdr::Mat3,
    lms: hdr::Mat3,
    lms_inv: hdr::Mat3,
    ipt: hdr::Mat3,
    ipt_inv: hdr::Mat3,
}

impl Planned {
    pub(crate) fn new(bands: [BandAdjust; 8]) -> Planned {
        let scale = |m: [[f64; 3]; 3]| m.map(|row| row.map(|x| x / 4096.0));
        let (lms, ipt) = (scale(master::ICTCP_LMS), scale(master::ICTCP_IPT));
        let to_2020 = pixlrgb::to_rec2020();
        let scaled = std::array::from_fn(|i| {
            let b = bands[i];
            // The calibration evens out the push; a pull keeps its ends:
            // −1 is grey in every band, as `HslBands`' is (`C × (1 + s)`),
            // which a scale below 1 would leave short of.
            let saturation = f64::from(b.saturation);
            [
                f64::from(b.hue),
                if saturation > 0.0 {
                    saturation * SATURATION_SCALE[i]
                } else {
                    saturation
                },
                f64::from(b.luminance) * LUMINANCE_SCALE[i],
            ]
        });
        Planned {
            bands: scaled,
            to_2020,
            from_2020: hdr::invert(&to_2020),
            lms,
            lms_inv: hdr::invert(&lms),
            ipt,
            ipt_inv: hdr::invert(&ipt),
        }
    }

    pub(crate) fn device(&self) -> DeviceBands {
        DeviceBands::new(
            false,
            [CHROMA_FULL, 0.0],
            [
                &self.to_2020,
                &self.from_2020,
                &self.lms,
                &self.lms_inv,
                &self.ipt,
                &self.ipt_inv,
            ],
            self.bands,
        )
    }

    /// The adjustment at hue `h` (degrees): the periodic piecewise-linear
    /// blend of the two bands whose centres bracket it.
    fn at(&self, h: f64) -> [f64; 3] {
        let first = CENTRES_DEG[0];
        let h = first + (h - first).rem_euclid(360.0);
        for i in 0..8 {
            let (a, b) = (
                CENTRES_DEG[i],
                if i < 7 {
                    CENTRES_DEG[i + 1]
                } else {
                    first + 360.0
                },
            );
            if h >= a && h <= b {
                let t = (h - a) / (b - a);
                let (x, y) = (self.bands[i], self.bands[(i + 1) % 8]);
                return [0, 1, 2].map(|k| x[k] + t * (y[k] - x[k]));
            }
        }
        self.bands[0]
    }

    /// One pixel, linear working light (`1.0` = white), in place. Returns
    /// whether it moved, and whether it lies outside Rec.2020's LMS cone (a
    /// component below 0, which PQ and so ICtCp cannot hold). Such a pixel
    /// is left exactly as it was (2026-10-04: "Leave them
    /// untouched"), and the caller counts it. A pixel it leaves keeps its
    /// bits.
    pub(crate) fn apply(&self, px: &mut [f32]) -> (bool, bool) {
        let v = [px[0], px[1], px[2]].map(f64::from);
        let rgb = master::apply3(&self.to_2020, v).map(|c| c * WHITE_NITS);
        let lms_lin = master::apply3(&self.lms, rgb);
        if lms_lin.iter().any(|&x| x < 0.0) {
            return (false, true);
        }
        let lms = lms_lin.map(master::pq_signal);
        let [i, ct, cp] = master::apply3(&self.ipt, lms);
        let c = ct.hypot(cp);
        if c.is_nan() || c <= 0.0 {
            return (false, false);
        }
        let w = {
            let t = (c / CHROMA_FULL).min(1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let h = cp.atan2(ct).to_degrees();
        let [dh, ds, dl] = self.at(h).map(|a| a * w);
        if dh == 0.0 && ds == 0.0 && dl == 0.0 {
            return (false, false);
        }
        let h1 = (h + dh).to_radians();
        let c1 = (c * (1.0 + ds)).max(0.0);
        let i1 = if dl == 0.0 {
            i
        } else {
            master::pq_signal(master::pq_nits(i) * dl.exp2())
        };
        let lms1 =
            master::apply3(&self.ipt_inv, [i1, c1 * h1.cos(), c1 * h1.sin()]).map(master::pq_nits);
        let rgb1 = master::apply3(&self.lms_inv, lms1).map(|x| x / WHITE_NITS);
        let out = master::apply3(&self.from_2020, rgb1);
        if out.iter().all(|x| x.is_finite()) {
            for (o, x) in px.iter_mut().zip(out) {
                *o = x as f32;
            }
            (true, false)
        } else {
            (false, false)
        }
    }
}

/// [`Density`](crate::color::grade::Density)'s chroma at which a colour
/// takes the whole of its band's darkening: about an sRGB primary's ICtCp
/// chroma at full saturation (red 0.30, green 0.29, blue 0.31, yellow 0.25,
/// orange 0.24 at HSV value 1; aqua only 0.08). The scale is absolute, the
/// same at every hue: a fully saturated aqua takes about a third of the
/// stated stops, and a host that wants every hue alike lowers the other
/// bands' weights rather than lifting aqua's (a weight is at most 1).
pub const DENSITY_CHROMA: f64 = 0.25;

/// Below this ICtCp chroma a colour is a neutral to rounding (a grey's
/// chroma after the moves into ICtCp is about 1e-7) and Density leaves it
/// with its bits; at it the darkening would be 0.0004 of a stop.
pub const DENSITY_NEUTRAL: f64 = 1e-4;

/// Density, planned (E44): the eight band weights times `amount`, in
/// stops at full chroma, and the moves into and out of ICtCp. The maths is
/// on [`Density`](crate::color::grade::Density).
#[derive(Debug, Clone)]
pub struct PlannedDensity {
    stops: [f64; 8],
    to_2020: hdr::Mat3,
    from_2020: hdr::Mat3,
    lms: hdr::Mat3,
    lms_inv: hdr::Mat3,
    ipt: hdr::Mat3,
    ipt_inv: hdr::Mat3,
}

impl PlannedDensity {
    pub(crate) fn new(d: &crate::color::grade::Density) -> PlannedDensity {
        let scale = |m: [[f64; 3]; 3]| m.map(|row| row.map(|x| x / 4096.0));
        let (lms, ipt) = (scale(master::ICTCP_LMS), scale(master::ICTCP_IPT));
        let to_2020 = pixlrgb::to_rec2020();
        let amount = f64::from(d.amount);
        PlannedDensity {
            stops: d.bands.weights().map(|w| amount * f64::from(w)),
            to_2020,
            from_2020: hdr::invert(&to_2020),
            lms,
            lms_inv: hdr::invert(&lms),
            ipt,
            ipt_inv: hdr::invert(&ipt),
        }
    }

    pub(crate) fn device(&self) -> DeviceBands {
        DeviceBands::new(
            true,
            [DENSITY_CHROMA, DENSITY_NEUTRAL],
            [
                &self.to_2020,
                &self.from_2020,
                &self.lms,
                &self.lms_inv,
                &self.ipt,
                &self.ipt_inv,
            ],
            self.stops.map(|s| [0.0, 0.0, -s]),
        )
    }

    /// The darkening at hue `h` (degrees), in stops at full chroma: the
    /// periodic piecewise-linear blend of the two bands whose centres
    /// bracket it, as [`Planned`]'s.
    fn at(&self, h: f64) -> f64 {
        let first = CENTRES_DEG[0];
        let h = first + (h - first).rem_euclid(360.0);
        for i in 0..8 {
            let b = if i < 7 {
                CENTRES_DEG[i + 1]
            } else {
                first + 360.0
            };
            let a = CENTRES_DEG[i];
            if h >= a && h <= b {
                let t = (h - a) / (b - a);
                let (x, y) = (self.stops[i], self.stops[(i + 1) % 8]);
                return x + t * (y - x);
            }
        }
        self.stops[0]
    }

    /// One pixel, linear working light (`1.0` = white), in place. Returns
    /// whether it moved, and whether it lies outside Rec.2020's LMS cone
    /// (left exactly as it was, as [`Planned::apply`] leaves one).
    ///
    /// Above white nothing changes: `pq_signal` and `pq_nits` are the PQ
    /// curve's closed forms with no clamp at the top, so past 10 000 cd/m²
    /// (about 49× white) they are the curve's own analytic continuation,
    /// still increasing and still each other's inverse. The darkening of a
    /// highlight with headroom is the stated stops at any level
    /// (`density_holds_its_stops_above_white_and_past_pqs_top`).
    pub(crate) fn apply(&self, px: &mut [f32]) -> (bool, bool) {
        let v = [px[0], px[1], px[2]].map(f64::from);
        let rgb = master::apply3(&self.to_2020, v).map(|c| c * WHITE_NITS);
        let lms_lin = master::apply3(&self.lms, rgb);
        if lms_lin.iter().any(|&x| x < 0.0) {
            return (false, true);
        }
        let lms = lms_lin.map(master::pq_signal);
        let [i, ct, cp] = master::apply3(&self.ipt, lms);
        let c = ct.hypot(cp);
        if c.is_nan() || c < DENSITY_NEUTRAL {
            return (false, false);
        }
        let t = (c / DENSITY_CHROMA).min(1.0);
        let stops = self.at(cp.atan2(ct).to_degrees()) * t;
        if stops == 0.0 {
            return (false, false);
        }
        let i1 = master::pq_signal(master::pq_nits(i) * (-stops).exp2());
        let lms1 = master::apply3(&self.ipt_inv, [i1, ct, cp]).map(master::pq_nits);
        let rgb1 = master::apply3(&self.lms_inv, lms1).map(|x| x / WHITE_NITS);
        let out = master::apply3(&self.from_2020, rgb1);
        if out.iter().all(|x| x.is_finite()) {
            for (o, x) in px.iter_mut().zip(out) {
                *o = x as f32;
            }
            (true, false)
        } else {
            (false, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::{Density, DensityBands};

    /// The ICtCp of a linear working-space pixel.
    fn ictcp(p: &PlannedDensity, px: [f32; 3]) -> [f64; 3] {
        let rgb = master::apply3(&p.to_2020, px.map(f64::from)).map(|c| c * WHITE_NITS);
        master::apply3(&p.ipt, master::apply3(&p.lms, rgb).map(master::pq_signal))
    }

    /// A neutral keeps its bits; a saturated colour darkens by the stated
    /// stops and keeps its Ct, Cp; the darkening grows with chroma.
    #[test]
    fn density_darkens_in_proportion_to_chroma_and_leaves_neutrals() {
        let p = PlannedDensity::new(&Density {
            amount: 1.0,
            bands: DensityBands::ALL,
        });
        let mut grey = [0.18f32, 0.18, 0.18];
        let before = grey.map(f32::to_bits);
        p.apply(&mut grey);
        assert_eq!(grey.map(f32::to_bits), before);

        // Red at rising saturation: the light lost grows with chroma.
        let mut last = 0.0;
        for s in [0.2f32, 0.4, 0.6, 0.8] {
            let src = [0.5f32, 0.5 * (1.0 - s), 0.5 * (1.0 - s)];
            let mut px = src;
            assert!(p.apply(&mut px).0);
            let [i0, ct0, cp0] = ictcp(&p, src);
            let [i1, ct1, cp1] = ictcp(&p, px);
            assert!((ct1 - ct0).abs() < 1e-6 && (cp1 - cp0).abs() < 1e-6);
            let lost = (master::pq_nits(i0) / master::pq_nits(i1)).log2();
            let c = ct0.hypot(cp0);
            let want = (c / DENSITY_CHROMA).min(1.0);
            assert!(
                (lost - want).abs() < 1e-4,
                "s {s}: {lost} stops, want {want}"
            );
            assert!(lost > last);
            last = lost;
        }
    }

    /// A saturated red with headroom (its red channel 5× white, and 100×
    /// white, past PQ's 10 000 cd/m²) is finite, darker, and loses the stated stops, as it
    /// does below white: the PQ closed forms continue past their top.
    #[test]
    fn density_holds_its_stops_above_white_and_past_pqs_top() {
        let p = PlannedDensity::new(&Density {
            amount: 0.6,
            bands: DensityBands::ALL,
        });
        for scale in [1.0f32, 10.0, 200.0] {
            let src = [0.5f32, 0.1, 0.1].map(|c| c * scale);
            let mut px = src;
            assert_eq!(p.apply(&mut px), (true, false), "{scale}× red");
            assert!(px.iter().all(|c| c.is_finite()), "{scale}×: {px:?}");
            let [i0, ct0, cp0] = ictcp(&p, src);
            let [i1, ..] = ictcp(&p, px);
            assert!(i1 < i0, "{scale}×: not darker");
            let lost = (master::pq_nits(i0) / master::pq_nits(i1)).log2();
            let want = 0.6 * (ct0.hypot(cp0) / DENSITY_CHROMA).min(1.0);
            assert!(
                (lost - want).abs() < 1e-3,
                "{scale}×: {lost} stops, want {want}"
            );
        }
    }

    /// One band at 1 and the rest at 0 darkens its own hue, not the far
    /// side of the wheel.
    #[test]
    fn a_band_weight_isolates_its_hue() {
        let p = PlannedDensity::new(&Density {
            amount: 0.8,
            bands: DensityBands {
                blue: 1.0,
                ..DensityBands {
                    red: 0.0,
                    orange: 0.0,
                    yellow: 0.0,
                    green: 0.0,
                    aqua: 0.0,
                    blue: 0.0,
                    purple: 0.0,
                    magenta: 0.0,
                }
            },
        });
        let mut yellow = [0.6f32, 0.55, 0.05];
        let before = yellow.map(f32::to_bits);
        assert_eq!(p.apply(&mut yellow), (false, false));
        assert_eq!(yellow.map(f32::to_bits), before);
        let mut blue = [0.05f32, 0.08, 0.6];
        assert!(p.apply(&mut blue).0);
        assert!(blue[2] < 0.6);
    }

    /// Saturation −1 is grey in every band, the bands whose push is scaled
    /// below 1 (blue, purple) included.
    #[test]
    fn saturation_minus_one_is_grey_in_every_band() {
        let none = BandAdjust {
            hue: 0.0,
            saturation: 0.0,
            luminance: 0.0,
        };
        let p = Planned::new(
            [BandAdjust {
                saturation: -1.0,
                ..none
            }; 8],
        );
        for &hue in &CENTRES_DEG {
            // A saturated colour at the band's centre, at full chroma.
            let h = hue.to_radians();
            let lms = master::apply3(&p.ipt_inv, [0.45, 0.15 * h.cos(), 0.15 * h.sin()])
                .map(master::pq_nits);
            let rgb = master::apply3(&p.lms_inv, lms).map(|x| x / WHITE_NITS);
            let v = master::apply3(&p.from_2020, rgb);
            let mut px = v.map(|x| x as f32);
            assert!(p.apply(&mut px).0, "{hue}");
            let back = master::apply3(&p.to_2020, px.map(f64::from)).map(|c| c * WHITE_NITS);
            let [_, ct, cp] =
                master::apply3(&p.ipt, master::apply3(&p.lms, back).map(master::pq_signal));
            assert!(ct.hypot(cp) < 1e-5, "{hue}: chroma {}", ct.hypot(cp));
        }
    }

    /// A colour outside Rec.2020's LMS cone keeps its bits and is reported
    /// as outside; one inside under the same bands moves.
    #[test]
    fn a_colour_outside_the_cone_is_left_as_it_was() {
        let p = Planned::new(
            [BandAdjust {
                hue: 10.0,
                saturation: 0.5,
                luminance: 0.3,
            }; 8],
        );
        // A Rec.2020 colour with a strongly negative channel: outside the
        // LMS cone.
        let outside = master::apply3(&p.from_2020, [-0.4, 0.05, 1.2]);
        let mut px = outside.map(|x| x as f32);
        let lms = master::apply3(&p.lms, master::apply3(&p.to_2020, px.map(f64::from)));
        assert!(lms.iter().any(|&x| x < 0.0), "{lms:?}");
        let before = px.map(f32::to_bits);
        assert_eq!(p.apply(&mut px), (false, true));
        assert_eq!(px.map(f32::to_bits), before);
        let mut inside = [0.6f32, 0.3, 0.2];
        assert_eq!(p.apply(&mut inside), (true, false));
    }
}
