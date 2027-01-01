//! The white-balance eyedropper: a colour the caller says is neutral, turned
//! into the [`WhiteBalance`] that makes it neutral.
//!
//! Pure and advisory, like `suggest_encode`: it reads no file, the engine never
//! calls it, and what it returns is an ordinary `WhiteBalance` the host puts on
//! its sliders, edits or ignores. Where the neutral came from — a click on the
//! preview, `analyze`'s grey-world means, a patch of a colour checker — is the
//! host's decision.

use crate::color::grade::{GradeSpace, Rgb, WhiteBalance};
use crate::color::grade_run::{self, SpaceMoves};
use crate::color::{hdr, pixlrgb};
use crate::error::PixlError;

/// The `WhiteBalance` under which `rgb` becomes neutral.
///
/// `rgb` is one colour as stated in `space`: encoded values of an `Encoded`
/// space (a pixel the host sampled from a preview in sRGB, say), linear
/// PixlRGB for `LinearWorking` — which is what `analyze` reports as
/// `channel_mean` in `AnalysisDomain::Linear`, so grey-world white balance is
/// this call on those means — or the PQ/HLG signal for `Rec2100Pq`/`Hlg`.
///
/// The maths, stated. The colour is taken to the linear working space
/// (PixlRGB) the way a grade stage leaves its space (the same analytic move
/// for a built-in space, the same Little CMS transform with the stated
/// intent for a caller's profile; PQ through its EOTF, HLG through its
/// inverse OETF, then out of Rec.2020's primaries — the OOTF is a gain
/// common to the three channels, so the chromaticity needs no luminances),
/// then to XYZ `p`. The op adapts the white it is given to its reference
/// white `W₀ = white_xyz(6504 K, 0)` by Bradford, `B(from → W₀)`, and the
/// working space's own white is D65 (`R = G = B`), which `W₀` sits within
/// about 1e-4 of in `y` but not on. So the white asked for is the one the op
/// would carry `p` exactly onto D65: in Bradford's cone space `ρ`,
///
/// ```text
/// ρ(from) = ρ(W₀) ⊙ ρ(p) ⊘ ρ(D65)
/// ```
///
/// and `from`'s chromaticity goes through `temperature_tint`, the op's own
/// model inverted. Under the returned balance, in `LinearWorking` or
/// `Encoded { LinearSrgb }` (both D65), `p` comes out with `R = G = B`, to
/// the precision of the sliders' `f32`s and the numeric inverse.
///
/// Refused by name: `rgb` non-finite, black or otherwise with no chromaticity
/// (`X + Y + Z ≤ 0`), or neutral under no white the op can name (outside
/// 1667–25000 K or ±0.1 Δuv — a saturated colour is not a neutral); `space`
/// grey, since one channel has no colour to balance.
pub fn white_balance_from_pixel(rgb: Rgb, space: GradeSpace) -> Result<WhiteBalance, PixlError> {
    for (name, v) in [("r", rgb.r), ("g", rgb.g), ("b", rgb.b)] {
        if !v.is_finite() {
            return Err(PixlError::invalid(
                &format!("rgb.{name}"),
                format!("must be a finite number, got {v}"),
            ));
        }
    }
    let linear = to_working(rgb, &space)?;
    let p = mat_vec(&pixlrgb::rgb_to_xyz(), linear);
    // Finite inputs (checked above) cannot sum to a NaN here.
    if p[0] + p[1] + p[2] <= 0.0 {
        return Err(PixlError::invalid(
            "rgb",
            "this colour has no chromaticity (it is black, or sums to nothing in XYZ) — sample a neutral with some light in it",
        ));
    }
    let d65 = mat_vec(&pixlrgb::rgb_to_xyz(), [1.0, 1.0, 1.0]);
    let reference = grade_run::white_xyz(6504.0, 0.0);
    let (rho_p, rho_d65, rho_ref) = (cone(p), cone(d65), cone(reference));
    let rho_from = [
        rho_ref[0] * rho_p[0] / rho_d65[0],
        rho_ref[1] * rho_p[1] / rho_d65[1],
        rho_ref[2] * rho_p[2] / rho_d65[2],
    ];
    let from = mat_vec(&hdr::invert(&BRADFORD), rho_from);
    let sum = from[0] + from[1] + from[2];
    let xy = [from[0] / sum, from[1] / sum];
    let Some((kelvin, tint)) = grade_run::temperature_tint(xy) else {
        return Err(PixlError::invalid(
            "rgb",
            format!(
                "no white the white-balance op can name (1667–25000 K, tint ±0.1 Δuv) makes this colour neutral: its chromaticity is x {:.4} y {:.4} — sample something that is meant to be grey",
                xy[0], xy[1]
            ),
        ));
    };
    // The op's ranges are inclusive at 1667, 25000 and ±0.1, and all four are
    // exact in `f32`, so a result on the edge still validates.
    Ok(WhiteBalance {
        temperature_kelvin: kelvin as f32,
        tint: tint as f32,
    })
}

/// Bradford's cone response matrix, as the white-balance op uses it.
const BRADFORD: hdr::Mat3 = grade_run::BRADFORD;

fn cone(xyz: [f64; 3]) -> [f64; 3] {
    mat_vec(&BRADFORD, xyz)
}

fn mat_vec(m: &hdr::Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// One colour in `space` → the linear working space, as a grade stage
/// leaves it.
fn to_working(rgb: Rgb, space: &GradeSpace) -> Result<[f64; 3], PixlError> {
    let mut v = [rgb.r, rgb.g, rgb.b];
    match space {
        GradeSpace::LinearWorking => {}
        GradeSpace::Encoded {
            space,
            intent,
            black_point_compensation,
        } => {
            if space.is_grey() {
                return Err(PixlError::invalid(
                    "space",
                    format!(
                        "{} has one channel, and one channel has no colour to balance",
                        space.name()
                    ),
                ));
            }
            match space.hdr_transfer() {
                // Chromaticity only: HLG's OOTF multiplies the three channels
                // by one gain, and PQ's EOTF is absolute already.
                Some(transfer) => {
                    let lin = if transfer == 16 {
                        v.map(hdr::pq_eotf)
                    } else {
                        v.map(hdr::hlg_inverse_oetf)
                    };
                    let m = pixlrgb::from_rec2020();
                    return Ok(mat_vec(&m, lin.map(f64::from)));
                }
                None => {
                    SpaceMoves::new(space, false, *intent, *black_point_compensation)?
                        .leave
                        .apply(&mut v, 1)?;
                }
            }
        }
    }
    Ok(v.map(f64::from))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::{Blend, Grade, GradeLayer, GradeOp, GradeStage};
    use crate::color::{ColourSpaceRef, RenderingIntent};
    use crate::framing::Window;

    fn encoded(space: ColourSpaceRef) -> GradeSpace {
        GradeSpace::Encoded {
            space,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        }
    }

    /// Linear PixlRGB of a white given as XYZ, scaled to `level`.
    fn linear_of(xyz: [f64; 3], level: f64) -> [f32; 3] {
        let m = hdr::invert(&pixlrgb::rgb_to_xyz());
        mat_vec(&m, xyz).map(|c| (c * level) as f32)
    }

    /// `linear` (the working space) as the values `space` states it in.
    fn stated_in(linear: [f32; 3], space: &GradeSpace) -> Rgb {
        let mut v = linear;
        if let GradeSpace::Encoded { space, intent, .. } = space {
            if space.hdr_transfer().is_some() {
                let m = pixlrgb::to_rec2020();
                v = mat_vec(&m, v.map(f64::from)).map(|c| c as f32);
            }
            match space.hdr_transfer() {
                Some(16) => v = v.map(|c| hdr::pq_inverse_eotf(c * 100.0)),
                Some(_) => v = v.map(hdr::hlg_oetf),
                None => {
                    SpaceMoves::new(space, false, *intent, false)
                        .unwrap()
                        .enter
                        .apply(&mut v, 1)
                        .unwrap();
                }
            }
        }
        Rgb {
            r: v[0],
            g: v[1],
            b: v[2],
        }
    }

    /// The white-balance op itself, on one pixel in `LinearWorking`.
    fn balanced(linear: [f32; 3], wb: WhiteBalance) -> [f32; 3] {
        let grade = Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::WhiteBalance(wb)],
                }],
            }],
        };
        let plan = grade_run::plan(&grade, false, None, 1, 1, crate::limits::Cap::NONE).unwrap();
        let mut buf = linear.to_vec();
        grade_run::run(
            &mut buf,
            3,
            &Window::full(1, 1),
            &plan,
            1,
            None,
            crate::cancel::Cancel::NONE,
        )
        .unwrap();
        [buf[0], buf[1], buf[2]]
    }

    #[test]
    fn the_returned_balance_neutralises_the_pixel() {
        for kelvin in [2500.0, 4000.0, 5000.0, 6504.0, 9000.0, 15000.0] {
            for tint in [-0.02, 0.0, 0.015] {
                let lit = linear_of(grade_run::white_xyz(kelvin, tint), 0.4);
                let wb = white_balance_from_pixel(
                    Rgb {
                        r: lit[0],
                        g: lit[1],
                        b: lit[2],
                    },
                    GradeSpace::LinearWorking,
                )
                .unwrap();
                let out = balanced(lit, wb);
                let spread = out.iter().cloned().fold(f32::MIN, f32::max)
                    - out.iter().cloned().fold(f32::MAX, f32::min);
                assert!(
                    spread < 1e-4 * out[1],
                    "{kelvin} K tint {tint}: {wb:?} leaves {out:?}"
                );
            }
        }
    }

    #[test]
    fn a_pixel_lit_by_a_known_white_gives_that_white_back_in_every_space() {
        let p3_icc = crate::color::cms::icc_bytes(
            &crate::color::cms::profile_for(&ColourSpaceRef::DisplayP3).unwrap(),
        )
        .unwrap();
        let spaces = [
            GradeSpace::LinearWorking,
            encoded(ColourSpaceRef::Srgb),
            encoded(ColourSpaceRef::LinearSrgb),
            encoded(ColourSpaceRef::DisplayP3),
            encoded(ColourSpaceRef::AdobeRgb),
            encoded(ColourSpaceRef::Rec2020),
            encoded(ColourSpaceRef::PixlRgb),
            encoded(ColourSpaceRef::LinearPixlRgb),
            encoded(ColourSpaceRef::Rec2100Pq),
            encoded(ColourSpaceRef::Rec2100Hlg),
            encoded(ColourSpaceRef::Icc(p3_icc)),
        ];
        // The white the op itself treats as the reference, and D65, both
        // map to the identity's neighbourhood; a lit pixel maps to its light.
        for space in &spaces {
            for kelvin in [3000.0, 5000.0, 6504.0, 8000.0] {
                for tint in [-0.01, 0.0, 0.01] {
                    // A mid-level so a wide gamut's white stays in range.
                    let lit = linear_of(grade_run::white_xyz(kelvin, tint), 0.3);
                    let wb = white_balance_from_pixel(stated_in(lit, space), space.clone())
                        .unwrap_or_else(|e| panic!("{} {kelvin} K: {e}", space.name()));
                    // The answer adapts `lit` onto D65 rather than onto the
                    // op's own reference, which moves it by the ~1e-4 the
                    // two whites differ: a few kelvin, a hair of tint.
                    assert!(
                        (wb.temperature_kelvin as f64 - kelvin).abs() < 2e-3 * kelvin,
                        "{}: {kelvin} K came back as {wb:?}",
                        space.name()
                    );
                    assert!(
                        (wb.tint as f64 - tint).abs() < 5e-4,
                        "{}: tint {tint} came back as {wb:?}",
                        space.name()
                    );
                }
            }
        }
    }

    #[test]
    fn a_neutral_already_needs_no_balance() {
        // R = G = B in the working space is D65, which is neutral already:
        // the balance that keeps it so must leave it so.
        let grey = Rgb {
            r: 0.18,
            g: 0.18,
            b: 0.18,
        };
        let wb = white_balance_from_pixel(grey, GradeSpace::LinearWorking).unwrap();
        let out = balanced([0.18; 3], wb);
        for c in out {
            assert!((c - 0.18).abs() < 2e-6, "{wb:?} moved grey to {out:?}");
        }
    }

    #[test]
    fn nothing_that_is_not_a_neutral_gets_a_balance() {
        let field = |rgb: Rgb, space: GradeSpace| match white_balance_from_pixel(rgb, space) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{other:?}"),
        };
        let rgb = |r: f32, g: f32, b: f32| Rgb { r, g, b };
        assert_eq!(field(rgb(0.0, 0.0, 0.0), GradeSpace::LinearWorking), "rgb");
        assert_eq!(
            field(rgb(f32::NAN, 0.2, 0.2), GradeSpace::LinearWorking),
            "rgb.r"
        );
        // The op's tint reaches ±0.1 Δuv, which takes in even sRGB's green
        // primary (0.096 off the locus); its blue primary is far outside.
        assert_eq!(
            field(rgb(0.0, 0.0, 1.0), encoded(ColourSpaceRef::Srgb)),
            "rgb",
            "sRGB's blue primary is not a neutral under any light the op can name"
        );
        assert_eq!(
            field(rgb(0.5, 0.5, 0.5), encoded(ColourSpaceRef::GenericGray22)),
            "space"
        );
    }
}
