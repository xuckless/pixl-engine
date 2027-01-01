//! Print: CMYK separations and a preflight of them — the honest subset of an
//! Illustrator "Print" row / Photoshop's CMYK half.
//!
//! [`separations`] turns a decoded RGB or grey picture into one 8-bit plate
//! per process ink (C, M, Y, K, in that order) through the caller's own CMYK
//! ICC profile, plus one plate per spot colour the caller supplies a coverage
//! plane for. [`preflight`] runs the same separation internally and reports
//! ink coverage, the maximum total ink, pixels over a stated total-ink limit,
//! pixels carrying an ink below a stated minimum dot, and whether a stated
//! effective resolution meets a stated minimum — a data-driven verdict, no
//! recommendation dressed as one.
//!
//! The caller states the profile; PIXL never invents one, and black
//! generation (GCR/UCR, how much black a shadow is made of) is the profile's
//! business, not a field here: Little CMS reads whatever separations the
//! profile's tables encode. The one fixed choice, stated rather than hidden,
//! is the transform's intent: **perceptual, with black-point compensation**.
//! Separating runs the profile's B2A0 table and proofing its A2B0 table,
//! both of which every printing CMYK profile carries; a profile missing
//! either is refused by `cmyk_profile`, naming the table.
//!
//! What is deliberately not here (v1):
//! - Trapping and overprint are nodes of their own on the plates (`PlateTrap`,
//!   `PlateOverprint`), seen through `PlateProof`.
//! - **Spot colour libraries** (Pantone and friends are licensed): a spot
//!   plate is a coverage plane the caller made, with a CMYK aim the caller
//!   states; PIXL separ­ates nothing to it and looks nothing up.
//! - **PDF/X boxes** (trim/bleed/media) and any geometry beyond the frame:
//!   there is no trim box, no bleed_mm, to check against. `effective_ppi` is
//!   the caller's own number, compared against the caller's `ppi_minimum`.
//! - A CMYK *file* sink: plates come back as samples in memory, as
//!   [`SeparationsReport`] states them. Writing a CMYK TIFF/JPEG is a
//!   `convert` encoder question, not this module's.
//! - Alpha: a source with alpha is **refused by `source`**. Compositing
//!   transparent art over something printable is a decision (over white?
//!   over the page colour?) that belongs to the caller; PIXL will not make
//!   it silently. Send an opaque picture.
//! - A gain-map source is separated as its decoded base rendition (the SDR
//!   base `decode_capped` hands back); the HDR rendition is not applied.
//! - RAW sources: there is no `raw` field (by design, as specified), and a
//!   RAW request is refused by `input` — develop first, then separate.
//!
//! Determinism: the Little CMS transform is per pixel (`NO_CACHE`, so the
//! transform is `Sync` and shared across the caller's threads), and the
//! preflight statistics sum `f32` ink in fixed 64-row blocks folded in
//! order — every number, plate samples included, is the same at any thread
//! count.

use lcms2::{
    ColorSpaceSignature, DisallowCache, Flags, GlobalContext, Intent, Locale, PixelFormat, Profile,
    Transform,
};

use crate::color::cms;
use crate::error::PixlError;
use crate::par;

/// One ink: a process ink, or a spot ink the caller supplied a coverage
/// plane (and a CMYK aim) for. Process plates come first, in C/M/Y/K order;
/// spot plates follow in request order.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Ink {
    /// The cyan process ink.
    Cyan,
    /// The magenta process ink.
    Magenta,
    /// The yellow process ink.
    Yellow,
    /// The black (key) process ink.
    Black,
    /// A spot colour, by the name the caller gave its plate.
    Spot {
        /// The name the caller gave the plate.
        name: String,
    },
}

impl Ink {}

/// One process ink's figures in a [`PreflightReport`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PlateStats {
    /// The ink measured.
    pub ink: Ink,
    /// Mean ink over the frame, `0..=1` — the coverage fraction.
    pub coverage: f32,
    /// The heaviest sample of this ink, `0..=1`.
    pub max: f32,
    /// Samples of this ink strictly between 0 and the request's `min_dot`.
    pub pixels_under_min_dot: u64,
}

/// What [`preflight`] found, against the caller's stated limits — numbers,
/// and a verdict folded from them by the stated rules (see the enum).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PreflightReport {
    /// Pixels across the frame.
    pub width: u32,
    /// Pixels down the frame.
    pub height: u32,
    /// The CMYK profile's stated description, as on [`SeparationsReport`].
    pub profile_description: String,
    /// C, M, Y, K — the process plates the separation was measured on.
    /// (Preflight has no spot field: a spot plate's coverage alone says
    /// nothing about total ink until its aim and the process inks are
    /// combined, which `PlateProof` does for the eye and nothing here measures.)
    pub plates: Vec<PlateStats>,
    /// The largest C+M+Y+K over any pixel, `0..=4`.
    pub total_ink_max: f32,
    /// Pixels whose total ink is strictly above `total_ink_limit`.
    pub pixels_over_limit: u64,
    /// Ink samples (summed over the four plates — one pixel can contribute
    /// up to four) strictly between 0 and `min_dot`.
    pub pixels_under_min_dot_nonzero: u64,
    /// `effective_ppi >= ppi_minimum` when both are stated; `None` when
    /// `effective_ppi` was not stated.
    pub effective_ppi_ok: Option<bool>,
    /// The overall judgement.
    pub verdict: PreflightVerdict,
}

/// The preflight verdict, folded from the report's numbers by stated rules:
/// a failure is total ink over the limit anywhere, or a stated effective
/// resolution below the stated minimum; a warning is any under-minimum-dot
/// ink. Failures take precedence — when both occur the verdict is
/// `Failures` (failures only) and the under-dot count remains in
/// [`PreflightReport::pixels_under_min_dot_nonzero`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PreflightVerdict {
    /// No failure and no warning.
    Pass,
    /// Messages saying what to look at; nothing fails.
    Warnings(Vec<String>),
    /// Messages saying what breaks a stated limit.
    Failures(Vec<String>),
}

pub(crate) const PROCESS_INKS: [Ink; 4] = [Ink::Cyan, Ink::Magenta, Ink::Yellow, Ink::Black];

/// The caller's CMYK profile, parsed and held to what separations need:
/// parseable ICC, CMYK data colour space, perceptual transforms both ways —
/// each refusal by `cmyk_profile`. Returns the profile and its description.
pub(crate) fn cmyk_profile(bytes: &[u8]) -> Result<(Profile, String), PixlError> {
    let profile = Profile::new_icc(bytes).map_err(|e| {
        PixlError::invalid(
            "cmyk_profile",
            format!(
                "the supplied {} byte profile is not a valid ICC profile: {e:?} — name a CMYK output profile's bytes",
                bytes.len()
            ),
        )
    })?;
    if profile.color_space() != ColorSpaceSignature::CmykData {
        return Err(PixlError::invalid(
            "cmyk_profile",
            format!(
                "is a {} profile — separations need a CMYK output profile, because PIXL will not invent the press's ink tables",
                match profile.color_space() {
                    ColorSpaceSignature::RgbData => "RGB",
                    ColorSpaceSignature::GrayData => "grey",
                    other =>
                        return Err(PixlError::invalid(
                            "cmyk_profile",
                            format!(
                                "is a {other:?} profile — separations need a CMYK output profile"
                            ),
                        )),
                }
            ),
        ));
    }
    // Little CMS's used direction: 0 reads the profile as input (device to
    // PCS), 1 as output.
    for (direction, table, use_of_it) in [(1, "B2A0", "separations"), (0, "A2B0", "proofs")] {
        if !profile.is_intent_supported(Intent::Perceptual, direction) {
            return Err(PixlError::invalid(
                "cmyk_profile",
                format!(
                    "carries no perceptual ({table}) transform — {use_of_it} run perceptually, so name a CMYK profile that carries one"
                ),
            ));
        }
    }
    let description = profile
        .info(lcms2::InfoType::Description, Locale::none())
        .map(|d| d.trim().to_string())
        .filter(|d| !d.is_empty())
        .unwrap_or_else(|| "caller CMYK profile".to_string());
    Ok((profile, description))
}

/// Little CMS's CMYK floats (percent) as inks in `0..=1`; a non-finite ink
/// is `Invariant`, never written into a plate.
fn finish_inks(mut inks: Vec<f32>) -> Result<Vec<f32>, PixlError> {
    for (i, v) in inks.iter_mut().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invariant(
                "separations",
                format!(
                    "ink sample {} of the separation is {v}, not a number — nothing was produced",
                    i / 4
                ),
            ));
        }
        // Little CMS's CMYK float range is 0..=100 percent.
        *v = (*v / 100.0).clamp(0.0, 1.0);
    }
    Ok(inks)
}

/// Linear PixlRGB (`channels` 1 or 3, interleaved `f32`) as interleaved CMYK
/// inks in `0..=1` through `cmyk`: the transform of [`separations`]
/// (perceptual, black-point compensation), from the graph's own working
/// space. Shared with the graph's `CmykSeparations` and `Preflight`.
pub(crate) fn linear_to_inks(
    rgb: &[f32],
    channels: u8,
    cmyk: &Profile,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let (from, format) = match channels {
        1 => (cms::linear_working(true)?, PixelFormat::GRAY_FLT),
        3 => (cms::pixlrgb_profile(true)?, PixelFormat::RGB_FLT),
        n => {
            return Err(PixlError::invalid(
                "image",
                format!("the picture has {n} channels — separations take a grey or RGB picture"),
            ));
        }
    };
    let stride = channels as usize * 4;
    let pixels = rgb.len() / channels as usize;
    let transform: Transform<u8, u8, GlobalContext, DisallowCache> = Transform::new_flags_context(
        GlobalContext::new(),
        &from,
        format,
        cmyk,
        PixelFormat::CMYK_FLT,
        Intent::Perceptual,
        Flags::NO_CACHE | Flags::BLACKPOINT_COMPENSATION,
    )
    .map_err(|e| PixlError::color("build CMYK separation transform", format!("{e:?}")))?;
    let mut inks = vec![0f32; pixels * 4];
    par::for_each_run(&mut inks, 4, threads, |first, out| {
        let n = out.len() / 4;
        let from = first * stride;
        transform.transform_pixels(
            &bytemuck::cast_slice::<f32, u8>(rgb)[from..from + n * stride],
            bytemuck::cast_slice_mut(out),
        );
    });
    finish_inks(inks)
}

/// Interleaved CMYK inks in `0..=1` as linear PixlRGB through `cmyk`: the way
/// back from [`linear_to_inks`], under the same intent.
pub(crate) fn inks_to_linear(
    inks: &[f32],
    cmyk: &Profile,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let transform: Transform<u8, u8, GlobalContext, DisallowCache> = Transform::new_flags_context(
        GlobalContext::new(),
        cmyk,
        PixelFormat::CMYK_FLT,
        &cms::pixlrgb_profile(true)?,
        PixelFormat::RGB_FLT,
        Intent::Perceptual,
        Flags::NO_CACHE | Flags::BLACKPOINT_COMPENSATION,
    )
    .map_err(|e| PixlError::color("build CMYK proof transform", format!("{e:?}")))?;
    // Little CMS's CMYK float range is 0..=100 percent.
    let percent: Vec<f32> = inks.iter().map(|v| v * 100.0).collect();
    let mut rgb = vec![0f32; inks.len() / 4 * 3];
    par::for_each_run(&mut rgb, 3, threads, |first, out| {
        let n = out.len() / 3;
        transform.transform_pixels(
            bytemuck::cast_slice::<f32, u8>(&percent[first * 4..(first + n) * 4]),
            bytemuck::cast_slice_mut(out),
        );
    });
    Ok(rgb)
}

/// CIE L*a*b* triples (relative to D50) as linear PixlRGB, white to white.
pub(crate) fn lab_to_linear(lab: &[f64]) -> Result<Vec<f32>, PixlError> {
    let failed = |e: lcms2::Error| PixlError::color("Lab to PixlRGB", e.to_string());
    let white = lcms2::CIExyY {
        x: 0.3457,
        y: 0.3585,
        Y: 1.0,
    };
    let transform: Transform<u8, u8, GlobalContext, DisallowCache> = Transform::new_flags_context(
        GlobalContext::new(),
        &Profile::new_lab4_context(GlobalContext::new(), &white).map_err(failed)?,
        PixelFormat::Lab_DBL,
        &cms::pixlrgb_profile(true)?,
        PixelFormat::RGB_FLT,
        Intent::RelativeColorimetric,
        Flags::NO_CACHE,
    )
    .map_err(failed)?;
    let mut rgb = vec![0f32; lab.len()];
    transform.transform_pixels(
        bytemuck::cast_slice::<f64, u8>(lab),
        bytemuck::cast_slice_mut::<f32, u8>(&mut rgb),
    );
    Ok(rgb)
}

/// An ink in `0..=1` as an 8-bit plate sample: rounded once.
pub(crate) fn ink_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// One 64-row block's ink figures, summed on its own so the fold over
/// blocks — in order, whatever the thread count — is deterministic
/// (the same fixed-block discipline as `analyze`).
#[derive(Default)]
struct InkBlock {
    sum: [f64; 4],
    max: [f32; 4],
    under_min_dot: [u64; 4],
    over_limit: u64,
    total_max: f32,
}

/// The preflight figures over interleaved CMYK inks: per-plate coverage,
/// maxima and under-minimum-dot counts; the maximum total ink; and the
/// pixels over the stated total-ink limit.
pub(crate) fn ink_stats(
    inks: &[f32],
    width: u32,
    height: u32,
    total_ink_limit: f32,
    min_dot: f32,
    threads: usize,
) -> (Vec<PlateStats>, f32, u64, u64) {
    const BLOCK_ROWS: usize = 64;
    let (w, h) = (width as usize, height as usize);
    let blocks = h.div_ceil(BLOCK_ROWS).max(1);
    let parts = par::map_ranges_min(
        blocks,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first, count| {
            let mut out = Vec::with_capacity(count);
            for block in first..first + count {
                let mut b = InkBlock::default();
                let y0 = block * BLOCK_ROWS;
                let y1 = ((block + 1) * BLOCK_ROWS).min(h);
                for p in y0 * w..y1 * w {
                    let px = &inks[p * 4..p * 4 + 4];
                    let mut total = 0f32;
                    for (k, &v) in px.iter().enumerate() {
                        b.sum[k] += f64::from(v);
                        if v > b.max[k] {
                            b.max[k] = v;
                        }
                        if v > 0.0 && v < min_dot {
                            b.under_min_dot[k] += 1;
                        }
                        total += v;
                    }
                    if total > b.total_max {
                        b.total_max = total;
                    }
                    if total > total_ink_limit {
                        b.over_limit += 1;
                    }
                }
                out.push(b);
            }
            out
        },
    );
    let pixels = (w * h) as f64;
    let mut sum = [0f64; 4];
    let mut max = [0f32; 4];
    let mut under = [0u64; 4];
    let mut over = 0u64;
    let mut total_max = 0f32;
    for part in &parts {
        for b in part {
            for k in 0..4 {
                sum[k] += b.sum[k];
                max[k] = max[k].max(b.max[k]);
                under[k] += b.under_min_dot[k];
            }
            over += b.over_limit;
            total_max = total_max.max(b.total_max);
        }
    }
    let plates = PROCESS_INKS
        .iter()
        .enumerate()
        .map(|(k, ink)| PlateStats {
            ink: ink.clone(),
            coverage: (sum[k] / pixels) as f32,
            max: max[k],
            pixels_under_min_dot: under[k],
        })
        .collect();
    let under_total: u64 = under.iter().sum();
    (plates, total_max, over, under_total)
}

/// The verdict table: (is it satisfied, is a miss a failure, its message).
/// Data first, folded after — the rules are stated here, in one place.
pub(crate) fn verdict(
    pixels_over_limit: u64,
    pixels_under_min_dot: u64,
    total_ink_limit: f32,
    min_dot: f32,
    effective_ppi: Option<f32>,
    ppi_minimum: f32,
) -> PreflightVerdict {
    let ppi_ok = effective_ppi.map(|ppi| ppi >= ppi_minimum);
    let checks: Vec<(bool, bool, String)> = vec![
        (
            pixels_over_limit == 0,
            true,
            format!(
                "{pixels_over_limit} pixels exceed the total ink limit of {total_ink_limit:.2} ({:.0}%)",
                total_ink_limit * 100.0
            ),
        ),
        (
            ppi_ok != Some(false),
            true,
            match effective_ppi {
                Some(ppi) => format!(
                    "effective resolution {ppi:.1} ppi is below the stated minimum of {ppi_minimum:.1} ppi"
                ),
                None => String::new(),
            },
        ),
        (
            pixels_under_min_dot == 0,
            false,
            format!(
                "{pixels_under_min_dot} ink samples lie below the minimum dot of {min_dot:.2} ({:.0}%) but above zero — they will not hold on press",
                min_dot * 100.0
            ),
        ),
    ];
    let failures: Vec<String> = checks
        .iter()
        .filter(|&&(ok, is_failure, _)| !ok && is_failure)
        .map(|(_, _, m)| m.clone())
        .collect();
    if !failures.is_empty() {
        return PreflightVerdict::Failures(failures);
    }
    let warnings: Vec<String> = checks
        .iter()
        .filter(|&&(ok, is_failure, _)| !ok && !is_failure)
        .map(|(_, _, m)| m.clone())
        .collect();
    if warnings.is_empty() {
        PreflightVerdict::Pass
    } else {
        PreflightVerdict::Warnings(warnings)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ink_u8_rounds_once() {
        assert_eq!(ink_u8(0.0), 0);
        assert_eq!(ink_u8(1.0), 255);
        assert_eq!(ink_u8(0.5), 128);
        assert_eq!(ink_u8(-0.2), 0);
        assert_eq!(ink_u8(1.2), 255);
    }

    #[test]
    fn ink_stats_count_over_limit_and_under_dot() {
        // Two pixels: (1,1,1,0) totals 3.0; (0, 0.01, 1, 0) totals 1.01.
        let inks = [1.0, 1.0, 1.0, 0.0, 0.0, 0.01, 1.0, 0.0];
        let (plates, total_max, over, under) = ink_stats(&inks, 2, 1, 2.5, 0.02, 1);
        assert_eq!(total_max, 3.0);
        assert_eq!(over, 1);
        assert_eq!(under, 1);
        assert_eq!(plates[1].pixels_under_min_dot, 1);
        assert_eq!(plates[0].coverage, 0.5);
        assert_eq!(plates[3].max, 0.0);
    }

    #[test]
    fn ink_stats_are_thread_count_independent() {
        let mut inks = Vec::new();
        for i in 0..200 * 150 {
            let v = ((i * 37) % 101) as f32 / 100.0;
            inks.extend([v, v * 0.5, 1.0 - v, 0.25]);
        }
        let a = ink_stats(&inks, 200, 150, 2.0, 0.03, 1);
        let b = ink_stats(&inks, 200, 150, 2.0, 0.03, 8);
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        assert_eq!(a.2, b.2);
        assert_eq!(a.3, b.3);
    }

    #[test]
    fn verdict_rules() {
        assert_eq!(
            verdict(0, 0, 3.0, 0.02, Some(300.0), 150.0),
            PreflightVerdict::Pass
        );
        assert_eq!(
            verdict(0, 0, 3.0, 0.02, None, 150.0),
            PreflightVerdict::Pass
        );
        match verdict(3, 5, 3.0, 0.02, Some(300.0), 150.0) {
            PreflightVerdict::Failures(f) => assert_eq!(f.len(), 1),
            other => panic!("expected failures, got {other:?}"),
        }
        match verdict(0, 5, 3.0, 0.02, Some(300.0), 150.0) {
            PreflightVerdict::Warnings(w) => assert_eq!(w.len(), 1),
            other => panic!("expected warnings, got {other:?}"),
        }
        match verdict(0, 0, 3.0, 0.02, Some(72.0), 150.0) {
            PreflightVerdict::Failures(f) => assert_eq!(f.len(), 1),
            other => panic!("expected failures, got {other:?}"),
        }
    }

    #[test]
    fn a_non_cmyk_profile_is_refused_by_field() {
        let srgb = cms::icc_bytes(&Profile::new_srgb()).unwrap();
        let err = cmyk_profile(&srgb).unwrap_err();
        assert!(
            matches!(&err, PixlError::InvalidRequest { field, .. } if field == "cmyk_profile"),
            "{err:?}"
        );
        let err = cmyk_profile(b"not an icc profile").unwrap_err();
        assert!(
            matches!(&err, PixlError::InvalidRequest { field, .. } if field == "cmyk_profile"),
            "{err:?}"
        );
    }
}
