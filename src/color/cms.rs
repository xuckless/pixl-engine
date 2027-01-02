//! Little CMS bindings — the only place in PIXL that actually transforms colour.
//!
//! Alpha never reaches lcms2. It is not colour, it carries no profile, and
//! routing it through a transform only invites the library's alpha-handling
//! quirks. Callers split it off, transform the colour channels, and reattach it.
//!
//! The working space is **linear PixlRGB** ([`pixlrgb`]). Linear because
//! averaging gamma-encoded samples is arithmetically wrong; PixlRGB because its
//! triangle encloses every visible colour, so no colour a source or a camera
//! holds is negative or clipped on the way through.
//!
//! **Threads.** Every transform here takes the caller's `threads` and cuts the
//! pixels into that many contiguous runs (`crate::par`). One transform serves
//! every run: it is built with `Flags::NO_CACHE`, which is exactly when the
//! `lcms2` crate marks a `Transform` `Sync` — lcms2 then keeps no state a
//! `cmsDoTransform` writes, so concurrent calls on disjoint pixels are sound.
//! The one-pixel cache it gives up only memoises the previous pixel's result,
//! so the numbers are the ones a cached transform produces, and they do not
//! depend on the thread count.
//!
//! **The analytic path.** Between the working space and a space PIXL defines
//! itself (`Srgb`, `LinearSrgb`, `DisplayP3`, `AdobeRgb`, `Rec2020`,
//! `PixlRgb`, `LinearPixlRgb`, `LinearDisplayP3`, named by the caller as
//! `known`), a move with
//! float samples on either side does not call lcms2 at all. lcms2 runs every
//! such transform through its float pipeline (`FloatXFORM`; a float format
//! on either side is enough), which for two matrix-shaper profiles is tone
//! curves → one joined 3×3 matrix → tone curves, with integer samples
//! unrolled as `v / 255` or `v / 65535` in `f32` and packed through
//! `_cmsQuickSaturateWord`. This module evaluates exactly that — the same
//! stages, the same `f64` arithmetic, the same `f32` between stages, the
//! same rounding — without the per-pixel overhead, and with the
//! input curve of a 16-bit ingest read from a table of its 65536 values.
//! `tests::the_analytic_path_is_what_little_cms_computes` holds the two
//! together bit for bit over every space, intent, black-point setting and
//! depth, including samples far outside `0..=1`. Grey is analytic too: for
//! a grey profile with a built-in space's curve (`GenericGray22`, or an RGB
//! space's curve on one channel) lcms2's pipeline is that curve → a 3×1
//! matrix into XYZ (`GrayInputMatrix`) → a 1×3 matrix picking Y
//! (`PickYMatrix`) → the reversed curve, the two matrices never joined
//! (`_MultiplyMatrix` joins only 3×3), and that is what [`Stage::Grey`]
//! evaluates. A caller's ICC profile and every integer-to-integer transform
//! stay on lcms2.
//!
//! **What is held.** A space PIXL defines has one analytic move each way, a
//! constant of the space: it is made from its profiles once a process
//! (`held`) and read after that, so a frame builds no profile for it.
//! Nothing a caller passes is held.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use lcms2::{
    CIExyY, CIExyYTRIPLE, DisallowCache, Flags, GlobalContext, Intent, PixelFormat, Profile, Tag,
    TagSignature, ToneCurve, Transform,
};

use crate::color::{Cicp, ColourSpaceRef, RenderingIntent, Resolved, pixlrgb};
use crate::error::PixlError;
use crate::frame::{FrameSample, Scale};
use crate::graph::nodes::pixel_source::SignalRange;
use crate::graph::{NodeKey, RenderCache, RenderSpan};
use crate::par;
use crate::request::Depth;
use crate::time::Rational;

const D65: CIExyY = CIExyY {
    x: 0.3127,
    y: 0.3290,
    Y: 1.0,
};

fn xy(x: f64, y: f64) -> CIExyY {
    CIExyY { x, y, Y: 1.0 }
}

fn triple(r: (f64, f64), g: (f64, f64), b: (f64, f64)) -> CIExyYTRIPLE {
    CIExyYTRIPLE {
        Red: xy(r.0, r.1),
        Green: xy(g.0, g.1),
        Blue: xy(b.0, b.1),
    }
}

/// The parameters of the exact sRGB transfer as an ICC type-4 parametric
/// curve: `(a·X + b)^2.4` above `0.04045`, `X / 12.92` below. Not "gamma 2.2" —
/// the difference is visible in shadows. They are the parameters lcms2's own
/// `cmsCreate_sRGBProfile` uses, so `Srgb` and `DisplayP3` share one curve.
pub(crate) const SRGB_PARAMS: [f64; 5] = [2.4, 1.0 / 1.055, 0.055 / 1.055, 1.0 / 12.92, 0.04045];

/// Adobe's specified gamma is 563/256, not 2.2. Using 2.2 shifts midtones.
const ADOBE_GAMMA: f64 = 563.0 / 256.0;

/// Rec.2020 and Rec.709 as a display encodes them: BT.1886's gamma 2.4.
const VIDEO_GAMMA: f64 = 2.4;

/// `GenericGray22`'s curve.
const GREY_GAMMA: f64 = 2.2;

fn srgb_curve() -> Result<ToneCurve, PixlError> {
    ToneCurve::new_parametric(4, &SRGB_PARAMS)
        .map_err(|e| PixlError::color("build sRGB tone curve", format!("{e:?}")))
}

fn gamma_curve(g: f64) -> ToneCurve {
    ToneCurve::new(g)
}

fn rgb_profile(
    primaries: CIExyYTRIPLE,
    curve: &ToneCurve,
    label: &str,
) -> Result<Profile, PixlError> {
    let curves = [curve, curve, curve];
    Profile::new_rgb(&D65, &primaries, &curves)
        .map_err(|e| PixlError::color("build RGB profile", format!("{label}: {e:?}")))
}

/// Build a profile for a space the caller named.
pub fn profile_for(space: &ColourSpaceRef) -> Result<Profile, PixlError> {
    match space {
        ColourSpaceRef::Srgb => Ok(Profile::new_srgb()),
        ColourSpaceRef::LinearSrgb => rgb_profile(
            triple((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
            &gamma_curve(1.0),
            "linear sRGB",
        ),
        ColourSpaceRef::DisplayP3 => rgb_profile(
            triple((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
            &srgb_curve()?,
            "Display P3",
        ),
        ColourSpaceRef::LinearDisplayP3 => rgb_profile(
            triple((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
            &gamma_curve(1.0),
            "linear Display P3",
        ),
        ColourSpaceRef::AdobeRgb => rgb_profile(
            triple((0.640, 0.330), (0.210, 0.710), (0.150, 0.060)),
            &gamma_curve(ADOBE_GAMMA),
            "Adobe RGB",
        ),
        ColourSpaceRef::Rec2020 => rgb_profile(
            triple((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
            &gamma_curve(VIDEO_GAMMA),
            "Rec.2020",
        ),
        ColourSpaceRef::Rec709 => rgb_profile(
            triple((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
            &gamma_curve(VIDEO_GAMMA),
            "Rec.709",
        ),
        // The published file, parsed, so the pixels are computed with the
        // s15.16 colorants it states: under the pure 2.2 curve the exact
        // colorants' rounding alone moves a dark channel by up to 30 16-bit
        // codes. The linear form is the working space as built (no curve
        // amplifies the rounding there, at most 6.7e-6).
        ColourSpaceRef::PixlRgb => Profile::new_icc(&pixlrgb_icc(false)?)
            .map_err(|e| PixlError::color("build PixlRGB profile", format!("{e:?}"))),
        ColourSpaceRef::LinearPixlRgb => pixlrgb_profile(true),
        // PQ and HLG have no ICC form. Refusing here is what keeps every
        // ConvertTo out of them; the HDR paths never ask for a profile.
        ColourSpaceRef::Rec2100Pq | ColourSpaceRef::Rec2100Hlg => Err(PixlError::color(
            "build profile",
            format!(
                "{} has no ICC equivalent — reach it with ColourPolicy::Expand (SDR source) or Preserve / Assign / ToneMap (HDR source), not ConvertTo",
                space.name()
            ),
        )),
        ColourSpaceRef::GenericGray22 => Profile::new_gray(&D65, &gamma_curve(GREY_GAMMA))
            .map_err(|e| PixlError::color("build grey profile", format!("{e:?}"))),
        // The log spaces (E73) are grading spaces: entered and left
        // analytically ([`SpaceMove::into_named`]), never a file's.
        ColourSpaceRef::AcesCct
        | ColourSpaceRef::DavinciIntermediate
        | ColourSpaceRef::PixlLog
        | ColourSpaceRef::Camera(_) => Err(PixlError::color(
            "build profile",
            format!(
                "{} is a log grading space with no ICC form — use it as a grade stage's, a blend's or a mask's space, not as a file's",
                space.name()
            ),
        )),
        ColourSpaceRef::Icc(bytes) => Profile::new_icc(bytes).map_err(|e| {
            PixlError::color(
                "parse ICC profile",
                format!(
                    "the supplied {} byte profile is not valid: {e:?}",
                    bytes.len()
                ),
            )
        }),
    }
}

/// Build a profile from CICP code points.
///
/// Only the code points with an exact ICC equivalent are honoured. PQ and HLG are
/// refused rather than approximated — silently treating an HDR transfer as if it
/// were sRGB is precisely the class of error this module exists to prevent.
pub fn profile_from_cicp(cicp: Cicp, grey: bool) -> Result<Profile, PixlError> {
    if cicp.is_hdr() {
        return Err(PixlError::color(
            "cicp → profile",
            format!(
                "{} has no ICC equivalent; it needs tone mapping, not a profile",
                cicp.transfer_name()
            ),
        ));
    }

    let curve = match cicp.transfer {
        1 | 6 | 14 | 15 => gamma_curve(2.4), // BT.709 / BT.601 family, displayed per BT.1886
        4 => gamma_curve(2.2),
        5 => gamma_curve(2.8),
        8 => gamma_curve(1.0),
        13 => srgb_curve()?,
        other => {
            return Err(PixlError::color(
                "cicp → profile",
                format!("transfer characteristic {other} is not one PIXL can build a profile for"),
            ));
        }
    };

    // SMPTE RP 431's DCI-P3 (11) has its own white; 12 is P3 under D65.
    let white = match cicp.primaries {
        11 => xy(0.314, 0.351),
        _ => D65,
    };
    if grey {
        return Profile::new_gray(&white, &curve)
            .map_err(|e| PixlError::color("build grey profile", format!("{e:?}")));
    }

    let primaries = match cicp.primaries {
        1 => triple((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
        5 => triple((0.640, 0.330), (0.290, 0.600), (0.150, 0.060)),
        6 | 7 => triple((0.630, 0.340), (0.310, 0.595), (0.155, 0.070)),
        9 => triple((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
        11 | 12 => triple((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
        other => {
            return Err(PixlError::color(
                "cicp → profile",
                format!("colour primaries {other} are not one PIXL can build a profile for"),
            ));
        }
    };
    Profile::new_rgb(&white, &primaries, &[&curve, &curve, &curve])
        .map_err(|e| PixlError::color("build RGB profile", format!("cicp: {e:?}")))
}

/// The profile describing an already-decoded buffer.
pub fn source_profile(resolved: &Resolved, grey: bool) -> Result<Profile, PixlError> {
    if let Some(icc) = &resolved.icc {
        // A frame in the working space (a RAW's Scene develop, a float file
        // PIXL wrote from one) enters through the very profile the working
        // space is built as, so the move in is the identity, bit for bit.
        if is_linear_pixlrgb(icc) {
            return linear_working(grey);
        }
        // Item 79: every call refuses a profile that doesn't describe the
        // pixels right after the decode, by field. This is the backstop, so
        // nothing reaches Little CMS's own refusal unnamed.
        if let Some(mismatch) = embedded_mismatch(icc, if grey { 1 } else { 3 }) {
            return Err(PixlError::color("embedded ICC profile", mismatch));
        }
        return Profile::new_icc(icc).map_err(|e| {
            PixlError::color(
                "parse embedded ICC profile",
                format!(
                    "the source's {} byte profile is not valid: {e:?}",
                    icc.len()
                ),
            )
        });
    }
    if let Some(space) = &resolved.space {
        return match grey && !space.is_grey() {
            true => grey_profile_for(space),
            false => profile_for(space),
        };
    }
    if let Some(cicp) = resolved.cicp {
        return profile_from_cicp(cicp, grey);
    }
    // resolve() always leaves at least a fallback space, so this is unreachable
    // in practice — but returning an error beats assuming sRGB behind the caller.
    Err(PixlError::color(
        "resolve source colour",
        "the source carries no ICC profile, no CICP code points and no assumed space",
    ))
}

/// The grey profile for grey pixels described by an RGB space: that space's
/// transfer on a single channel, with its white.
///
/// It is what an untagged grey PNG or JPEG resolves to (the format's default
/// is sRGB) and what an RGB source reduced with `pixel.channels: Some(1)` is
/// left with. An RGB profile cannot describe a one-channel buffer — lcms2
/// refuses the pair outright — and the grey profile with the same curve is
/// what `Preserve` already writes for grey through `profile_from_cicp`, so
/// ingest and egress agree.
pub(crate) fn grey_profile_for(space: &ColourSpaceRef) -> Result<Profile, PixlError> {
    let curve = match space {
        ColourSpaceRef::Srgb | ColourSpaceRef::DisplayP3 => srgb_curve()?,
        ColourSpaceRef::LinearSrgb | ColourSpaceRef::LinearDisplayP3 => gamma_curve(1.0),
        ColourSpaceRef::AdobeRgb => gamma_curve(ADOBE_GAMMA),
        ColourSpaceRef::Rec2020 | ColourSpaceRef::Rec709 => gamma_curve(VIDEO_GAMMA),
        ColourSpaceRef::PixlRgb => gamma_curve(pixlrgb::INTEGER_GAMMA),
        ColourSpaceRef::LinearPixlRgb => gamma_curve(1.0),
        // No ICC form either way; `profile_for` says so by name.
        ColourSpaceRef::Rec2100Pq
        | ColourSpaceRef::Rec2100Hlg
        | ColourSpaceRef::GenericGray22
        | ColourSpaceRef::AcesCct
        | ColourSpaceRef::DavinciIntermediate
        | ColourSpaceRef::PixlLog
        | ColourSpaceRef::Camera(_) => return profile_for(space),
        ColourSpaceRef::Icc(_) => {
            let profile = profile_for(space)?;
            if profile.color_space() == lcms2::ColorSpaceSignature::GrayData {
                return Ok(profile);
            }
            return Err(PixlError::color(
                "build grey profile",
                "the pixels are grey and the profile describing them is not; \
                 assign a grey profile, or keep three channels",
            ));
        }
    };
    Profile::new_gray(&D65, &curve)
        .map_err(|e| PixlError::color("build grey profile", format!("{}: {e:?}", space.name())))
}

/// The working space every float pass runs in: linear PixlRGB
/// ([`pixlrgb`]), or linear grey.
pub fn linear_working(grey: bool) -> Result<Profile, PixlError> {
    if grey {
        return Profile::new_gray(&D65, &gamma_curve(1.0))
            .map_err(|e| PixlError::color("build linear grey profile", format!("{e:?}")));
    }
    pixlrgb_profile(true)
}

/// PixlRGB as an ICC profile: linear (the working space, and what a frame
/// in it carries), or under its integer form's pure 2.2 power curve.
///
/// Little CMS builds the matrix from the primaries' unscaled columns
/// `(x, y, 1 − x − y)`, so blue's negative `y` needs nothing special. The
/// profile names itself and carries PIXL's copyright tag; its
/// chromaticity tag (`chrm`) is left out, because the ICC stores it as
/// unsigned fixed point and two of PixlRGB's coordinates are negative. The
/// tag is optional and informational: the colorants say everything.
pub(crate) fn pixlrgb_profile(linear: bool) -> Result<Profile, PixlError> {
    let p = pixlrgb::PRIMARIES_XY;
    let curve = gamma_curve(if linear { 1.0 } else { pixlrgb::INTEGER_GAMMA });
    let name = if linear {
        pixlrgb::LINEAR_NAME
    } else {
        "PixlRGB"
    };
    let mut profile = rgb_profile(
        triple((p[0][0], p[0][1]), (p[1][0], p[1][1]), (p[2][0], p[2][1])),
        &curve,
        name,
    )?;
    let text = |sig: TagSignature, text: &str, profile: &mut Profile| {
        let mut mlu = lcms2::MLU::new(1);
        let set = mlu.set_text_ascii(text, lcms2::Locale::new("en_US"));
        if set && profile.write_tag(sig, Tag::MLU(&mlu)) {
            Ok(())
        } else {
            Err(PixlError::color(
                "build PixlRGB profile",
                format!("{name}: could not write the {sig:?} tag"),
            ))
        }
    };
    text(TagSignature::ProfileDescriptionTag, name, &mut profile)?;
    text(TagSignature::CopyrightTag, pixlrgb::COPYRIGHT, &mut profile)?;
    profile.remove_tag(TagSignature::ChromaticityTag);
    Ok(profile)
}

/// PixlRGB's profile as bytes ([`pixlrgb_profile`]), reproducible as every
/// profile PIXL builds ([`icc_bytes`]) and with its MD5 profile ID set.
pub fn pixlrgb_icc(linear: bool) -> Result<Vec<u8>, PixlError> {
    let mut icc = icc_bytes(&pixlrgb_profile(linear)?)?;
    if icc.len() >= 128 {
        let id = profile_id(&icc);
        icc[84..100].copy_from_slice(&id);
    }
    Ok(icc)
}

/// Whether `icc` is PIXL's own linear PixlRGB profile, byte for byte: a
/// frame already in the working space, which enters it unchanged.
/// Item 79 (Pass 112): whether an embedded profile can describe pixels of
/// `colour_channels` (1 grey, 3 RGB): `Some` of the mismatch in words when it
/// can't, `None` when it can.
///
/// It can when its data colour space is the pixels' (Gray for grey, RGB for
/// colour) and it is a source class (input, display, output or colour space);
/// a device link, an abstract or a named-colour profile describes no pixels.
/// PIXL's own linear PixlRGB profile describes a grey frame too (the working
/// space's grey form, [`source_profile`]). A profile Little CMS can't parse
/// isn't judged here: [`source_profile`] refuses it as it always has.
pub(crate) fn embedded_mismatch(icc: &[u8], colour_channels: u8) -> Option<String> {
    if is_linear_pixlrgb(icc) {
        return None;
    }
    let profile = Profile::new_icc(icc).ok()?;
    let name = profile
        .info(lcms2::InfoType::Description, lcms2::Locale::none())
        .filter(|d| !d.trim().is_empty())
        .map_or_else(String::new, |d| format!(" ('{}')", d.trim()));
    let pixels = if colour_channels == 1 { "grey" } else { "RGB" };
    let class = profile.device_class();
    if matches!(
        class,
        lcms2::ProfileClassSignature::LinkClass
            | lcms2::ProfileClassSignature::AbstractClass
            | lcms2::ProfileClassSignature::NamedColorClass
    ) {
        return Some(format!(
            "the embedded ICC profile{name} is {} profile, which describes no pixels; the pixels are {pixels}",
            match class {
                lcms2::ProfileClassSignature::LinkClass => "a device-link",
                lcms2::ProfileClassSignature::AbstractClass => "an abstract",
                _ => "a named-colour",
            }
        ));
    }
    let space = profile.color_space();
    let fits = match colour_channels {
        1 => space == lcms2::ColorSpaceSignature::GrayData,
        _ => space == lcms2::ColorSpaceSignature::RgbData,
    };
    (!fits).then(|| {
        format!(
            "the embedded ICC profile{name} describes {} data, and the pixels are {pixels}",
            space_name(space)
        )
    })
}

/// A data colour space in words.
fn space_name(space: lcms2::ColorSpaceSignature) -> String {
    use lcms2::ColorSpaceSignature as S;
    match space {
        S::GrayData => "Gray".into(),
        S::RgbData => "RGB".into(),
        S::CmykData => "CMYK".into(),
        S::CmyData => "CMY".into(),
        S::LabData => "Lab".into(),
        S::XYZData => "XYZ".into(),
        S::YCbCrData => "YCbCr".into(),
        other => format!("{other:?}"),
    }
}

/// Item 79's refusal for a call that reads its source's embedded profile:
/// `InvalidRequest` naming `field`, with `remedy` saying what to send.
pub(crate) fn check_embedded(
    resolved: &Resolved,
    colour_channels: u8,
    field: &str,
    remedy: &str,
) -> Result<(), PixlError> {
    match resolved
        .icc
        .as_deref()
        .and_then(|icc| embedded_mismatch(icc, colour_channels))
    {
        Some(mismatch) => Err(PixlError::invalid(field, format!("{mismatch}; {remedy}"))),
        None => Ok(()),
    }
}

/// The remedy for a call that takes no colour override (Pass 112): re-tag.
pub(crate) const RETAG: &str = "this call takes no colour override, and PIXL won't guess which is true — re-tag the file with convert's colour: ColourPolicy::Assign { to } (stating what the pixels are) and send that";

pub(crate) fn is_linear_pixlrgb(icc: &[u8]) -> bool {
    pixlrgb_icc(true).is_ok_and(|ours| ours == icc) || is_pixlrgb_form(icc, true)
}

/// Whether `icc` is either of PIXL's PixlRGB profiles: the linear one or
/// the integer form's (the 2.2 curve, `docs/pixlrgb/PixlRGB.icc`). Byte for
/// byte when PIXL wrote it; otherwise by content — the published profile
/// files were serialised by another Little CMS build (timestamps, tag
/// layout), and they are still PixlRGB's profiles.
pub(crate) fn is_pixlrgb(icc: &[u8]) -> bool {
    is_linear_pixlrgb(icc)
        || pixlrgb_icc(false).is_ok_and(|ours| ours == icc)
        || is_pixlrgb_form(icc, false)
}

/// `icc` is the PixlRGB profile of the stated form by content: the same
/// colorant matrix and white point PIXL builds, and the same curve.
fn is_pixlrgb_form(icc: &[u8], linear: bool) -> bool {
    let Ok(profile) = Profile::new_icc(icc) else {
        return false;
    };
    let Ok(ours) = pixlrgb_profile(linear) else {
        return false;
    };
    let (Ok(a), Ok(b)) = (colorants(&profile), colorants(&ours)) else {
        return false;
    };
    if !a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() < 1e-4)
    {
        return false;
    }
    let white = |p: &Profile| match p.read_tag(TagSignature::MediaWhitePointTag) {
        Tag::CIEXYZ(xyz) => Some(*xyz),
        _ => None,
    };
    let (Some(w1), Some(w2)) = (white(&profile), white(&ours)) else {
        return false;
    };
    if (w1.X - w2.X).abs() >= 1e-4 || (w1.Y - w2.Y).abs() >= 1e-4 || (w1.Z - w2.Z).abs() >= 1e-4 {
        return false;
    }
    let want = if linear {
        1.0
    } else {
        crate::color::pixlrgb::INTEGER_GAMMA
    };
    // A look-up table would override the curves.
    !LUT_TAGS.iter().any(|&t| profile.has_tag(t))
        && [
            TagSignature::RedTRCTag,
            TagSignature::GreenTRCTag,
            TagSignature::BlueTRCTag,
        ]
        .into_iter()
        .all(|tag| {
            matches!(profile.read_tag(tag), Tag::ToneCurve(c)
                if c.estimated_gamma(0.01).is_some_and(|g| (g - want).abs() < 0.02))
        })
}

/// Whether an output's description says sRGB (or, for one channel, grey with
/// sRGB's curve): by its code points, else by the profile's content.
pub(crate) fn describes_srgb(meta: &crate::metadata::Meta) -> bool {
    match (meta.cicp, &meta.icc) {
        (Some(c), _) => c == crate::color::Cicp::SRGB,
        (None, Some(icc)) => is_srgb_form(icc),
        (None, None) => false,
    }
}

/// `icc` holds sRGB's curve at D50-adapted sRGB colorants (or is grey with
/// that curve), whichever build serialised it.
fn is_srgb_form(icc: &[u8]) -> bool {
    let (Ok(profile), Ok(curve)) = (Profile::new_icc(icc), srgb_curve()) else {
        return false;
    };
    let follows = |tag: TagSignature| {
        matches!(profile.read_tag(tag), Tag::ToneCurve(c)
        if (0..=16u8).all(|i| {
            let x = f32::from(i) / 16.0;
            (c.eval(x) - curve.eval(x)).abs() < 2e-3
        }))
    };
    if profile.color_space() == lcms2::ColorSpaceSignature::GrayData {
        return follows(TagSignature::GrayTRCTag);
    }
    let (Ok(srgb), Ok(a)) = (profile_for(&ColourSpaceRef::Srgb), colorants(&profile)) else {
        return false;
    };
    let Ok(b) = colorants(&srgb) else {
        return false;
    };
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .all(|(x, y)| (x - y).abs() < 1e-3)
        && [
            TagSignature::RedTRCTag,
            TagSignature::GreenTRCTag,
            TagSignature::BlueTRCTag,
        ]
        .into_iter()
        .all(follows)
}

/// A linear-transfer profile with the primaries of a named space — the space
/// gamut compression works in before the final move into the space itself.
pub fn linear_profile_of(space: &ColourSpaceRef) -> Result<Profile, PixlError> {
    let primaries = match space {
        ColourSpaceRef::Srgb | ColourSpaceRef::LinearSrgb | ColourSpaceRef::Rec709 => {
            triple((0.640, 0.330), (0.300, 0.600), (0.150, 0.060))
        }
        ColourSpaceRef::DisplayP3 | ColourSpaceRef::LinearDisplayP3 => {
            triple((0.680, 0.320), (0.265, 0.690), (0.150, 0.060))
        }
        ColourSpaceRef::AdobeRgb => triple((0.640, 0.330), (0.210, 0.710), (0.150, 0.060)),
        ColourSpaceRef::Rec2020 | ColourSpaceRef::Rec2100Pq | ColourSpaceRef::Rec2100Hlg => {
            triple((0.708, 0.292), (0.170, 0.797), (0.131, 0.046))
        }
        ColourSpaceRef::PixlRgb | ColourSpaceRef::LinearPixlRgb => return pixlrgb_profile(true),
        ColourSpaceRef::GenericGray22
        | ColourSpaceRef::Icc(_)
        | ColourSpaceRef::AcesCct
        | ColourSpaceRef::DavinciIntermediate
        | ColourSpaceRef::PixlLog
        | ColourSpaceRef::Camera(_) => {
            return Err(PixlError::color(
                "build linear profile",
                format!(
                    "{} has no RGB primaries to build a linear profile from",
                    space.name()
                ),
            ));
        }
    };
    rgb_profile(primaries, &gamma_curve(1.0), "linear target")
}

/// Serialise a profile so it can be embedded in an output file.
///
/// The bytes are the same on every run and every platform (see
/// `make_reproducible`). A caller's own profile never comes through here —
/// it is embedded verbatim.
pub fn icc_bytes(profile: &Profile) -> Result<Vec<u8>, PixlError> {
    let mut icc = profile
        .icc()
        .map_err(|e| PixlError::color("serialise ICC profile", format!("{e:?}")))?;
    make_reproducible(&mut icc);
    Ok(icc)
}

/// The creation date PIXL writes into every profile it builds:
/// 2026-01-01 00:00:00 UTC, as the header's six big-endian `u16`s.
pub(crate) const ICC_CREATED: [u16; 6] = [2026, 1, 1, 0, 0, 0];

/// Take the two run-dependent fields out of a serialised profile header.
///
/// Little CMS stamps the time the profile *object* was created (bytes 24..36)
/// and the platform it was built on (40..44: `MSFT` on Windows, `APPL`
/// elsewhere), and offers no setter for either. Both vary between two runs
/// of the same conversion, so the same request would write a different file.
/// They are overwritten with [`ICC_CREATED`] and `APPL`. If the header
/// carries a profile ID (84..100, an MD5 over the profile with the flags,
/// rendering intent and ID fields zeroed, ICC.1 § 7.2.18), it is recomputed
/// so it still matches; an all-zero ID means "not computed" and stays so.
fn make_reproducible(icc: &mut [u8]) {
    if icc.len() < 128 {
        return;
    }
    for (i, v) in ICC_CREATED.iter().enumerate() {
        icc[24 + 2 * i..26 + 2 * i].copy_from_slice(&v.to_be_bytes());
    }
    icc[40..44].copy_from_slice(b"APPL");
    if icc[84..100].iter().any(|&b| b != 0) {
        let id = profile_id(icc);
        icc[84..100].copy_from_slice(&id);
    }
}

/// The ICC profile ID of `icc`: MD5 over the bytes with the profile flags
/// (44..48), rendering intent (64..68) and the ID itself (84..100) zeroed.
fn profile_id(icc: &[u8]) -> [u8; 16] {
    let mut zeroed = icc.to_vec();
    zeroed[44..48].fill(0);
    zeroed[64..68].fill(0);
    zeroed[84..100].fill(0);
    md5::compute(&zeroed).0
}

fn intent_of(intent: RenderingIntent) -> Intent {
    match intent {
        RenderingIntent::Perceptual => Intent::Perceptual,
        RenderingIntent::RelativeColorimetric => Intent::RelativeColorimetric,
        RenderingIntent::Saturation => Intent::Saturation,
        RenderingIntent::AbsoluteColorimetric => Intent::AbsoluteColorimetric,
    }
}

/// The lcms2 pixel layout for interleaved samples stored at `depth`. Colour
/// channels only — 1 for grey, 3 for RGB. `f32` storage is lcms2's float
/// layout, so every function here that takes a `Depth` takes an `f32`
/// buffer too: into it nothing rounds and nothing clamps, since lcms2's float
/// pipeline carries values outside `0..=1` (see [`SpaceMove`]).
fn int_format(channels: u8, depth: Depth) -> Result<PixelFormat, PixlError> {
    Ok(match (channels, depth) {
        (_, Depth::F32) => return float_format(channels),
        (1, Depth::Eight) => PixelFormat::GRAY_8,
        (1, Depth::Sixteen) => PixelFormat::GRAY_16,
        (3, Depth::Eight) => PixelFormat::RGB_8,
        (3, Depth::Sixteen) => PixelFormat::RGB_16,
        (n, _) => {
            return Err(PixlError::color(
                "pixel layout",
                format!("colour transforms take 1 or 3 colour channels, got {n}"),
            ));
        }
    })
}

fn float_format(channels: u8) -> Result<PixelFormat, PixlError> {
    Ok(match channels {
        1 => PixelFormat::GRAY_FLT,
        3 => PixelFormat::RGB_FLT,
        n => {
            return Err(PixlError::color(
                "pixel layout",
                format!("colour transforms take 1 or 3 colour channels, got {n}"),
            ));
        }
    })
}

fn flags(black_point_compensation: bool) -> Flags {
    if black_point_compensation {
        Flags::BLACKPOINT_COMPENSATION
    } else {
        Flags::default()
    }
}

/// Number of whole pixels in a buffer, rejecting a ragged one rather than
/// letting lcms2 read past the end.
fn pixel_count(len: usize, stride: usize, what: &str) -> Result<usize, PixlError> {
    if stride == 0 || !len.is_multiple_of(stride) {
        return Err(PixlError::color(
            "colour transform",
            format!("{what}: buffer of {len} bytes is not a whole number of {stride}-byte pixels"),
        ));
    }
    Ok(len / stride)
}

// ── Shared transforms ────────────────────────────────────────────────────────

/// A transform the runs of one call share: no one-pixel cache, and therefore
/// `Sync` (see the module notes).
type Shared = Transform<u8, u8, GlobalContext, DisallowCache>;

/// Build a [`Shared`] transform. `what` names the operation in the error.
fn build(
    from: &Profile,
    in_format: PixelFormat,
    to: &Profile,
    out_format: PixelFormat,
    intent: Intent,
    flags: Flags,
    what: &str,
) -> Result<Shared, PixlError> {
    Transform::new_flags_context(
        GlobalContext::new(),
        from,
        in_format,
        to,
        out_format,
        intent,
        Flags::NO_CACHE | flags,
    )
    .map_err(|e| PixlError::color(what, format!("{e:?}")))
}

/// Run `t` from `src` (`in_stride` bytes a pixel) into `dst` (`out_stride`
/// bytes a pixel), cut into runs of whole pixels on `threads` scoped threads.
/// lcms2 transforms every pixel on its own, so the bytes are the same however
/// the buffer is cut.
fn run(
    t: &Shared,
    src: &[u8],
    in_stride: usize,
    dst: &mut [u8],
    out_stride: usize,
    threads: usize,
) {
    par::for_each_run(dst, out_stride, threads, |first, out| {
        let from = first * in_stride;
        let len = out.len() / out_stride * in_stride;
        t.transform_pixels(&src[from..from + len], out);
    });
}

/// [`run`] with the output written over the input: a float-to-float move,
/// whose pixels are the same size on both sides.
fn run_in_place(t: &Shared, buf: &mut [u8], stride: usize, threads: usize) {
    par::for_each_run(buf, stride, threads, |_, pixels| {
        t.transform_in_place(pixels)
    });
}

/// Transform interleaved `f32` samples described by `from` into integer samples
/// in `to`. The general form of [`from_linear_f32`], for a caller that holds
/// its floats in some other linear space.
#[expect(clippy::too_many_arguments)]
pub fn f32_to_int(
    src: &[f32],
    channels: u8,
    depth: Depth,
    from: &Profile,
    to: &Profile,
    intent: RenderingIntent,
    black_point_compensation: bool,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    let in_format = float_format(channels)?;
    let out_format = int_format(channels, depth)?;
    let count = pixel_count(src.len(), channels as usize, "float → integer")?;
    let transform = build(
        from,
        in_format,
        to,
        out_format,
        intent_of(intent),
        flags(black_point_compensation),
        "build output transform",
    )?;
    let out_stride = channels as usize * depth.bytes();
    let mut out = vec![0u8; count * out_stride];
    run(
        &transform,
        bytemuck::cast_slice(src),
        channels as usize * 4,
        &mut out,
        out_stride,
        threads,
    );
    Ok(out)
}

/// Transform interleaved integer colour samples into `f32` in the linear working
/// space. This is the entry point for colour-correct resampling.
///
/// `known` is the space `from` was built from with [`profile_for`], when it
/// is one; for a built-in RGB space the move is analytic (see the module
/// notes) and gives lcms2's floats exactly.
pub fn to_linear_f32(
    src: &[u8],
    channels: u8,
    depth: Depth,
    from: &Profile,
    known: Option<&ColourSpaceRef>,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let in_format = int_format(channels, depth)?;
    let out_format = float_format(channels)?;
    let stride = channels as usize * depth.bytes();
    let count = pixel_count(src.len(), stride, "linearise")?;
    if let Some(a) = analytic_out_of(known, from, channels)? {
        return Ok(analytic_linear(&a, src, depth, count, threads));
    }
    let working = linear_working(channels == 1)?;

    // Relative colorimetric with black point compensation: this is a working-space
    // move, not a rendering decision, so nothing should be reshaped on the way in.
    let transform = build(
        from,
        in_format,
        &working,
        out_format,
        Intent::RelativeColorimetric,
        Flags::BLACKPOINT_COMPENSATION,
        "build linearising transform",
    )?;

    let mut out = vec![0f32; count * channels as usize];
    // lcms2 sizes its work from the pixel format, and `u8` is its documented
    // "any format" escape hatch — so hand it a byte view rather than paying for
    // a second full-size buffer just to change the element type.
    run(
        &transform,
        src,
        stride,
        bytemuck::cast_slice_mut(&mut out),
        channels as usize * 4,
        threads,
    );
    Ok(out)
}

/// Transform interleaved integer colour samples into interleaved **sRGB-encoded**
/// `f32` RGB in `0..=1` — the encoding super-resolution models are trained on.
/// Grey input comes out as three equal channels, since that is what a model
/// expects to see.
pub fn to_srgb_f32(
    src: &[u8],
    channels: u8,
    depth: Depth,
    from: &Profile,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let srgb = Profile::new_srgb();
    // Pass 124b (P3): an RGB matrix-shaper at 8 or 16 bits takes Pass 110's
    // direct move, guarded against this function's own transform below.
    // (Both ways refuse a ragged buffer with the same error.)
    if channels == 3
        && matches!(depth, Depth::Eight | Depth::Sixteen)
        && pixel_count(src.len(), 3 * depth.bytes(), "encode for model")?
            >= model_ingest_min_pixels(depth)
    {
        let lcms = |bytes: &[u8]| to_srgb_f32_lcms(bytes, channels, depth, from, &srgb, threads);
        if let Some(out) = direct_int_to_f32(
            src,
            channels,
            depth,
            from,
            &srgb,
            Some(&ColourSpaceRef::Srgb),
            threads,
            lcms,
        )? {
            return Ok(out);
        }
    }
    to_srgb_f32_lcms(src, channels, depth, from, &srgb, threads)
}

/// [`to_srgb_f32`] through Little CMS.
fn to_srgb_f32_lcms(
    src: &[u8],
    channels: u8,
    depth: Depth,
    from: &Profile,
    srgb: &Profile,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let in_format = int_format(channels, depth)?;
    let stride = channels as usize * depth.bytes();
    let count = pixel_count(src.len(), stride, "encode for model")?;
    let transform = build(
        from,
        in_format,
        srgb,
        PixelFormat::RGB_FLT,
        Intent::RelativeColorimetric,
        Flags::BLACKPOINT_COMPENSATION,
        "build model-input transform",
    )?;

    let mut out = vec![0f32; count * 3];
    run(
        &transform,
        src,
        stride,
        bytemuck::cast_slice_mut(&mut out),
        12,
        threads,
    );
    Ok(out)
}

/// sRGB-encoded `f32` RGB into the linear working space, with `channels`
/// colour channels (1 or 3) — for resampling a model's output in linear light.
pub fn srgb_f32_to_linear(
    src: &[f32],
    channels: u8,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let out_format = float_format(channels)?;
    let count = pixel_count(src.len(), 3, "linearise model output")?;
    let srgb = Profile::new_srgb();
    let working = linear_working(channels == 1)?;
    let transform = build(
        &srgb,
        PixelFormat::RGB_FLT,
        &working,
        out_format,
        Intent::RelativeColorimetric,
        Flags::BLACKPOINT_COMPENSATION,
        "build linearising transform",
    )?;

    let mut out = vec![0f32; count * channels as usize];
    run(
        &transform,
        bytemuck::cast_slice(src),
        12,
        bytemuck::cast_slice_mut(&mut out),
        channels as usize * 4,
        threads,
    );
    Ok(out)
}

/// Interleaved `f32` samples, `in_channels` per pixel in the space `from`
/// describes, into a new buffer of `out_channels` per pixel in `to` —
/// relative colorimetric with black point compensation, the working-space
/// move every model's way in and out uses. Grey to RGB gives the neutral;
/// RGB to grey its luminance. Values outside `0..=1` go through as Little
/// CMS's float pipeline carries them.
pub fn move_f32(
    src: &[f32],
    in_channels: u8,
    from: &Profile,
    out_channels: u8,
    to: &Profile,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let count = pixel_count(src.len(), in_channels as usize, "model move")?;
    let transform = build(
        from,
        float_format(in_channels)?,
        to,
        float_format(out_channels)?,
        Intent::RelativeColorimetric,
        Flags::BLACKPOINT_COMPENSATION,
        "build model-space move",
    )?;
    let mut out = vec![0f32; count * out_channels as usize];
    run(
        &transform,
        bytemuck::cast_slice(src),
        in_channels as usize * 4,
        bytemuck::cast_slice_mut(&mut out),
        out_channels as usize * 4,
        threads,
    );
    Ok(out)
}

/// Transform interleaved `f32` samples described by `from` into `f32` samples
/// encoded in `to` — the general form of [`linear_f32_to_space`], for the
/// gamut-compressed tone map whose floats sit in the target's own linear
/// primaries, when the rounding is going to be dithered rather than lcms2's.
#[allow(clippy::too_many_arguments)]
pub fn f32_to_f32(
    src: &[f32],
    channels: u8,
    from: &Profile,
    to: &Profile,
    intent: RenderingIntent,
    black_point_compensation: bool,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let mut out = src.to_vec();
    float_move(
        &mut out,
        channels,
        from,
        to,
        (intent, black_point_compensation),
        threads,
        "build float transform",
    )?;
    Ok(out)
}

/// One float-to-float Little CMS transform over `buf`, in place.
fn float_move(
    buf: &mut [f32],
    channels: u8,
    from: &Profile,
    to: &Profile,
    (intent, black_point_compensation): (RenderingIntent, bool),
    threads: usize,
    what: &str,
) -> Result<(), PixlError> {
    let format = float_format(channels)?;
    pixel_count(buf.len(), channels as usize, "float → float")?;
    let transform = build(
        from,
        format,
        to,
        format,
        intent_of(intent),
        flags(black_point_compensation),
        what,
    )?;
    run_in_place(
        &transform,
        bytemuck::cast_slice_mut(buf),
        channels as usize * 4,
        threads,
    );
    Ok(())
}

/// Soft proofing's distance (`Inspect::GamutWarning`, 0.21.0): for each
/// pixel of `lin` (linear working floats, `channels` 1 or 3; a grey pixel is
/// the neutral `(Y, Y, Y)`), the CIEDE2000 distance between its own CIELAB
/// and the CIELAB of what the output profile `to` makes of it.
///
/// The way out is `intent` with `black_point_compensation`; every device
/// channel is then held to its encoding's range (0..1, CMYK 0..100 %), since
/// a device makes nothing past its own colorants — Little CMS's float
/// pipeline would otherwise carry a matrix-shaper's out-of-range values
/// through unchanged; the way back, and the pixel's own CIELAB, are
/// relative colorimetric (absolute when `intent` is), into CIELAB D50.
/// Every transform is per pixel and `Sync` (no cache), so the plane is the
/// same at any thread count. A distance that is not a number is
/// `Invariant`, never written.
/// The output profile a gamut warning proofs against (`Inspect::GamutWarning`'s
/// `to`), its device format, channel count and each channel's range: an RGB,
/// grey or CMYK profile (0..100 % for CMYK), else refused by `inspect.to`.
/// Called by the request's validation too, so a bad profile is refused
/// before a byte of the source is read.
pub(crate) fn proof_target(
    to: &ColourSpaceRef,
) -> Result<(Profile, PixelFormat, usize, f32), PixlError> {
    use lcms2::ColorSpaceSignature as S;
    let target = profile_for(to).map_err(|e| PixlError::invalid("inspect.to", e))?;
    let (format, channels, max) = match target.color_space() {
        S::RgbData => (PixelFormat::RGB_FLT, 3, 1.0f32),
        S::GrayData => (PixelFormat::GRAY_FLT, 1, 1.0),
        S::CmykData => (PixelFormat::CMYK_FLT, 4, 100.0),
        other => {
            return Err(PixlError::invalid(
                "inspect.to",
                format!(
                    "is a {} profile — name an RGB, CMYK or grey output profile",
                    space_name(other)
                ),
            ));
        }
    };
    Ok((target, format, channels, max))
}

pub(crate) fn gamut_distance(
    lin: &[f32],
    channels: u8,
    to: &ColourSpaceRef,
    intent: RenderingIntent,
    black_point_compensation: bool,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let ch = channels as usize;
    if !matches!(ch, 1 | 3) {
        return Err(PixlError::color(
            "gamut warning",
            format!("takes 1 or 3 colour channels, got {ch}"),
        ));
    }
    let pixels = pixel_count(lin.len(), ch, "gamut warning")?;
    let (target, device_format, device_ch, device_max) = proof_target(to)?;
    let working = linear_working(false)?;
    // CIELAB's own D50, as Little CMS states it (cmsD50_XYZ).
    let (x, y, z) = (0.9642, 1.0, 0.8249);
    let d50 = CIExyY {
        x: x / (x + y + z),
        y: y / (x + y + z),
        Y: 1.0,
    };
    let lab = Profile::new_lab4_context(GlobalContext::new(), &d50)
        .map_err(|e| PixlError::color("build CIELAB profile", format!("{e:?}")))?;
    let back = match intent {
        RenderingIntent::AbsoluteColorimetric => Intent::AbsoluteColorimetric,
        _ => Intent::RelativeColorimetric,
    };
    let out_to = build(
        &working,
        PixelFormat::RGB_FLT,
        &target,
        device_format,
        intent_of(intent),
        flags(black_point_compensation),
        "build the proof's way out",
    )?;
    let from_device = build(
        &target,
        device_format,
        &lab,
        PixelFormat::Lab_FLT,
        back,
        Flags::default(),
        "build the proof's way back",
    )?;
    let own = build(
        &working,
        PixelFormat::RGB_FLT,
        &lab,
        PixelFormat::Lab_FLT,
        back,
        Flags::default(),
        "build the picture's CIELAB",
    )?;
    // Fixed blocks inside each run: the scratch stays small, and every
    // pixel's arithmetic is its own.
    const BLOCK: usize = 4096;
    let mut out = vec![0f32; pixels];
    par::for_each_run(&mut out, 1, threads, |first, run| {
        let mut rgb = vec![0f32; BLOCK * 3];
        let mut device = vec![0f32; BLOCK * device_ch];
        let mut proofed = vec![0f32; BLOCK * 3];
        let mut original = vec![0f32; BLOCK * 3];
        for (b, block) in run.chunks_mut(BLOCK).enumerate() {
            let at = first + b * BLOCK;
            let n = block.len();
            let rgb = &mut rgb[..n * 3];
            if ch == 3 {
                rgb.copy_from_slice(&lin[at * 3..(at + n) * 3]);
            } else {
                for (px, &v) in rgb.as_chunks_mut::<3>().0.iter_mut().zip(&lin[at..at + n]) {
                    px.fill(v);
                }
            }
            let device = &mut device[..n * device_ch];
            let proofed = &mut proofed[..n * 3];
            let original = &mut original[..n * 3];
            out_to.transform_pixels(bytemuck::cast_slice(rgb), bytemuck::cast_slice_mut(device));
            for v in device.iter_mut() {
                *v = v.clamp(0.0, device_max);
            }
            from_device.transform_pixels(
                bytemuck::cast_slice(device),
                bytemuck::cast_slice_mut(proofed),
            );
            own.transform_pixels(
                bytemuck::cast_slice(rgb),
                bytemuck::cast_slice_mut(original),
            );
            for ((d, p), o) in block
                .iter_mut()
                .zip(proofed.as_chunks::<3>().0)
                .zip(original.as_chunks::<3>().0)
            {
                let lab = |v: &[f32]| lcms2::CIELab {
                    L: f64::from(v[0]),
                    a: f64::from(v[1]),
                    b: f64::from(v[2]),
                };
                *d = lcms2::CIELabExt::cie2000_delta_e(&lab(o), &lab(p), 1.0, 1.0, 1.0) as f32;
            }
        }
    });
    if let Some(i) = out.iter().position(|d| !d.is_finite()) {
        return Err(PixlError::invariant(
            "gamut warning",
            format!("pixel {i}'s ΔE2000 is {}, not a number", out[i]),
        ));
    }
    Ok(out)
}

/// `f32` linear working-space samples into `f32` samples encoded in `to` —
/// through Little CMS, whatever `to` is. A grade stage and a blend enter their
/// space with a [`SpaceMove`] instead, which is analytic for the spaces PIXL
/// defines; this is the general form, for a destination known only as a
/// profile.
///
/// No range is imposed: what comes out of `0..=1` is what lcms2's parametric
/// curves give (see [`SpaceMove`] for what that is, space by space).
pub fn linear_f32_to_space(
    src: &[f32],
    channels: u8,
    to: &Profile,
    intent: RenderingIntent,
    black_point_compensation: bool,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let working = linear_working(channels == 1)?;
    let mut out = src.to_vec();
    float_move(
        &mut out,
        channels,
        &working,
        to,
        (intent, black_point_compensation),
        threads,
        "build encoding transform",
    )?;
    Ok(out)
}

/// Transform `f32` linear working-space samples back out to integer samples in a
/// destination profile.
///
/// `known` is as for [`to_linear_f32`]: a built-in RGB destination is
/// reached analytically, with lcms2's own rounding.
#[expect(clippy::too_many_arguments)]
pub fn from_linear_f32(
    src: &[f32],
    channels: u8,
    depth: Depth,
    to: &Profile,
    known: Option<&ColourSpaceRef>,
    intent: RenderingIntent,
    black_point_compensation: bool,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    // The formats first: a refusal comes in the same order on every path.
    float_format(channels)?;
    int_format(channels, depth)?;
    let count = pixel_count(src.len(), channels as usize, "delinearise")?;
    if let Some(a) = analytic_into(known, to, channels)? {
        let mut out = vec![0u8; count * channels as usize * depth.bytes()];
        analytic_egress(&a, src, depth, &mut out, threads);
        return Ok(out);
    }
    let working = linear_working(channels == 1)?;
    let lcms = |src: &[f32]| {
        from_linear_f32_lcms(
            src,
            channels,
            depth,
            to,
            &working,
            intent,
            black_point_compensation,
            threads,
        )
    };
    // Pass 124b (P2): 8 bits into any other matrix-shaper (an embedded
    // profile) by step points, guarded against Little CMS's own transform.
    if depth == Depth::Eight
        && count >= EGRESS_MIN_PIXELS
        && let Some(out) = embedded_egress8(src, channels, to, &working, threads, lcms)?
    {
        return Ok(out);
    }
    lcms(src)
}

/// [`from_linear_f32`] through Little CMS.
#[expect(clippy::too_many_arguments)]
fn from_linear_f32_lcms(
    src: &[f32],
    channels: u8,
    depth: Depth,
    to: &Profile,
    working: &Profile,
    intent: RenderingIntent,
    black_point_compensation: bool,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    let in_format = float_format(channels)?;
    let out_format = int_format(channels, depth)?;
    let count = pixel_count(src.len(), channels as usize, "delinearise")?;
    let transform = build(
        working,
        in_format,
        to,
        out_format,
        intent_of(intent),
        flags(black_point_compensation),
        "build delinearising transform",
    )?;

    let out_stride = channels as usize * depth.bytes();
    let mut out = vec![0u8; count * out_stride];
    run(
        &transform,
        bytemuck::cast_slice(src),
        channels as usize * 4,
        &mut out,
        out_stride,
        threads,
    );
    Ok(out)
}

// ── Space moves ─────────────────────────────────────────────────────────────

/// A float move between the linear working space and an encoded space, built
/// once (at plan time) and run in place as often as it is needed.
///
/// For the RGB spaces PIXL defines itself — `Srgb`, `LinearSrgb`,
/// `DisplayP3`, `AdobeRgb`, `Rec2020`, `PixlRgb`, `LinearPixlRgb` and
/// `LinearDisplayP3`, whose
/// profiles `profile_for` builds from a matrix and a parametric curve — and
/// for grey pixels under one of their curves or `GenericGray22` — the move
/// is **analytic**: the matrix-shaper (or grey) pipeline lcms2 would build,
/// evaluated here without it. Anything else (a caller's ICC profile) is a
/// Little CMS transform. The two agree to the last bit on x86-64 and within
/// `1e-5` wherever a C compiler fuses the matrix's multiply-adds; the test
/// says which.
///
/// What lcms2 does with values outside `0..=1`, and so what this does: no
/// space clips anything above 1 (the parametric curves are unbounded); the
/// pure-gamma spaces (`AdobeRgb`, `Rec2020`, `PixlRgb`) send a negative
/// linear value to 0 on the way in and a negative encoded value to 0 on the
/// way out; `Srgb` and `DisplayP3` carry negatives through their linear toe
/// (`× 12.92` one way, `÷ 12.92` the other); `LinearSrgb`,
/// `LinearPixlRgb` and `LinearDisplayP3` carry everything. All four rendering intents and both
/// black-point settings are the same numbers between these spaces: every
/// one is D65 with a black at zero.
pub struct SpaceMove {
    channels: usize,
    how: How,
}

enum How {
    /// The move is the identity (same space both ways, joined matrix
    /// dropped, both curves linear): no sample is touched, lcms's curve
    /// domain clamp included (item 15).
    Identity,
    Analytic(Analytic),
    Lcms(Shared),
    /// A log grading space (E73, [`crate::color::log`]): its matrix and
    /// curve in `f64`, one rounding.
    Log(crate::color::log::LogMove),
}

impl SpaceMove {
    /// Working space → the space `profile` describes. `known` is the space
    /// `profile` was built from with [`profile_for`], when it is one; `None`
    /// (or an `Icc` space) is a profile known only as a profile.
    pub fn into_space(
        known: Option<&ColourSpaceRef>,
        profile: &Profile,
        channels: u8,
        intent: RenderingIntent,
        black_point_compensation: bool,
    ) -> Result<SpaceMove, PixlError> {
        if let Some(a) = analytic_into(known, profile, channels)? {
            return Ok(SpaceMove::analytic(channels, a));
        }
        let working = linear_working(channels == 1)?;
        let format = float_format(channels)?;
        Ok(SpaceMove {
            channels: channels as usize,
            how: How::Lcms(build(
                &working,
                format,
                profile,
                format,
                intent_of(intent),
                flags(black_point_compensation),
                "build encoding transform",
            )?),
        })
    }

    /// The space `profile` describes → working space: the inverse of
    /// [`SpaceMove::into_space`].
    pub fn out_of_space(
        known: Option<&ColourSpaceRef>,
        profile: &Profile,
        channels: u8,
        intent: RenderingIntent,
        black_point_compensation: bool,
    ) -> Result<SpaceMove, PixlError> {
        if let Some(a) = analytic_out_of(known, profile, channels)? {
            return Ok(SpaceMove::analytic(channels, a));
        }
        let working = linear_working(channels == 1)?;
        let format = float_format(channels)?;
        Ok(SpaceMove {
            channels: channels as usize,
            how: How::Lcms(build(
                profile,
                format,
                &working,
                format,
                intent_of(intent),
                flags(black_point_compensation),
                "build linearising transform",
            )?),
        })
    }

    /// The move `a` describes; one that touches no sample is the identity.
    fn analytic(channels: u8, a: Analytic) -> SpaceMove {
        SpaceMove {
            channels: channels as usize,
            how: if a.is_identity_move() {
                How::Identity
            } else {
                How::Analytic(a)
            },
        }
    }

    /// Working space → a space the caller named, with no profile in hand:
    /// a log grading space (E73) analytically, a space PIXL defines from
    /// what is `held` for it, any other through [`profile_for`] and
    /// [`SpaceMove::into_space`].
    pub fn into_named(
        space: &ColourSpaceRef,
        channels: u8,
        intent: RenderingIntent,
        black_point_compensation: bool,
    ) -> Result<SpaceMove, PixlError> {
        if let Some(curve) = crate::color::log::LogCurve::of(space) {
            return Ok(SpaceMove {
                channels: channels as usize,
                how: How::Log(crate::color::log::LogMove::new(
                    curve,
                    channels as usize,
                    true,
                )),
            });
        }
        // Only where `profile_for` describes pixels of `channels`: any other
        // pairing is refused below, as before.
        if (channels == 1) == space.is_grey()
            && let Some([into, _]) = held(space, channels)?
        {
            return Ok(SpaceMove::analytic(channels, into));
        }
        let profile = profile_for(space)?;
        SpaceMove::into_space(
            Some(space),
            &profile,
            channels,
            intent,
            black_point_compensation,
        )
    }

    /// The inverse of [`SpaceMove::into_named`].
    pub fn out_of_named(
        space: &ColourSpaceRef,
        channels: u8,
        intent: RenderingIntent,
        black_point_compensation: bool,
    ) -> Result<SpaceMove, PixlError> {
        if let Some(curve) = crate::color::log::LogCurve::of(space) {
            return Ok(SpaceMove {
                channels: channels as usize,
                how: How::Log(crate::color::log::LogMove::new(
                    curve,
                    channels as usize,
                    false,
                )),
            });
        }
        // Only where `profile_for` describes pixels of `channels`: any other
        // pairing is refused below, as before.
        if (channels == 1) == space.is_grey()
            && let Some([_, out_of]) = held(space, channels)?
        {
            return Ok(SpaceMove::analytic(channels, out_of));
        }
        let profile = profile_for(space)?;
        SpaceMove::out_of_space(
            Some(space),
            &profile,
            channels,
            intent,
            black_point_compensation,
        )
    }

    /// Move `buf` (interleaved samples, `channels` per pixel) in place, cut
    /// into runs of whole pixels on `threads` scoped threads.
    pub fn apply(&self, buf: &mut [f32], threads: usize) -> Result<(), PixlError> {
        pixel_count(buf.len(), self.channels, "space move")?;
        match &self.how {
            How::Identity => {}
            How::Analytic(a) => {
                let ch = self.channels;
                par::for_each_run(buf, ch, threads, |_, pixels| {
                    for px in pixels.chunks_exact_mut(ch) {
                        a.pixel(px);
                    }
                })
            }
            How::Lcms(t) => {
                run_in_place(t, bytemuck::cast_slice_mut(buf), self.channels * 4, threads)
            }
            How::Log(m) => m.apply(buf, threads),
        }
        Ok(())
    }
}

/// The transfer function of a built-in RGB space, as the ICC parametric curve
/// its profile carries (`profile_for` builds each one from these). `None` for
/// a space lcms2 must evaluate.
#[derive(Debug, Clone, Copy)]
enum Transfer {
    /// ICC type 1: `Y = X^g`.
    Gamma(f64),
    /// ICC type 4 with [`SRGB_PARAMS`].
    Srgb,
}

/// The transfer function of `known`, when it is a built-in space and
/// `profile` really is its profile: an RGB profile over three channels, or a
/// grey one with an XYZ connection space over one (lcms2 builds a grey
/// profile's pipeline differently on a Lab PCS), and a tone curve that lcms2
/// evaluates to exactly what [`Curve`] does at a spread of probe points. A
/// profile that is not what `known` says keeps lcms2 rather than being
/// computed wrongly.
fn builtin(known: Option<&ColourSpaceRef>, profile: &Profile, channels: u8) -> Option<Transfer> {
    let tags: &[TagSignature] = match channels {
        3 if profile.color_space() == lcms2::ColorSpaceSignature::RgbData => &[
            TagSignature::RedTRCTag,
            TagSignature::GreenTRCTag,
            TagSignature::BlueTRCTag,
        ],
        1 if profile.color_space() == lcms2::ColorSpaceSignature::GrayData
            && profile.pcs() == lcms2::ColorSpaceSignature::XYZData =>
        {
            &[TagSignature::GrayTRCTag]
        }
        _ => return None,
    };
    let transfer = Transfer::of(known?)?;
    let forward = transfer.forward();
    for &sig in tags {
        let Tag::ToneCurve(curve) = profile.read_tag(sig) else {
            return None;
        };
        for probe in [-0.1f32, 0.0, 0.002, 0.03, 0.2, 0.5, 0.9, 1.0, 1.7] {
            if curve.eval(probe).to_bits() != forward.eval(probe).to_bits() {
                return None;
            }
        }
    }
    Some(transfer)
}

impl Transfer {
    fn of(space: &ColourSpaceRef) -> Option<Transfer> {
        match space {
            ColourSpaceRef::Srgb | ColourSpaceRef::DisplayP3 => Some(Transfer::Srgb),
            ColourSpaceRef::LinearSrgb | ColourSpaceRef::LinearDisplayP3 => {
                Some(Transfer::Gamma(1.0))
            }
            ColourSpaceRef::AdobeRgb => Some(Transfer::Gamma(ADOBE_GAMMA)),
            ColourSpaceRef::Rec2020 | ColourSpaceRef::Rec709 => Some(Transfer::Gamma(VIDEO_GAMMA)),
            ColourSpaceRef::PixlRgb => Some(Transfer::Gamma(pixlrgb::INTEGER_GAMMA)),
            ColourSpaceRef::LinearPixlRgb => Some(Transfer::Gamma(1.0)),
            ColourSpaceRef::GenericGray22 => Some(Transfer::Gamma(GREY_GAMMA)),
            ColourSpaceRef::Rec2100Pq
            | ColourSpaceRef::Rec2100Hlg
            | ColourSpaceRef::Icc(_)
            | ColourSpaceRef::AcesCct
            | ColourSpaceRef::DavinciIntermediate
            | ColourSpaceRef::PixlLog
            | ColourSpaceRef::Camera(_) => None,
        }
    }

    fn forward(self) -> Curve {
        match self {
            Transfer::Gamma(g) => Curve::Gamma { g, reversed: false },
            Transfer::Srgb => Curve::Srgb,
        }
    }

    /// lcms2 reverses a single-segment parametric curve analytically, as the
    /// negative type with the same parameters (`cmsReverseToneCurveEx`).
    fn reversed(self) -> Curve {
        match self {
            Transfer::Gamma(g) => Curve::Gamma { g, reversed: true },
            Transfer::Srgb => {
                // Type −4's breakpoint, `(a·d + b)^γ`: lcms2 works it out on
                // every call; it is the same number every time.
                let p = SRGB_PARAMS;
                let e = p[1] * p[4] + p[2];
                let disc = if e < 0.0 { 0.0 } else { e.powf(p[0]) };
                Curve::SrgbReversed { disc }
            }
        }
    }
}

/// lcms2's constants for the arithmetic below (`lcms2_internal.h`,
/// `cmsgamma.c`, `cmsio1.c`, `cmsopt.c`), so the analytic moves compute what
/// its pipelines compute.
mod lcms {
    /// The domain of a parametric segment, `(-1E22F, +1E22F]`.
    pub const MINUS_INF: f64 = -1e22f32 as f64;
    pub const PLUS_INF: f64 = 1e22f32 as f64;
    pub const MATRIX_DET_TOLERANCE: f64 = 0.0001;
    pub const MAX_ENCODEABLE_XYZ: f64 = 1.0 + 32767.0 / 32768.0;
    /// The scale a matrix-shaper's matrix carries into, and out of, the PCS.
    pub const INP_ADJ: f64 = 1.0 / MAX_ENCODEABLE_XYZ;
    pub const OUTP_ADJ: f64 = MAX_ENCODEABLE_XYZ;
    /// `CloseEnoughFloat`: how near the identity a joined matrix must be for
    /// the pipeline to drop it.
    pub const IDENTITY_TOLERANCE: f64 = 0.00001f32 as f64;
    /// `cmsD50X`, `cmsD50Y`, `cmsD50Z`.
    pub const D50: [f64; 3] = [0.9642, 1.0, 0.8249];
    /// `GrayInputMatrix`: a grey value into the XYZ PCS, `InpAdj × D50`.
    pub const GREY_INPUT: [f64; 3] = [INP_ADJ * D50[0], INP_ADJ * D50[1], INP_ADJ * D50[2]];
    /// `PickYMatrix`: the PCS's Y back out, `(0, OutpAdj × D50Y, 0)`.
    pub const PICK_Y: [f64; 3] = [0.0, OUTP_ADJ * D50[1], 0.0];

    /// `_cmsQuickFloor`: floor through the double-rounding trick — `val`
    /// rounded to the nearest `2⁻¹⁶` (ties to even), then floored.
    #[inline]
    pub fn quick_floor(val: f64) -> i32 {
        let t = val + 68719476736.0 * 1.5;
        (t.to_bits() as u32 as i32) >> 16
    }

    /// `_cmsQuickSaturateWord`: `d` rounded to a 16-bit code, saturating.
    #[inline]
    pub fn quick_saturate_word(d: f64) -> u16 {
        let d = d + 0.5;
        if d <= 0.0 {
            return 0;
        }
        if d >= 65535.0 {
            return 0xffff;
        }
        (quick_floor(d - 32767.0) as u16).wrapping_add(32767)
    }

    /// `FROM_16_TO_8`.
    #[inline]
    pub fn from_16_to_8(v: u16) -> u8 {
        ((v as u32 * 65281 + 8388608) >> 24) as u8
    }
}

/// One tone-curve stage, evaluated as `cmsEvalToneCurveFloat` evaluates a
/// single-segment parametric curve: the `f32` promoted to `f64`, checked
/// against the segment's domain, the formula in `f64`, back to `f32`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Curve {
    /// Type 1 (`X^g`) or its reverse, type −1 (`X^(1/g)`). A negative input is
    /// carried through when `g` is 1 and sent to 0 otherwise.
    Gamma { g: f64, reversed: bool },
    /// Type 4 with [`SRGB_PARAMS`].
    Srgb,
    /// Its reverse, type −4, with the breakpoint `disc` below which it is
    /// the linear toe.
    SrgbReversed { disc: f64 },
}

impl Curve {
    /// The working space's own curve (gamma 1), forward or reversed alike.
    const LINEAR: Curve = Curve::Gamma {
        g: 1.0,
        reversed: false,
    };

    #[inline]
    fn eval(self, v: f32) -> f32 {
        let r = v as f64;
        // Outside the segment (and NaN) lcms2 returns MINUS_INF.
        if !(r > lcms::MINUS_INF && r <= lcms::PLUS_INF) {
            return lcms::MINUS_INF as f32;
        }
        let out = match self {
            Curve::Gamma { g, reversed } => {
                if g == 1.0 {
                    // `pow(R, 1)` is R exactly, and a negative is carried.
                    r
                } else if r < 0.0 {
                    if (g - 1.0).abs() < lcms::MATRIX_DET_TOLERANCE {
                        r
                    } else {
                        0.0
                    }
                } else if !reversed {
                    r.powf(g)
                } else if g.abs() < lcms::MATRIX_DET_TOLERANCE {
                    lcms::PLUS_INF
                } else {
                    r.powf(1.0 / g)
                }
            }
            Curve::Srgb => {
                let p = SRGB_PARAMS;
                if r >= p[4] {
                    let e = p[1] * r + p[2];
                    if e > 0.0 { e.powf(p[0]) } else { 0.0 }
                } else {
                    r * p[3]
                }
            }
            Curve::SrgbReversed { disc } => {
                let p = SRGB_PARAMS;
                if r >= disc {
                    (r.powf(1.0 / p[0]) - p[2]) / p[1]
                } else {
                    r / p[3]
                }
            }
        };
        // lcms2 answers an infinity of either sign with PLUS_INF.
        if out.is_infinite() {
            return lcms::PLUS_INF as f32;
        }
        out as f32
    }
}

/// The three stages of a float matrix-shaper pipeline once lcms2 has joined
/// its two matrices — curves, matrix (absent when the join is the identity),
/// curves — or of a grey one: curve, the two grey matrices, curve.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Analytic {
    decode: Curve,
    matrix: Stage,
    encode: Curve,
}

/// What sits between the two curves.
#[derive(Debug, Clone, Copy)]
enum Stage {
    /// RGB: one joined 3×3 matrix, or none when the join is the identity.
    Joined(Option<[[f64; 3]; 3]>),
    /// Grey: `GrayInputMatrix` (3×1, grey → XYZ) then `PickYMatrix` (1×3,
    /// XYZ → grey), evaluated as two stages, each an `f64` running sum from
    /// zero cast to `f32` — lcms2 joins only 3×3 matrices.
    Grey,
}

impl Analytic {
    /// Whether the move touches no sample: the joined matrix dropped as
    /// the identity and both curves the linear gamma. The curves alone
    /// would still clamp at lcms2's ±1e22 domain, which an identity must
    /// not do to samples already in the working space.
    fn is_identity_move(&self) -> bool {
        let linear = |c: Curve| matches!(c, Curve::Gamma { g, .. } if g == 1.0);
        matches!(self.matrix, Stage::Joined(None)) && linear(self.decode) && linear(self.encode)
    }

    /// One pixel (three samples, or one for grey) through the whole move.
    #[inline]
    fn pixel(&self, px: &mut [f32]) {
        for v in px.iter_mut() {
            *v = self.decode.eval(*v);
        }
        self.finish(px);
    }

    /// The input curve and the matrix: everything but the output curve.
    #[inline]
    fn to_matrix(self, px: &mut [f32]) {
        for v in px.iter_mut() {
            *v = self.decode.eval(*v);
        }
        self.matrix_of(px);
    }

    /// [`Analytic::to_matrix`] of eight RGB pixels, for a move out of linear
    /// light: its decode hands on what lies inside the curve's domain and
    /// answers the domain's floor for the rest.
    #[inline]
    fn matrixed(&self, px: &[[f32; 3]; 8]) -> [[f32; 3]; 8] {
        let v = px.map(|p| {
            p.map(|x| {
                let r = f64::from(x);
                if r > lcms::MINUS_INF && r <= lcms::PLUS_INF {
                    x
                } else {
                    lcms::MINUS_INF as f32
                }
            })
        });
        match self.matrix {
            // `EvaluateMatrix`'s running sum from zero, as `matrix_of`.
            Stage::Joined(Some(m)) => v.map(|p| {
                let p = p.map(f64::from);
                m.map(|row| (0.0 + p[0] * row[0] + p[1] * row[1] + p[2] * row[2]) as f32)
            }),
            // A grey move has one channel and does not come here.
            Stage::Joined(None) | Stage::Grey => v,
        }
    }

    /// The matrix and the output curve, on samples already through the
    /// input curve.
    #[inline]
    fn finish(&self, a: &mut [f32]) {
        self.matrix_of(a);
        for v in a.iter_mut() {
            *v = self.encode.eval(*v);
        }
    }

    #[inline]
    fn matrix_of(&self, a: &mut [f32]) {
        match &self.matrix {
            // `EvaluateMatrix`: a running `f64` sum from zero, in column
            // order, then `f32`.
            Stage::Joined(Some(m)) => {
                let v = [a[0], a[1], a[2]];
                for (out, row) in a.iter_mut().zip(m) {
                    let mut t = 0.0f64;
                    t += v[0] as f64 * row[0];
                    t += v[1] as f64 * row[1];
                    t += v[2] as f64 * row[2];
                    *out = t as f32;
                }
            }
            Stage::Joined(None) => {}
            Stage::Grey => {
                let g = a[0] as f64;
                let xyz = lcms::GREY_INPUT.map(|c| {
                    let mut t = 0.0f64;
                    t += g * c;
                    t as f32
                });
                let mut t = 0.0f64;
                t += xyz[0] as f64 * lcms::PICK_Y[0];
                t += xyz[1] as f64 * lcms::PICK_Y[1];
                t += xyz[2] as f64 * lcms::PICK_Y[2];
                a[0] = t as f32;
            }
        }
    }

    fn channels(&self) -> usize {
        match self.matrix {
            Stage::Joined(_) => 3,
            Stage::Grey => 1,
        }
    }
}

/// A space move as the device runs it: a curve, a matrix (`None` the
/// identity), a curve. A curve is four words, its kind first, the floats as
/// their bits (`common.wgsl`'s `curve` lists the kinds).
#[derive(Debug, Clone, Copy)]
pub(crate) struct AnalyticParts {
    pub decode: [u32; 4],
    pub matrix: Option<[[f64; 3]; 3]>,
    pub encode: [u32; 4],
}

impl AnalyticParts {
    const LINEAR: [u32; 4] = [3, 0, 0, 0];

    /// No move: the same space.
    pub(crate) const SAME: AnalyticParts = AnalyticParts {
        decode: Self::LINEAR,
        matrix: None,
        encode: Self::LINEAR,
    };

    /// `[enter, leave]` of a Rec.2100 signal with transfer `transfer` (16
    /// PQ, 18 HLG) in a pipeline whose 1.0 is `white` cd/m², for a display
    /// of `peak`; `None` for another code.
    pub(crate) fn signal(transfer: u8, white: f32, peak: f32) -> Option<[AnalyticParts; 2]> {
        let curve = |kind: u32| match transfer {
            16 => Some([4 + kind, white.to_bits(), 0, 0]),
            18 => Some([
                14 + kind,
                white.to_bits(),
                peak.to_bits(),
                crate::color::hdr::hlg_system_gamma(peak).to_bits(),
            ]),
            _ => None,
        };
        Some([
            AnalyticParts {
                matrix: Some(pixlrgb::to_rec2020()),
                encode: curve(0)?,
                ..Self::SAME
            },
            AnalyticParts {
                decode: curve(1)?,
                matrix: Some(pixlrgb::from_rec2020()),
                ..Self::SAME
            },
        ])
    }

    /// `[enter, leave]` of the effects' tone scale (`white`, `top`) in the
    /// primaries `into` moves to and `out_of` back from.
    pub(crate) fn tones(
        [white, top]: [f32; 2],
        into: Option<Mat3>,
        out_of: Option<Mat3>,
    ) -> [AnalyticParts; 2] {
        let curve = |kind: u32| [kind, white.to_bits(), top.to_bits(), 0];
        [
            AnalyticParts {
                matrix: into,
                encode: curve(6),
                ..Self::SAME
            },
            AnalyticParts {
                decode: curve(7),
                matrix: out_of,
                ..Self::SAME
            },
        ]
    }

    /// The 18 words `common.wgsl`'s `move_through` reads.
    pub(crate) fn words(&self) -> [u32; 18] {
        let mut w = [0; 18];
        w[..4].copy_from_slice(&self.decode);
        w[4] = u32::from(self.matrix.is_some());
        for (o, v) in w[5..14]
            .iter_mut()
            .zip(self.matrix.unwrap_or_default().as_flattened())
        {
            *o = (*v as f32).to_bits();
        }
        w[14..].copy_from_slice(&self.encode);
        w
    }
}

impl SpaceMove {
    /// The RGB move as its kernel's words; `None` for a Little CMS move, a
    /// grey one, or a curve the kernel doesn't carry.
    pub(crate) fn analytic_parts(&self) -> Option<AnalyticParts> {
        let a = match &self.how {
            How::Identity => return Some(AnalyticParts::SAME),
            How::Log(m) => return Some(m.device_parts()),
            How::Lcms(_) => return None,
            How::Analytic(a) => a,
        };
        let Stage::Joined(matrix) = a.matrix else {
            return None;
        };
        Some(AnalyticParts {
            decode: a.decode.gpu_words()?,
            matrix,
            encode: a.encode.gpu_words()?,
        })
    }
}

impl SpaceMove {
    /// [`SpaceMove::analytic_parts`] of a move into the working space, grey
    /// pixels too: theirs is the decode curve alone, the two grey matrices
    /// between being the identity within a rounding.
    pub(crate) fn ingest_parts(&self) -> Option<AnalyticParts> {
        match &self.how {
            How::Analytic(Analytic {
                decode,
                matrix: Stage::Grey,
                encode,
            }) => Some(AnalyticParts {
                decode: decode.gpu_words()?,
                matrix: None,
                encode: encode.gpu_words()?,
            }),
            How::Analytic(Analytic {
                matrix: Stage::Joined(_),
                ..
            })
            | How::Identity
            | How::Log(_)
            | How::Lcms(_) => self.analytic_parts(),
        }
    }
}

impl Curve {
    /// `[kind, exponent, breakpoint, carries a negative]`, the floats as
    /// their bits: kind 0 a power (`X^exponent`, a negative to 0 unless
    /// carried), 1 sRGB, 2 sRGB reversed below `breakpoint`'s toe, 3 the
    /// identity. `None` for a reversed gamma near 0 (lcms2's `PLUS_INF`).
    fn gpu_words(self) -> Option<[u32; 4]> {
        Some(match self {
            Curve::Gamma { g: 1.0, .. } => [3, 1f32.to_bits(), 0, 1],
            Curve::Gamma { g, reversed } => {
                if reversed && g.abs() < lcms::MATRIX_DET_TOLERANCE {
                    return None;
                }
                let exponent = if reversed { 1.0 / g } else { g };
                let carry = (g - 1.0).abs() < lcms::MATRIX_DET_TOLERANCE;
                [0, (exponent as f32).to_bits(), 0, carry as u32]
            }
            Curve::Srgb => [1, 0, 0, 0],
            Curve::SrgbReversed { disc } => [2, 0, (disc as f32).to_bits(), 0],
        })
    }
}

type Mat3 = [[f64; 3]; 3];

/// A profile's RGB → XYZ matrix from its colorant tags, as
/// `ReadICCMatrixRGB2XYZ` lays it out: row `i` is the X, Y or Z of red, green
/// and blue.
fn colorants(profile: &Profile) -> Result<Mat3, PixlError> {
    let read = |sig: TagSignature| match profile.read_tag(sig) {
        Tag::CIEXYZ(xyz) => Ok(*xyz),
        _ => Err(PixlError::color(
            "space move",
            format!("the profile has no {sig:?}, so it is not a matrix-shaper"),
        )),
    };
    let r = read(TagSignature::RedColorantTag)?;
    let g = read(TagSignature::GreenColorantTag)?;
    let b = read(TagSignature::BlueColorantTag)?;
    Ok([[r.X, g.X, b.X], [r.Y, g.Y, b.Y], [r.Z, g.Z, b.Z]])
}

/// `_cmsMAT3inverse`, operation for operation.
fn invert(a: &Mat3) -> Option<Mat3> {
    let c0 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c1 = -a[1][0] * a[2][2] + a[1][2] * a[2][0];
    let c2 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c0 + a[0][1] * c1 + a[0][2] * c2;
    if det.abs() < lcms::MATRIX_DET_TOLERANCE {
        return None;
    }
    Some([
        [
            c0 / det,
            (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / det,
            (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / det,
        ],
        [
            c1 / det,
            (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / det,
            (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / det,
        ],
        [
            c2 / det,
            (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / det,
            (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / det,
        ],
    ])
}

/// `_cmsMAT3per(r, a, b)`: `a × b`.
fn per(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut r = [[0.0; 3]; 3];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    r
}

/// The working space's [`colorants`], held: a constant of PIXL's own.
fn working_colorants() -> Result<Mat3, PixlError> {
    static HELD: OnceLock<Mat3> = OnceLock::new();
    if let Some(m) = HELD.get() {
        return Ok(*m);
    }
    let m = colorants(&pixlrgb_profile(true)?)?;
    Ok(*HELD.get_or_init(|| m))
}

/// The one matrix of a `from` → `to` float pipeline between two matrix-shaper
/// profiles (here by their [`colorants`]): `from`'s matrix into the PCS and
/// `to`'s inverse out of it, joined as `_MultiplyMatrix` joins them, and
/// dropped (`None`) when the join is the identity. The conversion between
/// them is empty for these spaces — the same D50 media white on both sides,
/// blacks at zero — which is why intent and black-point compensation do not
/// enter.
fn joined_matrix(from: Mat3, to: Mat3) -> Result<Option<Mat3>, PixlError> {
    let into_pcs = from.map(|row| row.map(|v| v * lcms::INP_ADJ));
    let out_of_pcs = invert(&to)
        .ok_or_else(|| PixlError::color("space move", "the destination's matrix is singular"))?
        .map(|row| row.map(|v| v * lcms::OUTP_ADJ));
    let joined = per(&out_of_pcs, &into_pcs);
    let identity = joined.iter().enumerate().all(|(i, row)| {
        row.iter().enumerate().all(|(j, &v)| {
            let want = if i == j { 1.0 } else { 0.0 };
            (want - v).abs() < lcms::IDENTITY_TOLERANCE
        })
    });
    Ok(if identity { None } else { Some(joined) })
}

/// Working space → `known`, analytically, when `known` is a built-in space
/// and `profile` its profile.
fn analytic_into(
    known: Option<&ColourSpaceRef>,
    profile: &Profile,
    channels: u8,
) -> Result<Option<Analytic>, PixlError> {
    let Some(transfer) = builtin(known, profile, channels) else {
        return Ok(None);
    };
    let matrix = match channels {
        1 => Stage::Grey,
        _ => Stage::Joined(joined_matrix(working_colorants()?, colorants(profile)?)?),
    };
    Ok(Some(Analytic {
        decode: Curve::LINEAR,
        matrix,
        encode: transfer.reversed(),
    }))
}

/// `known` → working space, analytically.
fn analytic_out_of(
    known: Option<&ColourSpaceRef>,
    profile: &Profile,
    channels: u8,
) -> Result<Option<Analytic>, PixlError> {
    let Some(transfer) = builtin(known, profile, channels) else {
        return Ok(None);
    };
    let matrix = match channels {
        1 => Stage::Grey,
        _ => Stage::Joined(joined_matrix(colorants(profile)?, working_colorants()?)?),
    };
    Ok(Some(Analytic {
        decode: transfer.forward(),
        matrix,
        encode: Curve::LINEAR,
    }))
}

/// The spaces with an analytic move: those [`Transfer::of`] names.
static HELD_SPACES: [ColourSpaceRef; 10] = [
    ColourSpaceRef::Srgb,
    ColourSpaceRef::LinearSrgb,
    ColourSpaceRef::DisplayP3,
    ColourSpaceRef::LinearDisplayP3,
    ColourSpaceRef::AdobeRgb,
    ColourSpaceRef::Rec2020,
    ColourSpaceRef::Rec709,
    ColourSpaceRef::PixlRgb,
    ColourSpaceRef::LinearPixlRgb,
    ColourSpaceRef::GenericGray22,
];

/// `[into, out_of]` of each of [`HELD_SPACES`], for three channels and for
/// one: constants of the space, no caller's data. The inner `None` is a
/// pairing with no analytic move (`GenericGray22` over three channels).
static HELD_PARTS: [[OnceLock<Option<[Analytic; 2]>>; 2]; HELD_SPACES.len()] =
    [const { [OnceLock::new(), OnceLock::new()] }; HELD_SPACES.len()];

/// The analytic moves between the working space and what describes
/// `channels`-channel pixels of `space` ([`source_profile`]'s choice of
/// profile): made once a process, `None` where Little CMS or a log curve
/// does the move.
fn held(space: &ColourSpaceRef, channels: u8) -> Result<Option<[Analytic; 2]>, PixlError> {
    let grey = match channels {
        1 => true,
        3 => false,
        _ => return Ok(None),
    };
    let Some(at) = HELD_SPACES.iter().position(|s| s == space) else {
        return Ok(None);
    };
    let slot = &HELD_PARTS[at][usize::from(grey)];
    if let Some(parts) = slot.get() {
        return Ok(*parts);
    }
    let profile = match grey && !space.is_grey() {
        true => grey_profile_for(space)?,
        false => profile_for(space)?,
    };
    let into = analytic_into(Some(space), &profile, channels)?;
    let out_of = analytic_out_of(Some(space), &profile, channels)?;
    let parts = into.zip(out_of).map(|(a, b)| [a, b]);
    // Two threads may both make it; they make the same.
    Ok(*slot.get_or_init(|| parts))
}

/// The held space whose primaries and curve `cicp` states, where there is one.
/// BT.709's curve has four code points.
fn held_space(cicp: Cicp) -> Option<&'static ColourSpaceRef> {
    let curve = |transfer: u8| match transfer {
        6 | 14 | 15 => 1,
        other => other,
    };
    HELD_SPACES.iter().find(|s| {
        s.cicp().is_some_and(|c| {
            c.primaries == cicp.primaries && curve(c.transfer) == curve(cicp.transfer)
        })
    })
}

/// What takes a source's pixels into the working space.
pub(crate) enum Entry {
    /// A stated space PIXL defines: its [`held`] move, no profile built.
    Held(Analytic),
    /// Anything else: the profile describing the pixels ([`source_profile`])
    /// and the space it was built from, when PIXL can name one.
    Profile(Profile, Option<ColourSpaceRef>),
    /// A camera's log curve, which no profile says.
    Log(crate::color::log::LogCurve),
}

impl Entry {
    /// The way in for `channels`-channel pixels described by `resolved`;
    /// `known` is the built-in space its profile is, when it is one.
    pub(crate) fn of(
        resolved: &Resolved,
        known: Option<&ColourSpaceRef>,
        channels: u8,
    ) -> Result<Entry, PixlError> {
        if let Some(ColourSpaceRef::Camera(camera)) = &resolved.space {
            return Ok(Entry::Log(crate::color::log::LogCurve::camera(*camera)));
        }
        if resolved.icc.is_none()
            && let Some(space) = &resolved.space
            && let Some([_, out_of]) = held(space, channels)?
        {
            return Ok(Entry::Held(out_of));
        }
        Ok(Entry::Profile(
            source_profile(resolved, channels == 1)?,
            known.cloned(),
        ))
    }

    /// The same way in as curves and a matrix, for the device; `None` where
    /// Little CMS or a log curve does it. A CICP that states a held space's
    /// primaries and curve is that space (the CPU stays on the profile, whose
    /// bits it keeps).
    pub(crate) fn parts(
        resolved: &Resolved,
        known: Option<&ColourSpaceRef>,
        channels: u8,
    ) -> Result<Option<AnalyticParts>, PixlError> {
        let stated = match (&resolved.icc, &resolved.space, resolved.cicp) {
            (None, None, Some(cicp)) => held_space(cicp),
            _ => None,
        };
        let entry = match stated {
            Some(space) => Entry::of(&Resolved::known(space.clone()), Some(space), channels)?,
            None => Entry::of(resolved, known, channels)?,
        };
        Ok(entry.float_move(channels)?.ingest_parts())
    }

    /// Integer samples into `f32` working values: [`to_linear_f32`] of a
    /// space PIXL names, [`embedded_to_linear_f32`] of any other profile.
    pub(crate) fn linearise(
        &self,
        src: &[u8],
        channels: u8,
        depth: Depth,
        threads: usize,
    ) -> Result<Vec<f32>, PixlError> {
        match self {
            Entry::Held(a) => {
                int_format(channels, depth)?;
                let stride = channels as usize * depth.bytes();
                let count = pixel_count(src.len(), stride, "linearise")?;
                Ok(analytic_linear(a, src, depth, count, threads))
            }
            Entry::Profile(profile, Some(known)) => {
                to_linear_f32(src, channels, depth, profile, Some(known), threads)
            }
            Entry::Profile(profile, None) => {
                embedded_to_linear_f32(src, channels, depth, profile, threads)
            }
            Entry::Log(_) => {
                int_format(channels, depth)?;
                let mut out = crate::resize::alpha_to_f32(src, depth, threads);
                self.float_move(channels)?.apply(&mut out, threads)?;
                Ok(out)
            }
        }
    }

    /// [`Self::linearise`] of one picture handed over in pieces: a profile's
    /// tables are built and checked once ([`profile_tables`]), not for every
    /// piece.
    pub(crate) fn in_pieces(
        &self,
        channels: u8,
        depth: Depth,
        threads: usize,
        kept: Option<(&RenderCache, &[u8])>,
    ) -> Result<impl Fn(&[u8]) -> Result<Vec<f32>, PixlError> + use<'_>, PixlError> {
        let tables = match self {
            Entry::Profile(profile, None) => {
                profile_tables(profile, channels, depth, threads, kept)?
            }
            Entry::Profile(_, Some(_)) | Entry::Held(_) | Entry::Log(_) => None,
        };
        Ok(move |src: &[u8]| match (&tables, self) {
            (Some(t), _) => {
                let mut out = vec![0f32; src.len() / depth.bytes()];
                t.ingest(src, depth, &mut out, threads);
                Ok(out)
            }
            // The guard has said no: Little CMS, without asking it again.
            (None, Entry::Profile(profile, None)) => {
                to_linear_f32(src, channels, depth, profile, None, threads)
            }
            (None, _) => self.linearise(src, channels, depth, threads),
        })
    }

    /// [`Self::tabulated`] for the device.
    pub(crate) fn codes(
        &self,
        channels: u8,
        threads: usize,
        kept: Option<(&RenderCache, &[u8])>,
    ) -> Result<Option<Codes>, PixlError> {
        Ok(self.tabulated(channels, threads, kept)?.map(|t| t.codes()))
    }

    /// The way in of `channels`-channel 8-bit samples as a table a channel and
    /// a matrix: [`Self::linearise`]'s own tables and matrix. `None` where
    /// Little CMS or a log curve does it.
    pub(crate) fn tabulated(
        &self,
        channels: u8,
        threads: usize,
        kept: Option<(&RenderCache, &[u8])>,
    ) -> Result<Option<Arc<Tabulated>>, PixlError> {
        let t = match self {
            Entry::Held(a) => Some(Arc::new(Tabulated::of(a))),
            Entry::Profile(profile, Some(known)) => {
                analytic_out_of(Some(known), profile, channels)?
                    .map(|a| Arc::new(Tabulated::of(&a)))
            }
            Entry::Profile(profile, None) => {
                profile_tables(profile, channels, Depth::Eight, threads, kept)?
            }
            Entry::Log(_) => None,
        };
        // Into the working space the output curve is the identity.
        Ok(t.filter(|t| matches!(t.rest.encode, Curve::Gamma { g, .. } if g == 1.0)))
    }

    /// The float move into the working space: relative colorimetric with
    /// black point compensation.
    pub(crate) fn float_move(&self, channels: u8) -> Result<SpaceMove, PixlError> {
        match self {
            Entry::Held(a) => Ok(SpaceMove::analytic(channels, *a)),
            Entry::Log(curve) => Ok(SpaceMove {
                channels: channels as usize,
                how: How::Log(crate::color::log::LogMove::new(
                    *curve,
                    channels as usize,
                    false,
                )),
            }),
            Entry::Profile(profile, known) => SpaceMove::out_of_space(
                known.as_ref(),
                profile,
                channels,
                RenderingIntent::RelativeColorimetric,
                true,
            ),
        }
    }
}

/// An 8-bit way in as the device runs it: each channel's 256 entries end to
/// end, then the matrix (`None` the identity).
pub(crate) struct Codes {
    pub(crate) tables: Vec<f32>,
    pub(crate) matrix: Option<[[f64; 3]; 3]>,
}

/// [`tabulated_ingest`], its guard against Little CMS and all, made once for a
/// profile, a channel count and a depth while `kept`'s cache holds it; the
/// bytes are the profile's. A profile the guard refuses is remembered too.
fn profile_tables(
    from: &Profile,
    channels: u8,
    depth: Depth,
    threads: usize,
    kept: Option<(&RenderCache, &[u8])>,
) -> Result<Option<Arc<Tabulated>>, PixlError> {
    let kept = kept.map(|(cache, icc)| {
        let shape = [channels, depth.bytes() as u8];
        let (one, span) = (Rational::raw(1, 1), RenderSpan::Instant);
        let key = NodeKey::of(
            "Colour.tables",
            icc,
            &shape,
            &[],
            None,
            one,
            span,
            None,
            0,
            None,
        );
        (cache, key)
    });
    let found =
        kept.and_then(|(cache, key)| cache.state(&key)?.downcast::<Option<Arc<Tabulated>>>().ok());
    if let Some(t) = found {
        return Ok((*t).clone());
    }
    let t = tabulated_ingest(from, channels, depth, threads)?.map(Arc::new);
    if let Some((cache, key)) = kept {
        let bytes = t
            .as_ref()
            .map_or(0, |t| 4 * t.tables.iter().map(Vec::len).sum::<usize>());
        cache.put_state(key, Arc::new(t.clone()), bytes);
    }
    Ok(t)
}

/// `matrix` as 8-bit input takes it: for 8-bit RGB lcms2's matrix-shaper
/// optimisation rebuilds the pipeline, and drops a joined matrix within
/// 1/65535 of the identity (`_cmsMAT3isIdentity`) where the float pipeline
/// alone keeps anything further than 1e-5 from it. It needs three channels:
/// grey keeps its float pipeline at every depth.
fn eight_bit_matrix(matrix: Stage) -> Stage {
    let Stage::Joined(Some(m)) = matrix else {
        return matrix;
    };
    let near_identity = m.iter().enumerate().all(|(i, row)| {
        row.iter().enumerate().all(|(j, &v)| {
            let want = if i == j { 1.0 } else { 0.0 };
            (want - v).abs() < 1.0 / 65535.0
        })
    });
    match near_identity {
        true => Stage::Joined(None),
        false => matrix,
    }
}

/// [`analytic_ingest`] of `count` pixels into a buffer of their own.
fn analytic_linear(
    a: &Analytic,
    src: &[u8],
    depth: Depth,
    count: usize,
    threads: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; count * a.channels()];
    analytic_ingest(a, src, depth, &mut out, threads);
    out
}

/// Three-channel 8-bit pixels through their channels' tables (256 entries
/// each), `rest`'s matrix and output curve, eight pixels at a time: the same
/// operations in the same order as [`Analytic::finish`] on one, so the same
/// bits. A linear output curve hands on what it is given inside ±1e22, which
/// nothing made of entries within ±1e6 and a profile's matrix leaves, so it is
/// not run.
fn eight_bit(tables: [&[f32]; 3], rest: &Analytic, src: &[u8], out: &mut [f32]) {
    const LANES: usize = 8;
    // The codes of these pixels alone: a run's source goes on past it.
    let src = &src[..out.len()];
    let matrix = match rest.matrix {
        Stage::Joined(m) => m,
        // A grey move has one channel and does not come here.
        Stage::Grey => None,
    };
    let linear = matches!(rest.encode, Curve::Gamma { g, .. } if g == 1.0)
        && tables.iter().all(|t| t.iter().all(|v| v.abs() <= 1e6));
    let (blocks, tail) = out.as_chunks_mut::<{ 3 * LANES }>();
    let (codes, rest_codes) = src.as_chunks::<{ 3 * LANES }>();
    for (block, codes) in blocks.iter_mut().zip(codes) {
        let mut v = [[0f32; LANES]; 3];
        for (c, (lane, table)) in v.iter_mut().zip(tables).enumerate() {
            for (k, v) in lane.iter_mut().enumerate() {
                *v = table[usize::from(codes[3 * k + c])];
            }
        }
        match matrix {
            Some(m) => {
                for (r, row) in m.iter().enumerate() {
                    for k in 0..LANES {
                        let mut t = 0.0f64;
                        t += v[0][k] as f64 * row[0];
                        t += v[1][k] as f64 * row[1];
                        t += v[2][k] as f64 * row[2];
                        block[3 * k + r] = t as f32;
                    }
                }
            }
            None => {
                for (c, lane) in v.iter().enumerate() {
                    for (k, v) in lane.iter().enumerate() {
                        block[3 * k + c] = *v;
                    }
                }
            }
        }
        if !linear {
            for v in block.iter_mut() {
                *v = rest.encode.eval(*v);
            }
        }
    }
    for (px, s) in tail
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(rest_codes.as_chunks::<3>().0)
    {
        for ((v, &code), table) in px.iter_mut().zip(s).zip(tables) {
            *v = table[usize::from(code)];
        }
        rest.finish(px);
    }
}

/// `to_linear_f32` without lcms2: integer samples unrolled as lcms2 unrolls
/// them (`v as f32 / max`), the input curve read from a table of every code
/// value's result, then the matrix and the output curve.
fn analytic_ingest(a: &Analytic, src: &[u8], depth: Depth, out: &mut [f32], threads: usize) {
    let mut a = *a;
    if depth == Depth::Eight {
        a.matrix = eight_bit_matrix(a.matrix);
    }
    let ch = a.channels();
    if depth == Depth::F32 {
        // Floats in: the whole float pipeline, per sample, as a space move
        // runs it — there is no code value to tabulate.
        let a = &a;
        par::for_each_run(out, ch, threads, |first, run| {
            let src = &src[first * ch * 4..];
            for (px, s) in run.chunks_exact_mut(ch).zip(src.chunks_exact(ch * 4)) {
                for (v, b) in px.iter_mut().zip(s.as_chunks::<4>().0) {
                    *v = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
                }
                a.pixel(px);
            }
        });
        return;
    }
    let table: Vec<f32> = if depth == Depth::Eight {
        (0..=255u32)
            .map(|v| a.decode.eval(v as f32 / 255.0))
            .collect()
    } else {
        (0..=65535u32)
            .map(|v| a.decode.eval(v as f32 / 65535.0))
            .collect()
    };
    let a = &a;
    let table = &table;
    par::for_each_run(out, ch, threads, |first, run| match depth {
        Depth::Eight if ch == 3 => eight_bit([table.as_slice(); 3], a, &src[first * ch..], run),
        Depth::Eight => {
            let src = &src[first * ch..];
            for (px, s) in run.chunks_exact_mut(ch).zip(src.chunks_exact(ch)) {
                for (v, &code) in px.iter_mut().zip(s) {
                    *v = table[code as usize];
                }
                a.finish(px);
            }
        }
        Depth::Sixteen | Depth::F32 => {
            let src = &src[first * ch * 2..];
            for (px, s) in run.chunks_exact_mut(ch).zip(src.chunks_exact(ch * 2)) {
                for (v, code) in px.iter_mut().zip(s.as_chunks::<2>().0) {
                    *v = table[u16::from_ne_bytes([code[0], code[1]]) as usize];
                }
                a.finish(px);
            }
        }
    });
}

/// Pass 108: an embedded profile's samples into `f32` linear working
/// values, through the analytic ingest when the profile allows it and
/// Little CMS otherwise ([`to_linear_f32`] with no `known`). The floats are
/// Little CMS's either way.
///
/// The analytic ingest serves an RGB matrix-shaper (or a grey profile with
/// an XYZ connection space) carrying no `A2B*`/`D2B*` tag, from 8- or
/// 16-bit samples ([`tabulated_ingest`]). Its input curves are not
/// transcribed: each channel's table is filled by Little CMS's own
/// evaluation of that channel's curve, `cmsEvalToneCurveFloat`, the call
/// its float pipeline makes for the curve stage (`EvaluateCurves`,
/// lcms2-sys 4.0.7 `vendor/src/cmslut.c` 167–184), at every code the depth
/// has. The matrix is the profile's own colorants joined with the working
/// space's, evaluated as `EvaluateMatrix` (`cmslut.c` 312–336: an `f64`
/// running sum from zero in column order, then `f32`), which
/// [`Analytic::finish`] transcribes (item 21).
///
/// **The guard.** Before it is used, the analytic result is compared with
/// Little CMS's own transform from the profile on every code of every
/// channel (`(v, 0, 0)`, `(0, v, 0)`, `(0, 0, v)`; every code for grey) and
/// on 65 536 mixed pixels. One bit apart anywhere and the ingest stays on
/// Little CMS. So the curves are exhaustively equal, and the matrix
/// arithmetic is Little CMS's transcribed and sampled. The guard runs on
/// every call (PIXL keeps nothing between calls); `tests/profile_ingest.rs`
/// measures it.
pub fn embedded_to_linear_f32(
    src: &[u8],
    channels: u8,
    depth: Depth,
    from: &Profile,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    if let Some(t) = tabulated_ingest(from, channels, depth, threads)? {
        let mut out = vec![
            0f32;
            pixel_count(src.len(), channels as usize * depth.bytes(), "linearise")?
                * channels as usize
        ];
        t.ingest(src, depth, &mut out, threads);
        return Ok(out);
    }
    to_linear_f32(src, channels, depth, from, None, threads)
}

/// An analytic ingest whose input curves are tables Little CMS filled.
pub(crate) struct Tabulated {
    /// One table per channel, `max + 1` entries (256 or 65 536).
    tables: Vec<Vec<f32>>,
    /// The matrix stage; both curves of [`Analytic`] are the identity here.
    rest: Analytic,
}

impl Tabulated {
    /// `a`'s way in at 8 bits, as [`analytic_ingest`] takes it.
    fn of(a: &Analytic) -> Tabulated {
        let table: Vec<f32> = (0..=255u32)
            .map(|v| a.decode.eval(v as f32 / 255.0))
            .collect();
        Tabulated {
            tables: vec![table; a.channels()],
            rest: Analytic {
                decode: Curve::LINEAR,
                matrix: eight_bit_matrix(a.matrix),
                encode: a.encode,
            },
        }
    }

    /// For the device, of 8-bit tables and a linear output curve. A grey
    /// pixel's whole way is a function of its one code: the table holds it,
    /// its two matrices and all.
    fn codes(&self) -> Codes {
        let mut tables = self.tables.concat();
        let matrix = match self.rest.matrix {
            Stage::Joined(m) => m,
            Stage::Grey => {
                for v in &mut tables {
                    self.rest.finish(std::slice::from_mut(v));
                }
                None
            }
        };
        Codes { tables, matrix }
    }

    /// `src`'s samples into `out`, as many as it holds.
    pub(crate) fn ingest(&self, src: &[u8], depth: Depth, out: &mut [f32], threads: usize) {
        let ch = self.tables.len();
        par::for_each_run(out, ch, threads, |first, run| match depth {
            Depth::Eight if ch == 3 => {
                let tables = [0, 1, 2].map(|c| self.tables[c].as_slice());
                eight_bit(tables, &self.rest, &src[first * ch..], run);
            }
            Depth::Eight => {
                let src = &src[first * ch..];
                for (px, s) in run.chunks_exact_mut(ch).zip(src.chunks_exact(ch)) {
                    for ((v, &code), t) in px.iter_mut().zip(s).zip(&self.tables) {
                        *v = t[code as usize];
                    }
                    self.rest.finish(px);
                }
            }
            _ => {
                let src = &src[first * ch * 2..];
                for (px, s) in run.chunks_exact_mut(ch).zip(src.chunks_exact(ch * 2)) {
                    for ((v, code), t) in px.iter_mut().zip(s.as_chunks::<2>().0).zip(&self.tables)
                    {
                        *v = t[u16::from_ne_bytes([code[0], code[1]]) as usize];
                    }
                    self.rest.finish(px);
                }
            }
        });
    }
}

/// The tags Little CMS reads in place of a matrix-shaper's curves and
/// matrix when present (`_cmsReadInputLUT`).
const LUT_TAGS: [TagSignature; 7] = [
    TagSignature::AToB0Tag,
    TagSignature::AToB1Tag,
    TagSignature::AToB2Tag,
    TagSignature::DToB0Tag,
    TagSignature::DToB1Tag,
    TagSignature::DToB2Tag,
    TagSignature::DToB3Tag,
];

/// [`embedded_to_linear_f32`]'s analytic ingest for `from` at `depth`, built
/// and checked against Little CMS; `None` when the profile isn't eligible
/// or the guard finds a bit apart.
fn tabulated_ingest(
    from: &Profile,
    channels: u8,
    depth: Depth,
    threads: usize,
) -> Result<Option<Tabulated>, PixlError> {
    let Some(tables) = input_tables(from, channels, depth) else {
        return Ok(None);
    };
    let working = linear_working(channels == 1)?;
    let t = Tabulated {
        tables,
        rest: Analytic {
            decode: Curve::LINEAR,
            matrix: matrix_stage(from, &working, channels, depth)?,
            encode: Curve::LINEAR,
        },
    };
    guarded(t, channels, depth, threads, |bytes| {
        to_linear_f32(bytes, channels, depth, from, None, threads)
    })
}

/// Pass 124b (P3): below this many pixels [`to_srgb_f32`] goes straight to
/// Little CMS, since the guard (every code of every channel and 65 536
/// mixed pixels, about 5 ms at 8 bits and 12 ms at 16, nearly fixed) would
/// cost more than the move saves; the floats are Little CMS's either way.
/// Set from S2's crossover (8 threads, pinned): at 8 bits Little CMS 7.25
/// ms against 7.28 guarded at 131 072 pixels and 8.15 against 6.10 at
/// 262 144; at 16 bits 13.47 against 16.55 at 524 288 and 27.23 against
/// 20.22 at 1 048 576. The first measured size that is faster.
fn model_ingest_min_pixels(depth: Depth) -> usize {
    if depth == Depth::Eight {
        1 << 18
    } else {
        1 << 20
    }
}

/// Pass 110's direct move as floats, against `reference` (Little CMS's own
/// transform for the caller's request): `from`'s input tables, the joined
/// `from → to` matrix, `to`'s reversed built-in curve; `None` when an end
/// isn't eligible or the guard finds a bit apart.
#[expect(clippy::too_many_arguments)]
pub(crate) fn direct_int_to_f32(
    src: &[u8],
    channels: u8,
    in_depth: Depth,
    from: &Profile,
    to: &Profile,
    to_known: Option<&ColourSpaceRef>,
    threads: usize,
    reference: impl Fn(&[u8]) -> Result<Vec<f32>, PixlError>,
) -> Result<Option<Vec<f32>>, PixlError> {
    let Some(transfer) = builtin(to_known, to, channels) else {
        return Ok(None);
    };
    let Some(tables) = input_tables(from, channels, in_depth) else {
        return Ok(None);
    };
    if channels == 3 && !to.is_matrix_shaper() {
        return Ok(None);
    }
    let count = pixel_count(
        src.len(),
        channels as usize * in_depth.bytes(),
        "integer transform",
    )?;
    let t = Tabulated {
        tables,
        rest: Analytic {
            decode: Curve::LINEAR,
            matrix: matrix_stage(from, to, channels, in_depth)?,
            encode: transfer.reversed(),
        },
    };
    let t = guarded(t, channels, in_depth, threads, reference)?;
    let Some(t) = t else {
        return Ok(None);
    };
    let mut out = vec![0f32; count * channels as usize];
    t.ingest(src, in_depth, &mut out, threads);
    Ok(Some(out))
}

/// One integer colour move, `from` → `to`, packed at `out_depth`: the
/// no-work conversion's move, restored at the graph's sink (Pass 110).
/// Into `Depth::F32` it is [`direct_int_to_f32`] guarded against Little
/// CMS's own int→float transform, or that transform itself when the
/// guard declines; into an integer depth it is that one transform. Either
/// way nothing stages through the working space, so an identity move
/// copies codes exactly and nothing rounds twice (items 12, 15).
#[expect(clippy::too_many_arguments)]
pub(crate) fn direct_int_move(
    src: &[u8],
    channels: u8,
    in_depth: Depth,
    from: &Profile,
    to: &Profile,
    to_known: Option<&ColourSpaceRef>,
    intent: RenderingIntent,
    black_point_compensation: bool,
    out_depth: Depth,
    threads: usize,
) -> Result<Vec<u8>, PixlError> {
    float_format(channels)?;
    int_format(channels, in_depth)?;
    int_format(channels, out_depth)?;
    let ch = channels as usize;
    let count = pixel_count(src.len(), ch * in_depth.bytes(), "integer transform")?;
    if out_depth == Depth::F32 {
        let lcms = |bytes: &[u8]| -> Result<Vec<f32>, PixlError> {
            let t = build(
                from,
                int_format(channels, in_depth)?,
                to,
                float_format(channels)?,
                intent_of(intent),
                flags(black_point_compensation),
                "build integer-to-float transform",
            )?;
            let n = pixel_count(bytes.len(), ch * in_depth.bytes(), "integer transform")?;
            let mut out = vec![0f32; n * ch];
            run(
                &t,
                bytes,
                ch * in_depth.bytes(),
                bytemuck::cast_slice_mut(&mut out),
                ch * 4,
                threads,
            );
            Ok(out)
        };
        let floats =
            match direct_int_to_f32(src, channels, in_depth, from, to, to_known, threads, lcms)? {
                Some(f) => f,
                None => lcms(src)?,
            };
        return Ok(bytemuck::cast_slice(&floats).to_vec());
    }
    let t = build(
        from,
        int_format(channels, in_depth)?,
        to,
        int_format(channels, out_depth)?,
        intent_of(intent),
        flags(black_point_compensation),
        "build integer transform",
    )?;
    let mut out = vec![0u8; count * ch * out_depth.bytes()];
    run(
        &t,
        src,
        ch * in_depth.bytes(),
        &mut out,
        ch * out_depth.bytes(),
        threads,
    );
    Ok(out)
}

/// Each channel's input curve as Little CMS evaluates it in its float
/// pipeline, at every code `depth` has, unrolled as it unrolls one
/// (`v / max` in `f32`); `None` unless `from` is eligible: an RGB
/// matrix-shaper (or grey) with an XYZ connection space and no `A2B*`/`D2B*`
/// tag, at 8 or 16 bits.
fn input_tables(from: &Profile, channels: u8, depth: Depth) -> Option<Vec<Vec<f32>>> {
    let max: u32 = match depth {
        Depth::Eight => 255,
        Depth::Sixteen => 65535,
        _ => return None,
    };
    let curve_tags: &[TagSignature] = match channels {
        3 if from.color_space() == lcms2::ColorSpaceSignature::RgbData
            && from.pcs() == lcms2::ColorSpaceSignature::XYZData
            && from.is_matrix_shaper() =>
        {
            &[
                TagSignature::RedTRCTag,
                TagSignature::GreenTRCTag,
                TagSignature::BlueTRCTag,
            ]
        }
        1 if from.color_space() == lcms2::ColorSpaceSignature::GrayData
            && from.pcs() == lcms2::ColorSpaceSignature::XYZData =>
        {
            &[TagSignature::GrayTRCTag]
        }
        _ => return None,
    };
    if LUT_TAGS.iter().any(|&t| from.has_tag(t)) {
        return None;
    }
    let mut tables = Vec::with_capacity(curve_tags.len());
    for &sig in curve_tags {
        let Tag::ToneCurve(curve) = from.read_tag(sig) else {
            return None;
        };
        tables.push(
            (0..=max)
                .map(|v| curve.eval(v as f32 / max as f32))
                .collect::<Vec<f32>>(),
        );
    }
    Some(tables)
}

/// The matrix stage of a `from → to` float pipeline: the joined matrix for
/// RGB (dropped, as lcms2's matrix-shaper optimisation drops it for 8-bit
/// RGB input, when within 1/65535 of the identity; see [`analytic_ingest`]),
/// grey's two matrices for grey.
fn matrix_stage(
    from: &Profile,
    to: &Profile,
    channels: u8,
    depth: Depth,
) -> Result<Stage, PixlError> {
    if channels == 1 {
        return Ok(Stage::Grey);
    }
    let matrix = Stage::Joined(joined_matrix(colorants(from)?, colorants(to)?)?);
    Ok(match depth {
        Depth::Eight => eight_bit_matrix(matrix),
        Depth::Sixteen | Depth::F32 => matrix,
    })
}

/// The guard of Passes 108 and 110: `t` against `reference` (Little CMS's
/// own transform) on every code of every channel (`(v, 0, 0)`, `(0, v, 0)`,
/// `(0, 0, v)`; every code for grey) and 65 536 mixed pixels; `t` when every
/// float is bit-equal, `None` otherwise.
fn guarded(
    t: Tabulated,
    channels: u8,
    depth: Depth,
    threads: usize,
    reference: impl Fn(&[u8]) -> Result<Vec<f32>, PixlError>,
) -> Result<Option<Tabulated>, PixlError> {
    let max: u32 = if depth == Depth::Eight { 255 } else { 65535 };
    let ch = channels as usize;
    let mut probe: Vec<u32> = Vec::new();
    for c in 0..ch {
        for v in 0..=max {
            let mut px = [0u32; 3];
            px[c] = v;
            probe.extend_from_slice(&px[..ch]);
        }
    }
    if ch == 3 {
        let mut z = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..65_536 {
            for _ in 0..3 {
                z = z
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                probe.push(((z >> 33) as u32) % (max + 1));
            }
        }
    }
    let bytes: Vec<u8> = match depth {
        Depth::Eight => probe.iter().map(|&v| v as u8).collect(),
        _ => probe
            .iter()
            .flat_map(|&v| (v as u16).to_ne_bytes())
            .collect(),
    };
    let want = reference(&bytes)?;
    let mut got = vec![0f32; want.len()];
    t.ingest(&bytes, depth, &mut got, threads);
    let same = want
        .iter()
        .zip(&got)
        .all(|(w, g)| w.to_bits() == g.to_bits());
    Ok(same.then_some(t))
}

/// `from_linear_f32` without lcms2: the float pipeline, then each sample
/// packed as lcms2 packs a float into an integer format
/// (`_cmsQuickSaturateWord(v × 65535)`, and `FROM_16_TO_8` below that). At 8
/// bits the output curve is read only through the code it lands on, so it is
/// replaced by that code's [`Steps`].
fn analytic_egress(a: &Analytic, src: &[f32], depth: Depth, out: &mut [u8], threads: usize) {
    let ch = a.channels();
    match depth {
        Depth::Eight => {
            let steps = Steps::of(a.encode, Pack::Lcms);
            let steps = &*steps;
            // From linear light, as most pictures come: the matrix alone,
            // eight pixels at a time, a pixel like the one before it copied.
            if let (Curve::Gamma { g: 1.0, .. }, Stage::Joined(_)) = (a.decode, &a.matrix) {
                return par::for_each_run(out, 3, threads, |first, run| {
                    let src = src[first * 3..].as_chunks::<3>().0;
                    let mut last = None;
                    for (out, block) in run.as_chunks_mut::<3>().0.chunks_mut(8).zip(src.chunks(8))
                    {
                        let mut px = [[0f32; 3]; 8];
                        px[..block.len()].copy_from_slice(block);
                        for ((o, s), m) in out.iter_mut().zip(block).zip(a.matrixed(&px)) {
                            let key = s.map(f32::to_bits);
                            *o = match last {
                                Some((of, codes)) if of == key => codes,
                                _ => m.map(|v| steps.code(v)),
                            };
                            last = Some((key, *o));
                        }
                    }
                });
            }
            par::for_each_run(out, ch, threads, |first, run| {
                let src = &src[first * ch..];
                let mut m = [0f32; 3];
                for (px, s) in run.chunks_exact_mut(ch).zip(src.chunks_exact(ch)) {
                    let m = &mut m[..ch];
                    m.copy_from_slice(s);
                    a.to_matrix(m);
                    for (o, &v) in px.iter_mut().zip(m.iter()) {
                        *o = steps.code(v);
                    }
                }
            });
        }
        Depth::Sixteen => par::for_each_run(out, ch * 2, threads, |first, run| {
            let src = &src[first * ch..];
            let mut v = [0f32; 3];
            for (px, s) in run.chunks_exact_mut(ch * 2).zip(src.chunks_exact(ch)) {
                let v = &mut v[..ch];
                v.copy_from_slice(s);
                a.pixel(v);
                for (o, &f) in px.as_chunks_mut::<2>().0.iter_mut().zip(v.iter()) {
                    let w = lcms::quick_saturate_word(f as f64 * 65535.0);
                    o.copy_from_slice(&w.to_ne_bytes());
                }
            }
        }),
        // Floats out: the float pipeline and nothing after it — no packing,
        // no clamp.
        Depth::F32 => par::for_each_run(out, ch * 4, threads, |first, run| {
            let src = &src[first * ch..];
            let mut v = [0f32; 3];
            for (px, s) in run.chunks_exact_mut(ch * 4).zip(src.chunks_exact(ch)) {
                let v = &mut v[..ch];
                v.copy_from_slice(s);
                a.pixel(v);
                for (o, &f) in px.as_chunks_mut::<4>().0.iter_mut().zip(v.iter()) {
                    o.copy_from_slice(&f.to_ne_bytes());
                }
            }
        }),
    }
}

/// What rounds an output curve's value into an 8-bit code.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Pack {
    /// As Little CMS packs it into a file ([`pack8`]).
    Lcms,
    /// As a frame of this range rounds it, held to `0..=1` first.
    Frame(SignalRange),
}

impl Pack {
    #[inline]
    fn code(self, v: f32) -> u8 {
        match self {
            Pack::Lcms => pack8(v),
            Pack::Frame(range) => {
                Scale::of(FrameSample::U8, range, false).code(v.clamp(0.0, 1.0), 0.0) as u8
            }
        }
    }
}

/// `pack.code(curve.eval(m))` as the inputs at which it steps up, found by
/// bisection over `f32` bit patterns with that function itself; a sample's code
/// is then the code of 0 and how many steps lie at or below it: those below the
/// inputs that share its sign, exponent and first [`STEP_BITS`] bits, from a
/// table, and one comparison or two instead of a `pow`.
///
/// Exact because the function is non-decreasing inside the curve's domain: every
/// stage is (the curves' `pow` runs on inputs that are distinct `f32`s, whose
/// results lie millions of `f64` ulps apart, far beyond `pow`'s half-ulp
/// error; the sRGB reverse steps *up* where its toe meets its power segment;
/// both packings' rounding is monotone). It is the code of 0 for every input
/// at or below 0. Outside the domain lcms2 gives the segment's floor rather
/// than anything monotone, so an input there is evaluated directly.
/// `tests::an_eight_bit_step_is_exactly_the_code` checks every input within
/// 4096 `f32`s of every step.
#[derive(Debug, Clone)]
struct Steps {
    curve: Curve,
    pack: Pack,
    /// The code of 0, and of everything above the last step.
    start: u8,
    end: u8,
    /// The `end - start` steps, then infinities that no input in the domain
    /// reaches.
    up: [f32; 256],
    /// From the first step's run of inputs on, how many steps lie at or below
    /// each run's first input.
    runs: Vec<u8>,
}

/// The bits of an input's fraction that say which run it is in. No run of
/// seven holds many steps, and the table of a curve is under 4 KB.
const STEP_BITS: u32 = 7;

fn step_run(m: f32) -> usize {
    (m.to_bits() >> (f32::MANTISSA_DIGITS - 1 - STEP_BITS)) as usize
}

impl Steps {
    /// [`Steps::make`], kept for the process: constants of a curve and a
    /// packing, and the curves are those of the spaces PIXL holds, so few.
    fn of(curve: Curve, pack: Pack) -> Cow<'static, Steps> {
        static KEPT: [OnceLock<Steps>; 24] = [const { OnceLock::new() }; 24];
        for slot in &KEPT {
            let steps = slot.get_or_init(|| Steps::make(curve, pack));
            if steps.curve == curve && steps.pack == pack {
                return Cow::Borrowed(steps);
            }
        }
        Cow::Owned(Steps::make(curve, pack))
    }

    fn make(curve: Curve, pack: Pack) -> Steps {
        let code = |m: f32| pack.code(curve.eval(m));
        let top = lcms::PLUS_INF as f32;
        let (start, end) = (code(0.0), code(top));
        let count = usize::from(end - start);
        let up: [f32; 256] = std::array::from_fn(|k| {
            if k >= count {
                return f32::INFINITY;
            }
            let want = usize::from(start) + k + 1;
            let (mut lo, mut hi) = (0u32, top.to_bits());
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if usize::from(code(f32::from_bits(mid))) >= want {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            f32::from_bits(hi)
        });
        let runs = (step_run(up[0])..=step_run(up[count - 1]))
            .map(|run| {
                let first = f32::from_bits((run as u32) << (f32::MANTISSA_DIGITS - 1 - STEP_BITS));
                up.partition_point(|&t| t <= first) as u8
            })
            .collect();
        Steps {
            curve,
            pack,
            start,
            end,
            up,
            runs,
        }
    }

    #[inline]
    fn code(&self, m: f32) -> u8 {
        let last = self.up[usize::from(self.end - self.start) - 1];
        if m >= self.up[0] && m < last {
            let mut n = self.runs[step_run(m) - step_run(self.up[0])];
            while m >= self.up[usize::from(n)] {
                n += 1;
            }
            return self.start + n;
        }
        let r = m as f64;
        if !(r > lcms::MINUS_INF && r <= lcms::PLUS_INF) {
            return self.pack.code(self.curve.eval(m));
        }
        if m < self.up[0] { self.start } else { self.end }
    }
}

/// A move out of linear light into the 8-bit codes of a frame: the matrix,
/// then the output curve and the rounding, which are a table.
pub(crate) struct FrameCodes {
    to: Analytic,
    steps: Cow<'static, Steps>,
}

impl FrameCodes {
    /// Eight pixels after the matrix: what the other two take.
    #[inline]
    pub(crate) fn matrixed(&self, px: &[[f32; 3]; 8]) -> [[f32; 3]; 8] {
        self.to.matrixed(px)
    }

    /// An opaque pixel's codes.
    #[inline]
    pub(crate) fn opaque(&self, m: [f32; 3]) -> [u8; 3] {
        m.map(|v| self.steps.code(v))
    }

    /// The codes of a pixel whose encoded colour `alpha` multiplies before the
    /// rounding: no table of the matrix's values holds that.
    #[inline]
    pub(crate) fn under(&self, m: [f32; 3], alpha: f32) -> [u8; 3] {
        m.map(|v| {
            let encoded = self.to.encode.eval(v).clamp(0.0, 1.0);
            self.steps.pack.code(encoded * alpha)
        })
    }
}

// ── Pass 124b (P2): 8-bit egress into an embedded matrix-shaper ───────────

/// Below this many pixels the egress goes straight to Little CMS, since its
/// guards (about 5 ms, nearly fixed: the coders' checks and Little CMS on
/// [`egress_probe`]'s 77 848 pixels) would cost more than the step points
/// save; the bytes are Little CMS's either way. Set from S2's crossover (8
/// threads, pinned): Little CMS 6.68 ms against 6.90 guarded at 262 144
/// pixels, 13.16 against 8.73 at 524 288. The first measured size that is
/// faster.
const EGRESS_MIN_PIXELS: usize = 1 << 19;

/// `f32::total_cmp`'s order as an `i32`, and back (the map is its own
/// inverse).
#[inline]
fn order_key(v: f32) -> i32 {
    let b = v.to_bits() as i32;
    b ^ (((b >> 31) as u32) >> 1) as i32
}

#[inline]
fn from_order_key(k: i32) -> f32 {
    f32::from_bits((k ^ (((k >> 31) as u32) >> 1) as i32) as u32)
}

/// How Little CMS packs an output curve's `f32` into an 8-bit code
/// (`FROM_16_TO_8(_cmsQuickSaturateWord(v × 65535))`).
#[inline]
fn pack8(v: f32) -> u8 {
    lcms::from_16_to_8(lcms::quick_saturate_word(v as f64 * 65535.0))
}

/// One channel's 8-bit code as a function of its output curve's input `m`,
/// for the curve Little CMS's float pipeline runs there: the profile's TRC
/// reversed by `cmsReverseToneCurve`, evaluated by `cmsEvalToneCurveFloat`.
enum Coder {
    /// A reverse Little CMS tabulated (16 bits): its float evaluation reads
    /// `m` only through `_cmsQuickSaturateWord(m × 65535)`, so one code per
    /// 16-bit index is exact for every `m`, monotone or not.
    Table(Vec<u8>),
    /// A reverse Little CMS made analytically (types −1, −4, −5): the code
    /// is non-decreasing on each side of `split` (the order key of the first
    /// `f32` at or above the curve's breakpoint, `i32::MIN` for one piece),
    /// so each side is its start code plus the steps at or below `m`.
    /// Outside the segment's domain Little CMS answers one constant,
    /// `beyond`.
    Steps {
        split: i32,
        lo: Piece,
        hi: Piece,
        beyond: u8,
    },
}

/// A monotone piece: its code at its start, then the order keys at which
/// the code steps up by one.
struct Piece {
    start: u8,
    up: Vec<i32>,
}

impl Coder {
    #[inline]
    fn code(&self, m: f32) -> u8 {
        match self {
            Coder::Table(t) => t[lcms::quick_saturate_word(m as f64 * 65535.0) as usize],
            Coder::Steps {
                split,
                lo,
                hi,
                beyond,
            } => {
                let r = m as f64;
                if !(r > lcms::MINUS_INF && r <= lcms::PLUS_INF) {
                    return *beyond;
                }
                let k = order_key(m);
                let p = if k >= *split { hi } else { lo };
                p.start + p.up.partition_point(|&t| t <= k) as u8
            }
        }
    }

    /// The coder for `trc`, or `None` when its reverse isn't one this
    /// covers, or its parameters (read from `para`, the tag's own bytes)
    /// don't make each piece monotone.
    fn of(trc: &lcms2::ToneCurveRef, para: Option<&TrcTag>) -> Option<Coder> {
        let inv = trc.reversed();
        let code = |m: f32| pack8(inv.eval(m));
        if inv.parametric_type() == 0 && !inv.is_multisegment() {
            let mut t = Vec::with_capacity(65_536);
            for i in 0..=65_535u32 {
                let m = i as f32 / 65535.0;
                if lcms::quick_saturate_word(m as f64 * 65535.0) as u32 != i {
                    return None;
                }
                t.push(code(m));
            }
            return Some(Coder::Table(t));
        }
        let Some(TrcTag::Parametric { kind, params }) = para else {
            return None;
        };
        if inv.parametric_type() != -kind {
            return None;
        }
        let p = params;
        // The breakpoint as Little CMS's evaluation computes it (`R >= disc`),
        // and the parameters under which each side is monotone.
        let disc = match (*kind, p.len()) {
            (1, 1) if p[0] > 0.0 => None,
            (4, 5) if p[0] > 0.0 && p[1] > 0.0 && p[3] > 0.0 => {
                let e = p[1] * p[4] + p[2];
                Some(if e < 0.0 { 0.0 } else { e.powf(p[0]) })
            }
            (5, 7) if p[0] > 0.0 && p[1] > 0.0 && p[3] > 0.0 => Some(p[3] * p[4] + p[6]),
            _ => return None,
        };
        // The domain, `(MINUS_INF, PLUS_INF]`, as order keys.
        let first = order_key(lcms::MINUS_INF as f32) + 1;
        let last = order_key(lcms::PLUS_INF as f32);
        let split = match disc {
            None => first,
            Some(d) => {
                // The first key whose value reaches `disc`.
                let (mut lo, mut hi) = (first as i64 - 1, last as i64 + 1);
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    if from_order_key(mid as i32) as f64 >= d {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                hi as i32
            }
        };
        let piece = |a: i32, b: i32| -> Piece {
            if a > b {
                return Piece {
                    start: 0,
                    up: Vec::new(),
                };
            }
            let start = code(from_order_key(a));
            let end = code(from_order_key(b));
            let up = (start as u16 + 1..=end as u16)
                .map(|k| {
                    let (mut lo, mut hi) = (a as i64, b as i64);
                    while lo + 1 < hi {
                        let mid = lo + (hi - lo) / 2;
                        if code(from_order_key(mid as i32)) as u16 >= k {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                    hi as i32
                })
                .collect();
            Piece { start, up }
        };
        let (lo, hi) = if split > last {
            (piece(first, last), piece(1, 0))
        } else {
            (piece(first, split - 1), piece(split.max(first), last))
        };
        Some(Coder::Steps {
            split: split.max(first),
            lo,
            hi,
            beyond: code(f32::MAX),
        })
    }

    /// Guard (a): the code against Little CMS's own curve and packing
    /// around every step and the breakpoint, and on a scatter.
    fn agrees(&self, trc: &lcms2::ToneCurveRef) -> bool {
        let inv = trc.reversed();
        let at = |m: f32| self.code(m) == pack8(inv.eval(m));
        let mut probes: Vec<f32> = Vec::new();
        if let Coder::Steps { split, lo, hi, .. } = self {
            for &k in lo.up.iter().chain(&hi.up) {
                probes.extend((-2..=2).map(|d| from_order_key(k.saturating_add(d))));
            }
            probes.extend((-4096..=4096).map(|d| from_order_key(split.saturating_add(d))));
        }
        let mut z = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..4096 {
            z = z
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            probes.push((z >> 40) as f32 / (1u64 << 24) as f32 * 4.5 - 0.5);
        }
        probes.extend([
            0.0,
            -0.0,
            1.0,
            f32::MAX,
            f32::MIN,
            1e22,
            -1e22,
            1.0000001e22,
        ]);
        probes.into_iter().all(at)
    }
}

/// [`from_linear_f32`] into an embedded profile at 8 bits: the joined
/// matrix out of the working space, as Little CMS evaluates it, then each
/// channel's [`Coder`]; `None` when `to` isn't eligible (an RGB
/// matrix-shaper, or grey, with an XYZ connection space and no `B2A*`/`D2B*`
/// tag, each curve one a [`Coder`] covers) or the guard finds one code
/// apart. Never an error of its own: `reference` (Little CMS's transform
/// for the caller's request) is the only call that can fail, and it fails
/// as the caller's own transform would.
fn embedded_egress8(
    src: &[f32],
    channels: u8,
    to: &Profile,
    working: &Profile,
    threads: usize,
    reference: impl Fn(&[f32]) -> Result<Vec<u8>, PixlError>,
) -> Result<Option<Vec<u8>>, PixlError> {
    let tags: &[(TagSignature, [u8; 4])] = match channels {
        3 if to.color_space() == lcms2::ColorSpaceSignature::RgbData
            && to.pcs() == lcms2::ColorSpaceSignature::XYZData
            && to.is_matrix_shaper() =>
        {
            &[
                (TagSignature::RedTRCTag, *b"rTRC"),
                (TagSignature::GreenTRCTag, *b"gTRC"),
                (TagSignature::BlueTRCTag, *b"bTRC"),
            ]
        }
        1 if to.color_space() == lcms2::ColorSpaceSignature::GrayData
            && to.pcs() == lcms2::ColorSpaceSignature::XYZData =>
        {
            &[(TagSignature::GrayTRCTag, *b"kTRC")]
        }
        _ => return Ok(None),
    };
    const OUTPUT_LUTS: [TagSignature; 7] = [
        TagSignature::BToA0Tag,
        TagSignature::BToA1Tag,
        TagSignature::BToA2Tag,
        TagSignature::BToD0Tag,
        TagSignature::BToD1Tag,
        TagSignature::BToD2Tag,
        TagSignature::BToD3Tag,
    ];
    if OUTPUT_LUTS.iter().any(|&t| to.has_tag(t)) {
        return Ok(None);
    }
    let Ok(icc) = to.icc() else {
        return Ok(None);
    };
    let mut coders = Vec::with_capacity(tags.len());
    for &(sig, name) in tags {
        let Tag::ToneCurve(trc) = to.read_tag(sig) else {
            return Ok(None);
        };
        let para = trc_tag(&icc, name);
        if let Some(TrcTag::Parametric { kind, params }) = &para {
            // The tag's parameters must be the curve Little CMS read.
            let Ok(rebuilt) = ToneCurve::new_parametric(*kind as i16, params) else {
                return Ok(None);
            };
            let same = (0..=64)
                .map(|i| i as f32 / 64.0)
                .chain([-0.25, 0.0031, 0.04, 0.081, 1.5, 7.0])
                .all(|v| rebuilt.eval(v).to_bits() == trc.eval(v).to_bits());
            if !same {
                return Ok(None);
            }
        }
        let Some(coder) = Coder::of(trc, para.as_ref()) else {
            return Ok(None);
        };
        if !coder.agrees(trc) {
            return Ok(None);
        }
        coders.push(coder);
    }
    let matrix = match channels {
        1 => Stage::Grey,
        _ => match colorants(working).and_then(|w| joined_matrix(w, colorants(to)?)) {
            Ok(m) => Stage::Joined(m),
            Err(_) => return Ok(None),
        },
    };
    let a = Analytic {
        decode: Curve::LINEAR,
        matrix,
        encode: Curve::LINEAR,
    };
    let run = |src: &[f32], out: &mut [u8], threads: usize| {
        let ch = channels as usize;
        par::for_each_run(out, ch, threads, |first, run| {
            let src = &src[first * ch..];
            let mut m = [0f32; 3];
            for (px, s) in run.chunks_exact_mut(ch).zip(src.chunks_exact(ch)) {
                let m = &mut m[..ch];
                m.copy_from_slice(s);
                a.to_matrix(m);
                for ((o, &v), c) in px.iter_mut().zip(m.iter()).zip(&coders) {
                    *o = c.code(v);
                }
            }
        });
    };
    // Guard (b): the whole move against Little CMS's on the probe set.
    let probe = egress_probe(channels);
    let want = reference(&probe)?;
    let mut got = vec![0u8; want.len()];
    run(&probe, &mut got, threads);
    if got != want {
        return Ok(None);
    }
    let mut out = vec![0u8; src.len()];
    run(src, &mut out, threads);
    Ok(Some(out))
}

/// Guard (b)'s probe: a 4 096-sample ramp across `-0.1..=1.3` on each
/// channel alone (one ramp for grey), the finite extremes on each channel,
/// then 65 536 mixed pixels in `-0.25..1.5` (RGB).
fn egress_probe(channels: u8) -> Vec<f32> {
    let ch = channels as usize;
    let mut out = Vec::new();
    for c in 0..ch {
        for i in 0..4096 {
            let mut px = [0f32; 3];
            px[c] = -0.1 + 1.4 * i as f32 / 4095.0;
            out.extend_from_slice(&px[..ch]);
        }
    }
    // The extremes a grade can leave, finite: past the curve's domain and
    // into the matrix's overflow.
    for v in [
        1e30f32,
        -1e30,
        f32::MAX,
        f32::MIN,
        1e22,
        1.0000001e22,
        -1e22,
        1e-40,
    ] {
        for c in 0..ch {
            let mut px = [0.5f32; 3];
            px[c] = v;
            out.extend_from_slice(&px[..ch]);
        }
    }
    if ch == 3 {
        let mut z = 0x2545_F491_4F6C_DD1D_u64;
        for _ in 0..65_536 * 3 {
            z = z
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            out.push((z >> 40) as f32 / (1u64 << 24) as f32 * 1.75 - 0.25);
        }
    }
    out
}

/// A TRC tag as its bytes state it: the parameters of a `para` (with
/// Little CMS's type, the ICC function type + 1) or a `curv` of 0 or 1
/// entries (a power), or a longer `curv` (a table).
#[derive(Debug, PartialEq)]
enum TrcTag {
    Parametric { kind: i32, params: Vec<f64> },
    Table,
}

/// `name`'s TRC tag in `icc`, read as Little CMS reads it
/// (`Type_ParametricCurve_Read`, `Type_Curve_Read`); `None` for anything
/// else. The bytes are untrusted: every offset and length is checked, and
/// anything malformed is `None`, never a panic.
fn trc_tag(icc: &[u8], name: [u8; 4]) -> Option<TrcTag> {
    let u32_at = |at: usize| -> Option<u32> {
        let b = icc.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let count = u32_at(128)? as usize;
    if count > (icc.len().saturating_sub(132)) / 12 {
        return None;
    }
    let entry = (0..count).find_map(|i| {
        let at = 132 + 12 * i;
        (icc.get(at..at + 4)? == name).then_some(at)
    })?;
    let offset = u32_at(entry + 4)? as usize;
    let size = u32_at(entry + 8)? as usize;
    let tag = icc.get(offset..offset.checked_add(size)?)?;
    let be16 = |at: usize| -> Option<u16> {
        let b = tag.get(at..at.checked_add(2)?)?;
        Some(u16::from_be_bytes([b[0], b[1]]))
    };
    let be32 = |at: usize| -> Option<u32> {
        let b = tag.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    match tag.get(0..4)? {
        b"para" => {
            let function = be16(8)? as usize;
            let n = *[1usize, 3, 4, 5, 7].get(function)?;
            let params = (0..n)
                .map(|i| {
                    // `_cms15Fixed16toDouble`: exactly the value / 65 536.
                    be32(12 + 4 * i).map(|v| v as i32 as f64 / 65536.0)
                })
                .collect::<Option<Vec<f64>>>()?;
            Some(TrcTag::Parametric {
                kind: function as i32 + 1,
                params,
            })
        }
        b"curv" => match be32(8)? {
            0 => Some(TrcTag::Parametric {
                kind: 1,
                params: vec![1.0],
            }),
            // `_cms8Fixed8toDouble`.
            1 => be16(12).map(|g| TrcTag::Parametric {
                kind: 1,
                params: vec![(g >> 8) as f64 + (g & 0xff) as f64 / 256.0],
            }),
            _ => Some(TrcTag::Table),
        },
        _ => None,
    }
}

impl SpaceMove {
    /// This move out of the working space with its rounding into a frame's
    /// 8-bit codes of `range`, where it is a matrix and a curve of linear
    /// light; `None` for any other, whose samples are made in floats.
    pub(crate) fn frame_codes(&self, range: SignalRange) -> Option<FrameCodes> {
        let How::Analytic(to) = &self.how else {
            return None;
        };
        matches!(
            (to.decode, &to.matrix),
            (Curve::Gamma { g: 1.0, .. }, Stage::Joined(_))
        )
        .then(|| FrameCodes {
            to: *to,
            steps: Steps::of(to.encode, Pack::Frame(range)),
        })
    }
}

#[cfg(test)]
impl SpaceMove {
    /// Whether this move is the analytic one rather than a Little CMS
    /// transform (a log space's move is analytic too, by its own formulas, and
    /// the identity, which touches nothing).
    pub fn is_analytic(&self) -> bool {
        match self.how {
            How::Identity | How::Analytic(_) | How::Log(_) => true,
            How::Lcms(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    /// A `RawMode::Scene` frame is described by PIXL's linear PixlRGB
    /// profile, which is the working space itself: the move in must be the
    /// identity, negatives (non-colours a grade made) and highlights above
    /// 1.0 included, or the develop's headroom would be lost at the first
    /// float pass.
    #[test]
    fn linear_pixlrgb_enters_the_working_space_unchanged() {
        let icc = pixlrgb_icc(true).unwrap();
        assert!(is_linear_pixlrgb(&icc));
        let resolved = Resolved {
            icc: Some(icc),
            cicp: None,
            space: None,
            source: crate::color::ColourSource::IccProfile,
        };
        let p = source_profile(&resolved, false).unwrap();
        let src = vec![-0.2f32, 1.5, 0.5, 3.0, -0.05, 0.25, 7.5, 0.0, 1e-6];
        let mut v = src.clone();
        SpaceMove::out_of_space(None, &p, 3, RenderingIntent::RelativeColorimetric, true)
            .unwrap()
            .apply(&mut v, 1)
            .unwrap();
        assert_eq!(
            v.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            src.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }

    /// `docs/pixlrgb/`'s profiles are what PIXL writes, byte for byte
    /// (`PIXL_WRITE_PROFILES=1` writes them again), and read back as
    /// PixlRGB: the primaries land on the working space's, and the integer
    /// form's curve is a pure 2.2 power.
    #[test]
    fn the_published_profiles_are_what_pixl_writes() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/pixlrgb");
        for (file, linear) in [("PixlRGB.icc", false), ("PixlRGB-linear.icc", true)] {
            let written = pixlrgb_icc(linear).unwrap();
            let path = dir.join(file);
            if std::env::var_os("PIXL_WRITE_PROFILES").is_some() {
                std::fs::write(&path, &written).unwrap();
            }
            let published = std::fs::read(&path).unwrap_or_default();
            assert!(published == written, "{file} is not what PIXL writes");
            let read = Profile::new_icc(&published).unwrap();
            assert_eq!(published[8], 4, "{file}: ICC version {}", published[8]);
            assert!(!read.has_tag(TagSignature::ChromaticityTag), "{file}");
            let mut v = vec![
                1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5,
            ];
            SpaceMove::out_of_space(None, &read, 3, RenderingIntent::RelativeColorimetric, false)
                .unwrap()
                .apply(&mut v, 1)
                .unwrap();
            for (c, want) in [[1.0f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                .iter()
                .enumerate()
            {
                for k in 0..3 {
                    assert!((v[c * 3 + k] - want[k]).abs() < 2e-4, "{file}: {v:?}");
                }
            }
            let grey = if linear { 0.5 } else { 0.5f32.powf(2.2) };
            assert!(
                v[9..].iter().all(|g| (g - grey).abs() < 1e-4),
                "{file}: {v:?}"
            );
        }
    }

    use super::*;

    /// Every code through its table and the matrix, eight pixels at a time and
    /// in the tail: `Σ table[code] · m`, a running `f64` sum in column order.
    #[test]
    fn eight_bit_pixels_are_their_tables_through_the_matrix() {
        let m = [[0.6, 0.3, 0.1], [0.07, 0.92, 0.01], [0.02, 0.1, 0.88]];
        let tables: [Vec<f32>; 3] = std::array::from_fn(|c| {
            (0..256)
                .map(|v| (v as f32 / 255.0).powi(c as i32 + 1))
                .collect()
        });
        let rest = Analytic {
            decode: Curve::LINEAR,
            matrix: Stage::Joined(Some(m)),
            encode: Curve::LINEAR,
        };
        // 259 pixels: 32 blocks and three over.
        let src: Vec<u8> = (0..259 * 3).map(|i| (i * 89 % 256) as u8).collect();
        let mut out = vec![0f32; src.len()];
        eight_bit(
            [0, 1, 2].map(|c| tables[c].as_slice()),
            &rest,
            &src,
            &mut out,
        );
        for (px, s) in out.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
            for (got, row) in px.iter().zip(m) {
                let mut t = 0.0f64;
                for c in 0..3 {
                    t += f64::from(tables[c][usize::from(s[c])]) * row[c];
                }
                assert_eq!(got.to_bits(), (t as f32).to_bits());
            }
        }
    }

    /// Every built-in export against its standard, not against Little CMS: the
    /// joined matrix is the exact PixlRGB → target move (proofs/pixlrgb
    /// `Export.lean`), and a pixel inside the target's gamut comes out as the
    /// standard's curve of that move, at F32, 16 and 8 bits. Outside the gamut
    /// the curve decides: sRGB's and P3's linear toe carry a negative, a pure
    /// gamma sends it to 0 (Little CMS's type 1), an integer clamps.
    #[test]
    fn every_export_is_its_standard() {
        fn srgb_enc(l: f64) -> f64 {
            if l <= 0.003_130_8 {
                12.92 * l
            } else {
                1.055 * l.powf(1.0 / 2.4) - 0.055
            }
        }
        fn srgb_dec(e: f64) -> f64 {
            if e <= 0.040_45 {
                e / 12.92
            } else {
                ((e + 0.055) / 1.055).powf(2.4)
            }
        }
        const SRGB: [[f64; 3]; 3] = [
            [2.5280571495948223, -1.5794237079419342, 0.05136655834711211],
            [-0.277673071370109, 1.428538688326289, -0.15086561695617984],
            [
                -0.01713060693632314,
                -0.14421709837326904,
                1.1613477053095922,
            ],
        ];
        const P3: [[f64; 3]; 3] = [
            [
                2.0299333298460907,
                -1.0453959859272446,
                0.015462656081153686,
            ],
            [
                -0.1845391044932466,
                1.3286917864083465,
                -0.14415268191509983,
            ],
            [
                0.007485288015126553,
                -0.054870709146554814,
                1.0473854211314282,
            ],
        ];
        const ADOBE: [[f64; 3]; 3] = [
            [1.728776455570603, -0.722532245703923, -0.006244209866680121],
            [-0.277673071370109, 1.428538688326289, -0.15086561695617984],
            [
                -0.027855042426413457,
                -0.07947940575651631,
                1.1073344481829297,
            ],
        ];
        const REC2020: [[f64; 3]; 3] = [
            [1.4939378930813951, -0.526789512617051, 0.03285161953565594],
            [-0.08084435273163816, 1.202826492695443, -0.1219821399638049],
            [
                0.001657478463336065,
                -0.029318760516748896,
                1.0276612820534128,
            ],
        ];
        const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let gamma = |g: f64| {
            (
                move |l: f64| l.max(0.0).powf(1.0 / g),
                move |e: f64| e.max(0.0).powf(g),
            )
        };
        let (adobe, video, pixl, linear) = (
            gamma(ADOBE_GAMMA),
            gamma(VIDEO_GAMMA),
            gamma(pixlrgb::INTEGER_GAMMA),
            gamma(1.0),
        );
        #[allow(clippy::type_complexity)]
        let spaces: [(
            ColourSpaceRef,
            [[f64; 3]; 3],
            f64,
            &dyn Fn(f64) -> f64,
            &dyn Fn(f64) -> f64,
        ); 8] = [
            (ColourSpaceRef::Srgb, SRGB, 1e-12, &srgb_enc, &srgb_dec),
            (
                ColourSpaceRef::LinearSrgb,
                SRGB,
                1e-12,
                &linear.0,
                &linear.1,
            ),
            (ColourSpaceRef::DisplayP3, P3, 1e-12, &srgb_enc, &srgb_dec),
            (
                ColourSpaceRef::LinearDisplayP3,
                P3,
                1e-12,
                &linear.0,
                &linear.1,
            ),
            (ColourSpaceRef::Rec709, SRGB, 1e-12, &video.0, &video.1),
            (ColourSpaceRef::AdobeRgb, ADOBE, 1e-12, &adobe.0, &adobe.1),
            (ColourSpaceRef::Rec2020, REC2020, 1e-12, &video.0, &video.1),
            // The published file's s15.16 colorants (Spec.lean: within 6.73e-6).
            (ColourSpaceRef::PixlRgb, IDENTITY, 3e-5, &pixl.0, &pixl.1),
        ];
        let working = linear_working(false).unwrap();
        // Target RGB in [0, 1]³: the corners, then a fixed scatter.
        let mut targets: Vec<[f64; 3]> = (0..8)
            .map(|c| [0, 1, 2].map(|k| f64::from((c >> k) & 1)))
            .collect();
        let mut s = 0x2545_f491_4f6c_dd1du64;
        for _ in 0..4000 {
            targets.push([0, 1, 2].map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64
            }));
        }
        let apply = |m: &[[f64; 3]; 3], v: [f64; 3]| {
            [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
        };
        for (space, exact, tol, enc, dec) in spaces {
            let name = space.name();
            let profile = profile_for(&space).unwrap();
            assert!(
                analytic_into(Some(&space), &profile, 3).unwrap().is_some(),
                "{name} left the analytic path"
            );
            let joined = joined_matrix(colorants(&working).unwrap(), colorants(&profile).unwrap())
                .unwrap()
                .unwrap_or(IDENTITY);
            let worst = (0..9)
                .map(|k| (joined[k / 3][k % 3] - exact[k / 3][k % 3]).abs())
                .fold(0.0, f64::max);
            assert!(
                worst <= tol,
                "{name}: the joined matrix is {worst:e} from the exact one"
            );
            let back = invert(&exact).unwrap();
            let src: Vec<f32> = targets
                .iter()
                .flat_map(|t| apply(&back, *t).map(|c| c as f32))
                .collect();
            let run = |depth: Depth| {
                from_linear_f32(
                    &src,
                    3,
                    depth,
                    &profile,
                    Some(&space),
                    RenderingIntent::RelativeColorimetric,
                    false,
                    1,
                )
                .unwrap()
            };
            let (f, w, b) = (run(Depth::F32), run(Depth::Sixteen), run(Depth::Eight));
            for (i, px) in src.as_chunks::<3>().0.iter().enumerate() {
                let want = apply(&exact, [0, 1, 2].map(|k| f64::from(px[k])));
                for (k, want) in want.iter().enumerate() {
                    let j = 3 * i + k;
                    let e = f64::from(f32::from_ne_bytes(f[4 * j..4 * j + 4].try_into().unwrap()));
                    let lin = want.clamp(0.0, 1.0);
                    assert!(
                        (dec(e) - lin).abs() <= 1e-6 + tol,
                        "{name} F32 {:?}: {e} decodes to {}, want {lin}",
                        targets[i],
                        dec(e)
                    );
                    let code = u16::from_ne_bytes([w[2 * j], w[2 * j + 1]]);
                    let ideal = enc(lin) * 65535.0;
                    assert!(
                        (f64::from(code) - ideal).abs() <= 1.0,
                        "{name} 16-bit {:?}: {code}, want {ideal}",
                        targets[i]
                    );
                    let ideal8 = enc(lin) * 255.0;
                    assert!(
                        (f64::from(b[j]) - ideal8).abs() <= 1.0,
                        "{name} 8-bit {:?}: {}, want {ideal8}",
                        targets[i],
                        b[j]
                    );
                }
            }
        }
        // Out of gamut: PixlRGB's own green, which no target holds.
        let green = [0.0f32, 1.0, 0.0];
        for (space, negative_kept) in [
            (ColourSpaceRef::Srgb, true),
            (ColourSpaceRef::DisplayP3, true),
            (ColourSpaceRef::AdobeRgb, false),
            (ColourSpaceRef::Rec2020, false),
        ] {
            let profile = profile_for(&space).unwrap();
            let f = from_linear_f32(
                &green,
                3,
                Depth::F32,
                &profile,
                Some(&space),
                RenderingIntent::RelativeColorimetric,
                false,
                1,
            )
            .unwrap();
            let red = f32::from_ne_bytes(f[0..4].try_into().unwrap());
            assert_eq!(red < 0.0, negative_kept, "{}: red {red}", space.name());
            assert!(negative_kept || red == 0.0, "{}: red {red}", space.name());
        }
    }

    #[test]
    fn every_built_in_space_builds_and_serialises() {
        for space in [
            ColourSpaceRef::Srgb,
            ColourSpaceRef::LinearSrgb,
            ColourSpaceRef::DisplayP3,
            ColourSpaceRef::AdobeRgb,
            ColourSpaceRef::Rec2020,
            ColourSpaceRef::PixlRgb,
            ColourSpaceRef::LinearPixlRgb,
            ColourSpaceRef::GenericGray22,
            ColourSpaceRef::LinearDisplayP3,
        ] {
            let name = space.name();
            let profile = profile_for(&space).unwrap_or_else(|e| panic!("{name}: {e}"));
            let icc = icc_bytes(&profile).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(icc.len() > 128, "{name} produced a stub profile");
            // Every ICC profile declares its own byte length in the header.
            let declared = u32::from_be_bytes([icc[0], icc[1], icc[2], icc[3]]) as usize;
            assert_eq!(declared, icc.len(), "{name} header size");
            // And carries nothing that depends on when or where it was built.
            let created: Vec<u8> = ICC_CREATED.iter().flat_map(|v| v.to_be_bytes()).collect();
            assert_eq!(&icc[24..36], &created[..], "{name} creation date");
            assert_eq!(&icc[40..44], b"APPL", "{name} platform");
            assert_eq!(
                icc,
                icc_bytes(&profile_for(&space).unwrap()).unwrap(),
                "{name}: a second build serialised differently"
            );
        }
    }

    #[test]
    fn a_profile_id_is_recomputed_over_the_reproducible_header() {
        let mut profile = profile_for(&ColourSpaceRef::DisplayP3).unwrap();
        profile.set_default_profile_id();
        // Little CMS's own ID over its own bytes is the rule `profile_id`
        // follows, so the two agree before anything is patched…
        let raw = profile.icc().unwrap();
        assert_ne!(&raw[84..100], &[0u8; 16], "lcms2 wrote an ID");
        assert_eq!(profile_id(&raw), raw[84..100], "the ICC.1 MD5 rule");
        // …and after the header is patched the ID is the one for the new
        // bytes, not the stale one.
        let icc = icc_bytes(&profile).unwrap();
        assert_eq!(profile_id(&icc), icc[84..100]);
        assert_eq!(&icc[40..44], b"APPL");
    }

    #[test]
    fn linear_round_trip_preserves_mid_grey() {
        let srgb = profile_for(&ColourSpaceRef::Srgb).unwrap();
        let linear = to_linear_f32(&[128, 128, 128], 3, Depth::Eight, &srgb, None, 1).unwrap();
        // sRGB 128 is roughly 21.6% of the way up in linear light, nowhere near 50%.
        assert!(
            linear[0] > 0.18 && linear[0] < 0.25,
            "sRGB mid-grey should linearise to ~0.216, got {}",
            linear[0]
        );
        let back = from_linear_f32(
            &linear,
            3,
            Depth::Eight,
            &srgb,
            None,
            RenderingIntent::RelativeColorimetric,
            false,
            1,
        )
        .unwrap();
        for v in back {
            assert!(v.abs_diff(128) <= 1, "round trip drifted to {v}");
        }
    }

    #[test]
    fn hdr_cicp_is_refused_rather_than_approximated() {
        let pq = Cicp {
            transfer: 16,
            ..Cicp::SRGB
        };
        assert!(profile_from_cicp(pq, false).is_err());
    }

    /// H.273's chromaticities and curves in closed form: `[r, g, b, white]`
    /// to XYZ, Bradford-adapted to the ICC's D50.
    fn closed_form(primaries: u8, transfer: u8, rgb: [f64; 3], grey: bool) -> [f64; 3] {
        let linear = rgb.map(|v| match transfer {
            1 => v.powf(2.4),
            4 => v.powf(2.2),
            5 => v.powf(2.8),
            8 => v,
            _ if v <= 0.04045 => v / 12.92,
            _ => ((v + 0.055) / 1.055).powf(2.4),
        });
        let d50 = [0.9642, 1.0, 0.8249];
        if grey {
            return d50.map(|w| w * linear[0]);
        }
        let c: [[f64; 2]; 4] = match primaries {
            1 => [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], [0.3127, 0.3290]],
            5 => [[0.64, 0.33], [0.29, 0.60], [0.15, 0.06], [0.3127, 0.3290]],
            6 | 7 => [[0.63, 0.34], [0.31, 0.595], [0.155, 0.07], [0.3127, 0.3290]],
            9 => [
                [0.708, 0.292],
                [0.17, 0.797],
                [0.131, 0.046],
                [0.3127, 0.3290],
            ],
            11 => [[0.68, 0.32], [0.265, 0.69], [0.15, 0.06], [0.314, 0.351]],
            _ => [[0.68, 0.32], [0.265, 0.69], [0.15, 0.06], [0.3127, 0.3290]],
        };
        let xyz = |[x, y]: [f64; 2]| [x / y, 1.0, (1.0 - x - y) / y];
        let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| {
            [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
        };
        let inverse = |m: &[[f64; 3]; 3]| {
            let co = |i: usize, j: usize| {
                let (a, b) = ((j + 1) % 3, (j + 2) % 3);
                let (d, e) = ((i + 1) % 3, (i + 2) % 3);
                m[a][d] * m[b][e] - m[a][e] * m[b][d]
            };
            let det = m[0][0] * co(0, 0) + m[0][1] * co(1, 0) + m[0][2] * co(2, 0);
            [0, 1, 2].map(|i| [0, 1, 2].map(|j| co(i, j) / det))
        };
        let columns = [xyz(c[0]), xyz(c[1]), xyz(c[2])];
        let p = [0, 1, 2].map(|i| [0, 1, 2].map(|j| columns[j][i]));
        let white = xyz(c[3]);
        let s = mul(&inverse(&p), white);
        let at = mul(&p, [0, 1, 2].map(|j| s[j] * linear[j]));
        let bradford = [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ];
        let (from, to) = (mul(&bradford, white), mul(&bradford, d50));
        let cone = mul(&bradford, at);
        mul(
            &inverse(&bradford),
            [0, 1, 2].map(|i| cone[i] * to[i] / from[i]),
        )
    }

    #[test]
    fn cicp_profiles_have_their_specifications_colorimetry() {
        let xyz = Profile::new_xyz();
        let samples: [[f32; 3]; 5] = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ];
        for primaries in [1, 5, 6, 7, 9, 11, 12] {
            for transfer in [1, 4, 5, 8, 13] {
                for grey in [false, true] {
                    let cicp = Cicp {
                        primaries,
                        transfer,
                        ..Cicp::SRGB
                    };
                    let profile = profile_from_cicp(cicp, grey).unwrap();
                    for s in samples {
                        let mut got = [[0.0f32; 3]];
                        if grey {
                            lcms2::Transform::new(
                                &profile,
                                lcms2::PixelFormat::GRAY_FLT,
                                &xyz,
                                lcms2::PixelFormat::XYZ_FLT,
                                lcms2::Intent::RelativeColorimetric,
                            )
                            .unwrap()
                            .transform_pixels(&[s[0]], &mut got);
                        } else {
                            lcms2::Transform::new(
                                &profile,
                                lcms2::PixelFormat::RGB_FLT,
                                &xyz,
                                lcms2::PixelFormat::XYZ_FLT,
                                lcms2::Intent::RelativeColorimetric,
                            )
                            .unwrap()
                            .transform_pixels(&[s], &mut got);
                        }
                        let want = closed_form(primaries, transfer, s.map(f64::from), grey);
                        for (g, w) in got[0].iter().zip(want) {
                            assert!(
                                (f64::from(*g) - w).abs() < 1e-4,
                                "{primaries}/{transfer} grey {grey} {s:?}: {got:?} vs {want:?}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// PixlRGB by content needs all three curves, not the red one alone.
    #[test]
    fn a_profile_with_other_green_and_blue_curves_is_not_pixlrgb() {
        for tag in [TagSignature::GreenTRCTag, TagSignature::BlueTRCTag] {
            let mut p = pixlrgb_profile(true).unwrap();
            let curve = gamma_curve(2.2);
            assert!(p.write_tag(tag, Tag::ToneCurve(&curve)));
            assert!(!is_linear_pixlrgb(&p.icc().unwrap()), "{tag:?}");
        }
    }

    // ── threads and the analytic moves ───────────────────────────────────────

    const BUILT_IN_RGB: [ColourSpaceRef; 8] = [
        ColourSpaceRef::Srgb,
        ColourSpaceRef::LinearSrgb,
        ColourSpaceRef::DisplayP3,
        ColourSpaceRef::AdobeRgb,
        ColourSpaceRef::Rec2020,
        ColourSpaceRef::PixlRgb,
        ColourSpaceRef::LinearPixlRgb,
        ColourSpaceRef::LinearDisplayP3,
    ];

    const INTENTS: [RenderingIntent; 4] = [
        RenderingIntent::Perceptual,
        RenderingIntent::RelativeColorimetric,
        RenderingIntent::Saturation,
        RenderingIntent::AbsoluteColorimetric,
    ];

    /// A deterministic spread of samples: a dense ramp across `-0.5..=2.5`
    /// on every channel, the edges and a scatter of arbitrary triples, so
    /// every branch of every curve (negatives, the sRGB toe, above 1) is hit.
    fn dense_samples() -> Vec<f32> {
        let mut out = Vec::new();
        for i in 0..=3000u32 {
            let v = -0.5 + 3.0 * i as f32 / 3000.0;
            out.extend_from_slice(&[v, v, v]);
            out.extend_from_slice(&[v, 0.25, 1.0 - v]);
            out.extend_from_slice(&[0.5 * v, v * v - 0.1, 0.02]);
        }
        let mut z = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..60_000 {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            out.push(((z >> 40) as f32 / (1u64 << 24) as f32) * 2.4 - 0.4);
        }
        for v in [
            0.0, -0.0, 1.0, 0.04045, 0.0031308, 1e-9, -1e-9, 100.0, -100.0,
        ] {
            out.extend_from_slice(&[v, v, v]);
        }
        out
    }

    fn lcms_move(
        src: &[f32],
        from: &Profile,
        to: &Profile,
        i: RenderingIntent,
        bpc: bool,
    ) -> Vec<f32> {
        lcms_move_in(src, 3, from, to, i, bpc)
    }

    fn lcms_move_in(
        src: &[f32],
        channels: u8,
        from: &Profile,
        to: &Profile,
        i: RenderingIntent,
        bpc: bool,
    ) -> Vec<f32> {
        // The pre-thread construction, cache and all: the reference.
        let format = float_format(channels).unwrap();
        let t: Transform<u8, u8> =
            Transform::new_flags(from, format, to, format, intent_of(i), flags(bpc)).unwrap();
        let mut out = vec![0f32; src.len()];
        t.transform_pixels(
            bytemuck::cast_slice(src),
            bytemuck::cast_slice_mut(&mut out),
        );
        out
    }

    /// Every grey profile the engine builds from a space: `GenericGray22`,
    /// and each built-in RGB space's curve on one channel (what an untagged
    /// grey file, or an RGB source reduced to grey, is described by).
    fn grey_profiles() -> Vec<(ColourSpaceRef, Profile)> {
        let mut out = vec![(
            ColourSpaceRef::GenericGray22,
            profile_for(&ColourSpaceRef::GenericGray22).unwrap(),
        )];
        for space in BUILT_IN_RGB {
            let profile = grey_profile_for(&space).unwrap();
            out.push((space, profile));
        }
        out
    }

    /// A move made from what is held for a space is the move its profiles
    /// give: the same stages (`Debug` writes a float exactly), and the same
    /// floats from integer samples.
    #[test]
    fn what_is_held_is_what_the_profiles_give() {
        let stages = |m: SpaceMove| match m.how {
            How::Identity => "identity".to_string(),
            How::Analytic(a) => format!("{a:?}"),
            How::Lcms(_) | How::Log(_) => panic!("not an analytic move"),
        };
        let intent = RenderingIntent::RelativeColorimetric;
        for space in &HELD_SPACES {
            // Three channels of an RGB space, and one of any of them.
            let rgb = (!space.is_grey()).then(|| (3u8, profile_for(space).unwrap()));
            let grey = (1u8, grey_profile_for(space).unwrap());
            for (channels, profile) in rgb.into_iter().chain([grey]) {
                let name = format!("{} over {channels}", space.name());
                let known = Some(space);
                let into = SpaceMove::into_space(known, &profile, channels, intent, true);
                let out_of = SpaceMove::out_of_space(known, &profile, channels, intent, true);
                let [a, b] = held(space, channels).unwrap().expect(&name);
                let (a, b) = (
                    SpaceMove::analytic(channels, a),
                    SpaceMove::analytic(channels, b),
                );
                assert_eq!(stages(a), stages(into.unwrap()), "{name}, into");
                assert_eq!(stages(b), stages(out_of.unwrap()), "{name}, out of");
                // `into_named` takes the pairings `profile_for` describes.
                if (channels == 1) == space.is_grey() {
                    let named = SpaceMove::into_named(space, channels, intent, true).unwrap();
                    let made = SpaceMove::into_space(known, &profile, channels, intent, true);
                    assert_eq!(stages(named), stages(made.unwrap()), "{name}, named");
                } else {
                    assert!(
                        SpaceMove::into_named(space, channels, intent, true).is_err(),
                        "{name}"
                    );
                }
                let resolved = crate::color::resolve(None, None, space.clone());
                let entry = Entry::of(&resolved, known, channels).unwrap();
                assert!(matches!(entry, Entry::Held(_)), "{name}");
                for depth in [Depth::Eight, Depth::Sixteen] {
                    let src = codes(1000, depth, 7);
                    assert_eq!(
                        bits(&entry.linearise(&src, channels, depth, 2).unwrap()),
                        bits(&to_linear_f32(&src, channels, depth, &profile, known, 1).unwrap()),
                        "{name} at {depth:?}"
                    );
                }
            }
        }
        // A pairing with no analytic move is held as none.
        assert!(held(&ColourSpaceRef::GenericGray22, 3).unwrap().is_none());
    }

    #[test]
    fn the_analytic_path_is_what_little_cms_computes() {
        let working = linear_working(false).unwrap();
        let src = dense_samples();
        for space in &BUILT_IN_RGB {
            let profile = profile_for(space).unwrap();
            let known = Some(space);
            for intent in INTENTS {
                for bpc in [false, true] {
                    let label = format!("{} {intent:?} bpc {bpc}", space.name());
                    // Float → float, both ways.
                    let into = SpaceMove::into_space(known, &profile, 3, intent, bpc).unwrap();
                    let out_of = SpaceMove::out_of_space(known, &profile, 3, intent, bpc).unwrap();
                    assert!(into.is_analytic() && out_of.is_analytic(), "{label}");
                    for (mv, from, to, dir) in [
                        (&into, &working, &profile, "into"),
                        (&out_of, &profile, &working, "out of"),
                    ] {
                        // The space itself: no sample is touched, Little CMS's
                        // clamp to the curves' domain included (item 15).
                        let want = match mv.how {
                            How::Identity => src.clone(),
                            How::Analytic(_) | How::Log(_) | How::Lcms(_) => {
                                lcms_move(&src, from, to, intent, bpc)
                            }
                        };
                        let mut got = src.clone();
                        mv.apply(&mut got, 3).unwrap();
                        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                            assert!(
                                g.to_bits() == w.to_bits() || (g - w).abs() <= 1e-5,
                                "{label} {dir}: sample {k} ({}) lcms2 {w}, analytic {g}",
                                src[k]
                            );
                        }
                    }
                    // Float → integer, at both depths.
                    for depth in [Depth::Eight, Depth::Sixteen] {
                        let want = from_linear_f32(&src, 3, depth, &profile, None, intent, bpc, 4)
                            .unwrap();
                        let got = from_linear_f32(&src, 3, depth, &profile, known, intent, bpc, 4)
                            .unwrap();
                        assert!(want == got, "{label}: egress at {depth:?}");
                    }
                }
            }
            // Integer → float: every 8-bit triple, and every 16-bit code on
            // each channel against a spread of the others plus a random
            // scatter.
            for high in 0..16u32 {
                let every8: Vec<u8> = (high << 20..(high + 1) << 20)
                    .flat_map(|v| [(v >> 16) as u8, (v >> 8) as u8, v as u8])
                    .collect();
                let want = to_linear_f32(&every8, 3, Depth::Eight, &profile, None, 16).unwrap();
                let got = to_linear_f32(&every8, 3, Depth::Eight, &profile, known, 16).unwrap();
                assert!(bits(&want) == bits(&got), "{}: 8-bit ingest", space.name());
            }
            let mut src16 = Vec::new();
            for code in 0..=65535u16 {
                for other in [0u16, 1, 257, 12345, 32768, 65535] {
                    for px in [[code, other, other], [other, code, 40000], [9, other, code]] {
                        for v in px {
                            src16.extend_from_slice(&v.to_ne_bytes());
                        }
                    }
                }
            }
            let mut z = 0x0005_DEEC_E66D_u64;
            for _ in 0..1_000_000 {
                z = z
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                for v in [(z >> 16) as u16, (z >> 32) as u16, (z >> 48) as u16] {
                    src16.extend_from_slice(&v.to_ne_bytes());
                }
            }
            let want = to_linear_f32(&src16, 3, Depth::Sixteen, &profile, None, 16).unwrap();
            let got = to_linear_f32(&src16, 3, Depth::Sixteen, &profile, known, 16).unwrap();
            assert!(bits(&want) == bits(&got), "{}: 16-bit ingest", space.name());
        }
    }

    #[test]
    fn the_analytic_grey_path_is_what_little_cms_computes() {
        let working = linear_working(true).unwrap();
        // One channel: every value of the dense spread is a grey sample.
        let src = dense_samples();
        for (space, profile) in grey_profiles() {
            let known = Some(&space);
            for intent in INTENTS {
                for bpc in [false, true] {
                    let label = format!("grey {} {intent:?} bpc {bpc}", space.name());
                    let into = SpaceMove::into_space(known, &profile, 1, intent, bpc).unwrap();
                    let out_of = SpaceMove::out_of_space(known, &profile, 1, intent, bpc).unwrap();
                    assert!(into.is_analytic() && out_of.is_analytic(), "{label}");
                    for (mv, from, to, dir) in [
                        (&into, &working, &profile, "into"),
                        (&out_of, &profile, &working, "out of"),
                    ] {
                        let want = lcms_move_in(&src, 1, from, to, intent, bpc);
                        let mut got = src.clone();
                        mv.apply(&mut got, 3).unwrap();
                        for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                            assert!(
                                g.to_bits() == w.to_bits() || (g - w).abs() <= 1e-5,
                                "{label} {dir}: sample {k} ({}) lcms2 {w}, analytic {g}",
                                src[k]
                            );
                        }
                    }
                    for depth in [Depth::Eight, Depth::Sixteen] {
                        let want = from_linear_f32(&src, 1, depth, &profile, None, intent, bpc, 4)
                            .unwrap();
                        let got = from_linear_f32(&src, 1, depth, &profile, known, intent, bpc, 4)
                            .unwrap();
                        assert!(want == got, "{label}: egress at {depth:?}");
                    }
                }
            }
            // Every code, at both depths.
            let every8: Vec<u8> = (0..=255u8).collect();
            let want = to_linear_f32(&every8, 1, Depth::Eight, &profile, None, 4).unwrap();
            let got = to_linear_f32(&every8, 1, Depth::Eight, &profile, known, 4).unwrap();
            assert!(
                bits(&want) == bits(&got),
                "grey {}: 8-bit ingest",
                space.name()
            );
            let every16: Vec<u8> = (0..=65535u16).flat_map(|v| v.to_ne_bytes()).collect();
            let want = to_linear_f32(&every16, 1, Depth::Sixteen, &profile, None, 4).unwrap();
            let got = to_linear_f32(&every16, 1, Depth::Sixteen, &profile, known, 4).unwrap();
            assert!(
                bits(&want) == bits(&got),
                "grey {}: 16-bit ingest",
                space.name()
            );
        }
    }

    #[test]
    fn an_eight_bit_step_is_exactly_the_code() {
        let mut specials = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            1e-45,
            -1e-45,
            1e-30,
            1e22,
            -1e22,
            1.0000001e22,
            0.5,
            1.0,
            2.0,
            -1.0,
            0.0031308,
            0.04045,
        ];
        let mut z = 0x0DDB_1A5E_5BAD_5EEDu64;
        for _ in 0..200_000 {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            specials.push(((z >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 1.0);
        }
        let packs = [
            Pack::Lcms,
            Pack::Frame(SignalRange::Full),
            Pack::Frame(SignalRange::Limited),
        ];
        for space in BUILT_IN_RGB.iter().chain([&ColourSpaceRef::GenericGray22]) {
            let Some(transfer) = Transfer::of(space) else {
                panic!("{} is built in", space.name());
            };
            let curve = transfer.reversed();
            for pack in packs {
                let steps = Steps::of(curve, pack);
                let same = |m: f32| {
                    let want = pack.code(curve.eval(m));
                    assert_eq!(steps.code(m), want, "{} {pack:?} at {m:e}", space.name());
                };
                for &t in &steps.up {
                    let b = t.to_bits();
                    for bits in b.saturating_sub(4096)..=b + 4096 {
                        same(f32::from_bits(bits));
                    }
                }
                specials.iter().for_each(|&m| same(m));
                (0..=1.0f32.to_bits())
                    .step_by(1009)
                    .for_each(|bits| same(f32::from_bits(bits)));
            }
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    /// s15.16, as an ICC `para` tag stores a parameter.
    fn s15(v: f64) -> f64 {
        (v * 65536.0).round() / 65536.0
    }

    /// An embedded-style matrix-shaper with Display P3's primaries (D65)
    /// and the given curves, read back from its own bytes as a file's
    /// profile would be.
    fn embedded(curves: [&ToneCurve; 3]) -> Profile {
        embedded_in(curves, None)
    }

    fn embedded_in(curves: [&ToneCurve; 3], version: Option<f64>) -> Profile {
        let xy = |x, y| lcms2::CIExyY { x, y, Y: 1.0 };
        let primaries = lcms2::CIExyYTRIPLE {
            Red: xy(0.680, 0.320),
            Green: xy(0.265, 0.690),
            Blue: xy(0.150, 0.060),
        };
        let mut p = Profile::new_rgb(&xy(0.3127, 0.3290), &primaries, &curves).unwrap();
        if let Some(v) = version {
            p.set_version(v);
        }
        Profile::new_icc(&p.icc().unwrap()).unwrap()
    }

    /// Apple's Display P3 curve: `para` type 3 (lcms2's 4) with the sRGB
    /// parameters rounded to s15.16.
    fn apple_curve() -> ToneCurve {
        ToneCurve::new_parametric(4, &SRGB_PARAMS.map(s15)).unwrap()
    }

    /// A 1 024-entry `curv`: a 1.8 power, tabulated.
    fn tabulated_curve() -> ToneCurve {
        let t: Vec<u16> = (0..1024)
            .map(|i| ((i as f64 / 1023.0).powf(1.8) * 65535.0).round() as u16)
            .collect();
        ToneCurve::new_tabulated(&t)
    }

    /// `n` deterministic pixels of integer codes at `depth`, native-endian.
    fn codes(n: usize, depth: Depth, seed: u64) -> Vec<u8> {
        let mut z = seed;
        let mut next = || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            z
        };
        match depth {
            Depth::Eight => (0..n * 3).map(|_| (next() >> 32) as u8).collect(),
            _ => (0..n * 3)
                .flat_map(|_| ((next() >> 32) as u16).to_ne_bytes())
                .collect(),
        }
    }

    /// Pass 124b (P3): the model's sRGB ingest takes the direct move for an
    /// RGB matrix-shaper at 8 and 16 bits, and its floats are Little CMS's
    /// own bit for bit, at 1 thread and 7.
    #[test]
    fn the_model_ingest_is_little_cms_bit_for_bit() {
        let apple = apple_curve();
        let table = tabulated_curve();
        let profiles = [
            (
                "Display P3",
                profile_for(&ColourSpaceRef::DisplayP3).unwrap(),
            ),
            ("Adobe RGB", profile_for(&ColourSpaceRef::AdobeRgb).unwrap()),
            ("Apple-like P3", embedded([&apple, &apple, &apple])),
            ("tabulated", embedded([&table, &table, &table])),
        ];
        let srgb = Profile::new_srgb();
        for (name, from) in &profiles {
            for depth in [Depth::Eight, Depth::Sixteen] {
                let n = model_ingest_min_pixels(depth) + 4099;
                let src = codes(n, depth, 0x51ed_270b_9e37_79b9);
                let want = to_srgb_f32_lcms(&src, 3, depth, from, &srgb, 4).unwrap();
                let direct = direct_int_to_f32(
                    &src,
                    3,
                    depth,
                    from,
                    &srgb,
                    Some(&ColourSpaceRef::Srgb),
                    4,
                    |b: &[u8]| to_srgb_f32_lcms(b, 3, depth, from, &srgb, 4),
                )
                .unwrap();
                assert!(direct.is_some(), "{name} {depth:?}: the guard refused");
                for threads in [1, 7] {
                    let got = to_srgb_f32(&src, 3, depth, from, threads).unwrap();
                    assert!(bits(&got) == bits(&want), "{name} {depth:?} at {threads}");
                }
            }
        }
    }

    /// [`embedded`] written at an ICC version from the start (2.1 writes a
    /// power as a 1-entry `curv`).
    fn embedded_at(curves: [&ToneCurve; 3], version: f64) -> Profile {
        embedded_in(curves, Some(version))
    }

    fn grey_embedded(curve: &ToneCurve) -> Profile {
        let d65 = lcms2::CIExyY {
            x: 0.3127,
            y: 0.3290,
            Y: 1.0,
        };
        let p = Profile::new_gray(&d65, curve).unwrap();
        Profile::new_icc(&p.icc().unwrap()).unwrap()
    }

    /// Type 4 whose linear toe ends below its power segment, so its reverse
    /// steps *down* at the breakpoint.
    fn steps_down_curve() -> ToneCurve {
        let p = SRGB_PARAMS;
        ToneCurve::new_parametric(4, &[p[0], p[1], p[2], p[3] * 0.97, p[4]].map(s15)).unwrap()
    }

    /// `para` function type 4 (Little CMS's 5), Rec. 709's shape.
    fn type5_curve() -> ToneCurve {
        let params = [
            1.0 / 0.45,
            1.0 / 1.099,
            0.099 / 1.099,
            1.0 / 4.5,
            0.081,
            0.0,
            0.0,
        ];
        ToneCurve::new_parametric(5, &params.map(s15)).unwrap()
    }

    /// The egress profiles P2 takes: (name, profile, channels).
    fn egress_profiles() -> Vec<(&'static str, Profile, u8)> {
        let (apple, down, table, t5) = (
            apple_curve(),
            steps_down_curve(),
            tabulated_curve(),
            type5_curve(),
        );
        let power = ToneCurve::new(2.2);
        let grey = ToneCurve::new_parametric(1, &[s15(2.2)]).unwrap();
        vec![
            ("Apple-like P3", embedded([&apple, &apple, &apple]), 3),
            ("steps down at disc", embedded([&down, &down, &down]), 3),
            ("tabulated", embedded([&table, &table, &table]), 3),
            ("para 4", embedded([&t5, &t5, &t5]), 3),
            ("mixed", embedded([&apple, &table, &t5]), 3),
            (
                "1-entry curv (v2)",
                embedded_at([&power, &power, &power], 2.1),
                3,
            ),
            ("grey para 0", grey_embedded(&grey), 1),
        ]
    }

    /// Pass 124b (P2): each covered curve's coder is Little CMS's reversed
    /// curve and packing at every `f32` within 4 096 of every step and of
    /// the breakpoint, on a scatter and on the specials.
    #[test]
    fn the_eight_bit_coder_is_little_cms_s_curve_at_every_step() {
        let mut specials = vec![
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::MAX,
            f32::MIN,
            1e-45,
            -1e-45,
            1e22,
            -1e22,
            1.0000001e22,
            -1.0000001e22,
            1.0,
            0.04045,
            0.081,
        ];
        let mut z = 0x0DDB_1A5E_5BAD_5EEDu64;
        for _ in 0..200_000 {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            specials.push(((z >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 1.0);
        }
        for (name, profile, channels) in egress_profiles() {
            let icc = profile.icc().unwrap();
            let tags: &[(TagSignature, [u8; 4])] = if channels == 1 {
                &[(TagSignature::GrayTRCTag, *b"kTRC")]
            } else {
                &[
                    (TagSignature::RedTRCTag, *b"rTRC"),
                    (TagSignature::GreenTRCTag, *b"gTRC"),
                    (TagSignature::BlueTRCTag, *b"bTRC"),
                ]
            };
            for &(sig, tag) in tags {
                let Tag::ToneCurve(trc) = profile.read_tag(sig) else {
                    panic!("{name}: no TRC");
                };
                let coder = Coder::of(trc, trc_tag(&icc, tag).as_ref())
                    .unwrap_or_else(|| panic!("{name}: not covered"));
                let inv = trc.reversed();
                let want = |m: f32| pack8(inv.eval(m));
                let mut keys: Vec<i32> = Vec::new();
                if let Coder::Steps { split, lo, hi, .. } = &coder {
                    keys.extend(lo.up.iter().chain(&hi.up).copied());
                    keys.push(*split);
                }
                for k in keys {
                    for d in -4096..=4096 {
                        let m = from_order_key(k.saturating_add(d));
                        assert_eq!(coder.code(m), want(m), "{name} at {m:e}");
                    }
                }
                for &m in &specials {
                    assert_eq!(coder.code(m), want(m), "{name} at {m:e}");
                }
            }
        }
    }

    /// Linear samples for the egress: `n` pixels across `-0.5..2.5`, then
    /// the specials a grade can leave (finite only, as the sanity check
    /// guarantees before every rounding).
    fn egress_samples(n: usize, channels: usize) -> Vec<f32> {
        let mut z = 0x9E37_79B9_7F4A_7C15_u64;
        let mut out: Vec<f32> = (0..n * channels)
            .map(|_| {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                ((z >> 40) as f32 / (1u64 << 24) as f32) * 3.0 - 0.5
            })
            .collect();
        for v in [0.0, -0.0, 1.0, 1e30, -1e30, 1e22, f32::MAX, f32::MIN, 1e-40] {
            out.extend(std::iter::repeat_n(v, channels));
        }
        out
    }

    /// Pass 124b (P2): 8-bit egress into an embedded profile takes the
    /// step points for every covered profile, and its bytes are Little
    /// CMS's own at 1 thread and 7, for both intents a matrix-shaper reads
    /// the same and with black-point compensation on and off.
    #[test]
    fn the_embedded_egress_is_little_cms_bit_for_bit() {
        for (name, to, ch) in egress_profiles() {
            let working = linear_working(ch == 1).unwrap();
            let src = egress_samples(EGRESS_MIN_PIXELS + 3001, ch as usize);
            for intent in [
                RenderingIntent::RelativeColorimetric,
                RenderingIntent::Perceptual,
            ] {
                for bpc in [false, true] {
                    let lcms = |s: &[f32]| {
                        from_linear_f32_lcms(s, ch, Depth::Eight, &to, &working, intent, bpc, 4)
                    };
                    let want = lcms(&src).unwrap();
                    let direct = embedded_egress8(&src, ch, &to, &working, 4, lcms).unwrap();
                    if intent == RenderingIntent::RelativeColorimetric && !bpc {
                        assert!(direct.is_some(), "{name}: the guard refused");
                    }
                    if let Some(d) = direct {
                        assert!(d == want, "{name} {intent:?} bpc {bpc}");
                    }
                    for threads in [1, 7] {
                        let got = from_linear_f32(
                            &src,
                            ch,
                            Depth::Eight,
                            &to,
                            None,
                            intent,
                            bpc,
                            threads,
                        )
                        .unwrap();
                        assert!(got == want, "{name} {intent:?} bpc {bpc} at {threads}");
                    }
                }
            }
        }
    }

    /// Pass 124b (P2): what P2 doesn't cover stays on Little CMS, with
    /// Little CMS's bytes (or its refusal): `para` 1 and 2, a descending
    /// curve, a `B2A0` pipeline, a buffer smaller than the guard, and a
    /// profile whose saved bytes no longer state its curve. That last one is
    /// a v4 `para` curve re-saved at version 2.1: once Little CMS has read
    /// the tag, `icc()` writes it again as a 1-entry `curv`, rounded to
    /// 8.8, while the transform runs the s15.16 curve it read. The
    /// cross-check refuses it.
    #[test]
    fn the_embedded_egress_keeps_little_cms_where_it_must() {
        let p = SRGB_PARAMS.map(s15);
        let para1 = ToneCurve::new_parametric(2, &[p[0], p[1], p[2]]).unwrap();
        let para2 = ToneCurve::new_parametric(3, &[p[0], p[1], p[2], 0.01]).unwrap();
        let descending = ToneCurve::new_parametric(1, &[s15(-2.2)]).unwrap();
        let apple = apple_curve();
        // In memory only: the crate builds no pipeline with stages, and an
        // empty one doesn't save. The tag alone refuses it.
        let mut b2a0 = embedded([&apple, &apple, &apple]);
        let empty = lcms2::Pipeline::new(3, 3).unwrap();
        assert!(b2a0.write_tag(TagSignature::BToA0Tag, Tag::Pipeline(&empty)));
        let power = ToneCurve::new(2.2);
        let mut resaved = embedded([&power, &power, &power]);
        resaved.set_version(2.1);
        let resaved = Profile::new_icc(&resaved.icc().unwrap()).unwrap();
        let working = linear_working(false).unwrap();
        let intent = RenderingIntent::RelativeColorimetric;
        let src = egress_samples(EGRESS_MIN_PIXELS + 10, 3);
        for (name, to) in [
            ("para 1", embedded([&para1, &para1, &para1])),
            ("para 2", embedded([&para2, &para2, &para2])),
            (
                "descending",
                embedded([&descending, &descending, &descending]),
            ),
            ("B2A0", b2a0),
            ("re-saved at v2", resaved),
        ] {
            let lcms = |s: &[f32]| {
                from_linear_f32_lcms(s, 3, Depth::Eight, &to, &working, intent, false, 4)
            };
            // Little CMS first: it reads the tags, as a conversion's plan
            // does before its egress.
            let want = format!("{:?}", lcms(&src));
            let direct = embedded_egress8(&src, 3, &to, &working, 4, lcms);
            assert!(
                matches!(&direct, Ok(None)) || format!("{direct:?}").starts_with("Err"),
                "{name} took the step points"
            );
            let got = from_linear_f32(&src, 3, Depth::Eight, &to, None, intent, false, 4);
            assert!(format!("{got:?}") == want, "{name}");
        }
        let to = embedded([&apple, &apple, &apple]);
        let small = egress_samples(500, 3);
        let got = from_linear_f32(&small, 3, Depth::Eight, &to, None, intent, false, 4).unwrap();
        let want = from_linear_f32_lcms(&small, 3, Depth::Eight, &to, &working, intent, false, 4);
        assert!(got == want.unwrap());
    }

    /// Pass 124b's measurement (ignored; run alone, pinned, at 8 threads):
    /// Little CMS against the guarded analytic move at a range of buffer
    /// sizes, with the guard's own cost, for P3 (8- and 16-bit RGB into the
    /// model's sRGB) and P2 (8-bit egress into an Apple-like P3). The
    /// crossover is where "below this, straight to Little CMS" belongs.
    #[test]
    #[ignore]
    fn the_guards_cost_and_the_crossover() {
        use std::time::Instant;
        let median = |f: &mut dyn FnMut()| {
            f();
            let mut t: Vec<f64> = (0..7)
                .map(|_| {
                    let s = Instant::now();
                    f();
                    s.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            t.sort_by(f64::total_cmp);
            t[3]
        };
        let threads = 8;
        let sizes = [
            16_384usize,
            65_536,
            131_072,
            262_144,
            524_288,
            1 << 20,
            4 << 20,
        ];
        let apple = apple_curve();
        let p3 = embedded([&apple, &apple, &apple]);
        let srgb = Profile::new_srgb();
        for depth in [Depth::Eight, Depth::Sixteen] {
            for &n in &sizes {
                let src = codes(n, depth, 11);
                let lcms = median(&mut || {
                    to_srgb_f32_lcms(&src, 3, depth, &p3, &srgb, threads).unwrap();
                });
                let analytic = median(&mut || {
                    let r = direct_int_to_f32(
                        &src,
                        3,
                        depth,
                        &p3,
                        &srgb,
                        Some(&ColourSpaceRef::Srgb),
                        threads,
                        |b: &[u8]| to_srgb_f32_lcms(b, 3, depth, &p3, &srgb, threads),
                    )
                    .unwrap();
                    assert!(r.is_some());
                });
                println!("P3 {depth:?} {n:>8} px: lcms2 {lcms:8.2} ms, guarded {analytic:8.2} ms");
            }
        }
        let working = linear_working(false).unwrap();
        let intent = RenderingIntent::RelativeColorimetric;
        let lcms_of = |s: &[f32]| {
            from_linear_f32_lcms(s, 3, Depth::Eight, &p3, &working, intent, false, threads)
        };
        let probe = egress_probe(3);
        let guard = median(&mut || {
            lcms_of(&probe).unwrap();
        });
        println!("P2 guard (b)'s Little CMS run alone: {guard:.2} ms");
        for &n in &sizes {
            let src = egress_samples(n, 3);
            let lcms = median(&mut || {
                lcms_of(&src).unwrap();
            });
            let analytic = median(&mut || {
                let r = embedded_egress8(&src, 3, &p3, &working, threads, lcms_of).unwrap();
                assert!(r.is_some());
            });
            println!("P2 {n:>8} px: lcms2 {lcms:8.2} ms, guarded {analytic:8.2} ms");
        }
    }

    /// Pass 124b (P2): the TRC reader reads what Little CMS reads, and on
    /// malformed bytes answers `None`, never a panic: every truncation,
    /// a huge tag count, a tag past the end, overlapping tags, a `para`
    /// whose function type wants more bytes than it has, an unknown type.
    #[test]
    fn the_trc_reader_never_panics_on_malformed_bytes() {
        let apple = apple_curve();
        let icc = embedded([&apple, &apple, &apple]).icc().unwrap();
        let Some(TrcTag::Parametric { kind: 4, params }) = trc_tag(&icc, *b"rTRC") else {
            panic!("the Apple-like curve reads as para 3");
        };
        assert_eq!(params, SRGB_PARAMS.map(s15).to_vec());
        let entry = |icc: &[u8], name: &[u8; 4]| -> usize {
            let n = u32::from_be_bytes(icc[128..132].try_into().unwrap()) as usize;
            (0..n)
                .map(|i| 132 + 12 * i)
                .find(|&at| &icc[at..at + 4] == name)
                .unwrap()
        };
        let set = |icc: &mut Vec<u8>, at: usize, v: u32| {
            icc[at..at + 4].copy_from_slice(&v.to_be_bytes())
        };
        // Every truncation.
        for len in 0..icc.len() {
            let _ = trc_tag(&icc[..len], *b"rTRC");
        }
        // A huge tag count.
        let mut huge = icc.clone();
        set(&mut huge, 128, u32::MAX);
        assert_eq!(trc_tag(&huge, *b"rTRC"), None);
        // A tag past the end, and one whose end overflows.
        let r = entry(&icc, b"rTRC");
        let mut past = icc.clone();
        set(&mut past, r + 4, icc.len() as u32 - 4);
        assert_eq!(trc_tag(&past, *b"rTRC"), None);
        let mut wrap = icc.clone();
        set(&mut wrap, r + 4, u32::MAX - 2);
        set(&mut wrap, r + 8, u32::MAX);
        assert_eq!(trc_tag(&wrap, *b"rTRC"), None);
        // Overlapping tags: rTRC two bytes into gTRC's data.
        let g = entry(&icc, b"gTRC");
        let mut overlap = icc.clone();
        let g_at = u32::from_be_bytes(icc[g + 4..g + 8].try_into().unwrap());
        set(&mut overlap, r + 4, g_at + 2);
        let _ = trc_tag(&overlap, *b"rTRC");
        // A `para` claiming function type 4 (seven parameters) in the
        // bytes of type 3 (five), and an unknown function type.
        let at = u32::from_be_bytes(icc[r + 4..r + 8].try_into().unwrap()) as usize;
        let mut wrong = icc.clone();
        wrong[at + 8..at + 10].copy_from_slice(&4u16.to_be_bytes());
        set(&mut wrong, r + 8, 12 + 4 * 5);
        assert_eq!(trc_tag(&wrong, *b"rTRC"), None);
        let mut unknown = icc.clone();
        unknown[at + 8..at + 10].copy_from_slice(&9u16.to_be_bytes());
        assert_eq!(trc_tag(&unknown, *b"rTRC"), None);
        // A tag that isn't a curve.
        assert_eq!(trc_tag(&icc, *b"wtpt"), None);
        assert_eq!(trc_tag(&icc, *b"none"), None);
    }

    /// Pass 124b (P3): what stays on Little CMS gives Little CMS's floats
    /// and refusals: grey (one channel in, three out), a buffer smaller than
    /// the guard, a ragged buffer.
    #[test]
    fn the_model_ingest_keeps_little_cms_where_it_must() {
        let srgb = Profile::new_srgb();
        let p3 = profile_for(&ColourSpaceRef::DisplayP3).unwrap();
        let small = codes(1000, Depth::Eight, 7);
        assert_eq!(
            bits(&to_srgb_f32(&small, 3, Depth::Eight, &p3, 3).unwrap()),
            bits(&to_srgb_f32_lcms(&small, 3, Depth::Eight, &p3, &srgb, 3).unwrap())
        );
        let grey = profile_for(&ColourSpaceRef::GenericGray22).unwrap();
        let g: Vec<u8> = (0..=255u8).cycle().take(300_000).collect();
        assert_eq!(
            bits(&to_srgb_f32(&g, 1, Depth::Eight, &grey, 3).unwrap()),
            bits(&to_srgb_f32_lcms(&g, 1, Depth::Eight, &grey, &srgb, 3).unwrap())
        );
        let mut ragged = codes(model_ingest_min_pixels(Depth::Eight) + 10, Depth::Eight, 9);
        ragged.pop();
        let a = to_srgb_f32(&ragged, 3, Depth::Eight, &p3, 3).unwrap_err();
        let b = to_srgb_f32_lcms(&ragged, 3, Depth::Eight, &p3, &srgb, 3).unwrap_err();
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }

    #[test]
    fn what_leaves_zero_to_one_is_what_little_cms_gives() {
        // Not a clip to 0..=1: the parametric curves are unbounded above, the
        // pure gammas zero a negative, the sRGB toe carries one through.
        let enc = |space: ColourSpaceRef, v: f32| {
            let profile = profile_for(&space).unwrap();
            let mv = SpaceMove::into_space(
                Some(&space),
                &profile,
                3,
                RenderingIntent::RelativeColorimetric,
                false,
            )
            .unwrap();
            let mut px = [v, v, v];
            mv.apply(&mut px, 1).unwrap();
            px[0]
        };
        assert!(enc(ColourSpaceRef::Srgb, 2.0) > 1.2);
        assert!(enc(ColourSpaceRef::Rec2020, 2.0) > 1.2);
        assert!(enc(ColourSpaceRef::Srgb, -0.01) < -0.1);
        assert_eq!(enc(ColourSpaceRef::AdobeRgb, -0.01), 0.0);
        assert_eq!(enc(ColourSpaceRef::Rec2020, -0.01), 0.0);
        assert!(enc(ColourSpaceRef::LinearSrgb, -0.01) < 0.0);
    }

    #[test]
    fn a_threaded_move_gives_one_threads_bytes() {
        let srgb = profile_for(&ColourSpaceRef::Srgb).unwrap();
        // Runs of repeated pixels exercise exactly what the cache memoises.
        let mut z = 0x9E37_79B9_7F4A_7C15u64;
        let mut src16 = Vec::new();
        for i in 0..40_000u32 {
            z = z
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let px = [(z >> 16) as u16, (z >> 32) as u16, (z >> 48) as u16];
            for _ in 0..(1 + i % 3) {
                for v in px {
                    src16.extend_from_slice(&v.to_ne_bytes());
                }
            }
        }
        // Through lcms2 and analytically.
        for known in [None, Some(&ColourSpaceRef::Srgb)] {
            let lin1 = to_linear_f32(&src16, 3, Depth::Sixteen, &srgb, known, 1).unwrap();
            let lin7 = to_linear_f32(&src16, 3, Depth::Sixteen, &srgb, known, 7).unwrap();
            assert!(lin1 == lin7);
            let intent = RenderingIntent::RelativeColorimetric;
            let out1 =
                from_linear_f32(&lin1, 3, Depth::Eight, &srgb, known, intent, false, 1).unwrap();
            let out7 =
                from_linear_f32(&lin1, 3, Depth::Eight, &srgb, known, intent, false, 7).unwrap();
            assert!(out1 == out7);
        }
    }

    /// Item 79: a profile describes the pixels when its data colour space is
    /// theirs and its class is a source's; the mismatch is said in words,
    /// with the profile's own name.
    #[test]
    fn an_embedded_profile_must_describe_the_pixels_colour_model() {
        let srgb = Profile::new_srgb().icc().unwrap();
        let grey = Profile::new_gray(&D65, &ToneCurve::new(2.2))
            .unwrap()
            .icc()
            .unwrap();
        assert_eq!(embedded_mismatch(&srgb, 3), None);
        assert_eq!(embedded_mismatch(&grey, 1), None);
        let m = embedded_mismatch(&srgb, 1).unwrap();
        assert!(
            m.contains("describes RGB data, and the pixels are grey"),
            "{m}"
        );
        let m = embedded_mismatch(&grey, 3).unwrap();
        assert!(
            m.contains("describes Gray data, and the pixels are RGB"),
            "{m}"
        );

        // The working space's own profile describes a grey frame too.
        let linear = pixlrgb_icc(true).unwrap();
        assert_eq!(embedded_mismatch(&linear, 1), None);
        assert_eq!(embedded_mismatch(&linear, 3), None);

        // CMYK: the header's data colour space is what's judged.
        let mut cmyk = grey.clone();
        cmyk[16..20].copy_from_slice(b"CMYK");
        let m = embedded_mismatch(&cmyk, 3).unwrap();
        assert!(
            m.contains("describes CMYK data, and the pixels are RGB"),
            "{m}"
        );

        // A device link and an abstract profile describe no pixels, even
        // with the pixels' colour space.
        let p = Profile::new_srgb();
        let t = Transform::<[u8; 3], [u8; 3]>::new(
            &p,
            PixelFormat::RGB_8,
            &p,
            PixelFormat::RGB_8,
            Intent::Perceptual,
        )
        .unwrap();
        let link = Profile::new_device_link(&t, 4.3, Flags::default())
            .unwrap()
            .icc()
            .unwrap();
        let m = embedded_mismatch(&link, 3).unwrap();
        assert!(
            m.contains("is a device-link profile, which describes no pixels"),
            "{m}"
        );
        let lab = Profile::new_lab4_context(GlobalContext::new(), &D65)
            .unwrap()
            .icc()
            .unwrap();
        let m = embedded_mismatch(&lab, 3).unwrap();
        assert!(m.contains("is an abstract profile"), "{m}");

        // Bytes Little CMS can't parse aren't judged here.
        assert_eq!(embedded_mismatch(b"not a profile", 3), None);

        // The backstop names the mismatch instead of Little CMS's refusal.
        let resolved = Resolved {
            icc: Some(grey),
            cicp: None,
            space: None,
            source: crate::color::ColourSource::IccProfile,
        };
        let e = source_profile(&resolved, false).unwrap_err();
        assert!(
            matches!(&e, PixlError::Colour { operation, detail }
                if operation == "embedded ICC profile" && detail.contains("Gray data")),
            "{e:?}"
        );
    }

    #[test]
    fn a_round_trip_into_a_grade_space_and_back_is_near_lossless() {
        let space = ColourSpaceRef::DisplayP3;
        let p3 = profile_for(&space).unwrap();
        let lin: Vec<f32> = (0..=255u32)
            .flat_map(|i| {
                let v = i as f32 / 255.0;
                [v * 0.9, v * 0.4, 0.8 - v * 0.7]
            })
            .collect();
        let intent = RenderingIntent::RelativeColorimetric;
        let mut there = lin.clone();
        SpaceMove::into_space(Some(&space), &p3, 3, intent, false)
            .unwrap()
            .apply(&mut there, 1)
            .unwrap();
        SpaceMove::out_of_space(Some(&space), &p3, 3, intent, false)
            .unwrap()
            .apply(&mut there, 1)
            .unwrap();
        for (a, b) in lin.iter().zip(&there) {
            assert!((a - b).abs() < 2e-3, "linear {a} came back as {b}");
        }
    }

    /// Only a profile PIXL built from the named space is computed as that
    /// space: an ICC one, an unnamed one and a mislabelled one keep Little CMS.
    #[test]
    fn an_icc_profile_and_a_mislabelled_profile_keep_little_cms() {
        let icc = icc_bytes(&profile_for(&ColourSpaceRef::DisplayP3).unwrap()).unwrap();
        let icc = ColourSpaceRef::Icc(icc);
        let p3 = profile_for(&icc).unwrap();
        let adobe = profile_for(&ColourSpaceRef::AdobeRgb).unwrap();
        for (name, known, profile) in [
            ("an ICC profile", Some(&icc), &p3),
            ("no name", None, &p3),
            (
                "Adobe RGB said to be sRGB",
                Some(&ColourSpaceRef::Srgb),
                &adobe,
            ),
        ] {
            let mv = SpaceMove::into_space(known, profile, 3, RenderingIntent::Perceptual, false)
                .unwrap();
            assert!(!mv.is_analytic(), "{name}");
        }
        let grey = profile_for(&ColourSpaceRef::GenericGray22).unwrap();
        let mv = SpaceMove::out_of_space(
            Some(&ColourSpaceRef::Srgb),
            &grey,
            1,
            RenderingIntent::RelativeColorimetric,
            false,
        )
        .unwrap();
        assert!(!mv.is_analytic(), "grey said to be sRGB");
    }
}
