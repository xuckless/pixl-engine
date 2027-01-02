//! The colour model.
//!
//! PIXL treats colour as data, not decoration. A buffer is only meaningful
//! alongside the space its samples live in, so every decoder resolves one and
//! every encoder writes one. The caller states what it wants via [`ColourPolicy`];
//! nothing here guesses.
//!
//! Two independent ways of naming a colour space show up in real files:
//!
//! * an **ICC profile** — a blob describing primaries, transfer and rendering;
//! * **CICP code points** — three small integers from ITU-T H.273, carried in
//!   HEIF `nclx` boxes, PNG `cICP` chunks and AVIF. Phone HEICs very often have
//!   these and *no* ICC at all.
//!
//! Both are first class. [`Meta`](crate::metadata::Meta) carries either or both.

pub mod apply;
pub mod camera_log;
pub mod cms;
pub mod denoise;
pub mod detail;
pub mod dither;
pub mod effects;
pub mod glow;
pub mod grade;
pub mod grade_run;
pub mod hdr;
pub(crate) mod laplacian;
pub(crate) mod log;
pub mod lut;
pub mod mask;
pub mod mask_raster;
pub mod mask_run;
pub(crate) mod mask_snap;
pub mod mask_stroke;
pub mod master;
pub mod overlay;
pub mod perceptual;
pub mod pixlrgb;
pub mod smoothing;
pub mod white_balance;

use crate::error::PixlError;

/// Colour signalling as ITU-T H.273 code points — the contents of a HEIF `nclx`
/// box or a PNG `cICP` chunk.
///
/// These are deliberately raw `u8`s rather than enums: the registry grows, and an
/// unknown code point must survive a round trip rather than being flattened to
/// "unknown" on the way through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Cicp {
    /// H.273 Table 2 — colour primaries. 1 = BT.709/sRGB, 9 = BT.2020, 12 = Display P3.
    pub primaries: u8,
    /// H.273 Table 3 — transfer characteristics. 8 = linear, 13 = sRGB, 16 = PQ, 18 = HLG.
    pub transfer: u8,
    /// H.273 Table 4 — matrix coefficients. 0 = identity (RGB), 1 = BT.709,
    /// 6 = BT.601, 9 = BT.2020.
    ///
    /// Every space PIXL names says 0, because that is what a container storing
    /// *RGB* samples must say: the PNG sink writes it into `cICP` verbatim and
    /// the JXL colour encoding has no matrix field at all. The HEIF family is
    /// the one sink whose codec sees YCbCr, and it does **not** read this
    /// field — it states the matrix the caller named (`encode.matrix`, a
    /// `YCbCrMatrix`), which is the one libheif converts with. Do not
    /// "correct" that back; see `src/encode/heif.rs`.
    pub matrix: u8,
    /// Full-range (PC) rather than narrow-range (TV) samples.
    pub full_range: bool,
}

/// What a signal's transfer is: SDR (every transfer an ICC profile can
/// describe), PQ (SMPTE ST 2084) or HLG (ARIB STD-B67), as `probe` reads
/// it from the file's CICP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum SignalTransfer {
    /// Every transfer that is neither PQ nor HLG.
    Sdr,
    /// SMPTE ST 2084, code 16: absolute luminance up to 10 000 cd/m².
    Pq,
    /// ARIB STD-B67, code 18: display-relative.
    Hlg,
}

impl SignalTransfer {
    /// PQ or HLG.
    pub fn is_hdr(self) -> bool {
        match self {
            SignalTransfer::Sdr => false,
            SignalTransfer::Pq | SignalTransfer::Hlg => true,
        }
    }
}

impl Cicp {
    /// BT.709 primaries with the sRGB transfer, RGB, full range.
    pub const SRGB: Cicp = Cicp {
        primaries: 1,
        transfer: 13,
        matrix: 0,
        full_range: true,
    };

    /// Display P3 primaries with the sRGB transfer, RGB, full range.
    pub const DISPLAY_P3: Cicp = Cicp {
        primaries: 12,
        transfer: 13,
        matrix: 0,
        full_range: true,
    };

    /// PQ (ST 2084) and HLG are the two HDR transfers in the wild. Everything
    /// else in the registry is SDR.
    pub fn is_hdr(self) -> bool {
        matches!(self.transfer, 16 | 18)
    }

    /// The transfer's class: PQ (16), HLG (18) or SDR (every other code).
    pub fn signal_transfer(self) -> SignalTransfer {
        match self.transfer {
            16 => SignalTransfer::Pq,
            18 => SignalTransfer::Hlg,
            _ => SignalTransfer::Sdr,
        }
    }

    /// A name for the transfer function, for error messages a human has to act on.
    pub fn transfer_name(self) -> &'static str {
        match self.transfer {
            1 => "BT.709",
            4 => "gamma 2.2",
            5 => "gamma 2.8",
            6 => "BT.601",
            8 => "linear",
            13 => "sRGB",
            16 => "PQ (SMPTE ST 2084)",
            18 => "HLG (ARIB STD-B67)",
            _ => "unknown transfer",
        }
    }

    /// A name for the primaries, for messages and reports.
    pub fn primaries_name(self) -> &'static str {
        match self.primaries {
            1 => "BT.709 / sRGB",
            5 => "BT.601 625-line",
            6 => "BT.601 525-line",
            9 => "BT.2020",
            11 => "DCI-P3",
            12 => "Display P3",
            _ => "unknown primaries",
        }
    }
}

/// A colour space the caller can name. `Icc` carries an arbitrary profile so a
/// caller is never limited to the built-in list.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ColourSpaceRef {
    /// sRGB (IEC 61966-2-1): BT.709 primaries, sRGB transfer, D65.
    Srgb,
    /// sRGB primaries with a linear transfer. The right target when the output
    /// feeds further computation rather than a display.
    LinearSrgb,
    /// Display P3: DCI-P3 primaries, sRGB transfer, D65. What Apple devices shoot.
    DisplayP3,
    /// Adobe RGB (1998): wide green primary, gamma 563/256.
    AdobeRgb,
    /// BT.2020 primaries with a BT.1886 (gamma 2.4) transfer. SDR Rec.2020 —
    /// this is *not* an HDR space; PQ and HLG are a separate matter.
    Rec2020,
    /// HD video: BT.709 primaries with a BT.1886 (gamma 2.4) transfer, D65.
    Rec709,
    /// PixlRGB ([`pixlrgb`]), PIXL's own space, in its integer form: primaries
    /// around every visible colour, D65, a pure 2.2 power curve, SDR (0 to
    /// white). Described by PIXL's ICC profile (`docs/pixlrgb/PixlRGB.icc`),
    /// since no CICP code names it. PIXL writes it at 10 bits or more: a
    /// conversion into it at 8 bits is refused by `pixel.depth`.
    PixlRgb,
    /// PixlRGB with a linear transfer: the working space itself, described
    /// by `docs/pixlrgb/PixlRGB-linear.icc`. A move between it and the
    /// working space is the identity, bit for bit.
    LinearPixlRgb,
    /// Rec.2100 with the PQ transfer (SMPTE ST 2084): BT.2020 primaries,
    /// absolute luminance up to 10 000 cd/m². No ICC profile describes it, so
    /// it is never a `ConvertTo` target: an SDR source reaches it through
    /// `ColourPolicy::Expand`, an HDR source through `Preserve`, `Assign` or
    /// `ToneMap`, and a grade stage in it works on PQ-encoded values.
    Rec2100Pq,
    /// Rec.2100 with the HLG transfer (ARIB STD-B67): BT.2020 primaries,
    /// display-relative, its OOTF evaluated for a stated nominal peak. Same
    /// rules as `Rec2100Pq`.
    Rec2100Hlg,
    /// Single-channel grey, gamma 2.2, D65.
    GenericGray22,
    /// An explicit ICC profile supplied by the caller.
    Icc(Vec<u8>),
    /// Display P3's primaries with a linear transfer, D65 (Pass 96): what
    /// macOS calls extended linear Display P3 when its values pass 1. The
    /// master's float output for a canvas or EDR
    /// ([`MasterFloat::ExtendedLinearDisplayP3`](master::MasterFloat)) is
    /// in it, `1.0` = SDR white. CICP 12/8.
    LinearDisplayP3,
    /// ACEScct (E73): ACES AP1 primaries at the ACES white (entered from the
    /// working space's D65 through Bradford) under the ACEScct log curve of
    /// S-2016-001, its linear toe below 0.0078125. 18% grey encodes at
    /// 0.4135884, white at 0.5547945, 0 at 0.0729055. A **grading space
    /// only** (`src/color/log.rs` states the maths): a grade stage, a
    /// blend, a mask's keying space and a stated colour take it; no file
    /// is written in it, so every colour policy and `sdr.to` refuse it.
    AcesCct,
    /// DaVinci Intermediate (E73): DaVinci Wide Gamut primaries, D65, under
    /// Blackmagic's DaVinci Intermediate log curve with its linear toe. 18%
    /// grey encodes at 0.336043, white at 0.513837. A grading space only, as
    /// `AcesCct`.
    DavinciIntermediate,
    /// PIXL's own log (E73): PixlRGB's primaries (the working space's, so no
    /// matrix) under the models' log curve, `ModelEncoding::Log { gain: 64,
    /// peak: 8 }`, unclamped past the peak: 18% grey at 0.405, white at
    /// 0.669, 8× white at 1. A grading space only, as `AcesCct`.
    PixlLog,
    /// A camera's log curve in its own primaries
    /// ([`camera_log`](camera_log)): what footage is recorded in. A grading
    /// space as `AcesCct`, and also the colour of a source
    /// (`PixelColour::Space`, `SourceColour::Stated`) and the signal of an
    /// `EncodeFrame` (`OutputSignal::Camera`). No ICC profile or code point
    /// says it, so no file is written in it.
    Camera(camera_log::CameraLog),
}

impl ColourSpaceRef {
    /// The space's name as reports and errors print it.
    pub fn name(&self) -> &'static str {
        match self {
            ColourSpaceRef::Srgb => "sRGB",
            ColourSpaceRef::LinearSrgb => "linear sRGB",
            ColourSpaceRef::DisplayP3 => "Display P3",
            ColourSpaceRef::AdobeRgb => "Adobe RGB (1998)",
            ColourSpaceRef::Rec2020 => "Rec.2020",
            ColourSpaceRef::Rec709 => "Rec.709",
            ColourSpaceRef::PixlRgb => "PixlRGB",
            ColourSpaceRef::LinearPixlRgb => pixlrgb::LINEAR_NAME,
            ColourSpaceRef::Rec2100Pq => "Rec.2100 PQ",
            ColourSpaceRef::Rec2100Hlg => "Rec.2100 HLG",
            ColourSpaceRef::GenericGray22 => "grey gamma 2.2",
            ColourSpaceRef::Icc(_) => "caller-supplied ICC profile",
            ColourSpaceRef::LinearDisplayP3 => "linear Display P3",
            ColourSpaceRef::AcesCct => "ACEScct",
            ColourSpaceRef::DavinciIntermediate => "DaVinci Intermediate",
            ColourSpaceRef::PixlLog => "PixlLog",
            ColourSpaceRef::Camera(camera) => camera.name(),
        }
    }

    /// The CICP code points equivalent to this space, where one exists. Used to
    /// tag formats that signal colour numerically rather than with a profile.
    pub fn cicp(&self) -> Option<Cicp> {
        let (primaries, transfer) = match self {
            ColourSpaceRef::Srgb => (1, 13),
            ColourSpaceRef::LinearSrgb => (1, 8),
            ColourSpaceRef::DisplayP3 => (12, 13),
            ColourSpaceRef::LinearDisplayP3 => (12, 8),
            ColourSpaceRef::Rec2020 => (9, 1),
            ColourSpaceRef::Rec709 => (1, 1),
            ColourSpaceRef::Rec2100Pq => (9, 16),
            ColourSpaceRef::Rec2100Hlg => (9, 18),
            // Adobe RGB's 563/256 gamma has no H.273 code point, PixlRGB's
            // primaries have none, and grey has no primaries. Saying so beats
            // inventing an approximation.
            ColourSpaceRef::AdobeRgb
            | ColourSpaceRef::PixlRgb
            | ColourSpaceRef::LinearPixlRgb
            | ColourSpaceRef::GenericGray22
            | ColourSpaceRef::Icc(_)
            | ColourSpaceRef::AcesCct
            | ColourSpaceRef::DavinciIntermediate
            | ColourSpaceRef::PixlLog
            | ColourSpaceRef::Camera(_) => return None,
        };
        Some(Cicp {
            primaries,
            transfer,
            matrix: 0,
            full_range: true,
        })
    }

    /// Whether this space describes single-channel data.
    pub fn is_grey(&self) -> bool {
        matches!(self, ColourSpaceRef::GenericGray22)
    }

    /// Whether this space carries a PQ or HLG transfer — the spaces no ICC
    /// profile can describe and no `ConvertTo` can reach.
    pub fn is_hdr(&self) -> bool {
        matches!(self, ColourSpaceRef::Rec2100Pq | ColourSpaceRef::Rec2100Hlg)
    }

    /// Whether this is a log grading space (`AcesCct`,
    /// `DavinciIntermediate`, `PixlLog`, a camera's): entered and left
    /// analytically, never a file's space.
    pub fn is_log(&self) -> bool {
        log::LogCurve::of(self).is_some()
    }

    /// Whether this space can hold a picture with this many colour
    /// channels (`grey`: one). A log space holds either: a grey picture's
    /// one linear value goes through the curve alone, as a neutral does
    /// through the matrix. Every other space holds only its own count.
    pub(crate) fn holds_channels(&self, grey: bool) -> bool {
        self.is_log() || self.is_grey() == grey
    }

    /// The H.273 transfer code of an HDR space (16 for PQ, 18 for HLG).
    pub(crate) fn hdr_transfer(&self) -> Option<u8> {
        match self {
            ColourSpaceRef::Rec2100Pq => Some(16),
            ColourSpaceRef::Rec2100Hlg => Some(18),
            _ => None,
        }
    }
}

/// ICC rendering intent. Only meaningful for [`ColourPolicy::ConvertTo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum RenderingIntent {
    /// Compresses out-of-gamut colour smoothly. The usual choice for photographs.
    Perceptual,
    /// Clips out-of-gamut colour, leaves in-gamut colour untouched. The usual
    /// choice when exactness of in-gamut colour matters more than gradients.
    RelativeColorimetric,
    /// The ICC saturation intent: keeps colours vivid over exact.
    Saturation,
    /// Relative colorimetric without white-point adaptation. For proofing.
    AbsoluteColorimetric,
}

/// How highlights roll off when an HDR source is brought down to SDR. Named by
/// the caller: this is a look, and the engine has no opinion on looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ToneMapOperator {
    /// ITU-R BT.2390 EETF: a Hermite knee in the PQ domain between the source
    /// and target peaks. The broadcast reference; faithful in the midtones.
    Bt2390,
    /// The Uncharted 2 filmic curve, normalised to the source peak. A gentle
    /// shoulder that suits photographs.
    Hable,
    /// Extended Reinhard, `x(1 + x/W²)/(1 + x)`, with white at the source peak.
    Reinhard,
    /// Scale by target/source peak and clip. A null operator, for comparison
    /// and for sources that already fit.
    Clip,
}

/// What a tone-mapping operator's curve is applied to. Named by the caller,
/// beside the operator: like the curve, it decides what bright colours turn
/// into, and the engine has no opinion on looks. A one-channel picture has
/// one sample, so every mode is the same there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ToneMapMode {
    /// Each channel through the curve on its own, the classic way: a bright
    /// saturated colour's brightest channel rolls off first, so it
    /// desaturates toward white and its hue moves (an orange flame turns
    /// yellow). Negative channels go to black.
    PerChannel,
    /// The pixel's brightest channel through the curve, and every channel
    /// scaled by the same factor `curve(m) / m`: hue and saturation are
    /// kept, and no channel ends above the target's white. A pixel with no
    /// channel above zero is scaled as `Clip` would scale it.
    MaxRgb,
    /// The pixel's luminance `Y` (Rec.2020's weights: every operator runs on
    /// Rec.2020's channels, moved there from the working space) through the
    /// curve, and every channel
    /// scaled by `curve(Y) / Y`: hue, saturation and the picture's tonal
    /// relationships are kept. A saturated colour can then land above the
    /// target's white in a channel, and `gamut` decides what happens to it
    /// (`Clip` clips that channel, `Compress` desaturates toward the
    /// luminance). A pixel with no luminance above zero is scaled as `Clip`
    /// would scale it.
    Luminance,
}

/// How an SDR source is placed into an HDR container. Named by the caller:
/// inventing highlights is a look, and the engine has no opinion on looks.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ExpandOperator {
    /// Linear placement: every linear value is multiplied by
    /// `sdr_white_nits`, so SDR white lands at that luminance and nothing
    /// above it is invented. 203 cd/m² is BT.2408's graphics white, 100 a
    /// reference SDR display. The honest default for graphics and photographs.
    Linear {
        /// The luminance SDR white lands at, in cd/m²; positive and finite,
        /// else refused by `colour.operator.sdr_white_nits`.
        sdr_white_nits: f32,
    },
    /// Report ITU-R BT.2446-1 § 4.2, conversion Method A, exactly as its
    /// Table 4 states it: the SDR signal (a reference 100 cd/m² display,
    /// BT.2020 colorimetry, BT.1886 gamma 2.4) is taken to `Y'C'bC'r`, the
    /// luma is expanded as `Y'_HDR = (255 Y')^E` with the piecewise quadratic
    /// exponent `E` of the report (threshold 70), the chroma is scaled by
    /// `1.075 Y'_HDR / Y'`, and the result is decoded through gamma 2.4 into
    /// absolute nits with `L_max` = 1000 cd/m². SDR white therefore lands at
    /// 1000 cd/m² and mid-grey near 340; `peak_nits` limits above it.
    ///
    /// It takes display-referred values: its input is clipped to `0..=1`
    /// (SDR white) before the expansion, so a highlight a grade pushed above
    /// white is lost here. `Linear` is the operator for editing into headroom.
    Bt2446A,
}

/// What happens to luminance above the peak when PQ/HLG pixels leave the
/// working space. Named, no default: a hard clip and a roll-off are both
/// looks, and which one a highlight gets is the caller's call.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum HdrLimit {
    /// `v ← clamp(v, 0, peak)` per channel, in nits. Everything above the
    /// peak lands on it.
    Clip,
    /// ITU-R BT.2390's EETF knee, with the knee and the source maximum named
    /// rather than derived. Per channel, in nits, with PQ's inverse EOTF as
    /// the perceptual domain and everything normalised by
    /// `S = PQ⁻¹(source_max_nits)`:
    ///
    /// ```text
    /// E = PQ⁻¹(v)/S   KS = PQ⁻¹(knee_nits)/S   M = PQ⁻¹(peak)/S
    /// v ≤ knee_nits        → v (untouched; a negative → 0 as for Clip)
    /// v ≥ source_max_nits  → peak, exactly
    /// otherwise            t = (E − KS)/(1 − KS)
    ///   E′ = (2t³ − 3t² + 1)·KS + (t³ − 2t² + t)·(1 − KS) + (−2t³ + 3t²)·M
    ///   v′ = min(PQ(E′·S), peak)
    /// ```
    ///
    /// The Hermite leaves the knee with slope 1 and reaches the peak with
    /// slope 0, so the curve is continuous, and it is monotone exactly when
    /// `KS ≤ 1.5·M − 0.5` — which is the knee BT.2390 itself picks, so the
    /// Recommendation's own curve is this with the largest knee allowed. A
    /// lower knee starts the roll-off earlier and bends more gently. Needs
    /// `0 < knee_nits < peak < source_max_nits ≤ 10 000`; everything above
    /// `source_max_nits` is clipped at the peak.
    Rolloff {
        /// Where the roll-off starts, in cd/m²: above 0, below the peak.
        knee_nits: f32,
        /// The source luminance that lands on the peak, in cd/m²: above the peak,
        /// at most 10 000.
        source_max_nits: f32,
    },
}

impl HdrLimit {
    /// The limit's numbers against the peak it limits to; `prefix` is the
    /// field the limit sits in (`hdr.limit`, `colour.limit`).
    pub(crate) fn check(&self, prefix: &str, peak_nits: f32) -> Result<(), PixlError> {
        let HdrLimit::Rolloff {
            knee_nits,
            source_max_nits,
        } = *self
        else {
            return Ok(());
        };
        let pq_max = crate::color::hdr::PQ_PEAK_NITS;
        if !(source_max_nits > peak_nits && source_max_nits <= pq_max) {
            return Err(PixlError::invalid(
                &format!("{prefix}.source_max_nits"),
                format!(
                    "must lie above the peak ({peak_nits} cd/m²) and at most {pq_max}, got {source_max_nits} — at or below the peak there is nothing to roll off; use HdrLimit::Clip"
                ),
            ));
        }
        let largest = crate::color::hdr::largest_rolloff_knee(peak_nits, source_max_nits);
        if largest <= 0.0 {
            return Err(PixlError::invalid(
                &format!("{prefix}.source_max_nits"),
                format!(
                    "a peak of {peak_nits} cd/m² is too far below {source_max_nits} cd/m² for a monotone roll-off (it needs PQ⁻¹(peak) > PQ⁻¹(source max) / 3) — lower source_max_nits"
                ),
            ));
        }
        if !(knee_nits > 0.0 && knee_nits < peak_nits && knee_nits <= largest) {
            return Err(PixlError::invalid(
                &format!("{prefix}.knee_nits"),
                format!(
                    "must be a positive luminance below the peak and at most {largest:.3} cd/m² — the knee BT.2390 derives for a peak of {peak_nits} and a source max of {source_max_nits}, above which the curve would overshoot — got {knee_nits}"
                ),
            ));
        }
        Ok(())
    }
}

/// How PQ/HLG pixels enter and leave the linear working space when they are
/// worked on *as HDR*: a grade, a linear resample, a rotation or a headroom
/// inspection on a PQ/HLG source under `ColourPolicy::Preserve` or an `Assign`
/// to an HDR space. Required exactly then, refused otherwise — the numbers
/// are the caller's, not defaults.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HdrWorking {
    /// The luminance that is `1.0` in the working space, in cd/m²: an
    /// exposure of 0 stops means "as bright as this", a `Tone` band's `0.5`
    /// means half of it. 203 is BT.2408's HDR reference white; 100 is SDR
    /// reference white. Values above 1.0 are the highlights, and they pass
    /// through every linear-light operation unclipped.
    pub reference_white_nits: f32,
    /// For HLG, the nominal display peak the OOTF is evaluated for on the way
    /// in and out (1000 per BT.2100). For PQ, the ceiling the graded pixels
    /// are limited to before encoding (at most 10 000, PQ's own).
    pub peak_nits: f32,
    /// What happens to what the grade put above `peak_nits` on the way out.
    pub limit: HdrLimit,
}

impl HdrWorking {
    /// Both luminances and the limit in range, each refused by its own field
    /// name.
    pub(crate) fn check(&self) -> Result<(), PixlError> {
        check_luminances(self.reference_white_nits, self.peak_nits)?;
        self.limit.check("hdr.limit", self.peak_nits)
    }
}

/// How a PQ/HLG source is *read* into linear light without being written
/// back: `analyze`'s linear measurement. The same two numbers as
/// [`HdrWorking`], without a limit — nothing leaves the working space.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HdrSignal {
    /// The luminance that is `1.0` in the measurement, in cd/m².
    pub reference_white_nits: f32,
    /// For HLG, the nominal display peak the OOTF is evaluated for (1000 per
    /// BT.2100). For PQ, the top of the range the measurement spans (at most
    /// 10 000).
    pub peak_nits: f32,
}

impl HdrSignal {}

fn check_luminances(reference_white_nits: f32, peak_nits: f32) -> Result<(), PixlError> {
    if !(reference_white_nits > 0.0 && reference_white_nits.is_finite()) {
        return Err(PixlError::invalid(
            "hdr.reference_white_nits",
            format!("must be a positive luminance in cd/m², got {reference_white_nits}"),
        ));
    }
    if !(peak_nits > 0.0 && peak_nits <= crate::color::hdr::PQ_PEAK_NITS) {
        return Err(PixlError::invalid(
            "hdr.peak_nits",
            format!(
                "must be a positive luminance in cd/m² up to {}, got {peak_nits}",
                crate::color::hdr::PQ_PEAK_NITS
            ),
        ));
    }
    Ok(())
}

/// Where the source's peak luminance comes from.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Peak {
    /// What the file states: HEIF `clli` MaxCLL (else `mdcv` mastering peak),
    /// PNG `cLLi`/`mDCv`, JXL `intensity_target`. An `InvalidRequest` when the
    /// file states nothing — many PQ files do not.
    FromFile,
    /// A caller-supplied value in cd/m².
    Nits(f32),
}

/// What happens to colours the target gamut cannot hold after tone mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GamutMap {
    /// Per-channel clipping in the target space, as an ICC relative colorimetric
    /// transform does. Saturated highlights flatten.
    Clip,
    /// Luminance-preserving desaturation toward the gamut boundary along a soft
    /// knee. Needs a target with RGB primaries (not `Icc`, not grey).
    Compress,
}

/// What `ColourPolicy::ConvertTo` does with colours its target cannot hold.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ConvertGamut {
    /// The ICC colorimetric move: a channel past the target's cube clips
    /// at the output (an integer clamps, a gamma floors at 0), and the hue
    /// shifts.
    Clip,
    /// The master's gamut compression (Pass 80) toward the target's
    /// primaries: the picture's non-colours are guarded onto the visible
    /// range first, then each pixel past a knee set by the picture's
    /// reach is eased in along ICtCp's constant-hue line at its own
    /// luminance, so luminance and hue are kept and a picture that fits
    /// moves nothing. What lies above white is left to the output's clip,
    /// as the master's SDR way out leaves it. Needs a three-channel output
    /// and a target with RGB primaries (not grey, `Icc` or a log space).
    Compress {
        /// Measured on the whole picture (a region is refused by
        /// `colour.gamut`), or stated as the `color/gamut` node's report
        /// gave it.
        reach: master::MasterReach,
    },
}

/// What PIXL should do about colour. The caller names the outcome; PIXL never
/// picks a target on its own.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ColourPolicy {
    /// Carry the source's colour description through untouched and never alter a
    /// pixel. The cheapest path and the one that cannot introduce error.
    Preserve,
    /// Re-tag without transforming: the pixels are left exactly as they are and
    /// declared to be in `to`. For sources that lie about their own colour, or
    /// that carry no description at all.
    Assign {
        /// The space the pixels are declared to be in.
        to: ColourSpaceRef,
    },
    /// Transform the pixels into `to` and describe the output as `to`.
    ConvertTo {
        /// The space the pixels are converted into.
        to: ColourSpaceRef,
        /// How the profile connection treats colours and white.
        intent: RenderingIntent,
        /// Map source black to destination black. Prevents crushed shadows when
        /// the two spaces have different black points.
        black_point_compensation: bool,
        /// What happens to colours `to` cannot hold.
        gamut: ConvertGamut,
    },
    /// Take a PQ or HLG source down to the SDR space `to`, with every judgement
    /// stated: the operator, both peak luminances and the gamut strategy. The
    /// only policy that accepts an HDR source bound for an SDR sink. An SDR
    /// source is refused — there is nothing to tone map.
    ToneMap {
        /// The SDR space the output is written in.
        to: ColourSpaceRef,
        /// The curve that rolls highlights off.
        operator: ToneMapOperator,
        /// What the operator's curve is applied to.
        mode: ToneMapMode,
        /// For PQ, the luminance the source's brightest content reaches. For
        /// HLG, which is display-relative, the nominal peak of the display its
        /// OOTF is evaluated for — 1000 cd/m² by BT.2100.
        source_peak: Peak,
        /// The luminance the output's white should represent — 100 for a
        /// reference SDR display, 203 for BT.2408's HDR-aware graphics white.
        target_peak_nits: f32,
        /// What happens to colours `to` cannot hold.
        gamut: GamutMap,
        /// Intent for the final move from the linear working space into `to`.
        intent: RenderingIntent,
        /// Map source black to destination black on the move into `to`.
        black_point_compensation: bool,
    },
    /// Place an SDR source into the HDR space `to` (`Rec2100Pq` or
    /// `Rec2100Hlg`), with every judgement stated: how it is expanded and
    /// what the output is encoded for. The pixels go source → linear → the
    /// grade, if any → the operator → nits → the transfer function; the
    /// output is tagged with CICP, its content light level is measured and
    /// written where the sink has a place for it. The only policy that
    /// produces an HDR output from an SDR source; an HDR source is refused —
    /// there is nothing to expand.
    Expand {
        /// The HDR space written: `Rec2100Pq` or `Rec2100Hlg`.
        to: ColourSpaceRef,
        /// How SDR values are placed on the HDR scale.
        operator: ExpandOperator,
        /// For HLG, the nominal display peak the inverse OOTF is evaluated for
        /// (1000 per BT.2100). For PQ, the ceiling the expanded pixels are
        /// limited to (at most 10 000). Measured MaxCLL never exceeds it.
        peak_nits: f32,
        /// What happens to expanded (and graded) luminance above `peak_nits`.
        limit: HdrLimit,
    },
    /// The master (Pass 75): the engine's own path from any source to an
    /// HDR or an SDR output, with its built-in numbers
    /// ([`master`](crate::color::master)) in place of the caller's. Every
    /// source enters one master, linear light with `1.0` = 203 cd/m², and
    /// nothing clamps it between steps. At the egress:
    /// - `headroom: false` writes SDR: whatever lies above white rolls off
    ///   into it through the display tone map, from `peak`; a picture with
    ///   nothing above white is unchanged.
    /// - `headroom: true` lets the master float above white, holds it to
    ///   `ceiling`, and writes PQ (JXL, PNG) or an SDR base with a gain map
    ///   (AVIF, JPEG); an SDR-only sink gets the base.
    ///
    /// `hdr`, `sdr`, `gain_map` and `encode.gain_map` are refused beside it:
    /// a request uses the master or the explicit fields, not both. The
    /// report's `master` states every built-in choice.
    Master {
        /// Whether the output keeps what lies above white.
        headroom: bool,
        /// The picture's highlight peak, measured on this render or stated.
        peak: master::MasterPeak,
        /// The HDR export's ceiling: required exactly when `headroom` is
        /// true, refused otherwise.
        ceiling: Option<master::Ceiling>,
        /// The picture's gamut reach (Pass 80), measured on this render or
        /// stated: how far its colours lie past the output's, which sets
        /// how much of the most saturated the gamut compression eases.
        reach: master::MasterReach,
        /// The look (Pass 70), named and never defaulted: PIXL's colour
        /// science at a version, or none. Its table applies to the linear
        /// master of any source, its tone curve to a RAW's scene frame only;
        /// after retouching, before the grade.
        look: crate::raw::look::RawLook,
        /// What a float sink receives (Pass 96): the working space as it
        /// stands, or extended linear Display P3 for a canvas or EDR.
        /// Required; it matters only where the sink takes floats.
        float: master::MasterFloat,
        /// A second, small SDR output from the same render (Pass 96): the
        /// master's SDR rendition in 8-bit Display P3 at a stated longest
        /// side, in `ConvertReport::companion`, for picture readers beside
        /// an HDR or float output. `None`: no companion.
        companion: Option<master::SdrCompanion>,
    },
}

/// How a source's colour space was determined. Reported so a caller can tell
/// "this file says it is sRGB" from "nothing said, so sRGB was assumed".
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ColourSource {
    /// An ICC profile was embedded in the file.
    IccProfile,
    /// CICP code points (HEIF `nclx` / PNG `cICP`) described the colour.
    Cicp,
    /// Nothing in the file described its colour; the format's documented default
    /// was assumed. Treat downstream colour as advisory, not authoritative.
    Assumed,
}

/// The colour of a decoded buffer, resolved from whatever the file provided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    /// The ICC profile describing these pixels, when one is available verbatim.
    pub icc: Option<Vec<u8>>,
    /// CICP code points describing these pixels, when available.
    pub cicp: Option<Cicp>,
    /// A built-in space, when the colour is one PIXL can name. Lets the encoder
    /// tag numerically even if there is no profile blob.
    pub space: Option<ColourSpaceRef>,
    pub source: ColourSource,
}

impl Resolved {
    /// A known space, stated rather than guessed.
    pub fn known(space: ColourSpaceRef) -> Self {
        Resolved {
            icc: None,
            cicp: space.cicp(),
            space: Some(space),
            source: ColourSource::Cicp,
        }
    }

    pub fn is_hdr(&self) -> bool {
        self.cicp.is_some_and(Cicp::is_hdr)
    }

    /// The signal's transfer class, by its CICP (no CICP: SDR, which is
    /// all an ICC profile can describe).
    pub fn signal_transfer(&self) -> SignalTransfer {
        self.cicp.map_or(SignalTransfer::Sdr, Cicp::signal_transfer)
    }

    /// A short human description, for reports and error messages.
    pub fn describe(&self) -> String {
        if let Some(space) = &self.space {
            return space.name().to_string();
        }
        if let Some(cicp) = self.cicp {
            return format!(
                "{} primaries, {} transfer",
                cicp.primaries_name(),
                cicp.transfer_name()
            );
        }
        if self.icc.is_some() {
            return "embedded ICC profile".to_string();
        }
        "unspecified".to_string()
    }
}

/// Resolve the colour of a decoded buffer from what the file actually provided:
/// an embedded ICC profile wins, then CICP code points, then the format default.
///
/// The precedence is not arbitrary. An ICC profile is the most specific thing a
/// file can say, and when a file carries both they are expected to agree — but if
/// they disagree, the profile is what colour-managed software will honour.
pub fn resolve(icc: Option<&[u8]>, cicp: Option<Cicp>, fallback: ColourSpaceRef) -> Resolved {
    if let Some(icc) = icc.filter(|b| !b.is_empty()) {
        return Resolved {
            icc: Some(icc.to_vec()),
            cicp,
            space: None,
            source: ColourSource::IccProfile,
        };
    }
    if let Some(cicp) = cicp {
        return Resolved {
            icc: None,
            cicp: Some(cicp),
            space: None,
            source: ColourSource::Cicp,
        };
    }
    Resolved {
        icc: None,
        cicp: fallback.cicp(),
        space: Some(fallback),
        source: ColourSource::Assumed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hdr_transfers_are_recognised_and_named() {
        let pq = Cicp {
            transfer: 16,
            ..Cicp::SRGB
        };
        assert!(pq.is_hdr());
        assert!(pq.transfer_name().contains("PQ"));
        assert!(!Cicp::SRGB.is_hdr());
    }

    #[test]
    fn an_embedded_profile_outranks_cicp_and_the_fallback() {
        let r = resolve(
            Some(b"fake-profile"),
            Some(Cicp::SRGB),
            ColourSpaceRef::Srgb,
        );
        assert_eq!(r.source, ColourSource::IccProfile);
        assert_eq!(r.icc.as_deref(), Some(&b"fake-profile"[..]));
        // The CICP is still carried: it may be the only thing some sinks can write.
        assert_eq!(r.cicp, Some(Cicp::SRGB));
    }

    #[test]
    fn an_empty_profile_is_not_a_profile() {
        let r = resolve(Some(&[]), None, ColourSpaceRef::DisplayP3);
        assert_eq!(r.source, ColourSource::Assumed);
        assert_eq!(r.space, Some(ColourSpaceRef::DisplayP3));
    }
}
