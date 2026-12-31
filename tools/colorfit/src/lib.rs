//! PIXL's camera-colour tooling (the Colour science epic, Passes 67–69):
//! the spectral maths a camera profile is measured and fitted with. Dev
//! only: the engine's tests read it, and only the matrices it fits ever
//! reach the engine.
//!
//! - [`spectrum`]: a spectral power distribution on rawtoaces-data's grid
//!   (380–780 nm at 5 nm), resampling, and integration against the CIE 1931
//!   2° observer.
//! - [`illuminant`]: CIE illuminant A from the CIE's formula, Planck's law,
//!   and the CIE daylight series from its components S0/S1/S2.
//! - [`lab`]: XYZ → CIELab and CIEDE2000.
//! - [`matrix`]: 3 × 3 arithmetic, chromaticities, Bradford.
//! - [`data`]: rawtoaces-data's JSON and the CIE's CSV tables, as
//!   `tests/colour/fetch.sh` downloads them.
//! - [`harness`]: a synthetic sensor's response to a chart under a light,
//!   the reference each patch should develop to, the D65-only baseline
//!   matrix, and ΔE statistics.
//! - [`dng`]: the chart as a CFA DNG, with the matrices under test in its
//!   tags, for the engine's `RawMode::Scene` to develop.
//! - [`fit`]: the fitter (Pass 69) — a calibration (ColorMatrix and
//!   ForwardMatrix) from a camera's spectral sensitivities under a light,
//!   by the Academy's procedure P-2013-001, minimising the mean CIEDE2000.
//! - [`libraw`]: LibRaw's colour table (the Adobe matrix `Container`
//!   develops a camera format with), read from the vendored source, and
//!   which LibRaw name each rawtoaces-data camera has.
//! - [`database`]: PIXL's camera database (Pass 68), the decisions it is
//!   made from and the document `data/camera-colour/v<N>.json` holds.
//! - [`pixlrgb`]: PixlRGB's candidate primaries (Pass 78), the smallest
//!   triangles holding every colour, and the figures set beside them.
//! - [`rawtoaces`]: rawtoaces' own fits of the same cameras under the same
//!   A and D65 (`tools/colorfit/rawtoaces/idt.json`), the fitter's
//!   cross-check.
//!
//! **Credits.** The camera sensitivities, the training reflectances, the
//! ISO 7589 studio tungsten and the CIE 1931 observer file are
//! rawtoaces-data's (Academy Software Foundation, Apache-2.0; the observer
//! table CC BY 4.0). The CIE's illuminant tables are the CIE's open-access
//! datasets, CC BY-SA 4.0: the daylight components S0/S1/S2 (DOI
//! 10.25039/CIE.DS.w7zunnny), the LED series (10.25039/CIE.DS.vgssnyfg) and
//! the fluorescent series (10.25039/CIE.DS.ukaymjdn), with the CIE 1931
//! observer (10.25039/CIE.DS.xvudnb9b, CC BY 4.0). Their data points are
//! used as facts; the matrices fitted from them are PIXL's.
//!
//! Every function states its maths; nothing here guesses a default.

pub mod data;
pub mod database;
pub mod dng;
pub mod fit;
pub mod harness;
pub mod illuminant;
pub mod lab;
pub mod libraw;
pub mod matrix;
pub mod pixlrgb;
pub mod rawtoaces;
pub mod spectrum;
